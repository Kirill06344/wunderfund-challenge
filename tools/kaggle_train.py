"""Запуск обучения на Kaggle: залить код, собрать ядро, дождаться, забрать ONNX.

Kaggle-ядро типа `script` — это **один** файл, а обучение у нас пакет
(`training/` с `models/`). Поэтому пакет едет приватным датасетом, а ядро
становится трёхстрочным стабом, который кладёт его на `sys.path` и зовёт
`main([...])`. Утилитные ядра (`kernel_sources`) для этого не годятся:
проверено 22.09 — источник монтируется как `/kaggle/input/notebooks/<user>/
<slug>/__script__.py`, на `sys.path` его нет, и имя файла всегда `__script__`,
то есть пакет из нескольких модулей так не довезти.

Опасность схемы — забыть обновить датасет и молча обучиться по старому коду.
Закрыта сверкой: хэш пакета считается локально и передаётся ядру ключом
`--expect-code-hash`, трейнер сверяет его на первой секунде и падает при
расхождении. Он же пишется в `training_log.json`, так что прогон пришпилен
к точной версии кода — для верификации топ-8 это строже, чем прежняя
копипаста файла в ядро.

    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --epochs 6
    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --fetch-only

Ядро приватное и без интернета: данные соревнования распространять нельзя.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import zipfile
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KAGGLE = str(ROOT / '.venv' / 'bin' / 'kaggle')
PACKAGE = ROOT / 'training'

from training.codehash import package_hash  # noqa: E402


def run(*args: str, check: bool = True) -> str:
    result = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    output = (result.stdout or '') + (result.stderr or '')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(args)} упал:\n{output}')
    return output


def upload_code(user: str, code_slug: str, staging: Path) -> str:
    """Залить пакет `training/` приватным датасетом. Возвращает его хэш.

    Пакет кладётся одним zip, а не деревом файлов: `datasets create` по
    умолчанию пропускает подкаталоги (`--dir-mode skip`) и отвечает «Please
    upload at least one file», а полагаться на то, распакует ли Kaggle архив
    при монтировании, не хочется — стаб распакует сам.
    """
    digest = package_hash(PACKAGE)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(staging / 'training.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob('*.py')):
            if '__pycache__' not in path.parts:
                archive.write(path, Path('training') / path.relative_to(PACKAGE))
    dataset = f'{user}/{code_slug}'
    (staging / 'dataset-metadata.json').write_text(json.dumps({
        'title': code_slug.replace('-', ' '), 'id': dataset,
        'licenses': [{'name': 'other'}],
    }, indent=2))
    existing = run('datasets', 'list', '--mine', '-s', code_slug, check=False)
    if dataset in existing:
        print(run('datasets', 'version', '-p', str(staging), '-m', digest, '-q'))
    else:
        # Без --public: датасет создаётся приватным. Код публиковать нельзя.
        print(run('datasets', 'create', '-p', str(staging), '-q'))
    print(f'код залит: {dataset}, хэш пакета {digest}')
    return digest


def build_kernel(folder: Path, user: str, slug: str, data_slug: str, code_slug: str,
                 train_args: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Ядро — стаб. Путь ищем глобом, а не зашиваем: Kaggle монтирует датасет
    # не всегда по ожидаемому слагу (та же причина, что у resolve_data).
    (folder / 'run_training.py').write_text(
        '# === сгенерировано tools/kaggle_train.py ===\n'
        'import sys, zipfile\n'
        'from pathlib import Path\n'
        '# Два пути: Kaggle мог распаковать архив сам при монтировании, а мог\n'
        '# оставить его как файл. Ищем сначала готовое дерево, потом zip.\n'
        "found = sorted(Path('/kaggle/input').rglob('training/train.py'))\n"
        'if found:\n'
        '    root = found[0].parents[1]\n'
        'else:\n'
        "    archives = sorted(Path('/kaggle/input').rglob('training.zip'))\n"
        '    if not archives:\n'
        "        raise SystemExit('пакет training не найден под /kaggle/input')\n"
        "    root = Path('/kaggle/working/code')\n"
        '    zipfile.ZipFile(archives[0]).extractall(root)\n'
        'sys.path.insert(0, str(root))\n'
        "print(f'пакет: {root}', flush=True)\n"
        'from training.train import main\n'
        f'main({train_args!r})\n')
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{user}/{slug}',
        'title': slug.replace('-', ' '),
        'code_file': 'run_training.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [f'{user}/{data_slug}', f'{user}/{code_slug}'],
        'competition_sources': [],
        'kernel_sources': [],
    }, indent=2))


def wait(kernel: str, poll: int, timeout_minutes: int) -> str:
    deadline = time.time() + timeout_minutes * 60
    last = ''
    while time.time() < deadline:
        status = run('kernels', 'status', kernel, check=False).strip()
        if status != last:
            print(f'[{time.strftime("%H:%M:%S")}] {status}', flush=True)
            last = status
        lowered = status.lower()
        if 'complete' in lowered or 'error' in lowered or 'cancel' in lowered:
            return status
        time.sleep(poll)
    raise SystemExit(f'ядро не завершилось за {timeout_minutes} мин: {last}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slug', default='wnn-gru-trial')
    parser.add_argument('--user', default='badzhik')
    parser.add_argument('--data-slug', default='wnn-subset-200')
    parser.add_argument('--code-slug', default='wnn-code',
                        help='приватный датасет с пакетом training/')
    parser.add_argument('--arch', default=None, help='архитектура из training/models')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--extra', default='',
                        help='ключи training.train как есть, напр. "--standardize --ema 0.999"')
    parser.add_argument('--poll', type=int, default=30)
    parser.add_argument('--timeout-minutes', type=int, default=90)
    parser.add_argument('--fetch-only', action='store_true', help='только забрать результат')
    args = parser.parse_args()

    kernel = f'{args.user}/{args.slug}'
    out = ROOT / 'runs' / args.slug
    folder = ROOT / 'runs' / 'kernels' / args.slug

    if not args.fetch_only:
        digest = upload_code(args.user, args.code_slug, folder.parent / f'{args.slug}-code')
        extra = shlex.split(args.extra)
        # Ключ, заданный в --extra, вытесняет умолчание, а не дублирует его.
        # Раньше в ядре читалось `--seed 1 … --seed 2` и `--chunk 512 … --chunk 2048`:
        # argparse берёт последний, то есть работало, но такую строку пришлось бы
        # объяснять на верификации топ-8.
        defaults = [
            ('--epochs', str(args.epochs)), ('--batch', str(args.batch)),
            ('--chunk', str(args.chunk)), ('--lr', str(args.lr)),
            ('--holdout', str(args.holdout)), ('--seed', str(args.seed)),
        ] + ([('--arch', args.arch)] if args.arch else [])
        train_args = ['--data', f'/kaggle/input/{args.data_slug}',
                      '--out', '/kaggle/working/model']
        for flag, value in defaults:
            if flag not in extra:
                train_args += [flag, value]
        train_args += ['--require-gpu', '--expect-code-hash', digest] + extra
        build_kernel(folder, args.user, args.slug, args.data_slug, args.code_slug, train_args)
        print(run('kernels', 'push', '-p', str(folder)))
        time.sleep(10)  # статус появляется не мгновенно
        status = wait(kernel, args.poll, args.timeout_minutes)
        if 'error' in status.lower():
            print(run('kernels', 'output', kernel, '-p', str(out), check=False))
            raise SystemExit(f'ядро упало: {status}')

    out.mkdir(parents=True, exist_ok=True)
    print(run('kernels', 'output', kernel, '-p', str(out)))
    log = out / f'{args.slug}.log'
    if log.exists():
        entries = json.loads(log.read_text())
        print('--- лог ядра ---')
        print('\n'.join(e.get('data', '') for e in entries[-40:]))
    for item in sorted(out.iterdir()):
        print(f'  {item.name}: {item.stat().st_size} байт')


if __name__ == '__main__':
    main()
