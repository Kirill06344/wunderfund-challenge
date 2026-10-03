"""Запуск обучения на Kaggle: залить код, собрать ядро, дождаться, забрать ONNX.

Kaggle-ядро типа `script` — это **один** файл, а обучение у нас пакет
(`src/` с `models/`). Поэтому пакет едет приватным датасетом, а ядро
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

    .venv/bin/python tools/kaggle_train.py --config configs/2000b/ple8.yaml
    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --epochs 6
    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --fetch-only

Ядро можно запустить на аккаунте второго участника команды (его квота GPU):
`--runner-user` и `--runner-token` (файл его access_token). Код по-прежнему
заливает `--user` своим токеном, ядро читает данные и код из датасетов
`--user`, расшаренных исполнителю (Viewer).

Ядро приватное и без интернета: данные соревнования распространять нельзя.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
PACKAGE = ROOT / 'src'

from src.codehash import package_files, package_hash  # noqa: E402


class Tee:
    """Печать и в терминал, и в runs/<slug>/train.log — лог запуска всегда рядом с моделью."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, 'a', encoding='utf-8')

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def safety_gate() -> None:
    """Не запускать обучение, пока локальные тесты не зелёные (tests/)."""
    result = subprocess.run([sys.executable, '-m', 'pytest', '-x', '--disable-warnings', str(ROOT / 'tests')],
                            cwd=ROOT, capture_output=True, text=True)
    tail = '\n'.join((result.stdout + result.stderr).strip().splitlines()[-15:])
    if result.returncode:
        raise SystemExit(f'тесты упали, ядро не запускаю (--skip-tests — на свой риск):\n{tail}')
    summary = [line for line in tail.splitlines() if 'passed' in line]
    print(f'тесты: {summary[-1] if summary else tail.splitlines()[-1]}')


def run(*args: str, check: bool = True, token: str | None = None) -> str:
    # token — путь к access_token другого аккаунта; KAGGLE_API_TOKEN принимает
    # и путь, и перекрывает ~/.kaggle/access_token.
    # Без token — аккаунт по умолчанию (~/.kaggle/access_token): KAGGLE_API_TOKEN из окружения убираем, иначе
    # операции владельца (заливка кода) молча уходят от имени исполнителя (01.10: очередь экспортировала токен ripkob).
    env = ({**os.environ, 'KAGGLE_API_TOKEN': token} if token
           else {k: v for k, v in os.environ.items() if k != 'KAGGLE_API_TOKEN'})
    result = subprocess.run([KAGGLE, *args], capture_output=True, text=True, env=env)
    output = (result.stdout or '') + (result.stderr or '')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(args)} упал:\n{output}')
    return output


ACTIVE = ROOT / 'runs' / '.kaggle' / 'active'


def worker_status(output: str) -> str | None:
    """Статус ядра из ответа `kernels status` (`queued`, `running`, `complete`, `error`, `cancel_…`).

    None — статуса в ответе нет: сетевой сбой (02.10 `NameResolutionError` выдали за падение ядра) или нет доступа."""
    match = re.search(r'\bhas status [\"\'](?:KernelWorkerStatus\.)?([A-Za-z_]+)[\"\']', output)
    return match.group(1).lower() if match else None


def finished(status: str | None) -> bool:
    return status in ('complete', 'error') or (status or '').startswith('cancel')


def kernel_gone(output: str) -> bool:
    """Ядра нет или оно не видно этому аккаунту — Kaggle отвечает одинаково (`Permission 'kernels.get' was denied`)."""
    return bool(re.search(r'Cannot access kernel|\b404\b|not found', output, re.IGNORECASE))


def queued_kernels(token: str | None, digest: str) -> list[str]:
    """Наши ядра в очереди, ждущие другой версии кода, чем `digest`.

    Завершённые и пропавшие вычищаются; без ответа (сеть) запись сохраняется и бережёт ядро от чужого кода.
    Статус спрашивается токеном аккаунта, запустившего ядро (третье поле записи): чужой аккаунт ядро не видит.

    Ядро читает код из датасета в момент старта, а не отправки: новая версия,
    залитая, пока другое ядро ждёт в очереди, достанется ему, и проверка хэша
    его уронит (27.09 так едва не потеряли прогон). RUNNING — уже смонтировано.
    """
    waiting = []
    for entry in sorted(ACTIVE.glob('*')) if ACTIVE.exists() else []:
        kernel, expects, owner = (entry.read_text().split() + ['', ''])[:3]
        output = run('kernels', 'status', kernel, check=False,
                     token=token if not owner else None if owner == '-' else owner)
        status = worker_status(output)
        if finished(status) or (status is None and kernel_gone(output)):
            entry.unlink()
        elif status in ('queued', None) and expects != digest:
            waiting.append(kernel)
    return waiting


def updated_at(listing: str, dataset: str) -> str:
    """Время последнего обновления датасета из `datasets list` (строка таблицы с его ref) или ''."""
    for line in listing.splitlines():
        parts = line.split()
        if parts and parts[0] == dataset:
            stamps = [p for p in parts if p[:2] == '20' and '-' in p]
            return ' '.join(parts[parts.index(stamps[0]):parts.index(stamps[0]) + 2]) if stamps else ''
    return ''


def upload_code(user: str, code_slug: str, staging: Path, token: str | None) -> str:
    """Залить пакет `src/` приватным датасетом. Возвращает его хэш.

    Пакет кладётся одним zip, а не деревом файлов: `datasets create` по
    умолчанию пропускает подкаталоги (`--dir-mode skip`) и отвечает «Please
    upload at least one file», а полагаться на то, распакует ли Kaggle архив
    при монтировании, не хочется — стаб распакует сам.

    Пока новая версия обрабатывается, ядро чужого аккаунта (`token`) не
    принимает датасет источником («not valid dataset sources», 24.09) и
    остаётся без кода; `datasets status` при этом уже отвечает `ready` про
    прошлую версию. Поэтому неизменённый код не перезаливается вовсе, а после
    заливки ждём, пока исполнитель увидит новый список файлов.
    """
    digest = package_hash(PACKAGE)
    dataset = f'{user}/{code_slug}'
    marker = staging.parent / f'.{code_slug}.hash'
    if marker.exists() and marker.read_text() == digest:
        print(f'код не менялся: {dataset}, хэш пакета {digest}')
        return digest
    waiting = queued_kernels(token, digest)
    if waiting:
        raise SystemExit(f'код изменился ({digest}), а в очереди ядра {waiting}: новая версия '
                         f'досталась бы им и уронила проверку хэша. Дождаться их старта.')
    before = run('datasets', 'files', '-v', dataset, check=False, token=token)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(staging / 'src.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in package_files(PACKAGE):
            archive.write(path, Path('src') / path.relative_to(PACKAGE))
    (staging / 'dataset-metadata.json').write_text(json.dumps({
        'title': code_slug.replace('-', ' '), 'id': dataset,
        'licenses': [{'name': 'other'}],
    }, indent=2))
    existing = run('datasets', 'list', '--mine', '-s', code_slug, check=False)
    stamp = updated_at(existing, dataset)
    if dataset in existing:
        out = run('datasets', 'version', '-p', str(staging), '-m', digest, '-q')
    else:
        # Без --public: датасет создаётся приватным. Код публиковать нельзя.
        out = run('datasets', 'create', '-p', str(staging), '-q')
    print(out)
    if 'error' in out.lower():  # CLI отвечает кодом 0 и на «Dataset creation error»
        raise SystemExit(f'{dataset}: заливка кода не удалась:\n{out}')
    for _ in range(40):
        time.sleep(15)
        now = run('datasets', 'files', '-v', dataset, check=False, token=token)
        fresh = updated_at(run('datasets', 'list', '--mine', '-s', code_slug, check=False), dataset)
        # Kaggle распаковывает архив при обработке: в списке `src/…`, а не `src.zip`. Новая версия — по времени
        # обновления у владельца (сравнение списков ложно срабатывает, если `before` пришёл с ошибкой).
        if (fresh and fresh != stamp and now != before and 'error' not in now.lower()
                and ('src/' in now or 'src.zip' in now)):
            break
    else:
        raise SystemExit(f'{dataset}: новая версия не видна за 10 мин')
    marker.write_text(digest)
    print(f'код залит: {dataset}, хэш пакета {digest}')
    return digest


def build_kernel(folder: Path, runner: str, owner: str, slug: str, data_slug: str,
                 code_slug: str, train_args: list[str], extra_data: list[str],
                 entry: str = 'src.train') -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Ядро — стаб. Путь ищем глобом, а не зашиваем: Kaggle монтирует датасет
    # не всегда по ожидаемому слагу (та же причина, что у resolve_data).
    (folder / 'run_training.py').write_text(
        '# === сгенерировано tools/kaggle_train.py ===\n'
        'import sys, zipfile\n'
        'from pathlib import Path\n'
        '# Два пути: Kaggle мог распаковать архив сам при монтировании, а мог\n'
        '# оставить его как файл. Ищем сначала готовое дерево, потом zip.\n'
        "found = sorted(Path('/kaggle/input').rglob('src/train.py'))\n"
        'if found:\n'
        '    root = found[0].parents[1]\n'
        'else:\n'
        "    archives = sorted(Path('/kaggle/input').rglob('src.zip'))\n"
        '    if not archives:\n'
        "        raise SystemExit('пакет src не найден под /kaggle/input')\n"
        "    root = Path('/kaggle/working/code')\n"
        '    zipfile.ZipFile(archives[0]).extractall(root)\n'
        'sys.path.insert(0, str(root))\n'
        "print(f'пакет: {root}', flush=True)\n"
        f'from {entry} import main\n'
        f'main({train_args!r})\n')
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{runner}/{slug}',
        'title': slug.replace('-', ' '),
        'code_file': 'run_training.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [f'{owner}/{s}' for s in (data_slug, code_slug, *extra_data)],
        'competition_sources': [],
        'kernel_sources': [],
    }, indent=2))


def wait(kernel: str, poll: int, timeout_minutes: int, token: str | None,
         requeue=None, requeue_minutes: int = 0) -> str:
    """Ждать конца ядра. Зависшее в QUEUED дольше `requeue_minutes` — `requeue()`.

    27.09 ядра трижды стояли в QUEUED по 25+ минут при свободных слотах и
    стартовали сразу после удаления и повторной отправки. Два слота у нас
    никогда не заняты больше чем двумя своими запусками, так что долгий QUEUED —
    зависание, а не очередь; повтор стоит только места в очереди.

    Срок — по `time.monotonic()`: в Linux эти часы стоят, пока ноутбук спит. По настенным часам ночью 03.10
    ожидание после пробуждения сразу сдалось, хотя ядра к тому времени уже были COMPLETE.
    """
    deadline = time.monotonic() + timeout_minutes * 60
    last, queued_since, retries = '', None, 0
    while time.monotonic() < deadline:
        status = run('kernels', 'status', kernel, check=False, token=token).strip()
        if status != last:
            print(f'[{time.strftime("%H:%M:%S")}] {status}', flush=True)
            last = status
        lowered = worker_status(status)
        if finished(lowered):
            return status
        if lowered == 'queued':
            queued_since = queued_since or time.monotonic()
            if (requeue and requeue_minutes and retries < 2
                    and time.monotonic() - queued_since > requeue_minutes * 60):
                retries += 1
                print(f'[{time.strftime("%H:%M:%S")}] QUEUED дольше {requeue_minutes} мин — '
                      f'удаляю и отправляю заново (попытка {retries})', flush=True)
                requeue()
                queued_since, last = None, ''
        elif lowered is not None:
            queued_since = None
        time.sleep(poll)
    raise SystemExit(f'ядро не завершилось за {timeout_minutes} мин: {last}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='',
                        help='YAML эксперимента (src/config.py): слаг, данные и ключи трейнера')
    parser.add_argument('--skip-tests', action='store_true', help='не гонять tests/ перед запуском')
    parser.add_argument('--dry-run', action='store_true',
                        help='показать слаг, датасеты и ключи ядра и выйти, ничего не заливая')
    parser.add_argument('--slug', default='wnn-gru-trial')
    parser.add_argument('--user', default='badzhik', help='владелец данных и кода')
    parser.add_argument('--runner-user', default=None,
                        help='аккаунт, на котором идёт ядро; по умолчанию --user')
    parser.add_argument('--runner-token', default=None,
                        help='файл access_token аккаунта-исполнителя')
    parser.add_argument('--data-slug', default='wnn-subset-200')
    parser.add_argument('--code-slug', default='wnn-code',
                        help='приватный датасет с пакетом src/')
    parser.add_argument('--extra-data', action='append', default=[],
                        help='ещё датасет --user в ядро, напр. учитель для --teacher')
    parser.add_argument('--entry', default='src.train',
                        help='модуль пакета с main(argv); не трейнер — ключи только из --extra '
                             '(плюс --out, --require-gpu, --expect-code-hash)')
    parser.add_argument('--arch', default=None, help='архитектура из src/models')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--extra', default='',
                        help='ключи src.train как есть, напр. "--standardize --ema 0.999"')
    parser.add_argument('--requeue-minutes', type=int, default=20,
                        help='QUEUED дольше — удалить ядро и отправить заново (0 — не трогать)')
    parser.add_argument('--poll', type=int, default=30)
    parser.add_argument('--timeout-minutes', type=int, default=90)
    parser.add_argument('--fetch-only', action='store_true', help='только забрать результат')
    args = parser.parse_args()

    config = None
    if args.config:
        from src.config import load_config
        config = load_config(Path(args.config))
        kaggle = config['kaggle']
        args.slug = config['slug']
        args.data_slug = kaggle.get('data_slug', args.data_slug)
        args.extra_data = list(kaggle.get('extra_data', [])) + args.extra_data
        args.entry = kaggle.get('entry', args.entry)
        args.timeout_minutes = kaggle.get('timeout_minutes', args.timeout_minutes)

    if bool(args.runner_user) != bool(args.runner_token):
        raise SystemExit('--runner-user и --runner-token задаются только вместе')
    runner = args.runner_user or args.user
    token = str(Path(args.runner_token).expanduser()) if args.runner_token else None
    kernel = f'{runner}/{args.slug}'
    out = ROOT / 'runs' / args.slug
    # Служебное (стаб ядра, заливка кода) — в runs/.kaggle, результаты — в runs/<slug>.
    folder = ROOT / 'runs' / '.kaggle' / args.slug
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(sys.stdout, out / 'train.log')
        # И stderr: SystemExit с причиной падения печатается туда, а запуск из
        # очереди идёт с выводом в /dev/null — без этого он умирал молча.
        sys.stderr = Tee(sys.stderr, out / 'train.log')

    if not args.fetch_only:
        if not args.skip_tests:
            safety_gate()
        if args.dry_run:
            digest = package_hash(PACKAGE)
        else:
            digest = upload_code(args.user, args.code_slug, folder.parent / f'{args.slug}-code',
                                 token)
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
        if config is not None:
            if args.extra:
                raise SystemExit('--config и --extra вместе не используются: всё — в YAML')
            from src.config import train_argv
            from src.train import build_parser
            train_args = ['--data', f'/kaggle/input/{args.data_slug}',
                          '--out', '/kaggle/working/model',
                          *train_argv(build_parser(), config['train'])]
        elif args.entry == 'src.train':
            train_args = ['--data', f'/kaggle/input/{args.data_slug}',
                          '--out', '/kaggle/working/model']
            for flag, value in defaults:
                if flag not in extra:
                    train_args += [flag, value]
        else:
            train_args = ['--out', '/kaggle/working/model']
        train_args += ['--require-gpu', '--expect-code-hash', digest] + extra
        if args.dry_run:
            print(f'ядро {kernel}\nданные {[args.data_slug, *args.extra_data]}\n'
                  f'точка входа {args.entry}\nключи {" ".join(train_args)}')
            return
        if config is not None:
            import yaml
            out.mkdir(parents=True, exist_ok=True)
            (out / 'config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True,
                                                            sort_keys=False))
        build_kernel(folder, runner, args.user, args.slug, args.data_slug, args.code_slug,
                     train_args, args.extra_data, args.entry)
        def push():
            print(run('kernels', 'push', '-p', str(folder), token=token))
            time.sleep(10)  # статус появляется не мгновенно

        def requeue():
            run('kernels', 'delete', '-y', kernel, check=False, token=token)
            time.sleep(10)
            push()

        push()
        ACTIVE.mkdir(parents=True, exist_ok=True)
        (ACTIVE / args.slug).write_text(f'{kernel} {digest} {token or "-"}')
        status = wait(kernel, args.poll, args.timeout_minutes, token,
                      requeue=requeue, requeue_minutes=args.requeue_minutes)
        (ACTIVE / args.slug).unlink(missing_ok=True)
        if worker_status(status) == 'error':
            print(run('kernels', 'output', kernel, '-p', str(out), check=False, token=token))
            raise SystemExit(f'ядро упало: {status}')

    out.mkdir(parents=True, exist_ok=True)
    print(run('kernels', 'output', kernel, '-p', str(out), token=token))
    log = out / f'{args.slug}.log'
    if log.exists():
        entries = json.loads(log.read_text())
        print('--- лог ядра ---')
        print('\n'.join(e.get('data', '') for e in entries[-40:]))
    for item in sorted(out.iterdir()):
        print(f'  {item.name}: {item.stat().st_size} байт')


if __name__ == '__main__':
    main()
