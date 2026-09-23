"""Заливка подвыборки на Kaggle приватным датасетом.

Данные соревнования распространять запрещено — публикация = дисквалификация.
Поэтому: `kaggle datasets create` вызывается без `--public`, а после заливки
приватность **перепроверяется запросом к API**, а не принимается на веру.

    .venv/bin/python tools/kaggle_upload.py --dir data/subset_200
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / '.venv' / 'bin' / 'kaggle')


def run(*args: str) -> str:
    result = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    output = (result.stdout or '') + (result.stderr or '')
    if result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(args)} упал:\n{output}')
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', required=True)
    parser.add_argument('--user', default='badzhik')
    parser.add_argument('--slug', default=None, help='по умолчанию по имени папки')
    parser.add_argument('--new-version', action='store_true', help='обновить существующий датасет')
    args = parser.parse_args()

    folder = Path(args.dir).resolve()
    manifest = json.loads((folder / 'manifest.json').read_text())
    slug = args.slug or f'wnn-{folder.name.replace("_", "-")}'
    dataset = f'{args.user}/{slug}'

    # Название — строго из слага, а не из имени папки: иначе `--slug` уводит
    # их врозь, и в веб-интерфейсе появляются датасеты с неразличимыми
    # надписями (так завелись «wnn subset 2000» в двух экземплярах — 22.09).
    (folder / 'dataset-metadata.json').write_text(json.dumps({
        'title': slug.replace('-', ' '),
        'id': dataset,
        'licenses': [{'name': 'other'}],
    }, indent=2))

    size = sum(f.stat().st_size for f in folder.iterdir()) / 2**20
    print(f'{dataset}: {manifest["sequences"]} последовательностей, {size:.0f} МБ')

    started = time.perf_counter()
    if args.new_version:
        print(run('datasets', 'version', '-p', str(folder), '-m',
                  f'{manifest["sequences"]} sequences, seed {manifest["seed"]}', '-q'))
    else:
        # Без --public: датасет создаётся приватным.
        print(run('datasets', 'create', '-p', str(folder), '-q'))
    print(f'заливка: {(time.perf_counter() - started) / 60:.1f} мин '
          f'({size / (time.perf_counter() - started):.1f} МБ/с)')

    verify_private(dataset, slug)
    print(f'\nна Kaggle подключать как: /kaggle/input/{slug}/')


def verify_private(dataset: str, slug: str) -> None:
    """Спросить у сервера, приватный ли датасет.

    `datasets list --mine` индексируется с задержкой и сразу после заливки
    возвращает пусто, поэтому источник правды — `datasets metadata`: она
    отдаёт запись сервера с полем isPrivate.
    """
    import tempfile

    # Сразу после заливки датасет ещё создаётся и metadata отвечает 403 —
    # это не «не приватный», это «пока не готов». Повторяем, а не сдаёмся:
    # непроверенная приватность недопустима.
    info = {}
    for attempt in range(40):  # 46 ГБ обрабатывались на стороне Kaggle >10 мин
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([KAGGLE, 'datasets', 'metadata', '-p', tmp, dataset],
                                    capture_output=True, text=True)
            if result.returncode == 0:
                info = json.loads((Path(tmp) / 'dataset-metadata.json').read_text()).get('info', {})
                break
        print(f'metadata ещё не отвечает (попытка {attempt + 1}/40), ждём 30 с', flush=True)
        time.sleep(30)
    else:
        raise SystemExit(f'!!! не удалось проверить приватность {dataset} — '
                         f'проверить вручную или удалить:\n'
                         f'    .venv/bin/kaggle datasets delete {dataset}')
    private = info.get('isPrivate')
    if private is not True:
        raise SystemExit(
            f'!!! {dataset}: isPrivate={private!r} — данные соревнования '
            f'распространять запрещено, удалить немедленно:\n'
            f'    .venv/bin/kaggle datasets delete {dataset}')
    print(f'приватность подтверждена сервером: isPrivate={private}')

    # Вторая, независимая проверка: приватного датасета не должно быть видно
    # в публичном поиске.
    public = run('datasets', 'list', '-s', slug, '--csv')
    if slug in public:
        raise SystemExit(f'!!! {dataset} виден в публичном поиске:\n{public}')
    print('в публичном поиске не виден')
    print(run('datasets', 'files', dataset))


if __name__ == '__main__':
    main()
