"""sha256 пакета обучения — общий для трейнера и сборщика ядра.

Код едет на Kaggle приватным датасетом, а датасет можно забыть обновить, и
тогда обучение молча пойдёт по старой версии. Поэтому `kaggle_train.py`
считает хэш локально и передаёт его ядру ключом `--expect-code-hash`, а
трейнер сверяет на первой секунде и падает при расхождении — тем же приёмом,
что `--require-gpu` ловит ядро без ускорителя.

Модуль намеренно без зависимостей: его импортирует и сборщик ядра, которому
torch не нужен.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def package_files(folder: Path) -> list[Path]:
    """Что едет в пакете: все `.py` и данные к коду — веса посл. `seqweights/*.npy`,
    списки посл. `seqsplits/*.npy` и стартовые веса для дообучения `init/*.pt`."""
    folder = Path(folder)
    files = [p for p in folder.rglob('*.py') if '__pycache__' not in p.parts]
    files += list((folder / 'seqweights').glob('*.npy'))
    files += list((folder / 'seqsplits').glob('*.npy'))
    files += list((folder / 'init').glob('*.pt'))
    return sorted(files)


def package_hash(folder: Path) -> str:
    """Хэш по всем файлам пакета: путь относительно корня плюс содержимое."""
    digest = hashlib.sha256()
    for path in package_files(folder):
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
