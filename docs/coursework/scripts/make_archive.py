"""Собирает архив курсовой для dl.spbstu.ru: отчёт, код для проверки и обучения.

    .venv/bin/python docs/coursework/scripts/make_archive.py

Результат: dist/alfa-connectome-coursework.zip. Модели в архив не входят, они скачиваются с Hugging Face
скриптом fetch_model.py (раздел 7 отчёта). Данных соревнования, прогнозов и приватных разбиений нет.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

NAME = "alfa-connectome-coursework"
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def files():
    yield from ["utils.py", "requirements.txt", "tools/make_subset.py"]
    for pattern in ("src/*.py", "src/models/*.py", "src/seq_weight.json"):
        yield from sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))
    yield from sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs").rglob("*") if p.is_file())
    for p in sorted((ROOT / "docs/coursework").rglob("*")):
        if p.is_file() and not SKIP_PARTS & set(p.parts) and p.suffix != ".pyc":
            yield str(p.relative_to(ROOT))


def main() -> None:
    out = ROOT / "dist" / f"{NAME}.zip"
    out.parent.mkdir(exist_ok=True)
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files():
            z.write(ROOT / rel, f"{NAME}/{rel}")
            count += 1
    print(f"{out}: {out.stat().st_size / 1e6:.1f} МБ, {count} файлов")


if __name__ == "__main__":
    main()
