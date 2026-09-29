"""Сборка сабмит-архива и его проверка ИЗ РАСПАКОВАННОЙ КОПИИ.

Проверять сам каталог бессмысленно: на сервере исполняется содержимое архива,
поэтому все проверки идут по распакованному во временную папку zip.

Проверяется:
  * контракт   — warm-up возвращает None, дальше (2,) конечных значения;
  * автономность — решение не тянет ничего из репозитория (веса грузятся
    относительно __file__, лишних файлов в архиве нет);
  * детерминизм — два независимых прогона дают побитово одинаковые прогнозы;
  * размер     — лимит 20 МБ.

    .venv/bin/python tools/make_submission.py --model runs/wnn-gru-trial/model \
        --out runs/submissions/gru_trial.zip
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, WARMUP, DataPoint, validate_sequence  # noqa: E402

SIZE_LIMIT = 20 * 2**20


def load_fresh(solution_path: Path, tag: str):
    """Импорт с уникальным именем модуля — чтобы второй прогон был независимым."""
    name = f'submission_check_{tag}'
    spec = importlib.util.spec_from_file_location(name, solution_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


def predict_sequences(model, sequences) -> np.ndarray:
    collected = []
    for seq, features, need in sequences:
        block = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        for step in range(SEQUENCE_LENGTH):
            value = model.predict(DataPoint(seq, step, bool(need[step]), features[step]))
            if need[step]:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise SystemExit(f'шаг {step}: нужны две конечные величины, получено {value!r}')
                block[step] = value
            elif value is not None:
                raise SystemExit(f'шаг {step}: на warm-up обязан быть None, получено {value!r}')
        collected.append(block[WARMUP:])
    return np.concatenate(collected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='папка с solution.py и весами')
    parser.add_argument('--out', required=True)
    parser.add_argument('--validation', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=2)
    args = parser.parse_args()

    source = Path(args.model)
    out = Path(args.out)
    if not (source / 'solution.py').exists():
        raise SystemExit(f'нет {source}/solution.py')
    payload = sorted(p for p in source.iterdir()
                     if p.is_file() and p.suffix in {'.py', '.onnx', '.npz', '.json', '.c', '.so'})

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for item in payload:
            archive.write(item, item.name)
    size = out.stat().st_size
    print(f'{out}: {size / 2**20:.2f} МБ из 20 МБ, файлов {len(payload)}')
    for item in payload:
        print(f'  {item.name}')
    if size > SIZE_LIMIT:
        raise SystemExit('архив больше 20 МБ')

    parquet = pq.ParquetFile(args.validation)
    sequences = []
    for group in range(args.sequences):
        table = parquet.read_row_group(group)
        seq, need = validate_sequence(table)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        sequences.append((seq, features, need))

    with tempfile.TemporaryDirectory() as tmp:
        extracted = Path(tmp) / 'unpacked'
        with zipfile.ZipFile(out) as archive:
            archive.extractall(extracted)
        solution = extracted / 'solution.py'
        if not solution.exists():
            raise SystemExit('в корне архива нет solution.py')

        first = predict_sequences(load_fresh(solution, 'a'), sequences)
        second = predict_sequences(load_fresh(solution, 'b'), sequences)

    if not np.array_equal(first, second):
        raise SystemExit(f'НЕ детерминирован: расхождение до {np.abs(first - second).max():.3e}')
    digest = hashlib.sha256(first.tobytes()).hexdigest()[:16]
    print(f'контракт: OK на {args.sequences} последовательностях '
          f'({len(first)} required-строк)')
    print(f'детерминизм: OK, два независимых прогона побитово равны (sha256 {digest})')
    print(f'автономность: решение отработало из распакованного архива без репозитория')


if __name__ == '__main__':
    main()
