"""Сверка батчевого скорера с построчным — контракт доверия к `score_batch.py`.

Гоняет одни и те же последовательности двумя путями: построчно через
`PredictionModel.predict(DataPoint)` (как это делает платформа) и батчем через
ONNX целиком. Сравнивает и сырые прогнозы, и итоговую метрику.

Запускать после каждого нового экспорта ONNX — это проверка того, что батчевый
прогон эквивалентен тому, что будет исполняться на сервере.

    .venv/bin/python tools/check_batch_equiv.py --sequences 30
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import numpy as np
import pyarrow.parquet as pq

from utils import SEQUENCE_LENGTH, WARMUP, DataPoint, GlobalAccumulator  # noqa: E402
from score_batch import BatchRunner, read_sequence  # noqa: E402

# Допуск: float32-арифметика в разном порядке (пошагово против свёрнутого
# батчевого ядра) расходится на уровне единиц ULP, накапливаясь по 20k шагов.
PREDICTION_TOLERANCE = 2e-4
METRIC_TOLERANCE = 1e-6


def load_model(solution_path: Path):
    spec = importlib.util.spec_from_file_location('candidate_solution', solution_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate_solution'] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--solution', default=str(ROOT / 'baseline' / 'solution.py'))
    parser.add_argument('--onnx', default=str(ROOT / 'baseline' / 'baseline.onnx'))
    parser.add_argument('--validation', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=30)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    parquet = pq.ParquetFile(args.validation)
    groups = range(min(args.sequences, parquet.num_row_groups))

    model = load_model(Path(args.solution))
    runner = BatchRunner(Path(args.onnx), args.threads)
    rowwise_acc, batch_acc = GlobalAccumulator(), GlobalAccumulator()
    worst = 0.0
    worst_at = None
    rowwise_seconds = batch_seconds = 0.0

    for chunk_start in range(groups.start, groups.stop, args.batch):
        chunk = range(chunk_start, min(chunk_start + args.batch, groups.stop))
        read = [read_sequence(parquet, group) for group in chunk]

        started = time.perf_counter()
        batch_predictions = runner.run(np.stack([item[1] for item in read]))
        batch_seconds += time.perf_counter() - started

        # пятый элемент read_sequence — маска required-строк, здесь не нужна
        for (seq, features, targets, mask, _), batched in zip(read, batch_predictions):
            rowwise = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
            started = time.perf_counter()
            for step in range(SEQUENCE_LENGTH):
                need = step >= WARMUP
                value = model.predict(DataPoint(seq, step, need, features[step]))
                if need:
                    rowwise[step] = np.asarray(value, dtype=np.float32)
                elif value is not None:
                    raise ValueError('на warm-up решение обязано вернуть None')
            rowwise_seconds += time.perf_counter() - started

            block = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
            block[WARMUP:] = batched[WARMUP:]
            difference = np.abs(rowwise[WARMUP:] - block[WARMUP:])
            if difference.max() > worst:
                worst = float(difference.max())
                worst_at = (seq, int(np.unravel_index(difference.argmax(), difference.shape)[0]) + WARMUP)
            rowwise_acc.add(targets, rowwise, mask)
            batch_acc.add(targets, block, mask)
        print(f'[{chunk.stop}/{groups.stop}] max|Δprediction| = {worst:.2e}', flush=True)

    rowwise_result, batch_result = rowwise_acc.result(), batch_acc.result()
    print()
    print(f'последовательностей: {groups.stop}')
    print(f'построчно: {rowwise_seconds:.1f} с ({rowwise_seconds * 1e6 / (groups.stop * SEQUENCE_LENGTH):.1f} мкс/строку)')
    print(f'батчем:    {batch_seconds:.1f} с ({batch_seconds * 1e6 / (groups.stop * SEQUENCE_LENGTH):.2f} мкс/строку)'
          f' — ускорение ×{rowwise_seconds / batch_seconds:.1f}')
    where = f'на {worst_at}' if worst_at is not None else 'совпадение побитово'
    print(f'max|Δprediction| = {worst:.3e} {where} (допуск {PREDICTION_TOLERANCE:.0e})')
    failures = []
    if worst > PREDICTION_TOLERANCE:
        failures.append('прогнозы расходятся сильнее допуска')
    for key in ('t0', 't1', 'weighted_pearson'):
        delta = abs(rowwise_result[key] - batch_result[key])
        print(f'{key}: построчно {rowwise_result[key]:.9f} | батчем {batch_result[key]:.9f} | Δ {delta:.2e}')
        if delta > METRIC_TOLERANCE:
            failures.append(f'метрика {key} расходится на {delta:.2e}')
    if failures:
        print('\nРАСХОЖДЕНИЕ: ' + '; '.join(failures))
        return 1
    print('\nOK: батчевый скорер эквивалентен построчному')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
