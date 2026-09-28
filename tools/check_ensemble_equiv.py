"""Сверка ансамблевого решения с батчевым прогоном каждого участника.

То же, что `check_batch_equiv.py`, но для нескольких графов: построчный путь
идёт через `solution_ens.py` (как на сервере), батчевый — прогоняет каждый
граф целиком и усредняет прогнозы. Совпадение доказывает не только экспорт,
но и проводку ансамбля: что состояния участников не перепутаны между собой и
что сброс при смене последовательности задевает все графы.

    .venv/bin/python tools/check_ensemble_equiv.py --solution runs/candidates/x/solution.py \
        --onnx a.onnx --onnx b.onnx --sequences 5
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

# Тот же допуск, что в одномодельной сверке: float32 в разном порядке
# расходится на единицы ULP, накапливаясь по 20k шагов.
PREDICTION_TOLERANCE = 2e-4
METRIC_TOLERANCE = 1e-6


def load_model(solution_path: Path):
    spec = importlib.util.spec_from_file_location('ensemble_solution', solution_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['ensemble_solution'] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--solution', required=True)
    parser.add_argument('--onnx', action='append', required=True,
                        help='участник ансамбля; повторить по разу на граф')
    parser.add_argument('--validation', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=5)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--weights', default='', help='веса участников, как у fuse_ensemble.py')
    args = parser.parse_args()
    weights = ([np.float32(w) for w in args.weights.split(',')] if args.weights
               else None)

    parquet = pq.ParquetFile(args.validation)
    groups = range(min(args.sequences, parquet.num_row_groups))

    model = load_model(Path(args.solution))
    runners = [BatchRunner(Path(path), args.threads) for path in args.onnx]
    print(f'участников: {len(runners)}')
    rowwise_acc, batch_acc = GlobalAccumulator(), GlobalAccumulator()
    worst = 0.0
    worst_at = None
    rowwise_seconds = 0.0

    for chunk_start in range(groups.start, groups.stop, args.batch):
        chunk = range(chunk_start, min(chunk_start + args.batch, groups.stop))
        read = [read_sequence(parquet, group) for group in chunk]
        stacked = np.stack([item[1] for item in read])
        # Порядок слагаемых — порядок --onnx; в решении он задан сортировкой
        # имён файлов, и вызывающий скрипт передаёт графы в том же порядке.
        if weights is None:
            summed = runners[0].run(stacked)
            for runner in runners[1:]:
                summed = summed + runner.run(stacked)
            batch_predictions = summed / np.float32(len(runners))
        else:   # та же арифметика, что в графе: вес на каждого, затем сумма по порядку
            batch_predictions = runners[0].run(stacked) * weights[0]
            for runner, weight in zip(runners[1:], weights[1:]):
                batch_predictions = batch_predictions + runner.run(stacked) * weight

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
    print(f'построчно: {rowwise_seconds:.1f} с '
          f'({rowwise_seconds * 1e6 / (groups.stop * SEQUENCE_LENGTH):.1f} мкс/строку, '
          f'без taskset и с фоном — не замер)')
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
    print('\nOK: построчный ансамбль эквивалентен усреднению батчевых прогонов')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
