"""Построчный скоринг решения на подмножестве row group'ов valid.

Тот же контракт, что и `utils.ScorerStepByStep`, но с ограничением числа
последовательностей — для смоук-теста перед сабмитом (полный valid ~25 минут).

    .venv/bin/python tools/score_subset.py --solution baseline/solution.py --sequences 3
    .venv/bin/python tools/score_subset.py --solution baseline/solution.py   # весь valid
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import (  # noqa: E402
    FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP,
    DataPoint, GlobalAccumulator, validate_sequence,
)


def load_model(solution_path: Path):
    spec = importlib.util.spec_from_file_location('candidate_solution', solution_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate_solution'] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--solution', default=str(ROOT / 'baseline' / 'solution.py'))
    parser.add_argument('--validation', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=0, help='0 = все')
    args = parser.parse_args()

    parquet = pq.ParquetFile(args.validation)
    expected = ['seq_ix', 'step_in_seq', 'need_prediction', 'is_scored',
                *FEATURE_COLUMNS, *TARGET_COLUMNS]
    if parquet.schema_arrow.names != expected:
        raise ValueError('нужна размеченная схема valid')

    total_groups = parquet.num_row_groups
    n_groups = total_groups if args.sequences <= 0 else min(args.sequences, total_groups)

    model = load_model(Path(args.solution))
    accumulator = GlobalAccumulator()
    seen = set()
    started = time.perf_counter()

    for group in range(n_groups):
        table = parquet.read_row_group(group, use_threads=False)
        seq, need = validate_sequence(table)
        if seq in seen:
            raise ValueError('дубль seq_ix')
        seen.add(seq)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        predictions = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        for step in range(SEQUENCE_LENGTH):
            value = model.predict(DataPoint(seq, step, bool(need[step]), features[step]))
            if not need[step]:
                if value is not None:
                    raise ValueError('на warm-up нужно вернуть None ПОСЛЕ обновления состояния')
            else:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError('на каждой required-строке нужны две конечные величины')
                predictions[step] = value
        accumulator.add(targets, predictions, table['is_scored'].to_numpy().astype(bool) & need)

        done = group + 1
        if done % 25 == 0 or done == n_groups:
            elapsed = time.perf_counter() - started
            rate = elapsed / done
            print(f'[{done}/{n_groups}] {elapsed/60:.1f} мин, '
                  f'{rate*1e6/SEQUENCE_LENGTH:.1f} мкс/строку, '
                  f'осталось ~{rate*(n_groups-done)/60:.1f} мин', flush=True)

    elapsed = time.perf_counter() - started
    result = accumulator.result()
    result['rows_seen'] = len(seen) * SEQUENCE_LENGTH
    result['predictions_required'] = len(seen) * (SEQUENCE_LENGTH - WARMUP)
    result['sequences'] = len(seen)
    result['elapsed_min'] = round(elapsed / 60, 2)
    result['us_per_row'] = round(elapsed * 1e6 / (len(seen) * SEQUENCE_LENGTH), 2)
    for key, value in result.items():
        print(f'{key}: {value}')


if __name__ == '__main__':
    main()
