"""Замер латентности решения: мкс/строку и экстраполяция на полный тест.

Локальные замеры завышают производительность, поэтому запускать под
`taskset -c 0` и с заглушенными потоками (см. PITFALLS.md §1, §7).

    taskset -c 0 .venv/bin/python tools/bench_latency.py --sequences 3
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

from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, WARMUP, DataPoint  # noqa: E402

TEST_ROWS = 1_970 * SEQUENCE_LENGTH  # 39_400_000
TIME_LIMIT_S = 60 * 60


class NullModel:
    """Нижняя граница: стоимость самого цикла и DataPoint, без модели."""

    def __init__(self):
        self.out = np.zeros(2, dtype=np.float32)

    def predict(self, data_point):
        return self.out if data_point.need_prediction else None


def load_model(solution_path: Path):
    spec = importlib.util.spec_from_file_location('candidate_solution', solution_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate_solution'] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


def run(model, sequences: list[np.ndarray], seq_base: int = 0) -> float:
    """Возвращает суммарное время в секундах на все строки.

    `seq_base` делает seq_ix уникальным между прогонами: решение обязано
    сбрасывать состояние по смене seq_ix и видеть шаги строго подряд.
    """
    elapsed = 0.0
    for offset, features in enumerate(sequences):
        seq_ix = seq_base + offset
        start = time.perf_counter()
        for step in range(SEQUENCE_LENGTH):
            model.predict(DataPoint(seq_ix, step, step >= WARMUP, features[step]))
        elapsed += time.perf_counter() - start
    return elapsed


def report(label: str, elapsed: float, rows: int) -> float:
    per_row_us = elapsed / rows * 1e6
    projected_s = per_row_us * 1e-6 * TEST_ROWS
    share = projected_s / TIME_LIMIT_S
    verdict = 'OK' if share <= 0.5 else ('РИСК' if share <= 0.85 else 'ТАЙМАУТ')
    print(f'{label:<22} {per_row_us:7.2f} мкс/строку   '
          f'тест ≈ {projected_s / 60:6.1f} мин   '
          f'{share * 100:5.1f}% лимита   {verdict}')
    return per_row_us


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--solution', default=str(ROOT / 'baseline' / 'solution.py'))
    parser.add_argument('--dataset', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=3,
                        help='сколько последовательностей замерять (плюс одна на прогрев)')
    args = parser.parse_args()

    parquet = pq.ParquetFile(args.dataset)
    need = 1 + args.sequences
    print(f'загрузка {need} последовательностей из {Path(args.dataset).name} ...')
    sequences = []
    for group in range(need):
        table = parquet.read_row_group(group, columns=list(FEATURE_COLUMNS), use_threads=False)
        sequences.append(np.column_stack(
            [table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32))

    rows = args.sequences * SEQUENCE_LENGTH
    print(f'замер на {rows:,} строках; тест = {TEST_ROWS:,} строк за {TIME_LIMIT_S // 60} мин '
          f'→ бюджет {TIME_LIMIT_S / TEST_ROWS * 1e6:.1f} мкс/строку\n')

    null = NullModel()
    run(null, sequences[:1], seq_base=0)
    overhead_us = report('цикл+DataPoint', run(null, sequences[1:], seq_base=100), rows)

    model = load_model(Path(args.solution))
    run(model, sequences[:1], seq_base=0)  # прогрев ORT
    total_us = report(Path(args.solution).parent.name,
                      run(model, sequences[1:], seq_base=100), rows)

    print(f'\nиз них модель: {total_us - overhead_us:.2f} мкс/строку '
          f'({(total_us - overhead_us) / total_us * 100:.0f}%), '
          f'накладные: {overhead_us:.2f} мкс/строку '
          f'({overhead_us / total_us * 100:.0f}%)')
    print('порог: ≤50% лимита — цель, >85% — почти гарантированный таймаут '
          '(разброс времени на сервере >2x, PITFALLS.md §1)')


if __name__ == '__main__':
    main()
