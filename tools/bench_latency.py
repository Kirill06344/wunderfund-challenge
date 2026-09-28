"""Замер латентности решения: мкс/строку и экстраполяция на полный тест.

Локальные замеры завышают производительность, поэтому запускать под
`taskset -c 3` (изолированное ядро) и с заглушенными потоками (см. docs/pitfalls.md §1, §7).

    taskset -c 3 .venv/bin/python tools/bench_latency.py --sequences 3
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


def check_cpu_state(allow_throttled: bool) -> None:
    """Отказаться мерить на сброшенной частоте.

    На батарее governor опускает такт в разы (наблюдали 1.3 ГГц против 4.7),
    и абсолютные мкс/строку становятся несравнимы с прежними замерами —
    baseline на той же машине показывал то 32.6, то 50.0 мкс/строку.
    Ошибка тихая и опасная: по ней принимается решение о 60-минутном лимите.
    """
    online = sorted(Path('/sys/class/power_supply').glob('*/online'))
    on_ac = any(p.read_text().strip() == '1' for p in online) if online else True

    # Частоту смотрим по ядрам вне nohz_full: на изолированных (2,3,6,7) тика нет, sysfs
    # не обновляется и показывает 400 МГц при реальном полном такте (проверено циклом 28.09).
    # Там остаётся только проверка питания — батарея и есть случай, ради которого всё это.
    nohz = Path('/sys/devices/system/cpu/nohz_full')
    quiet = set()
    if nohz.exists() and nohz.read_text().strip() not in ('', '(null)'):
        for part in nohz.read_text().strip().split(','):
            lo, _, hi = part.partition('-')
            quiet.update(range(int(lo), int(hi or lo) + 1))
    freqs = [int(p.read_text()) for p in
             sorted(Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_cur_freq'))
             if int(p.parent.parent.name[3:]) not in quiet]
    limit = Path('/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq')
    top = int(limit.read_text()) if limit.exists() else 0
    share = max(freqs) / top if freqs and top else 1.0

    if on_ac and share > 0.6:
        if freqs and top:
            print(f'CPU: {max(freqs) / 1e6:.2f} ГГц из {top / 1e6:.2f}, от сети — замер валиден\n')
        return

    reason = 'ноутбук на батарее' if not on_ac else f'такт {share * 100:.0f}% от максимума'
    message = (f'!!! {reason} — абсолютные мкс/строку будут несравнимы с прежними.\n'
               f'    Подключить питание и повторить, либо мерить кандидата и baseline\n'
               f'    подряд в одном сеансе и смотреть только на их отношение.\n'
               f'    Принудительно: --allow-throttled')
    if not allow_throttled:
        raise SystemExit(message)
    print(message + '\n    (продолжаю по --allow-throttled)\n')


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
    parser.add_argument('--allow-throttled', action='store_true',
                        help='мерить даже на сброшенной частоте (числа несравнимы)')
    args = parser.parse_args()

    check_cpu_state(args.allow_throttled)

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
          '(разброс времени на сервере >2x, docs/pitfalls.md §1)')


if __name__ == '__main__':
    main()
