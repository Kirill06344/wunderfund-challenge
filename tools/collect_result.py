"""Сбор чисел прогона в таблицу экспериментов docs/results/training.md.

Руками такие таблицы неизбежно расходятся с логами: перепутанная эпоха или
не та строка valid обесценивают всё сравнение. Поэтому строка собирается из
`training_log.json` и лога скорера, а не набирается заново.

    .venv/bin/python tools/collect_result.py --run runs/wnn-gru-2000 \
        --valid runs/wnn-gru-2000/valid_best.log --us-per-row 32.4 --write

Без `--write` строка печатается, но файл не трогается.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'docs' / 'results' / 'training.md'
TABLE_MARKER = '| прогон | посл. (train/отлож.) |'


def find_log(run: Path) -> Path:
    found = sorted(run.rglob('training_log.json'))
    if not found:
        raise SystemExit(f'не нашёл training_log.json под {run}')
    return found[0]


def parse_valid(path: Path | None) -> dict[str, float]:
    """Вытащить метрики из лога score_batch.py / score_subset.py."""
    if path is None:
        return {}
    values = {}
    for line in path.read_text().splitlines():
        match = re.match(r'^(t0|t1|weighted_pearson|us_per_row):\s*([-\d.eE+]+)\s*$', line)
        if match:
            values[match.group(1)] = float(match.group(2))
    return values


def cell(value, spec: str = '.5f') -> str:
    return '—' if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='папка прогона, напр. runs/wnn-gru-2000')
    parser.add_argument('--valid', default=None, help='лог полного valid для этой модели')
    parser.add_argument('--us-per-row', type=float, default=None, help='из bench_latency.py')
    parser.add_argument('--sequences', default=None,
                        help='«train/отложка», если их нет в training_log.json')
    parser.add_argument('--write', action='store_true', help='вписать в docs/results/training.md')
    args = parser.parse_args()

    run = Path(args.run)
    log = json.loads(find_log(run).read_text())
    train_args = log['args']
    history = log['history']

    if args.sequences:
        sequences = args.sequences
    elif 'train_sequences' in log:
        sequences = f"{log['train_sequences']} / {log['holdout_sequences']}"
    else:
        sequences = '?'

    valid = parse_valid(Path(args.valid) if args.valid else None)
    best_epoch = log.get('best_epoch') or len(history)
    best_holdout = log.get('best_holdout_gwp')
    if best_holdout is None:  # прогоны до появления чекпойнта по лучшей эпохе
        best_holdout = history[-1]['holdout_gwp']
    marker = f'{best_epoch}' + (' (=последняя)' if best_epoch == len(history) else '')

    row = (f"| `{run.name}` | {sequences} | {train_args['epochs']} | {train_args['batch']} "
           f"| {train_args['lr']:g} | {marker} | {best_holdout:.5f} "
           f"| {cell(valid.get('weighted_pearson'))} "
           f"| {cell(args.us_per_row, '.2f')} | {log['minutes']:.1f} |")
    print(row)
    if valid:
        print(f"| `{run.name}` | {cell(valid.get('t0'), '.4f')} | {cell(valid.get('t1'), '.4f')} |"
              f"   <- строка для таблицы по таргетам")

    if not args.write:
        print('\n(без --write файл не изменён)')
        return

    lines = RESULTS.read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(TABLE_MARKER))
    except StopIteration:
        raise SystemExit(f'не нашёл таблицу экспериментов в {RESULTS}')
    end = next(i for i in range(start + 2, len(lines)) if not lines[i].startswith('|'))

    existing = next((i for i in range(start + 2, end)
                     if lines[i].startswith(f'| `{run.name}` |')), None)
    if existing is None:
        lines.insert(end, row)
        print(f'\nдобавлена строка в {RESULTS}')
    else:
        lines[existing] = row
        print(f'\nобновлена строка `{run.name}` в {RESULTS}')
    RESULTS.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
