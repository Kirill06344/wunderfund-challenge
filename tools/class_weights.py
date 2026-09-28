"""Веса посл. по инструменту: 1 у выбранного класса, 0 у остальных (скрин «специалиста»).

Инструмент посл. — единица её таргета u (наименьший ненулевой |t|): их ровно четыре на весь
train и valid — 0.1254, 0.2413, 0.4685, 0.6569 (docs/results/data.md). Порядок — как в
features.npy подвыборки (manifest.json → row_groups train.parquet).

    .venv/bin/python tools/class_weights.py data/subset_2000 0.6569 src/seqweights/cls657_2000b.npy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def unit(pf: pq.ParquetFile, group: int) -> float:
    t = pf.read_row_group(group, columns=['t0', 't1'])
    v = np.abs(np.r_[t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64)
    return round(float(v[v > 1e-9].min()), 4)


def main():
    subset, target, out = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    groups = json.loads((subset / 'manifest.json').read_text())['row_groups']
    pf = pq.ParquetFile(ROOT / 'datasets/train.parquet')
    weight = np.array([unit(pf, g) == target for g in groups], dtype=np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, weight)
    print(f'{out}: {int(weight.sum())} из {len(weight)} посл. класса {target}')


if __name__ == '__main__':
    main()
