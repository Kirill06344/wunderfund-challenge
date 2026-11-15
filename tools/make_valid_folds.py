"""Два фолда valid по целым посл. для исследовательских пар на train+половина valid.

Стратификация: класс посл. (по наименьшему ненулевому |y|, как в half_eval: u 0.1254 / 0.2413 / 0.4685 / 0.6569),
внутри класса — по энергии таргетов (средний |y|): соседние по энергии посл. разводятся в разные половины
случайно. Классы и |y| — только для разбиения, в модель не идут.

    .venv/bin/python tools/make_valid_folds.py            # → src/seqsplits/valid_half{0,1}.npy

Фолд k: обучение на train + valid_half{k}, оценка на другой половине; склейка двух фолдов даёт оценку на всём valid.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
U = np.array([0.1254, 0.2413, 0.4685, 0.6569])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--targets', default=str(ROOT / 'data' / 'valid_full' / 'targets.npy'))
    parser.add_argument('--seed', type=int, default=20261006)
    parser.add_argument('--out', default=str(ROOT / 'src' / 'seqsplits'))
    args = parser.parse_args()
    y = np.abs(np.load(args.targets, mmap_mode='r'))
    n = len(y)
    cls = np.empty(n, int)
    energy = np.empty(n)
    for i in range(n):
        a = np.asarray(y[i], dtype=np.float32)
        nz = a[a > 1e-6]
        cls[i] = int(np.abs(U - nz.min()).argmin())
        energy[i] = float(np.clip(a, 0, 2).mean())
    rng = np.random.default_rng(args.seed)
    half = np.zeros(n, int)
    for c in range(len(U)):
        idx = np.flatnonzero(cls == c)
        idx = idx[np.argsort(energy[idx], kind='stable')]
        for j in range(0, len(idx), 2):
            pair = idx[j:j + 2]
            half[pair] = rng.permutation(2)[:len(pair)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        keep = np.flatnonzero(half == k).astype(np.int64)
        np.save(out / f'valid_half{k}.npy', keep)
        print(f'valid_half{k}: {len(keep)} посл.; по классам '
              f'{[int((cls[keep] == c).sum()) for c in range(len(U))]}, '
              f'средний |y| {energy[keep].mean():.4f}')


if __name__ == '__main__':
    main()
