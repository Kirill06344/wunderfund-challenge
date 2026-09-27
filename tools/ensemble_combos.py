"""Составы ансамблей на выгрузках `tools/dump_preds.py`: скоримые, вне маски, ρ ошибок.

    .venv/bin/python tools/ensemble_combos.py L=wnn-lstm96-full-seqw G=wnn-gru96-full-seqw \\
        M=wnn-mlp256-full  'L+G' 'L+G+M'
    .venv/bin/python tools/ensemble_combos.py L=… G=… M=… --search 3   # все составы из 3

Алиас=слаг задаёт участника, выражение `A+B+C` — среднее 1/N сырых прогнозов (как
в склеенном графе: масштабы наших моделей совпадают, откалиброванное среднее
отличается ≤ 0.00003). `--pairs` печатает ρ ошибок (взвешенная корреляция остатков
после калибровки наклоном) для всех пар.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

PREDS = Path(__file__).resolve().parents[1] / 'runs' / 'preds'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('items', nargs='+', help='алиас=слаг или состав A+B')
    ap.add_argument('--search', type=int, default=0, help='перебрать все составы такого размера')
    ap.add_argument('--pairs', action='store_true')
    a = ap.parse_args()
    alias = dict(i.split('=', 1) for i in a.items if '=' in i)
    combos = [i for i in a.items if '=' not in i]

    meta = np.load(PREDS / 'meta.npz')
    Y = np.clip(meta['y'], -2, 2).astype(np.float64)
    S = meta['scored']

    def wp(y, p):
        w = np.abs(y); W = w.sum()
        yc = y - (w * y).sum() / W; pc = p - (w * p).sum() / W
        return (w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())

    def gwp(P, sel):
        return np.mean([wp(Y[sel, k], np.clip(P[sel, k], -2, 2)) for k in range(2)])

    P = {k: np.load(PREDS / f'{v}.npy').astype(np.float64) for k, v in alias.items()}
    print('| модель | скор. | вне маски |\n|---|---:|---:|')
    for k in P:
        print(f'| {k} = {alias[k]} | {gwp(P[k], S):.5f} | {gwp(P[k], ~S):.5f} |')
    if a.pairs:
        w = np.abs(Y[S])
        cal = {k: p * ((w * Y[S] * p[S]).sum(0) / (w * p[S] ** 2).sum(0)) for k, p in P.items()}

        def rho(A, B):
            out = []
            for k in range(2):
                y = Y[S, k]; wk = np.abs(y); W = wk.sum()
                ea = y - A[S, k]; eb = y - B[S, k]
                ea -= (wk * ea).sum() / W; eb -= (wk * eb).sum() / W
                out.append((wk * ea * eb).sum() / np.sqrt((wk * ea * ea).sum() * (wk * eb * eb).sum()))
            return np.mean(out)
        print('\n| пара | ρ ошибок |\n|---|---:|')
        for x, y in itertools.combinations(P, 2):
            print(f'| {x}+{y} | {rho(cal[x], cal[y]):.4f} |')
    if a.search:
        combos += ['+'.join(c) for c in itertools.combinations(P, a.search)]
    rows = []
    for c in combos:
        parts = c.split('+')
        X = sum(P[p] for p in parts) / len(parts)
        rows.append((gwp(X, S), gwp(X, ~S), c))
    if rows:
        print('\n| состав | скор. | вне маски |\n|---|---:|---:|')
        for s, u, c in sorted(rows, reverse=True):
            print(f'| {c} | {s:.5f} | {u:.5f} |')


if __name__ == '__main__':
    main()
