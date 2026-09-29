"""Веса смешивания ансамбля по выгрузкам dump_preds: общие и по инструменту, подбор на чётных посл., проверка на нечётных.

    .venv/bin/python tools/blend_weights.py wnn-reslstm1-distmse-full wnn-lstm96-distmse-full wnn-mlp256-full

Счёт через достаточные статистики взвешенного Пирсона (суммы по классу), любой набор весов — мгновенно.
"""
import numpy as np, itertools, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / 'runs' / 'preds'
meta = np.load(P / 'meta.npz')
Yraw = meta['y'].astype(np.float64); Y = np.clip(Yraw, -2, 2)
S = meta['scored'].astype(bool); seq = meta['seq']
U = np.array([0.1254, 0.2413, 0.4685, 0.6569])
a = np.abs(Yraw); a[a < 1e-6] = np.inf
starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
useq = np.minimum.reduceat(a.min(1), starts)
C = np.repeat(np.abs(useq[:, None] - U[None]).argmin(1), np.diff(np.r_[starts, len(seq)]))
names = sys.argv[1:] or ['wnn-reslstm1-distmse-full', 'wnn-lstm96-distmse-full', 'wnn-mlp256-full']
X = np.stack([np.clip(np.load(P / f'{v}.npy').astype(np.float64), -2, 2) for v in names], -1)  # (N, 2, m)
m = X.shape[-1]

def suff(sel):
    """По классу и таргету: Σw, Σwy, Σwy², Σw·p (m), Σw·y·p (m), Σw·p·p' (m×m)."""
    out = []
    for c in range(4):
        r = sel & (C == c); row = []
        for k in range(2):
            y = Y[r, k]; w = np.abs(y); p = X[r, k]
            row.append((w.sum(), (w * y).sum(), (w * y * y).sum(), w @ p, (w * y) @ p, (p * w[:, None]).T @ p))
        out.append(row)
    return out

def score(st, W):   # W: (4, m) веса по классу
    res = []
    for k in range(2):
        sw = swy = swy2 = swp = swyp = swpp = 0.0
        for c in range(4):
            a_ = W[c]; t = st[c][k]
            sw += t[0]; swy += t[1]; swy2 += t[2]; swp += a_ @ t[3]; swyp += a_ @ t[4]; swpp += a_ @ t[5] @ a_
        cov = swyp - swy * swp / sw; vy = swy2 - swy ** 2 / sw; vp = swpp - swp ** 2 / sw
        res.append(cov / np.sqrt(vy * vp))
    return np.mean(res)

grid = np.array([w + (1 - sum(w),) for w in itertools.product(np.arange(0, 1.001, 0.025), repeat=m - 1) if sum(w) <= 1.0001])
even = seq % 2 == 0
eq = np.full((4, m), 1 / m)
for fit, ev, tag in [(even, ~even, 'чёт→нечёт'), (~even, even, 'нечёт→чёт')]:
    sf, se = suff(S & fit), suff(S & ev)
    base = score(se, eq)
    gbest = max(grid, key=lambda w: score(sf, np.tile(w, (4, 1))))
    W = eq.copy()
    for it in range(3):
        for c in range(4):
            best = max(grid, key=lambda w: score(sf, np.vstack([W[:c], w, W[c + 1:]])))
            W[c] = best
    print(f'{tag}: 1/{m} {base:.5f} | общие {np.round(gbest, 3)} {score(se, np.tile(gbest, (4, 1))):.5f} '
          f'({score(se, np.tile(gbest, (4, 1))) - base:+.5f}) | по классу {score(se, W):.5f} ({score(se, W) - base:+.5f})')
    for c in range(4):
        print(f'    u={U[c]}: {np.round(W[c], 3)}')
