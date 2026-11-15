"""Смесь 4c-прогнозов напарника на дальней половине valid с нашими выгрузками `runs/preds/<name>.npy`.

    .venv/bin/python tools/team_far_blend.py <far_table.npz> dbgmwd-c8 [ещё выгрузки...]

`far_table.npz` (ветка напарника art/research-2026-10-09, atlas/): G3E5@EP5, обученный на train-пуле и ближней
половине valid ×3, прогнозы на всех скоримых строках 936 посл. дальней половины. Честно для обеих сторон, только если
наша выгрузка от моделей, не видевших valid. Смесь — в масштабе напарника (наш прогноз × отношение взвешенных std),
bootstrap по посл., разрез по тику g.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / 'runs/preds'
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def main():
    ft = np.load(sys.argv[1])
    far, fseq, fstep = ft['far_idx'], ft['seq'], ft['step']
    pt, y, g = ft['p'].astype(np.float32), ft['y'], ft['g']
    meta = np.load(PREDS / 'meta.npz')
    key = meta['seq'].astype(np.int64) * 20000 + meta['step']
    want = far[fseq].astype(np.int64) * 20000 + fstep
    idx = np.searchsorted(key, want)
    if not ((key[idx] == want).all() and meta['scored'][idx].all()
            and np.allclose(np.clip(meta['y'][idx], -2, 2), y)):
        raise SystemExit('строки far_table не совпали с runs/preds/meta.npz')
    n = len(far)
    w = np.abs(np.clip(y, -2, 2))

    def sums(p):
        yy, pp = np.clip(y, -2, 2), np.clip(p, -2, 2)
        parts = [w, w * yy, w * pp, w * yy * yy, w * pp * pp, w * yy * pp]
        return np.stack([np.stack([np.bincount(fseq, q[:, j], n) for q in parts], -1) for j in range(2)], 1)

    def score(s):
        sw, sy, sp, syy, spp, syp = np.moveaxis(s.sum(0), -1, 0)
        my, mp = sy / sw, sp / sw
        return float(np.mean((syp / sw - my * mp) / np.sqrt((syy / sw - my ** 2) * (spp / sw - mp ** 2))))

    rng = np.random.default_rng(0)
    boot = [rng.integers(0, n, n) for _ in range(500)]
    base = sums(pt)
    print(f'напарник G3E5 4c, дальняя половина: {score(base):.5f}')
    for name in sys.argv[2:]:
        po = np.load(PREDS / f'{name}.npy', mmap_mode='r')[idx].astype(np.float32)
        sw = w.sum(0)
        ma, mb = (w * pt).sum(0) / sw, (w * po).sum(0) / sw
        sa, sb = np.sqrt((w * (pt - ma) ** 2).sum(0) / sw), np.sqrt((w * (po - mb) ** 2).sum(0) / sw)
        rho = (w * (pt - ma) * (po - mb)).sum(0) / sw / (sa * sb)
        curve = {a: sums((1 - a) * pt + a * po * (sa / sb)) for a in ALPHAS}
        gains = {a: score(c) - score(base) for a, c in curve.items()}
        best = max(gains, key=gains.get)
        sd = np.std([score(curve[best][i]) - score(base[i]) for i in boot])
        print(f'{name}: одиночно {score(sums(po)):.5f}, corr {rho.mean():.4f} | '
              + ' '.join(f'{a}:{v:+.5f}' for a, v in gains.items()) + f' | лучшая {best}, sd {sd:.5f}')
        for gv in np.unique(g):
            sel = np.unique(fseq[np.isclose(g, gv)])
            print(f'    g {gv:.3f} ({len(sel)} посл.): напарник {score(base[sel]):.4f}, наш {score(sums(po)[sel]):.4f}, '
                  f'смесь@{best} {score(curve[best][sel]) - score(base[sel]):+.5f}')


if __name__ == '__main__':
    main()
