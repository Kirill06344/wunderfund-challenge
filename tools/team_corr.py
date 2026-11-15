"""Корреляция и смесь прогнозов нашего C-кандидата и ансамбля напарника (движок gru_ens_v11) на общих посл.

    .venv/bin/python tools/team_corr.py --theirs <распакованный ZIP напарника> \
        --candidate runs/candidates/d128bwmw2-trval-c8 --out runs/team_corr [--n 60] [--workers 4]

Наборы: A — row groups train вне обучения обеих сторон (наша отложка 200 ∩ их отложка 1000, seed 20260922),
B — только их отложка, C — только наша, D — valid (обе стороны его видели). Вне A одна или обе стороны
in-sample: уровни и Δ там не оценка, а мера запоминания. Train без `is_scored`: веса |y|·p̂ (mask_10607b)
и строки p̂ ≥ 0.5. Наши участники считаются отдельно через `cstep_member`, смесь — в масштабе напарника.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from utils import FEATURE_COLUMNS  # noqa: E402

THEIR_HOLDOUT_SEED, N_TRAIN, THEIR_HOLDOUT, OUR_HOLDOUT = 20260922, 10607, 1000, 200
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
_ENG = None


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _engines(theirs: str, candidate: str):
    global _ENG
    if _ENG is None:
        sys.path.insert(0, theirs)
        t = _load(Path(theirs) / 'solution.py', 'their_solution').PredictionModel()
        if not t.backend.startswith('compiled'):
            raise RuntimeError(f'движок напарника: {t.backend} {t.backend_errors}')
        o = _load(Path(candidate) / 'solution.py', 'our_solution').CEnsemble(Path(candidate))
        _ENG = t, o
    return _ENG


def _read(src: str, rg: int):
    cols = FEATURE_COLUMNS + ['t0', 't1'] + (['is_scored'] if src == 'valid' else [])
    t = pq.ParquetFile(ROOT / f'datasets/{src}.parquet').read_row_group(rg, columns=cols)
    x = np.ascontiguousarray(np.stack([t.column(c).to_numpy() for c in FEATURE_COLUMNS], 1), np.float32)
    y = np.stack([t.column('t0').to_numpy(), t.column('t1').to_numpy()], 1).astype(np.float32)
    s = t.column('is_scored').to_numpy().astype(bool) if src == 'valid' else np.zeros(len(x), bool)
    return x, y, s


def _run(job):
    theirs, candidate, n_members, src, rg = job
    t, o = _engines(theirs, candidate)
    x, y, s = _read(src, rg)
    n = len(x)
    st = np.zeros_like(t.state)
    t._lib.engine_reset(t._a_cfg, st.ctypes.data)
    pt = np.zeros((n, t.n_out), np.float32)
    t._lib.engine_run(t._a_cfg, t._a_w, st.ctypes.data, x.ctypes.data, n, pt.ctypes.data)
    o.reset()
    pm = np.zeros((n, n_members, 2), np.float32)
    out = np.zeros(2, np.float32)
    step, xp, op = o.lib.cstep_member, o.x.ctypes.data, out.ctypes.data
    for i in range(n):
        o.x[:] = x[i]
        for k in range(n_members):
            step(k, xp, op)
            pm[i, k] = out
    return src, rg, pt, pm, y, s


def _sums(y, p, w):
    """Суммы моментов по посл. [n, 2, 6]: w, wy, wp, wyy, wpp, wyp (клип ±2, вес |y|·w)."""
    y, p = np.clip(y, -2, 2), np.clip(p, -2, 2)
    w = w[..., None] * np.abs(y)
    return np.stack([w.sum(1), (w * y).sum(1), (w * p).sum(1), (w * y * y).sum(1), (w * p * p).sum(1),
                     (w * y * p).sum(1)], -1)


def _score(s):
    w, sy, sp, syy, spp, syp = np.moveaxis(s.sum(0), -1, 0)
    my, mp = sy / w, sp / w
    return float(np.mean((syp / w - my * mp) / np.sqrt((syy / w - my ** 2) * (spp / w - mp ** 2))))


def _wstats(y, a, b, w):
    w = w[..., None] * np.abs(np.clip(y, -2, 2))
    sw = w.sum((0, 1))
    ma, mb = (w * a).sum((0, 1)) / sw, (w * b).sum((0, 1)) / sw
    sa, sb = np.sqrt((w * (a - ma) ** 2).sum((0, 1)) / sw), np.sqrt((w * (b - mb) ** 2).sum((0, 1)) / sw)
    return sa, sb, float(np.mean((w * (a - ma) * (b - mb)).sum((0, 1)) / sw / (sa * sb)))


def report(path: Path, names: list[str], rng):
    z = np.load(path)
    pt, pm, y, s, rg = z['pt'], z['pm'].astype(np.float32), z['y'], z['s'], z['rg']
    req = np.zeros(y.shape[:2], np.float32)
    req[:, 99:] = 1
    if s.any():
        weights = {'scored': req * s}
    else:
        mp = np.load(ROOT / 'data/mask_10607b/mask_p.npy', mmap_mode='r')
        ph = np.stack([np.asarray(mp[r], np.float32) for r in rg])
        weights = {'soft p': req * ph, 'p>=0.5': req * (ph >= 0.5)}
    print(f'=== {path.stem}: {len(rg)} посл.')
    for wn, w in weights.items():
        base = _sums(y, pt, w)
        for label, other in [('ours', pm.mean(2))] + [(n, pm[:, :, k]) for k, n in enumerate(names)]:
            sa, sb, rho = _wstats(y, pt, other, w)
            scaled = other * (sa / sb)
            curve = [_sums(y, (1 - a) * pt + a * scaled, w) for a in ALPHAS]
            gains = [_score(c) - _score(base) for c in curve]
            best = int(np.argmax(gains[:-1]))
            boot = [_score(curve[best][i]) - _score(base[i]) for i in
                    (rng.integers(0, len(rg), len(rg)) for _ in range(1000))]
            print(f'  [{wn}] {label:6s} corr {rho:.4f} | их {_score(base):.5f} наш {_score(curve[-1]):.5f} | '
                  + ' '.join(f'{a}:{g:+.5f}' for a, g in zip(ALPHAS[1:-1], gains[1:-1]))
                  + f' | лучшая {ALPHAS[best]} sd {np.std(boot):.5f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--theirs', required=True, help='распакованный ZIP напарника (solution.py, model.bin)')
    ap.add_argument('--candidate', default=str(ROOT / 'runs/candidates/d128bwmw2-trval-c8'))
    ap.add_argument('--out', default=str(ROOT / 'runs/team_corr'))
    ap.add_argument('--n', type=int, default=60, help='посл. в наборах B, C, D')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import json
    names = [m.split(':')[0] for m in json.loads((Path(a.candidate) / 'members.json').read_text())['members']]
    if not a.report_only:
        ours = set(range(OUR_HOLDOUT))
        theirs = set(np.random.default_rng(THEIR_HOLDOUT_SEED).permutation(N_TRAIN)[:THEIR_HOLDOUT].tolist())
        rs = np.random.default_rng(7)
        sets = {'A': [('train', r) for r in sorted(ours & theirs)],
                'B': [('train', int(r)) for r in rs.choice(sorted(theirs - ours), a.n, replace=False)],
                'C': [('train', int(r)) for r in rs.choice(sorted(ours - theirs), a.n, replace=False)],
                'D': [('valid', int(r)) for r in rs.choice(1873, a.n, replace=False)]}
        jobs = [(a.theirs, a.candidate, len(names), src, rg) for v in sets.values() for src, rg in v]
        res = {}
        with Pool(a.workers) as pool:
            for k, (src, rg, pt, pm, y, s) in enumerate(pool.imap_unordered(_run, jobs)):
                res[(src, rg)] = (pt, pm, y, s)
                print(f'{k + 1}/{len(jobs)}', flush=True)
        for name, js in sets.items():
            np.savez(out / f'preds_{name}.npz', pt=np.stack([res[j][0] for j in js]),
                     pm=np.stack([res[j][1] for j in js]).astype(np.float16), y=np.stack([res[j][2] for j in js]),
                     s=np.stack([res[j][3] for j in js]), rg=np.array([j[1] for j in js]))
    rng = np.random.default_rng(0)
    short = [n.replace('wnn-', '')[:14] for n in names]
    for name in 'ABCD':
        report(out / f'preds_{name}.npz', short, rng)


if __name__ == '__main__':
    main()
