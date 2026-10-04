"""Сравнение рецептов по распределению сидов, а не с одним (возможно, удачным) запуском контроля.

Группы — `ИМЯ=дамп1,дамп2,…` (слаги выгрузок `runs/preds`), первая — контроль. По каждому дампу: GWP скоримых,
вне маски, классы. По группе: n, среднее и разброс сидов. Вариант против контроля: Δ средних в единицах
стандартной ошибки по разбросу сидов контроля, √(1/n_к + 1/n_в)·σ_к. Затем среднее прогнозов первых двух сидов
варианта против среднего первых двух сидов контроля — парный bootstrap по посл. (шум valid при сглаженной удаче).

    .venv/bin/python tools/seed_compare.py control=a,b,c H07=d,e --h08 s11,s12,s21,s22
`--h08` — клетки (веса, порядок) = (1,1), (1,2), (2,1), (2,2): эффект весов и эффект порядка.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

P = Path('runs/preds')
U = np.array([0.1254, 0.2413, 0.4685, 0.6569])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('groups', nargs='+')
    ap.add_argument('--h08', default='')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    meta = np.load(P / 'meta.npz')
    y_raw = meta['y'].astype(np.float64)
    Y = np.clip(y_raw, -2, 2)
    S, seq = meta['scored'], meta['seq']
    order = np.argsort(seq, kind='stable')
    bounds = np.r_[0, np.flatnonzero(np.diff(seq[order])) + 1, len(seq)]
    cls = np.empty(len(seq), np.int64)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi]
        v = np.abs(y_raw[idx]).ravel()
        v = v[v > 1e-6]
        cls[idx] = np.abs(U - (v.min() if len(v) else 0)).argmin()

    def wp(y, p):
        w = np.abs(y)
        W = w.sum()
        yc, pc = y - (w * y).sum() / W, p - (w * p).sum() / W
        return (w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())

    def gwp(pr, sel):
        return float(np.mean([wp(Y[sel, k], np.clip(pr[sel, k], -2, 2)) for k in range(2)]))

    cache = {}

    def load(name):
        if name not in cache:
            cache[name] = np.load(P / f'{name}.npy').astype(np.float64)
        return cache[name]

    groups = []
    for spec in a.groups:
        name, _, dumps = spec.partition('=')
        groups.append((name, [d for d in dumps.split(',') if d and (P / f'{d}.npy').exists()],
                       [d for d in dumps.split(',') if d and not (P / f'{d}.npy').exists()]))
    print('| дамп | скоримые | вне маски | ' + ' | '.join(f'u={u}' for u in U) + ' |')
    stats = {}
    for name, dumps, missing in groups:
        rows = []
        for d in dumps:
            p = load(d)
            sc, un = gwp(p, S), gwp(p, ~S)
            rows.append((sc, un))
            print(f'| {name}: {d} | {sc:.5f} | {un:.5f} | '
                  + ' | '.join(f'{gwp(p, S & (cls == c)):.4f}' for c in range(4)) + ' |')
        for d in missing:
            print(f'| {name}: {d} | нет выгрузки | | | | | |')
        stats[name] = np.array(rows)

    control = groups[0][0]
    c = stats[control]
    sd_c = c[:, 0].std(ddof=1) if len(c) > 1 else float('nan')
    print(f'\nконтроль {control}: n {len(c)}, скоримые {c[:, 0].mean():.5f} ± {sd_c:.5f} (σ сидов), '
          f'размах {c[:, 0].min():.5f}…{c[:, 0].max():.5f}; вне маски {c[:, 1].mean():.5f} ± {c[:, 1].std(ddof=1):.5f}')
    for name, dumps, _ in groups[1:]:
        v = stats[name]
        if not len(v):
            continue
        d_sc = v[:, 0].mean() - c[:, 0].mean()
        d_un = v[:, 1].mean() - c[:, 1].mean()
        se = sd_c * np.sqrt(1 / len(c) + 1 / len(v))
        print(f'{name}: n {len(v)}, скоримые {v[:, 0].mean():.5f} (Δ к контролю {d_sc:+.5f}, {d_sc / se:+.1f} SE), '
              f'вне маски {v[:, 1].mean():.5f} (Δ {d_un:+.5f})')

    # Среднее двух сидов варианта против среднего двух сидов контроля: парный bootstrap по посл.
    c_dumps = groups[0][1][:2]
    if len(c_dumps) == 2:
        base = (load(c_dumps[0]) + load(c_dumps[1])) / 2
        _, q = np.unique(seq, return_inverse=True)
        nq = q.max() + 1
        counts = np.random.default_rng(20261002).multinomial(nq, np.full(nq, 1 / nq), size=a.boot).astype(np.float64)

        def moments(pr, sel):
            p = np.clip(pr, -2, 2)
            w = np.abs(Y) * sel[:, None]
            return np.stack([np.stack([np.bincount(q, col[:, t], minlength=nq) for col in
                                       (w, w * Y, w * p, w * Y * Y, w * p * p, w * Y * p)], -1) for t in range(2)], 1)

        def corr(m):
            w, sy, sp, syy, spp, syp = np.moveaxis(m, -1, 0)
            return ((syp - sy * sp / w) / np.sqrt((syy - sy * sy / w) * (spp - sp * sp / w))).mean(-1)

        print(f'\nсреднее двух сидов: контроль = {c_dumps[0]} + {c_dumps[1]}')
        for name, dumps, _ in groups[1:]:
            if len(dumps) < 2:
                continue
            var = (load(dumps[0]) + load(dumps[1])) / 2
            parts = []
            for label, sel in (('скоримые', S), ('вне маски', ~S)):
                mb, mv = moments(base, sel), moments(var, sel)
                point = float(corr(mv.sum(0)) - corr(mb.sum(0)))
                boot = corr(np.einsum('bn,ntk->btk', counts, mv)) - corr(np.einsum('bn,ntk->btk', counts, mb))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                parts.append(f'{label} {point:+.5f} [{lo:+.5f}; {hi:+.5f}]')
            print(f'- {name} ({dumps[0]} + {dumps[1]}): ' + ', '.join(parts))

    if a.h08:
        cells = a.h08.split(',')
        if all((P / f'{d}.npy').exists() for d in cells):
            g = [gwp(load(d), S) for d in cells]
            s11, s12, s21, s22 = g
            print(f'\nH08, скоримые: (веса 1, порядок 1) {s11:.5f}  (1, 2) {s12:.5f}  (2, 1) {s21:.5f}  (2, 2) {s22:.5f}')
            print(f'эффект весов 2 − 1 при том же порядке: {s21 - s11:+.5f} (порядок 1), {s22 - s12:+.5f} (порядок 2)')
            print(f'эффект порядка 2 − 1 при тех же весах: {s12 - s11:+.5f} (веса 1), {s22 - s21:+.5f} (веса 2)')
        else:
            print('\nH08: не все клетки выгружены')


if __name__ == '__main__':
    main()
