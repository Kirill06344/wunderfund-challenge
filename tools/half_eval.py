"""База против варианта на выгрузках `tools/dump_preds.py`: скоримые, вне маски, GWP по инструментам (u тика).

    .venv/bin/python tools/half_eval.py <слаг базы> <слаг варианта> --odd \
        --others <напарник> <напарник>      # + состав 1/N с базой и с вариантом

`--odd` — только нечётные посл. valid: чистая оценка моделей с весом по маске (предсказатель маски учился на чётных).
`--route K` — вариант только в классе K (0…3 = u 0.1254 / 0.2413 / 0.4685 / 0.6569), иначе база. Класс посл. — по
наименьшему ненулевому |y| (на инференсе его даёт warm-up, 99.8%).
`--seqs <файл>` — только посл. из src/seqsplits/ (дальняя половина 4c: valid_far4c.npy).
`--boot N` — парный bootstrap по целым посл. (N выборок): 95%-интервал Δ вариант − база для скоримых и вне маски,
одиночно и в составе. Интервал условен на обученных моделях: разброс сидов и смену периода он не включает.
"""
import argparse, numpy as np
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('variant')
ap.add_argument('--odd', action='store_true'); ap.add_argument('--route', type=int, default=-1)
ap.add_argument('--others', nargs='*', default=[], help='напарники состава (слаги), среднее 1/N')
ap.add_argument('--boot', type=int, default=0, help='парный bootstrap по посл.: число выборок (0 — нет)')
ap.add_argument('--seqs', default='', help='только посл. из src/seqsplits/<файл> (напр. valid_far4c.npy — судья протокола 4c)')
a = ap.parse_args()
P = Path('runs/preds'); meta = np.load(P / 'meta.npz')
y_raw = meta['y'].astype(np.float64); Y = np.clip(y_raw, -2, 2); S = meta['scored']; seq = meta['seq']
U = np.array([0.1254, 0.2413, 0.4685, 0.6569])
order = np.argsort(seq, kind='stable'); ss = seq[order]
st = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]; en = np.r_[st[1:], len(order)]
cls = np.empty(len(seq), np.int64)
for s0, e0 in zip(st, en):
    idx = order[s0:e0]; v = np.abs(y_raw[idx]).ravel(); v = v[v > 1e-6]
    cls[idx] = np.abs(U - (v.min() if len(v) else 0)).argmin()
def wp(y, p):
    w = np.abs(y); W = w.sum(); yc = y - (w*y).sum()/W; pc = p - (w*p).sum()/W
    return (w*yc*pc).sum()/np.sqrt((w*yc*yc).sum()*(w*pc*pc).sum())
def gwp(Pr, sel): return np.mean([wp(Y[sel, k], np.clip(Pr[sel, k], -2, 2)) for k in range(2)])
base = np.load(P / f'{a.base}.npy').astype(np.float64); var = np.load(P / f'{a.variant}.npy').astype(np.float64)
if a.route >= 0:
    var = np.where((cls == a.route)[:, None], var, base)
rows = (seq % 2 == 1) if a.odd else np.ones(len(seq), bool)
if a.seqs:
    rows &= np.isin(seq, np.load(Path('src/seqsplits') / a.seqs))
print(f'строки: {a.seqs if a.seqs else "нечётные посл." if a.odd else "весь valid"}' + (f', вариант только в классе {U[a.route]}' if a.route >= 0 else ''))
print('| | скоримые | вне маски | ' + ' | '.join(f'u={u}' for u in U) + ' |')
for name, pr in (('база', base), ('вариант', var)):
    print(f'| {name} | {gwp(pr, rows & S):.5f} | {gwp(pr, rows & ~S):.5f} | ' + ' | '.join(f'{gwp(pr, rows & S & (cls == c)):.4f}' for c in range(4)) + ' |')
if a.others:
    O = [np.load(P / f'{o}.npy').astype(np.float64) for o in a.others]
    for name, pr in (('состав с базой', base), ('состав с вариантом', var)):
        ens = (pr + sum(O)) / (1 + len(O))
        print(f'| {name} | {gwp(ens, rows & S):.5f} | {gwp(ens, rows & ~S):.5f} | ' + ' | '.join(f'{gwp(ens, rows & S & (cls == c)):.4f}' for c in range(4)) + ' |')
if a.boot:
    _, q = np.unique(seq[rows], return_inverse=True); nq = q.max() + 1
    def moments(pr, sel):  # (посл., таргет, 6): Σw, Σwy, Σwp, Σwy², Σwp², Σwyp по строкам sel
        p = np.clip(pr[rows], -2, 2); y = Y[rows]; w = np.abs(y) * sel[rows][:, None]
        return np.stack([np.stack([np.bincount(q, c[:, t], nq) for c in (w, w*y, w*p, w*y*y, w*p*p, w*y*p)], -1)
                         for t in range(2)], 1)
    def score(m):
        w, sy, sp, syy, spp, syp = np.moveaxis(m, -1, 0)
        return ((syp - sy*sp/w) / np.sqrt((syy - sy*sy/w) * (spp - sp*sp/w))).mean(-1)
    counts = np.random.default_rng(20261002).multinomial(nq, np.full(nq, 1 / nq), size=a.boot)
    pairs = [('одиночно', base, var)]
    if a.others:
        pairs.append(('в составе', (base + sum(O)) / (1 + len(O)), (var + sum(O)) / (1 + len(O))))
    print(f'Δ вариант − база, 95% по {nq} посл. ({a.boot} выборок):')
    for label, b, v in pairs:
        parts = []
        for sel_name, sel in (('скоримые', S), ('вне маски', ~S)):
            mb, mv = moments(b, sel), moments(v, sel)
            d = score(np.einsum('bq,qtk->btk', counts, mv)) - score(np.einsum('bq,qtk->btk', counts, mb))
            lo, hi = np.quantile(d, [0.025, 0.975])
            parts.append(f'{sel_name} {score(mv.sum(0)) - score(mb.sum(0)):+.5f} [{lo:+.5f}; {hi:+.5f}]')
        print(f'- {label}: ' + ', '.join(parts))
