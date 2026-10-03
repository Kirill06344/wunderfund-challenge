"""H19, CPU-зонд: несёт ли порядок взаимодействий изменений каналов сигнал сверх готовой пятёрки.

Путь z (8 координат): приращения 112 колонок, нормированные на std приращений train, → PCA по 4 компоненты
отдельно для блоков i0 (0–51) и i1 (52–103). Все статистики — по train. На причинных окнах W = 64 / 256 / 1024:

- контроль: сумма приращений s (8), поканальная квадратичная вариация q (8), симметричные произведения s_i·s_j (28) —
  та же степень нелинейности, но порядок не виден;
- вариант: контроль + антисимметричная площадь A_ij = ½ Σ_{a<i'<j'≤b} (d_i'·d_j' − d_j'·d_i') (28) — различает,
  какая координата сдвинулась раньше. Окно (a, b] — по тождеству Чена от накопленных Z и A с начала посл.

Корректор: по таргету взвешенная (|y|) ridge-регрессия y ≈ c + α·p + F·β на скоримых строках, p — прогноз
пятёрки `dbgmwd-c8`; by_class — отдельная регрессия на каждый класс инструмента (свои c, α, β). Посл. valid: fit 50% / выбор λ 25% / оценка 25% (сид 20261004). Главное сравнение —
вариант против контроля на оценочной части, парный bootstrap по посл.; вторая заранее заявленная спецификация —
by_class. Вне маски и классы — разрезы.

    systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 .venv/bin/python tools/h19_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import FEATURE_COLUMNS  # noqa: E402

PREDS = ROOT / 'runs' / 'preds'
OUT = ROOT / 'runs' / 'h19'
WINDOWS = (64, 256, 1024)
BLOCKS = (slice(0, 52), slice(52, 104))
K = 4                                   # компонент PCA на блок
D = K * len(BLOCKS)                     # размерность пути
IU = np.triu_indices(D, 1)              # 28 пар i < j
U = np.array([0.1254, 0.2413, 0.4685, 0.6569])
# λ — доля средней диагонали Грама признаков: 1e2 почти обнуляет добавку (корректор → c + α·p)
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2)
SEED = 20261004


def read_features(parquet: pq.ParquetFile, group: int) -> np.ndarray:
    table = parquet.read_row_group(group, columns=FEATURE_COLUMNS)
    return np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64)


def increments(x: np.ndarray) -> np.ndarray:
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return d


def train_projection(n_seq: int = 64):
    """std приращений по колонкам и PCA-проекции блоков i0/i1 — по n_seq посл. train, равномерно по файлу."""
    parquet = pq.ParquetFile(ROOT / 'datasets' / 'train.parquet')
    groups = np.linspace(0, parquet.num_row_groups - 1, n_seq).astype(int)
    d = np.concatenate([increments(read_features(parquet, int(g)))[1:] for g in groups])
    std = d.std(0)
    std[std < 1e-12] = 1.0
    d /= std
    proj = []
    for block in BLOCKS:
        part = d[:, block]
        cov = part.T @ part / len(part)
        vals, vecs = np.linalg.eigh(cov)
        top = np.argsort(vals)[::-1][:K]
        proj.append(vecs[:, top])
        share = vals[top].sum() / vals.sum()
        print(f'PCA {block.start}–{block.stop - 1}: {K} компонент объясняют {share:.1%} дисперсии приращений', flush=True)
    return std, proj, groups.tolist()


def path_features(x: np.ndarray, std: np.ndarray, proj, rows: np.ndarray) -> np.ndarray:
    """(len(rows), контроль 44·|W| + вариант 28·|W|): сначала все колонки контроля, затем площади A."""
    d = increments(x) / std
    dz = np.concatenate([d[:, b] @ p for b, p in zip(BLOCKS, proj)], 1)        # (T, 8)
    z = np.cumsum(dz, 0)                                                       # Z_t = Σ_{i≤t} dz_i
    zprev = np.vstack([np.zeros((1, D)), z[:-1]])
    pair = zprev[:, IU[0]] * dz[:, IU[1]] - dz[:, IU[0]] * zprev[:, IU[1]]
    area = 0.5 * np.cumsum(pair, 0)                                            # A(0, t] по парам i < j
    qv = np.cumsum(dz * dz, 0)
    control, variant = [], []
    for w in WINDOWS:
        a = rows - w                                                           # окно (a, t]; a < 0 → от начала
        zb, qb, ab = z[rows], qv[rows], area[rows]
        ok = a >= 0
        za = np.where(ok[:, None], z[np.maximum(a, 0)], 0.0)
        qa = np.where(ok[:, None], qv[np.maximum(a, 0)], 0.0)
        aa = np.where(ok[:, None], area[np.maximum(a, 0)], 0.0)
        s = zb - za
        A = ab - aa - 0.5 * (za[:, IU[0]] * s[:, IU[1]] - s[:, IU[0]] * za[:, IU[1]])
        control += [s, qb - qa, s[:, IU[0]] * s[:, IU[1]]]
        variant.append(A)
    return np.concatenate(control + variant, 1).astype(np.float32)


def wp(y, p, w=None):
    w = np.abs(y) if w is None else w
    total = w.sum()
    yc = y - (w * y).sum() / total
    pc = p - (w * p).sum() / total
    return float((w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum()))


def gwp(Y, P, sel):
    return float(np.mean([wp(Y[sel, k], np.clip(P[sel, k], -2, 2)) for k in range(2)]))


CHUNK = 400_000


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = np.load(PREDS / 'meta.npz')
    y_all = meta['y'].astype(np.float64)
    S_all, seq_all, step_all = meta['scored'], meta['seq'], meta['step']
    assert np.all(np.diff(seq_all) >= 0), 'выгрузка не упорядочена по посл.'
    base_all = np.load(PREDS / 'dbgmwd-c8.npy').astype(np.float64)

    bounds = np.r_[0, np.flatnonzero(np.diff(seq_all)) + 1, len(seq_all)]
    cls_all = np.empty(len(seq_all), np.int64)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        v = np.abs(y_all[lo:hi]).ravel()
        v = v[v > 1e-6]
        cls_all[lo:hi] = np.abs(U - (v.min() if len(v) else 0)).argmin()
    groups = np.unique(seq_all)
    perm = np.random.default_rng(SEED).permutation(groups)
    part = np.empty(groups.max() + 1, np.int8)
    part[perm[:len(perm) // 2]] = 0
    part[perm[len(perm) // 2: 3 * len(perm) // 4]] = 1
    part[perm[3 * len(perm) // 4:]] = 2
    # Нужны: скоримые всех частей + вне маски оценочной части
    keep = S_all | (part[seq_all] == 2)
    seq, step, S, cls = seq_all[keep], step_all[keep], S_all[keep], cls_all[keep]
    y_raw, base = y_all[keep], base_all[keep]
    Y = np.clip(y_raw, -2, 2)
    split = part[seq]
    fit, tune, ev, rows_ev = (split == 0) & S, (split == 1) & S, (split == 2) & S, split == 2
    del y_all, base_all, S_all, seq_all, step_all, cls_all

    std, proj, train_groups = train_projection()
    n_ctrl, n_area = 44 * len(WINDOWS), 28 * len(WINDOWS)
    m = n_ctrl + n_area
    cache = OUT / 'features.npy'
    if cache.exists() and np.load(cache, mmap_mode='r').shape == (len(seq), m):
        feats = np.load(cache, mmap_mode='r')
        print(f'признаки из кэша {cache}', flush=True)
    else:
        parquet = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
        feats = np.lib.format.open_memmap(cache, 'w+', np.float32, (len(seq), m))
        b = np.r_[0, np.flatnonzero(np.diff(seq)) + 1, len(seq)]
        for lo, hi in zip(b[:-1], b[1:]):
            g = int(seq[lo])
            feats[lo:hi] = path_features(read_features(parquet, g), std, proj, step[lo:hi].astype(np.int64))
            if g % 200 == 0:
                print(f'  признаки: посл. {g}, {time.perf_counter() - started:.0f} с', flush=True)
        feats.flush()
        feats = np.load(cache, mmap_mode='r')
    print(f'строк {len(seq)}, признаков {m} (контроль {n_ctrl}, площади {n_area}), '
          f'{time.perf_counter() - started:.0f} с', flush=True)

    def chunks(sel):
        idx = np.flatnonzero(sel)
        for i in range(0, len(idx), CHUNK):
            yield idx[i:i + CHUNK]

    # Нормировка по fit-скоримым
    s1, s2, n = np.zeros(m), np.zeros(m), 0
    for idx in chunks(fit):
        f = np.asarray(feats[idx], np.float64)
        s1 += f.sum(0); s2 += (f * f).sum(0); n += len(idx)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0))
    sd[sd < 1e-9] = 1.0

    def norm(idx):
        return np.clip((np.asarray(feats[idx], np.float64) - mu) / sd, -10, 10)

    # Грам по классам и таргетам на fit: X = [1, p_k, F], вес |y_k|. Контроль — подблок по столбцам.
    G = np.zeros((4, 2, m + 2, m + 2))
    B = np.zeros((4, 2, m + 2))
    W = np.zeros((4, 2))
    for idx in chunks(fit):
        F = norm(idx)
        for k in range(2):
            X = np.column_stack([np.ones(len(idx)), base[idx, k], F])
            w = np.abs(Y[idx, k])
            for c in range(4):
                r = cls[idx] == c
                xw = X[r] * w[r, None]
                G[c, k] += X[r].T @ xw
                B[c, k] += xw.T @ Y[idx[r], k]
                W[c, k] += w[r].sum()
    counts_fit = np.bincount(cls[fit], minlength=4)

    def solve(Gm, bm, lam, wsum, rows):
        # Штраф в масштабе самого Грама (до 04.10 был λ·Σw/строк ≈ 5% диагонали даже при λ = 1e5 — сетка
        # не доходила до сильной регуляризации).
        reg = np.full(len(bm), lam * np.diag(Gm)[2:].mean())
        reg[:2] = 0.0
        return np.linalg.solve(Gm + np.diag(reg), bm)

    arms = {'control': np.r_[0, 1, 2 + np.arange(n_ctrl)], 'variant': np.arange(m + 2)}
    # Коэффициенты-кандидаты: spec → arm → λ → (класс, k, m+2) с нулями вне столбцов руки
    cand = {}
    for spec in ('pooled', 'by_class'):
        for arm, cols in arms.items():
            for lam in LAMBDAS:
                coef = np.zeros((4, 2, m + 2))
                for k in range(2):
                    if spec == 'pooled':
                        g, bb = G[:, k].sum(0), B[:, k].sum(0)
                        sol = solve(g[np.ix_(cols, cols)], bb[cols], lam, W[:, k].sum(), counts_fit.sum())
                        coef[:, k, cols] = sol
                    else:
                        for c in range(4):
                            sol = solve(G[c, k][np.ix_(cols, cols)], B[c, k][cols], lam, W[c, k], counts_fit[c])
                            coef[c, k, cols] = sol
                cand[(spec, arm, lam)] = coef

    keys = list(cand)

    def predict_all(sel):
        """Прогнозы всех кандидатов на строках sel: (кандидат, строки, 2)."""
        idx_all = np.flatnonzero(sel)
        out = np.empty((len(keys), len(idx_all), 2))
        pos = 0
        for idx in chunks(sel):
            F = norm(idx)
            for c in range(4):
                r = np.flatnonzero(cls[idx] == c)
                if not len(r):
                    continue
                for k in range(2):
                    coef = np.stack([cand[key][c, k] for key in keys])          # (кандидаты, m+2)
                    out[:, pos + r, k] = (coef[:, :1] + coef[:, 1:2] * base[idx[r], k]
                                          + coef[:, 2:] @ F[r].T)
            pos += len(idx)
        return idx_all, out

    idx_t, pt = predict_all(tune)
    chosen = {}
    report = {'windows': WINDOWS, 'pca_per_block': K, 'train_groups': len(train_groups), 'seed': SEED,
              'lambdas': LAMBDAS, 'base': 'dbgmwd-c8', 'specs': {}}
    sel_t = np.zeros(len(seq), bool); sel_t[idx_t] = True
    for spec in ('pooled', 'by_class'):
        report['specs'][spec] = {}
        for arm in arms:
            scores = {lam: gwp(Y[idx_t], pt[keys.index((spec, arm, lam))], np.ones(len(idx_t), bool))
                      for lam in LAMBDAS}
            lam = max(scores, key=scores.get)
            chosen[(spec, arm)] = (spec, arm, lam)
            report['specs'][spec][arm] = {'lambda': lam, 'tune': scores[lam],
                                          'tune_by_lambda': {str(l): v for l, v in scores.items()}}
            print(f'{spec} {arm}: λ={lam:g}, tune {scores[lam]:.5f} (пятёрка {gwp(Y[idx_t], base[idx_t], np.ones(len(idx_t), bool)):.5f})',
                  flush=True)
    del pt

    idx_e, pe = predict_all(rows_ev)
    preds = {'base': base[idx_e]}
    for (spec, arm), key in chosen.items():
        preds[f'{spec}_{arm}'] = pe[keys.index(key)]
    del pe
    Ye, Se, ce, qe = Y[idx_e], S[idx_e], cls[idx_e], seq[idx_e]
    _, q = np.unique(qe, return_inverse=True)
    nq = q.max() + 1

    def moments(P, sel):
        p = np.clip(P, -2, 2)
        w = np.abs(Ye) * sel[:, None]
        return np.stack([np.stack([np.bincount(q, c[:, t], minlength=nq) for c in
                                   (w, w * Ye, w * p, w * Ye * Ye, w * p * p, w * Ye * p)], -1) for t in range(2)], 1)

    def corr(mm):
        w, sy, sp, syy, spp, syp = np.moveaxis(mm, -1, 0)
        return ((syp - sy * sp / w) / np.sqrt((syy - sy * sy / w) * (spp - sp * sp / w))).mean(-1)

    counts = np.random.default_rng(20261002).multinomial(nq, np.full(nq, 1 / nq), size=4000).astype(np.float64)

    def delta(a, b, sel):
        ma, mb = moments(preds[a], sel), moments(preds[b], sel)
        point = float(corr(mb.sum(0)) - corr(ma.sum(0)))
        boot = corr(np.einsum('bn,ntk->btk', counts, mb)) - corr(np.einsum('bn,ntk->btk', counts, ma))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return point, float(lo), float(hi)

    print(f'\nоценочная часть: {nq} посл., скоримых строк {int(Se.sum())}')
    print('| | скоримые | вне маски | ' + ' | '.join(f'u={u}' for u in U) + ' |')
    table = {}
    for name, P in preds.items():
        row = {'scored': gwp(Ye, P, Se), 'unscored': gwp(Ye, P, ~Se),
               'classes': [gwp(Ye, P, Se & (ce == c)) for c in range(4)]}
        table[name] = row
        print(f'| {name} | {row["scored"]:.5f} | {row["unscored"]:.5f} | '
              + ' | '.join(f'{v:.4f}' for v in row['classes']) + ' |')
    report['eval'] = table
    report['deltas'] = {}
    print('\nΔ, 95% по посл. (4000 выборок): скоримые / вне маски')
    for spec in ('pooled', 'by_class'):
        for a, b, label in (('base', f'{spec}_control', 'контроль − пятёрка'),
                            ('base', f'{spec}_variant', 'вариант − пятёрка'),
                            (f'{spec}_control', f'{spec}_variant', 'вариант − контроль (порядок)')):
            sc, un = delta(a, b, Se), delta(a, b, ~Se)
            report['deltas'][f'{spec}: {label}'] = {'scored': sc, 'unscored': un}
            print(f'- {spec}, {label}: {sc[0]:+.5f} [{sc[1]:+.5f}; {sc[2]:+.5f}] / '
                  f'{un[0]:+.5f} [{un[1]:+.5f}; {un[2]:+.5f}]')
    report['minutes'] = (time.perf_counter() - started) / 60
    (OUT / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f'\n{report["minutes"]:.1f} мин, отчёт {OUT / "report.json"}')


if __name__ == '__main__':
    main()
