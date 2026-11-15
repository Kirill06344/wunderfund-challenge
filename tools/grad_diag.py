"""H14 / H09, CPU: куда тянут градиенты обученного участника на данных, которых он не видел.

Градиенты — по параметрам последнего residual-блока и головы (остальное заморожено), TBPTT 512 с переносом
состояния, как в обучении. Меры — суммы по строкам после warm-up (масштаб на косинус не влияет):

- `ce`, `w` — части обучающего лосса: CE по корзинам словаря (обе стороны) и |y|-взвешенная MSE прогноза,
  с весом посл. по рангу std a6 (ранг — внутри взятой выборки посл.); `train` = ce/Σвес + w/Σ|y|вес — сам лосс;
- valid: `wS`, `wU` — та же MSE только на скоримых / только вне маски (без веса посл.: так считает метрика),
  `ceS` — CE только на скоримых;
- отложка train: `wq`, `ceq` — с весом предсказателя маски q (`data/mask_10607b/mask_p.npy`).

На train сошедшаяся модель почти стационарна: сумма градиентов классов ≈ 0, и отрицательный косинус между классами
там тривиален. Поэтому valid и отложка train (первые 200 посл. `data/subset_10607`, участник их не видел).

Сравнение — по случайным половинам посл. (200 разбиений): cos(мера₁ на A, мера₂ на B) против надёжности
cos(мера₂ на A, мера₂ на B). Близко — меры тянут в одну сторону; заметно ниже — расхождение меры обучения (H14).
По классам инструмента: cos(класс c на A, класс c' на B) против надёжности каждого класса (H09).

    systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 .venv/bin/python tools/grad_diag.py \
        wnn-reslstm3-d96-distmse-full --valid 240 --holdout 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from src.checkpoints import rebuild  # noqa: E402
from src.data import METRIC_CLIP, WARMUP  # noqa: E402
from utils import FEATURE_COLUMNS, TARGET_COLUMNS  # noqa: E402

U = np.array([0.1254, 0.2413, 0.4685, 0.6569])
A6 = 110
CHUNK = 512


def instrument_class(y):
    v = np.abs(y[WARMUP:]).ravel()
    v = v[v > 1e-6]
    return int(np.abs(U - (v.min() if len(v) else 0)).argmin())


def rank_weights(vol, low=0.4, high=2.5):
    order = np.argsort(vol, kind='stable')
    rank = np.empty(len(vol))
    rank[order] = np.arange(len(vol)) / max(1, len(vol) - 1)
    return low * (high / low) ** rank


def load_model(slug: str, stem: str):
    folder = ROOT / 'runs' / slug / 'model'
    log = json.loads((folder / 'training_log.json').read_text())
    state = torch.load(folder / f'{stem}.pt', map_location='cpu', weights_only=True)
    model = rebuild(log['args'], state).train()
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for p in [*model.blocks[-1].parameters(), *model.reg_head.parameters()] if p.dtype.is_floating_point]
    for p in params:
        p.requires_grad_(True)
    n_block = sum(p.numel() for p in model.blocks[-1].parameters())
    return model, params, n_block


def sequence_grads(model, params, x, y, extra: dict, sw: float):
    """Градиенты мер по одной посл. → {мера: вектор}. extra: {имя: вес строки (T,)} для ce/w-вариантов."""
    values = model.reg_head.values
    mids = (values[1:] + values[:-1]) / 2
    names = ['ce', 'w'] + [f'{kind}{tag}' for tag in extra for kind in ('ce', 'w')]
    total = {n: [torch.zeros_like(p) for p in params] for n in names}
    sums = {'ce': 0.0, 'w': 0.0}
    states = model.zero_state(1, torch.device('cpu'))
    for at in range(0, len(x), CHUNK):
        piece = torch.from_numpy(x[at:at + CHUNK][None])
        label = torch.clamp(torch.from_numpy(y[at:at + CHUNK]), -METRIC_CLIP, METRIC_CLIP)
        rows = torch.ones(len(label))
        if at < WARMUP:
            rows[:WARMUP - at] = 0.0
        pred, *states = model(piece, *states)
        states = [s.detach() for s in states]
        pred = pred[0]
        idx = torch.bucketize(label.contiguous(), mids)
        ce_row = sum(torch.nn.functional.cross_entropy(model.reg_head.last_logits[k][0], idx[:, k], reduction='none')
                     for k in range(2)) / 2
        w_row = (label.abs() * (pred - label) ** 2).sum(-1)
        terms = {'ce': (ce_row * rows * sw).sum(), 'w': (w_row * rows * sw).sum()}
        sums['ce'] += float((rows * sw).sum())
        sums['w'] += float((label.abs().sum(-1) * rows * sw).sum())
        for tag, weight in extra.items():
            wt = torch.from_numpy(weight[at:at + CHUNK]) * rows
            terms[f'ce{tag}'] = (ce_row * wt).sum()
            terms[f'w{tag}'] = (w_row * wt).sum()
        for i, name in enumerate(names):
            grads = torch.autograd.grad(terms[name], params, retain_graph=i < len(names) - 1, allow_unused=True)
            for acc, g in zip(total[name], grads):
                if g is not None:
                    acc += g
    flat = {n: torch.cat([g.reshape(-1) for g in total[n]]).numpy().astype(np.float64) for n in names}
    return flat, sums


def cos(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-300))


def split_halves(groups: np.ndarray, splits: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(splits):
        mask = np.zeros(len(groups), bool)
        mask[rng.permutation(len(groups))[:len(groups) // 2]] = True
        yield mask


def summarize(G: dict, sums: dict, cls: np.ndarray, pairs, splits=200, seed=20261004):
    """G: {мера: (посл., dim)}. pairs: [(мера₁, мера₂)]. → медианы и 5–95% по разбиениям."""
    out = {}
    halves = list(split_halves(np.arange(len(cls)), splits, seed))
    for m1, m2 in pairs:
        cross, rel = [], []
        for a in halves:
            g1a, g2a, g2b = G[m1][a].sum(0), G[m2][a].sum(0), G[m2][~a].sum(0)
            cross.append(cos(g1a, g2b))
            rel.append(cos(g2a, g2b))
        full = cos(G[m1].sum(0), G[m2].sum(0))
        out[f'{m1}~{m2}'] = {'cos_full': full, 'cross_median': float(np.median(cross)),
                             'cross_5_95': [float(np.percentile(cross, 5)), float(np.percentile(cross, 95))],
                             'reliability_median': float(np.median(rel))}
    # Классы: обучающая мера `train` по классам
    by_class = {}
    present = [c for c in range(4) if (cls == c).sum() >= 8]
    for c1 in present:
        for c2 in present:
            vals = []
            for a in halves:
                g1 = G['train'][a & (cls == c1)].sum(0)
                g2 = G['train'][~a & (cls == c2)].sum(0)
                vals.append(cos(g1, g2))
            by_class[f'{U[c1]}~{U[c2]}'] = float(np.median(vals))
    out['classes_train_measure'] = by_class
    return out


def read_valid(groups):
    parquet = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
    for g in groups:
        t = parquet.read_row_group(int(g), columns=[*FEATURE_COLUMNS, *TARGET_COLUMNS, 'is_scored', 'need_prediction'])
        x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y = np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        s = (t['is_scored'].to_numpy() & t['need_prediction'].to_numpy()).astype(np.float32)
        yield int(g), x, y, s


def full_valid(model, params, a, started):
    """Весь valid: суммы градиентов мер по 16 непересекающимся случайным группам посл. + градиент wS каждой посл.

    Устойчивость — cos между половинами из 8 групп (~936 посл. против ~936), 200 случайных разбиений групп.
    q-меры и их пары с маской — только на нечётных посл. (предсказатель маски учился на чётных)."""
    from mask_model import MaskNet, predict
    qnet = MaskNet()
    qnet.load_state_dict(torch.load(ROOT / a.mask_model, map_location='cpu', weights_only=True))
    pv = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
    n = min(pv.num_row_groups, a.limit) if a.limit else pv.num_row_groups
    groups_of = np.random.default_rng(20261004).permutation(n) % 16
    vols = []
    for g in range(n):
        vols.append(pv.read_row_group(g, columns=[FEATURE_COLUMNS[A6]])[0].to_numpy()[WARMUP:].std())
    sw = rank_weights(np.array(vols))
    names = ['ce', 'w', 'ceS', 'wS', 'ceU', 'wU']
    odd_names = ['ceS', 'wS', 'ceq', 'wq', 'ce', 'w']
    dim = sum(p.numel() for p in params)
    acc = np.zeros((16, len(names), dim))
    acc_odd = np.zeros((16, len(odd_names), dim))
    out_dir = ROOT / 'runs' / 'grad_diag'
    per_seq = np.lib.format.open_memmap(out_dir / f'{a.slug}__wS_per_seq.npy', 'w+', np.float32, (n, dim))
    cls = np.empty(n, np.int64)
    for g, x, y, s in read_valid(range(n)):
        extra = {'S': s, 'U': 1.0 - s}
        if g % 2 == 1:
            extra['q'] = predict(qnet, x[None])[0]
        flat, _ = sequence_grads(model, params, x, y, extra, float(sw[g]))
        k = groups_of[g]
        for j, name in enumerate(names):
            acc[k, j] += flat[name]
        if g % 2 == 1:
            for j, name in enumerate(odd_names):
                acc_odd[k, j] += flat[name]
        per_seq[g] = flat['wS'].astype(np.float32)   # float16 переполнялся (04.10)
        cls[g] = instrument_class(y)
        if g % 100 == 0:
            print(f'  valid {g}/{n}, {time.perf_counter() - started:.0f} с', flush=True)
    per_seq.flush()
    np.savez(out_dir / f'{a.slug}__full_groups.npz', acc=acc, acc_odd=acc_odd, names=names, odd_names=odd_names,
             groups_of=groups_of, cls=cls, sw=sw)

    def train_measure(arr, idx):
        ce, w = arr[:, idx['ce']], arr[:, idx['w']]
        return ce / np.linalg.norm(ce.sum(0)) + w / np.linalg.norm(w.sum(0))

    rng = np.random.default_rng(20261002)
    halvings = [rng.permutation(16) < 8 for _ in range(200)]

    def table(arr, nm, pairs):
        idx = {x: i for i, x in enumerate(nm)}
        G = {x: arr[:, i] for x, i in idx.items()}
        G['train'] = train_measure(arr, idx)
        res = {}
        for m1, m2 in pairs:
            cross = [cos(G[m1][h].sum(0), G[m2][~h].sum(0)) for h in halvings]
            rel1 = [cos(G[m1][h].sum(0), G[m1][~h].sum(0)) for h in halvings]
            rel2 = [cos(G[m2][h].sum(0), G[m2][~h].sum(0)) for h in halvings]
            res[f'{m1}~{m2}'] = {'cross_median': float(np.median(cross)),
                                 'cross_5_95': [float(np.percentile(cross, 5)), float(np.percentile(cross, 95))],
                                 'rel1_median': float(np.median(rel1)), 'rel2_median': float(np.median(rel2))}
        return res

    report = {'slug': a.slug, 'stem': a.stem, 'sequences': n, 'mask_model': a.mask_model}
    report['all'] = table(acc, names, [('wS', 'wS'), ('wU', 'wU'), ('train', 'train'), ('train', 'wS'), ('w', 'wS'),
                                       ('wU', 'wS'), ('ce', 'ceS'), ('ceS', 'wS'), ('ceU', 'ceS')])
    report['odd'] = table(acc_odd, odd_names, [('wq', 'wS'), ('ceq', 'ceS'), ('train', 'wS'), ('train', 'wq')])
    # Концентрация: доля проекции суммарного wS на свой же итог, которую дают топ-k посл.
    total = np.zeros(dim)
    for g in range(n):
        total += per_seq[g].astype(np.float64)
    unit = total / np.linalg.norm(total)
    proj = np.array([per_seq[g].astype(np.float64) @ unit for g in range(n)])
    order = np.argsort(-np.abs(proj))
    report['concentration'] = {f'top{k}_share_of_projection': float(proj[order[:k]].sum() / proj.sum())
                               for k in (10, 50, 200)}
    report['concentration']['positive_fraction'] = float((proj > 0).mean())
    report['concentration']['by_class_share'] = [float(proj[cls == c].sum() / proj.sum()) for c in range(4)]
    report['minutes'] = (time.perf_counter() - started) / 60
    path = out_dir / f'{a.slug}__{a.stem}__full.json'
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for part in ('all', 'odd'):
        print(f'\n== {part}: cos половин по 8 групп (~{n // 2 if part == "all" else n // 4} посл. на половину)')
        for key, v in report[part].items():
            print(f'{key:12s} {v["cross_median"]:+.3f} [{v["cross_5_95"][0]:+.3f}; {v["cross_5_95"][1]:+.3f}] | '
                  f'надёжность {v["rel1_median"]:+.3f} / {v["rel2_median"]:+.3f}')
    print('\nконцентрация wS:', json.dumps(report['concentration'], ensure_ascii=False))
    print(f'\n{report["minutes"]:.1f} мин, {path}')


def ce_variants(model, params, n_block, a, started):
    """H14, разделение факторов: CE, sw·CE, q·CE, sw·q·CE против CE по настоящей маске (S) на одних и тех же нечётных
    посл. valid (q их не видел). Только CE-части, 16 групп посл., cos половин из 8 групп; отдельно — весь вектор,
    последний блок, голова. sw — вес посл. по рангу std a6 среди всех посл. valid, как в обучении."""
    from mask_model import MaskNet, predict
    qnet = MaskNet()
    qnet.load_state_dict(torch.load(ROOT / a.mask_model, map_location='cpu', weights_only=True))
    pv = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
    n = pv.num_row_groups
    vols = np.array([pv.read_row_group(g, columns=[FEATURE_COLUMNS[A6]])[0].to_numpy()[WARMUP:].std() for g in range(n)])
    sw_all = rank_weights(vols)
    odd = np.arange(1, n, 2)
    if a.limit:
        odd = odd[:a.limit]
    groups_of = np.random.default_rng(20261004).permutation(len(odd)) % 16
    names = ['ce', 'ce_sw', 'ce_q', 'ce_swq', 'ce_S']
    dim = sum(p.numel() for p in params)
    acc = np.zeros((16, len(names), dim))
    values = model.reg_head.values
    mids = (values[1:] + values[:-1]) / 2
    for i, (g, x, y, s) in enumerate(read_valid(odd)):
        q = predict(qnet, x[None])[0]
        sw = float(sw_all[g])
        weights = {'ce': np.ones(len(x), np.float32), 'ce_sw': np.full(len(x), sw, np.float32),
                   'ce_q': q, 'ce_swq': sw * q, 'ce_S': s}
        total = {k: [torch.zeros_like(p) for p in params] for k in names}
        states = model.zero_state(1, torch.device('cpu'))
        for at in range(0, len(x), CHUNK):
            piece = torch.from_numpy(x[at:at + CHUNK][None])
            label = torch.clamp(torch.from_numpy(y[at:at + CHUNK]), -METRIC_CLIP, METRIC_CLIP)
            rows = torch.ones(len(label))
            if at < WARMUP:
                rows[:WARMUP - at] = 0.0
            _, *states = model(piece, *states)
            states = [t.detach() for t in states]
            idx = torch.bucketize(label.contiguous(), mids)
            ce_row = sum(torch.nn.functional.cross_entropy(model.reg_head.last_logits[k][0], idx[:, k],
                                                           reduction='none') for k in range(2)) / 2
            for j, k in enumerate(names):
                wt = torch.from_numpy(np.ascontiguousarray(weights[k][at:at + CHUNK])) * rows
                grads = torch.autograd.grad((ce_row * wt).sum(), params, retain_graph=j < len(names) - 1,
                                            allow_unused=True)
                for acc_t, gr in zip(total[k], grads):
                    if gr is not None:
                        acc_t += gr
        for j, k in enumerate(names):
            acc[groups_of[i], j] += torch.cat([t.reshape(-1) for t in total[k]]).numpy()
        if i % 100 == 0:
            print(f'  нечётные {i}/{len(odd)}, {time.perf_counter() - started:.0f} с', flush=True)
    out_dir = ROOT / 'runs' / 'grad_diag'
    np.savez(out_dir / f'{a.slug}__ce_variants_groups.npz', acc=acc, names=names, n_block=n_block)
    rng = np.random.default_rng(20261002)
    halvings = [rng.permutation(16) < 8 for _ in range(200)]
    parts = {'весь': slice(None), 'блок': slice(0, n_block), 'голова': slice(n_block, None)}
    report = {'slug': a.slug, 'stem': a.stem, 'odd_sequences': len(odd), 'parts': {}}
    target = names.index('ce_S')
    for pname, sl in parts.items():
        res = {}
        for j, k in enumerate(names):
            X = acc[:, j, sl]
            T = acc[:, target, sl]
            cross = [cos(X[h].sum(0), T[~h].sum(0)) for h in halvings]
            rel = [cos(X[h].sum(0), X[~h].sum(0)) for h in halvings]
            res[k] = {'cos_same_sequences': cos(X.sum(0), T.sum(0)), 'cross_median': float(np.median(cross)),
                      'cross_5_95': [float(np.percentile(cross, 5)), float(np.percentile(cross, 95))],
                      'reliability': float(np.median(rel))}
        report['parts'][pname] = res
    report['minutes'] = (time.perf_counter() - started) / 60
    path = out_dir / f'{a.slug}__{a.stem}__ce_variants.json'
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for pname, res in report['parts'].items():
        print(f'\n== {pname}: близость к CE по маске ({len(odd)} нечётных посл.)')
        for k, v in res.items():
            print(f'{k:7s} те же посл. {v["cos_same_sequences"]:+.3f} | половины {v["cross_median"]:+.3f} '
                  f'[{v["cross_5_95"][0]:+.3f}; {v["cross_5_95"][1]:+.3f}] | надёжность {v["reliability"]:+.3f}')
    print(f'\n{report["minutes"]:.1f} мин, {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('slug')
    ap.add_argument('--stem', default='model_last')
    ap.add_argument('--valid', type=int, default=240, help='посл. valid (случайно, сид 20261004)')
    ap.add_argument('--holdout', type=int, default=200, help='посл. отложки train (первые N)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='--full: только первые N посл. (проверка)')
    ap.add_argument('--ce-variants', action='store_true', help='H14: CE / sw·CE / q·CE / sw·q·CE против CE по маске')
    ap.add_argument('--full', action='store_true', help='весь valid группами (нужен --mask-model)')
    ap.add_argument('--mask-model', default='',
                    help='предсказатель маски (учился на чётных посл. valid): valid — только нечётные посл., '
                         'добавляются меры wq/ceq и сравнение q-веса с настоящей маской на тех же посл.')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    started = time.perf_counter()
    model, params, n_block = load_model(a.slug, a.stem)
    print(f'{a.slug}:{a.stem}: параметров с градиентом {sum(p.numel() for p in params)} '
          f'(последний блок {n_block}, голова — остальное)', flush=True)
    out_dir = ROOT / 'runs' / 'grad_diag'
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'slug': a.slug, 'stem': a.stem}
    if a.full:
        return full_valid(model, params, a, started)
    if a.ce_variants:
        return ce_variants(model, params, n_block, a, started)

    # valid
    pv = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
    pool = np.arange(1, pv.num_row_groups, 2) if a.mask_model else np.arange(pv.num_row_groups)
    groups = np.sort(np.random.default_rng(20261004).choice(pool, a.valid, replace=False))
    data = list(read_valid(groups))
    qnet = None
    if a.mask_model:
        from mask_model import MaskNet, predict
        qnet = MaskNet()
        qnet.load_state_dict(torch.load(ROOT / a.mask_model, map_location='cpu', weights_only=True))
        report['mask_model'] = a.mask_model
    sw = rank_weights(np.array([x[WARMUP:, A6].std() for _, x, _, _ in data]))
    G, cls = {}, []
    for i, (g, x, y, s) in enumerate(data):
        extra = {'S': s, 'U': 1.0 - s}
        if qnet is not None:
            extra['q'] = predict(qnet, x[None])[0]
        flat, _ = sequence_grads(model, params, x, y, extra, float(sw[i]))
        for k, v in flat.items():
            G.setdefault(k, []).append(v)
        cls.append(instrument_class(y))
        if i % 20 == 0:
            print(f'  valid {i}/{len(data)}, {time.perf_counter() - started:.0f} с', flush=True)
    G = {k: np.stack(v) for k, v in G.items()}
    G['train'] = G['ce'] / np.linalg.norm(G['ce'].sum(0)) + G['w'] / np.linalg.norm(G['w'].sum(0))
    cls = np.array(cls)
    pairs = [('train', 'wS'), ('w', 'wS'), ('ce', 'ceS'), ('wU', 'wS'), ('ce', 'wS'), ('ceS', 'wS'), ('train', 'train')]
    if qnet is not None:
        pairs += [('wq', 'wS'), ('ceq', 'ceS'), ('ceq', 'wS'), ('wS', 'wq'), ('train', 'wq')]
    report['valid'] = summarize(G, {}, cls, pairs)
    report['valid']['classes_count'] = np.bincount(cls, minlength=4).tolist()
    del G, data

    if a.holdout == 0:
        report['minutes'] = (time.perf_counter() - started) / 60
        path = out_dir / f'{a.slug}__{a.stem}{"__q" if qnet is not None else ""}.json'
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(f'\n== valid: посл. по классам {report["valid"]["classes_count"]}')
        for key, v in report['valid'].items():
            if key not in ('classes_count', 'classes_train_measure'):
                print(f'{key:12s} cos по всем {v["cos_full"]:+.3f} | половины: {v["cross_median"]:+.3f} '
                      f'[{v["cross_5_95"][0]:+.3f}; {v["cross_5_95"][1]:+.3f}], надёжность меры₂ {v["reliability_median"]:+.3f}')
        print(f'\n{report["minutes"]:.1f} мин, {path}')
        return

    # отложка train
    feats = np.load(ROOT / 'data' / 'subset_10607' / 'features.npy', mmap_mode='r')
    targs = np.load(ROOT / 'data' / 'subset_10607' / 'targets.npy', mmap_mode='r')
    qmask = np.load(ROOT / 'data' / 'mask_10607b' / 'mask_p.npy', mmap_mode='r')
    xs = [np.asarray(feats[i], np.float32) for i in range(a.holdout)]
    sw = rank_weights(np.array([x[WARMUP:, A6].std() for x in xs]))
    G, cls = {}, []
    for i in range(a.holdout):
        y = np.asarray(targs[i], np.float32)
        flat, _ = sequence_grads(model, params, xs[i], y, {'q': np.asarray(qmask[i], np.float32)}, float(sw[i]))
        for k, v in flat.items():
            G.setdefault(k, []).append(v)
        cls.append(instrument_class(y))
        if i % 20 == 0:
            print(f'  отложка {i}/{a.holdout}, {time.perf_counter() - started:.0f} с', flush=True)
    G = {k: np.stack(v) for k, v in G.items()}
    G['train'] = G['ce'] / np.linalg.norm(G['ce'].sum(0)) + G['w'] / np.linalg.norm(G['w'].sum(0))
    cls = np.array(cls)
    report['holdout'] = summarize(G, {}, cls, [('train', 'wq'), ('w', 'wq'), ('ce', 'ceq'), ('ce', 'w'),
                                                ('train', 'train')])
    report['holdout']['classes_count'] = np.bincount(cls, minlength=4).tolist()
    report['minutes'] = (time.perf_counter() - started) / 60
    path = out_dir / f'{a.slug}__{a.stem}.json'
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for part in ('valid', 'holdout'):
        print(f'\n== {part}: посл. по классам {report[part]["classes_count"]}')
        for key, v in report[part].items():
            if key in ('classes_count', 'classes_train_measure'):
                continue
            print(f'{key:12s} cos по всем {v["cos_full"]:+.3f} | половины: {v["cross_median"]:+.3f} '
                  f'[{v["cross_5_95"][0]:+.3f}; {v["cross_5_95"][1]:+.3f}], надёжность меры₂ {v["reliability_median"]:+.3f}')
        print('классы, мера train, cos(c на A, c\' на B):')
        for key, v in report[part]['classes_train_measure'].items():
            print(f'  {key}: {v:+.3f}')
    print(f'\n{report["minutes"]:.1f} мин, {path}')


if __name__ == '__main__':
    main()
