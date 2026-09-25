"""Прогноз `is_scored` по признакам — веса строк для `training.train --loss-mask`.

Маска есть только в valid, поэтому предсказатель учится на **чётных** его
последовательностях, AUC меряется на нечётных, а оценка моделей, обученных
с этими весами, честна только на нечётных (RESULTS, 25.09).

Причинность не нужна: прогноз маски — только веса лосса на обучении, в
решение он не идёт. Поэтому GRU двунаправленная.

    .venv/bin/python tools/mask_model.py cache                     # valid → data/valid_cache/*.npy
    .venv/bin/python tools/mask_model.py train --iters 600 --out data/mask_model.pt
    .venv/bin/python tools/mask_model.py label --model data/mask_model.pt \
        --data data/subset_2000 --out data/mask_2000b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

WARMUP, LENGTH = 99, 20000
CACHE = ROOT / 'data' / 'valid_cache'


class MaskNet(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.inp = nn.Linear(112, hidden)
        self.rnn = nn.GRU(hidden, hidden, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(Fn.gelu(self.inp(x.clamp(-10, 10))))[0])[..., 0]


@torch.no_grad()
def predict(model, feats, batch=16, chunk=4000, pad=500):
    """Окна по chunk с перекрытием pad с обеих сторон — у biGRU краевой эффект."""
    model.eval()
    n, length, _ = feats.shape
    out = np.zeros((n, length), np.float32)
    for i in range(0, n, batch):
        x = torch.from_numpy(np.asarray(feats[i:i + batch], dtype=np.float32))
        for s in range(0, length, chunk):
            a, b = max(0, s - pad), min(length, s + chunk + pad)
            p = torch.sigmoid(model(x[:, a:b])).numpy()
            out[i:i + batch, s:s + chunk] = p[:, s - a:s - a + min(chunk, length - s)]
    model.train()
    return out


def auc(p, y):
    r = np.empty(len(p))
    r[np.argsort(p, kind='stable')] = np.arange(len(p))
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(y) - n1))


def cache():
    import pyarrow.parquet as pq
    from score_batch import read_sequence
    pf = pq.ParquetFile(ROOT / 'datasets' / 'valid.parquet')
    n = pf.num_row_groups
    CACHE.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(CACHE / 'features.npy', 'w+', np.float16, (n, LENGTH, 112))
    mask = np.zeros((n, LENGTH), np.bool_)
    for g in range(n):
        _, f, _, m, _ = read_sequence(pf, g)
        feats[g], mask[g] = f, m
    feats.flush()
    np.save(CACHE / 'mask.npy', mask)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(args.threads)
    feats = np.load(CACHE / 'features.npy', mmap_mode='r')
    mask = np.load(CACHE / 'mask.npy')
    even, odd = np.arange(0, len(feats), 2), np.arange(1, len(feats), 2)
    model = MaskNet()
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.iters, pct_start=0.1)
    started = time.time()
    for it in range(args.iters):
        seqs = rng.choice(even, args.batch)
        starts = rng.integers(WARMUP, LENGTH - args.window + 1, args.batch)
        x = torch.from_numpy(np.stack([feats[s, a:a + args.window]
                                       for s, a in zip(seqs, starts)]).astype(np.float32))
        y = torch.from_numpy(np.stack([mask[s, a:a + args.window]
                                       for s, a in zip(seqs, starts)]).astype(np.float32))
        loss = Fn.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 50 == 0:
            print(it, round(loss.item(), 4), round(time.time() - started), flush=True)
    torch.save(model.state_dict(), args.out)
    sub = odd[::4]
    p = predict(model, feats[sub])
    print(f'AUC на нечётных (каждая 4-я): {auc(p[:, WARMUP:].ravel(), mask[sub][:, WARMUP:].ravel()):.4f}')


def label(args):
    torch.set_num_threads(args.threads)
    model = MaskNet()
    model.load_state_dict(torch.load(args.model))
    feats = np.load(Path(args.data) / 'features.npy', mmap_mode='r')
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(out_dir / 'mask_p.npy', 'w+', np.float16, feats.shape[:2])
    for i in range(0, len(feats), 64):
        out[i:i + 64] = predict(model, feats[i:i + 64])
    out.flush()
    # manifest.json с `sequences` и `seed` исходных данных — его читает kaggle_upload.
    source = json.loads((Path(args.data) / 'manifest.json').read_text())
    (out_dir / 'manifest.json').write_text(json.dumps({
        'mask_model': str(args.model), 'data': str(args.data),
        'sequences': source['sequences'], 'seed': source['seed'],
        'shape': list(out.shape), 'dtype': 'float16',
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cmd', choices=['cache', 'train', 'label'])
    parser.add_argument('--iters', type=int, default=600)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--window', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', default='data/mask_model.pt')
    parser.add_argument('--model', default='data/mask_model.pt')
    parser.add_argument('--data', default='data/subset_2000')
    args = parser.parse_args()
    {'cache': lambda _: cache(), 'train': train, 'label': label}[args.cmd](args)


if __name__ == '__main__':
    main()
