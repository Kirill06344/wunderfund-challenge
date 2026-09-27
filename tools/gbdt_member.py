"""Градиентный бустинг на причинных EMA-признаках как участник ансамбля (офлайн-замер).

Признаки ровно те же, что у MLP (`src.models.base.augment`): 112 сырых + отклонения
x − EMA_s для s в SPANS, EMA стартует с нуля, keep = 1 − 1/s. Обучение — LightGBM
на прореженных строках train, вес строки |clip y| × вес посл. по std a6 (как у сетей).
Прогнозы — на тех же строках valid, что `tools/dump_preds.py` (runs/preds/meta.npz), чтобы
считать пары и составы с уже выгруженными моделями.

    .venv/bin/python tools/gbdt_member.py OUT_NAME [--train-seqs 1000] [--stride 20] [--rounds 400]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
from scipy.signal import lfilter

ROOT = Path('/home/stewie/Загрузки/wnn_connectome_starterpack')
sys.path.insert(0, str(ROOT))
from src.data import sequence_weights  # noqa: E402

SPANS = (8.0, 28.0, 150.0, 1250.0)
WARMUP = 99
PREDS = ROOT / 'runs' / 'preds'


def augment(x):
    """(T, 112) -> (T, 112·(1+len(SPANS))), та же рекурсия, что в графе."""
    parts = [x]
    for s in SPANS:
        keep = 1.0 - 1.0 / s
        ema = lfilter([1.0 - keep], [1.0, -keep], x, axis=0)
        parts.append(x - ema)
    return np.concatenate(parts, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--train-seqs', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=20)
    ap.add_argument('--rounds', type=int, default=400)
    ap.add_argument('--leaves', type=int, default=63)
    a = ap.parse_args()

    feats = np.load(ROOT / 'data/subset_2000/features.npy', mmap_mode='r')
    targs = np.load(ROOT / 'data/subset_2000/targets.npy', mmap_mode='r')
    idx = np.arange(0, len(feats), max(1, len(feats) // a.train_seqs))[:a.train_seqs]
    sw, _ = sequence_weights(feats[idx])
    X, Y, W = [], [], []
    t0 = time.time()
    for j, i in enumerate(idx):
        x = np.asarray(feats[i], dtype=np.float64)
        f = augment(x)[WARMUP::a.stride]
        y = np.clip(np.asarray(targs[i, WARMUP::a.stride], dtype=np.float32), -2, 2)
        X.append(f); Y.append(y); W.append(np.abs(y) * sw[j])
    X = np.concatenate(X); Y = np.concatenate(Y); W = np.concatenate(W)
    print(f'обучающих строк {len(X)} × {X.shape[1]}, {time.time() - t0:.0f} с', flush=True)

    boosters = []
    for k in range(2):
        t0 = time.time()
        ds = lgb.Dataset(X, Y[:, k], weight=W[:, k], free_raw_data=False)
        params = dict(objective='regression', learning_rate=0.05, num_leaves=a.leaves,
                      min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0, num_threads=4, verbose=-1, seed=1)
        boosters.append(lgb.train(params, ds, num_boost_round=a.rounds))
        boosters[-1].save_model(str(PREDS / f'{a.name}_t{k}.txt'))
        print(f'таргет {k}: {time.time() - t0:.0f} с', flush=True)

    # Прогнозы на строках runs/preds/meta.npz: скоримые + каждая 10-я нескоримая required.
    mask = np.load(ROOT / 'data/valid_cache/mask.npy', mmap_mode='r')
    vfeat = np.load(ROOT / 'data/valid_full/features.npy', mmap_mode='r')
    out = []
    t0 = time.time()
    for g in range(len(vfeat)):
        mk = np.asarray(mask[g], bool)
        need = np.arange(mk.shape[0]) >= WARMUP
        rows = np.sort(np.concatenate([np.flatnonzero(mk), np.flatnonzero(need & ~mk)[::10]]))
        f = augment(np.asarray(vfeat[g], dtype=np.float64))[rows]
        out.append(np.stack([b.predict(f, num_threads=4) for b in boosters], 1).astype(np.float32))
    pred = np.concatenate(out)
    meta = np.load(PREDS / 'meta.npz')
    assert len(pred) == len(meta['y']), (len(pred), len(meta['y']))
    np.save(PREDS / f'{a.name}.npy', pred)
    print(f'valid: {len(pred)} строк, {time.time() - t0:.0f} с', flush=True)


if __name__ == '__main__':
    main()
