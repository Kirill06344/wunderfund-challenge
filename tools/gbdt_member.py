"""Градиентный бустинг на причинных EMA-признаках как участник ансамбля (офлайн-замер).

Признаки ровно те же, что у MLP (`src.models.base.augment`): 112 сырых + отклонения
x − EMA_s для s в SPANS, EMA стартует с нуля, keep = 1 − 1/s. Обучение — LightGBM
на прореженных строках train, вес строки |clip y| × вес посл. по std a6 (как у сетей).
Прогнозы — на тех же строках valid, что `tools/dump_preds.py` (runs/preds/meta.npz), чтобы
считать пары и составы с уже выгруженными моделями.

    .venv/bin/python tools/gbdt_member.py OUT_NAME [--train-seqs 1000] [--stride 20] [--rounds 400] [--threads 2]

Запускать под лимитом памяти, чтобы OOM убил только его:
    systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 .venv/bin/python tools/gbdt_member.py …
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
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()

    feats = np.load(ROOT / 'data/subset_2000/features.npy', mmap_mode='r')
    targs = np.load(ROOT / 'data/subset_2000/targets.npy', mmap_mode='r')
    step = max(1, len(feats) // a.train_seqs)
    idx = np.arange(0, len(feats), step)[:a.train_seqs]
    # Срез, а не feats[idx]: индексация массивом материализует все посл. сразу (4.5 ГБ
    # float16). Срез остаётся представлением mmap.
    sw, _ = sequence_weights(feats[:idx[-1] + 1:step])
    per = len(range(WARMUP, feats.shape[1], a.stride))
    X = np.empty((len(idx) * per, feats.shape[2] * (1 + len(SPANS))), np.float32)
    Y = np.empty((len(idx) * per, 2), np.float32)
    t0 = time.time()
    # Сразу в общий массив. Раньше в список шли срезы [WARMUP::stride] — представления,
    # державшие каждое полную посл. 20000×560 (45 МБ): 1000 посл. → OOM 28.09.
    for j, i in enumerate(idx):
        rows = slice(j * per, (j + 1) * per)
        X[rows] = augment(np.asarray(feats[i], dtype=np.float64))[WARMUP::a.stride]
        Y[rows] = np.clip(np.asarray(targs[i, WARMUP::a.stride], dtype=np.float32), -2, 2)
    W = np.abs(Y) * np.repeat(sw, per)[:, None]
    print(f'обучающих строк {len(X)} × {X.shape[1]}, {time.time() - t0:.0f} с', flush=True)

    # Один бинированный Dataset на оба таргета: сырой X (2+ ГБ) освобождается сразу после
    # построения, у второго таргета меняются только метка и вес.
    params = dict(objective='regression', learning_rate=0.05, num_leaves=a.leaves,
                  min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, num_threads=a.threads, verbose=-1, seed=1)
    ds = lgb.Dataset(X, Y[:, 0], weight=W[:, 0], params=params, free_raw_data=True).construct()
    del X
    boosters = []
    for k in range(2):
        t0 = time.time()
        ds.set_label(Y[:, k])
        ds.set_weight(W[:, k])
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
        out.append(np.stack([b.predict(f, num_threads=a.threads) for b in boosters], 1).astype(np.float32))
    pred = np.concatenate(out)
    meta = np.load(PREDS / 'meta.npz')
    assert len(pred) == len(meta['y']), (len(pred), len(meta['y']))
    np.save(PREDS / f'{a.name}.npy', pred)
    print(f'valid: {len(pred)} строк, {time.time() - t0:.0f} с', flush=True)


if __name__ == '__main__':
    main()
