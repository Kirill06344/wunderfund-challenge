"""Точный построчный GWP шагового графа на valid, как на сервере, — в N процессах.

    .venv/bin/python tools/score_rowwise.py runs/candidates/x/model.onnx [--procs 4] [--sequences 0]

Каждый процесс гоняет свой набор row group'ов строка за строкой (ORT в 1 поток,
состояния с нуля на каждой посл.) и собирает прогнозы скоримых строк. Нужен там,
где батчевый скорер не равен построчному: у int8 с динамической квантизацией масштаб
активаций считается по всему входному тензору, то есть в батче — по другому, чем на
сервере. Для fp32 быстрее и точно так же — `tools/score_batch.py`.

Весь valid (37.3M строк) на 4 процессах — ~25–40 мин в зависимости от графа и фона.
С `--out file.npz` сохраняет y и прогнозы скоримых строк (порядок детерминирован),
чтобы сравнивать два графа парно.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from utils import FEATURE_COLUMNS  # noqa: E402

WARMUP = 99


def work(job):
    path, groups = job
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    states = [i for i in sess.get_inputs() if i.name != 'features']
    names = [s.name for s in states]
    outs = ['prediction'] + ['next_' + n for n in names]
    pf = pq.ParquetFile(ROOT / 'datasets/valid.parquet')
    ys, ps = [], []
    feat = np.zeros((1, 1, 112), np.float32)
    for g in groups:
        t = pf.read_row_group(g, columns=list(FEATURE_COLUMNS) + ['t0', 't1', 'is_scored'])
        x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float32)
        m = t['is_scored'].to_numpy().astype(bool)
        st = [np.zeros(tuple(s.shape), np.float32) for s in states]
        pred = np.zeros((len(x), 2), np.float32)
        for i in range(len(x)):
            feat[0, 0] = x[i]
            o = sess.run(outs, {'features': feat, **dict(zip(names, st))})
            st = o[1:]
            pred[i] = o[0][0, 0]
        keep = m & (np.arange(len(x)) >= WARMUP)
        ys.append(y[keep]); ps.append(pred[keep])
    return np.concatenate(ys), np.concatenate(ps)


def gwp(y, p):
    def wp(a, b):
        a = np.clip(a, -2, 2).astype(np.float64); b = np.clip(b, -2, 2).astype(np.float64)
        w = np.abs(a); W = w.sum()
        ac = a - (w * a).sum() / W; bc = b - (w * b).sum() / W
        return (w * ac * bc).sum() / np.sqrt((w * ac * ac).sum() * (w * bc * bc).sum())
    return float(np.mean([wp(y[:, k], p[:, k]) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--out', default='')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--sequences', type=int, default=0)
    a = ap.parse_args()
    n = a.sequences or pq.ParquetFile(ROOT / 'datasets/valid.parquet').num_row_groups
    chunks = [list(range(n))[i::a.procs] for i in range(a.procs)]
    started = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(work, [(a.model, c) for c in chunks])
    y = np.concatenate([r[0] for r in res]); p = np.concatenate([r[1] for r in res])
    if a.out:
        np.savez(a.out, y=y, p=p)
    print(f'{a.model}: GWP {gwp(y, p):.5f} на {n} посл., {len(y)} скоримых строк, '
          f'{(time.time() - started) / 60:.1f} мин')


if __name__ == '__main__':
    main()
