"""Прогнозы моделей на полном valid для анализа ансамблей: одни и те же строки у всех.

Строки — все скоримые плюс каждая 10-я нескоримая required, в порядке row group'ов.
Пишет `runs/preds/meta.npz` (y, scored, seq, step — один раз) и `runs/preds/<slug>.npy`
(float32, (N, 2)); для чекпойнта не `model_last` — `<slug>__<stem>.npy`.

    .venv/bin/python tools/dump_preds.py wnn-lstm96-full-seqw wnn-mlp256-full[:model]

Прогон батчевый (`score_batch.BatchRunner`, 4 потока), для моделей с EMA-входом —
их `*_batch.onnx`. Для int8 с динамическим масштабом батч не равен построчному —
такие мерить `tools/score_rowwise.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np
import pyarrow.parquet as pq
from score_batch import BatchRunner, read_sequence  # noqa: E402

OUT = ROOT / 'runs' / 'preds'
WARMUP = 99


def selection(mask, need):
    unscored = np.flatnonzero(need & ~mask)[::10]
    return np.sort(np.concatenate([np.flatnonzero(mask), unscored]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get('SEQS', '0'))
    # Посл. за вызов графа; окну внимания 128 на 20 000 шагах батч 8 не влезает в 6 ГБ — DUMP_BATCH=1.
    step = int(os.environ.get('DUMP_BATCH', '8'))
    pf = pq.ParquetFile(ROOT / 'datasets/valid.parquet')
    groups = range(pf.num_row_groups if not limit else limit)
    if not (OUT / 'meta.npz').exists():
        ys, sc, sq, st = [], [], [], []
        for g in groups:
            _, _, t, mask, need = read_sequence(pf, g)
            rows = selection(mask, need)
            ys.append(t[rows]); sc.append(mask[rows])
            sq.append(np.full(len(rows), g, np.int32)); st.append(rows.astype(np.int32))
        np.savez(OUT / 'meta.npz', y=np.concatenate(ys), scored=np.concatenate(sc),
                 seq=np.concatenate(sq), step=np.concatenate(st))
        print('meta', sum(len(y) for y in ys), flush=True)
    for spec in sys.argv[1:]:
        slug, _, stem = spec.partition(':')
        stem = stem or 'model_last'
        target = OUT / (f'{slug}.npy' if stem == 'model_last' else f'{slug}__{stem}.npy')
        if target.exists():
            print('есть', target.name)
            continue
        model = ROOT / 'runs' / slug / 'model'
        graph = model / f'{stem}_batch.onnx'
        graph = graph if graph.exists() else model / f'{stem}.onnx'
        runner = BatchRunner(graph, threads=4)
        preds = []
        for start in range(groups.start, groups.stop, step):
            read = [read_sequence(pf, g) for g in range(start, min(start + step, groups.stop))]
            p = runner.run(np.stack([r[1] for r in read]))
            for (_, _, _, mask, need), pr in zip(read, p):
                preds.append(pr[selection(mask, need)])
        np.save(target, np.concatenate(preds).astype(np.float32))
        print('готово', target.name, flush=True)


if __name__ == '__main__':
    main()
