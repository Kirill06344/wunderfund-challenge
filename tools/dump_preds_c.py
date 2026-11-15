"""Прогнозы C-кандидата (`solution.py` + `cstep.npz`) на полном valid — те же строки, что у dump_preds.py.

    .venv/bin/python tools/dump_preds_c.py runs/candidates/rgmd-c8 [--name rgmd-c8] [--workers 4]

Прогон построчный, тем же движком, что уйдёт в сабмит (`CEnsemble`), посл. делятся между процессами.
Пишет `runs/preds/<name>.npy` — дальше `ensemble_combos.py` / `blend_weights.py` как с любой выгрузкой —
и печатает GWP: скоримые, required (по выборке dump_preds: все скоримые + каждая 10-я нескоримая), вне маски.

`ONLY_SEQS=valid_far4c.npy` — как у dump_preds.py: считать только посл. из src/seqsplits/<файл>, строки остальных — NaN,
GWP — по посчитанным; оценивать такую выгрузку только `half_eval.py --seqs <тот же файл>`.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from dump_preds import OUT, fingerprint, record, selection  # noqa: E402
from score_batch import read_sequence  # noqa: E402
from utils import weighted_pearson  # noqa: E402

_ENGINE = None


def _engine(candidate: str):
    global _ENGINE
    if _ENGINE is None:
        spec = importlib.util.spec_from_file_location('candidate_solution', Path(candidate) / 'solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ENGINE = module.CEnsemble(Path(candidate))
    return _ENGINE


def run_group(job):
    candidate, group, f16_input = job
    engine = _engine(candidate)
    pf = pq.ParquetFile(ROOT / 'datasets/valid.parquet')
    _, features, _, mask, need = read_sequence(pf, group)
    if f16_input:  # вход как в обучении: подвыборки train хранятся во float16
        features = features.astype(np.float16).astype(np.float32)
    engine.reset()
    preds = np.empty((len(features), 2), np.float32)
    for i, row in enumerate(features):
        preds[i] = engine.step(row)
    return group, preds[selection(mask, need)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('candidate')
    ap.add_argument('--name', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--f16-input', action='store_true',
                    help='округлить вход до float16, как в подвыборках train (проверка расхождения train/инференс)')
    a = ap.parse_args()
    name = a.name or Path(a.candidate).name
    meta = np.load(OUT / 'meta.npz')
    groups = range(pq.ParquetFile(ROOT / 'datasets/valid.parquet').num_row_groups)
    only = os.environ.get('ONLY_SEQS', '')
    keep = set(np.load(ROOT / 'src' / 'seqsplits' / only).tolist()) if only else set(groups)
    with Pool(a.workers) as pool:
        parts = dict(pool.imap_unordered(run_group, [(a.candidate, g, a.f16_input) for g in groups if g in keep],
                                         chunksize=4))
    rows = np.bincount(meta['seq'], minlength=len(groups))
    preds = np.concatenate([parts[g] if g in parts else np.full((rows[g], 2), np.nan, np.float32) for g in groups])
    if len(preds) != len(meta['y']):
        raise SystemExit(f'строк {len(preds)} против {len(meta["y"])} в meta.npz')
    np.save(OUT / f'{name}.npy', preds)
    # Из чего получена выгрузка: файлы кандидата (веса, движок, состав) и meta.npz — `<имя>.json` рядом.
    source = fingerprint(*sorted(p for p in Path(a.candidate).iterdir() if p.is_file()), OUT / 'meta.npz')
    record(OUT / f'{name}.npy', {**source, **({'f16_input': True} if a.f16_input else {}),
                                 **({'only_seqs': only} if only else {})})
    y, scored = meta['y'], meta['scored']
    done = np.isfinite(preds[:, 0])

    def gwp(rows):
        rows = rows & done
        return np.mean([weighted_pearson(y[rows, j], preds[rows, j]) for j in range(2)])
    print(f'{name}: скоримые {gwp(scored):.5f} | выборка required {gwp(np.ones_like(scored)):.5f} | '
          f'вне маски {gwp(~scored):.5f}')


if __name__ == '__main__':
    main()
