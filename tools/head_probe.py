"""Проба распределительной головы на замороженных участниках: маска словаря по инструменту и смесь распределений.

    .venv/bin/python tools/head_probe.py D=wnn-reslstm3-d96-distmse-full:model B2=wnn-reslstm2-distmse-full:model \
        G=wnn-resgru1-distmse-full M=wnn-mlp256-distmse-full W=wnn-reslstm1-h256-distmse-full [--every 1]

Участник гоняется в torch (fp32) по посл. valid, вход — float32 из parquet, как на сервере. По каждой строке
выгрузки (`dump_preds.selection`: все скоримые + каждая 10-я нескоримая) — моменты головы A = Σπ|v|v и B = Σπ|v|:
по всему словарю и только по значениям инструмента посл. (кратные его тику и клип ±2; инструмент — по меткам,
оракул). Прогноз — A/B. Печатает GWP участников с маской и без и ансамбль двумя способами: среднее прогнозов
(как в сабмите) и смесь распределений ΣA/ΣB (вес участника в строке ∝ его B = E|y|). Моменты — в
`runs/probe/<имя>.npz`, повторный запуск их переиспользует, если чекпойнт тот же (sha256 в `<имя>.json`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from dump_preds import OUT as PREDS, cached, fingerprint, record, selection  # noqa: E402
from src.checkpoints import rebuild  # noqa: E402
from score_batch import read_sequence  # noqa: E402

TICKS = np.array([0.1254, 0.2413, 0.4685, 0.6569])
OUT = ROOT / 'runs' / 'probe'
SAVE_H = False   # --save-h: моменты идут парой с выходом ствола (для tools/readout_fit.py)


def checkpoint_files(spec: str) -> tuple[Path, Path]:
    """Веса и training_log.json участника `слаг[:чекпойнт]` (по умолчанию model_last)."""
    slug, _, stem = spec.partition(':')
    folder = ROOT / 'runs' / slug / 'model'
    return folder / f'{stem or "model_last"}.pt', folder / 'training_log.json'


def load(spec: str):
    weights, log_file = checkpoint_files(spec)
    log = json.loads(log_file.read_text())
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model = rebuild(log['args'], state).eval()
    if not hasattr(model.reg_head, 'values'):
        raise SystemExit(f'{spec}: не распределительная голова')
    return model


def allowed_bins(values: np.ndarray) -> np.ndarray:
    """(4, V): значение словаря допустимо для инструмента — кратно его тику или равно клипу ±2.

    Тик берётся точный — ближайшее к TICKS значение словаря: округлённый до 4 знаков на 15 тиках уже ошибается
    на 0.006 тика."""
    exact = np.array([values[np.argmin(np.abs(values - t))] for t in TICKS], dtype=np.float64)
    ratio = values[None, :].astype(np.float64) / exact[:, None]
    return (np.abs(ratio - np.rint(ratio)) < 1e-3) | (np.abs(np.abs(values[None, :]) - 2.0) < 1e-6)


def moments(model, groups, pf, allowed) -> list[np.ndarray]:
    """По посл. батча: (строк выгрузки, 2 таргета, 4) — A, B по всему словарю и по допустимым значениям инструмента."""
    seqs = [read_sequence(pf, g) for g in groups]
    captured = {}
    hook = model.reg_head.register_forward_hook(lambda m, inp, out: captured.__setitem__('h', inp[0]))
    with torch.no_grad():
        x = torch.from_numpy(np.stack([s[1] for s in seqs]))
        model(x, *model.zero_state(len(seqs), torch.device('cpu')))
    hook.remove()
    values = model.reg_head.values.double()
    result = []
    for i, (_, features, targets, mask, need) in enumerate(seqs):
        rows = selection(mask, need)
        absolute = np.abs(targets[99:]).ravel()
        cls = int(np.argmin(np.abs(TICKS - absolute[absolute > 1e-6].min())))
        keep = torch.from_numpy(allowed[cls]).double()
        h = captured['h'][i, rows]
        out = np.empty((len(rows), 2, 4), np.float64)
        with torch.no_grad():
            for j, head in enumerate(model.reg_head.heads):
                prob = torch.softmax(head(h).double(), -1)
                out[:, j, 0] = (prob * values.abs() * values).sum(-1).numpy()
                out[:, j, 1] = (prob * values.abs()).sum(-1).numpy()
                out[:, j, 2] = (prob * keep * values.abs() * values).sum(-1).numpy()
                out[:, j, 3] = (prob * keep * values.abs()).sum(-1).numpy()
        result.append(out if not SAVE_H else (out, h.numpy().astype(np.float16)))
    return result


def gwp(y, p, rows):
    from utils import weighted_pearson
    return float(np.mean([weighted_pearson(y[rows, k], np.clip(p[rows, k], -2, 2)) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('members', nargs='+', help='ИМЯ=слаг[:чекпойнт]')
    ap.add_argument('--every', type=int, default=1, help='каждая k-я посл. valid (1 — все)')
    ap.add_argument('--batch', type=int, default=16, help='посл. за один проход сети')
    ap.add_argument('--save-h', action='store_true',
                    help='сохранить выход ствола по строкам выгрузки в runs/probe/<имя>-h.npy (float16)')
    a = ap.parse_args()
    global SAVE_H
    SAVE_H = a.save_h
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    OUT.mkdir(parents=True, exist_ok=True)
    meta = np.load(PREDS / 'meta.npz')
    pf = pq.ParquetFile(ROOT / 'datasets/valid.parquet')
    groups = list(range(0, pf.num_row_groups, a.every))
    seq = meta['seq']
    starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
    ends = np.r_[starts[1:], len(seq)]
    take = np.concatenate([np.arange(starts[g], ends[g]) for g in groups])
    y, scored = meta['y'][take].astype(np.float64), meta['scored'][take]
    results = {}
    for spec in a.members:
        name, _, run = spec.partition('=')
        cache = OUT / f'{name}-{run.replace(":", "__")}-e{a.every}.npz'
        hfile = OUT / f'{name}-{run.replace(":", "__")}-e{a.every}-h.npy'
        source = fingerprint(*checkpoint_files(run), PREDS / 'meta.npz')
        if (not a.save_h or hfile.exists()) and cached(cache, source):
            results[name] = np.load(cache)['m']
            continue
        model = load(run)
        allowed = allowed_bins(model.reg_head.values.numpy())
        parts, hs = [], []
        for i in range(0, len(groups), a.batch):
            chunk = moments(model, groups[i:i + a.batch], pf, allowed)
            if a.save_h:
                hs += [c[1] for c in chunk]
                chunk = [c[0] for c in chunk]
            parts += chunk
            if i // a.batch % 10 == 0:
                print(f'{name}: {i + a.batch}/{len(groups)} посл.', flush=True)
        results[name] = np.concatenate(parts)
        if a.save_h:
            np.save(hfile, np.concatenate(hs))
        np.savez(cache, m=results[name])
        record(cache, source)
        print(f'{name}: {len(groups)} посл. готово', flush=True)
    y_clip = np.clip(y, -2, 2)
    print(f'посл. {len(groups)}, строк выгрузки {len(take)}')
    print('| участник | скоримые | с маской словаря | вне маски | с маской словаря |')
    for name, m in results.items():
        p, pm = m[..., 0] / m[..., 1], m[..., 2] / m[..., 3]
        print(f'| {name} | {gwp(y_clip, p, scored):.5f} | {gwp(y_clip, pm, scored):.5f} | '
              f'{gwp(y_clip, p, ~scored):.5f} | {gwp(y_clip, pm, ~scored):.5f} |')
    if len(results) > 1:
        stack = np.stack(list(results.values()))                     # (участник, строка, таргет, 4)
        for label, a_i, b_i in (('без маски', 0, 1), ('с маской словаря', 2, 3)):
            mean = (stack[..., a_i] / stack[..., b_i]).mean(0)
            mix = stack[..., a_i].sum(0) / stack[..., b_i].sum(0)
            print(f'ансамбль {label}: среднее прогнозов {gwp(y_clip, mean, scored):.5f} / вне маски '
                  f'{gwp(y_clip, mean, ~scored):.5f}; смесь распределений {gwp(y_clip, mix, scored):.5f} / '
                  f'{gwp(y_clip, mix, ~scored):.5f}')


if __name__ == '__main__':
    main()
