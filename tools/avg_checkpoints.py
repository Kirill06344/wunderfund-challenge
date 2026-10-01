"""Среднее весов нескольких чекпойнтов одного прогона — SWA задним числом из того, что прогон сохранил.

    .venv/bin/python tools/avg_checkpoints.py wnn-reslstm3-d96-distmse-full --stems model,model_last --out model_avg

Пишет `runs/<слаг>/model/<out>.pt`; дальше как с любым чекпойнтом: `export_c.py <слаг>:<out>`. Вещественные тензоры
усредняются поровну, прочие (если есть) обязаны совпадать и берутся как есть. Норм с накоплением статистик (BatchNorm)
в наших моделях нет, пересчитывать нечего.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slug')
    ap.add_argument('--stems', default='model,model_last', help='чекпойнты через запятую')
    ap.add_argument('--out', default='model_avg')
    a = ap.parse_args()
    folder = ROOT / 'runs' / a.slug / 'model'
    states = [torch.load(folder / f'{s}.pt', map_location='cpu', weights_only=True) for s in a.stems.split(',')]
    keys = states[0].keys()
    if any(s.keys() != keys for s in states):
        raise SystemExit('у чекпойнтов разные ключи')
    out = {}
    for k in keys:
        values = [s[k] for s in states]
        if values[0].is_floating_point():
            out[k] = sum(v.double() for v in values).div(len(values)).to(values[0].dtype)
        elif all(torch.equal(values[0], v) for v in values):
            out[k] = values[0]
        else:
            raise SystemExit(f'{k}: невещественный тензор различается между чекпойнтами')
    torch.save(out, folder / f'{a.out}.pt')
    moved = max((states[-1][k].double() - states[0][k].double()).abs().max().item()
                for k in keys if states[0][k].is_floating_point() and states[0][k].numel())
    print(f'{a.slug}: {a.out}.pt из {a.stems} (наибольшее расхождение весов {moved:.4f})')


if __name__ == '__main__':
    main()
