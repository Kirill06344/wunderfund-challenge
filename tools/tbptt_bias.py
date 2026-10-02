"""Смещение градиента TBPTT у обученной модели (H04, CPU): насколько обрыв градиента на границе чанка меняет
градиент обучающего лосса по сравнению с длинным горизонтом.

Для чанка [t0, t0 + chunk) лосс — как в обучении (CE по корзинам + wMSE, вес посл. 1). Состояние на шаге t0 − R
считается без градиента с начала посл., с t0 − R прямой проход идёт с градиентом; лосс — только строки чанка.
R = 0 — нынешний тренер, R = 128 — H04 с градиентом по префиксу, эталон — R = --ref. Масштаб шума — градиент
того же чанка на другом батче посл. Отдельно — первые и последние 64 строки чанка.

    .venv/bin/python tools/tbptt_bias.py                      # D = B3-d96 сид 1, чекпойнт model
    .venv/bin/python tools/tbptt_bias.py --run wnn-reslstm1-h256-distmse-full --stem model_last

Пишет `runs/tbptt_bias/<run>__<stem>.json`. Диагностика одного батча не отделяет систематическую часть
смещения от шума батча и не измеряет эффект на обучение.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '4')

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.losses import weighted_mse  # noqa: E402
from src.models import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='wnn-reslstm3-d96-distmse-full')
    ap.add_argument('--stem', default='model')
    ap.add_argument('--data', default=str(ROOT / 'data/subset_10607'))
    ap.add_argument('--seqs', type=int, default=16, help='посл. в батче; берётся два непересекающихся батча')
    ap.add_argument('--starts', default='5120,12800', help='начала чанков, кратные --chunk')
    ap.add_argument('--replays', default='0,32,128,512,1024')
    ap.add_argument('--ref', type=int, default=2048, help='эталонный горизонт градиента')
    ap.add_argument('--seed', type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    run = ROOT / 'runs' / a.run / 'model'
    log = json.loads((run / 'training_log.json').read_text())
    args = log['args']
    if not args['arch'].startswith('res-') or not args.get('dist'):
        raise SystemExit('диагностика собрана для res-* с распределительной головой')
    state = torch.load(run / f'{a.stem}.pt', map_location='cpu', weights_only=True)
    model = build(args['arch'], hidden=args['hidden'], layers=args['layers'], d_model=args['d_model'],
                  ffn=args['ffn'], dist_bins=state['reg_head.values'].numel(),
                  **({'diff_input': True} if args.get('diff_input') else {}))
    model.load_state_dict(state)
    model.train()   # last_logits копятся только в обучении; dropout и статистик батча у модели нет
    values = model.reg_head.values
    mids = (values[1:] + values[:-1]) / 2
    params = list(model.parameters())
    chunk, holdout = args['chunk'], log['holdout_sequences']
    features = np.load(Path(a.data) / 'features.npy', mmap_mode='r')
    targets = np.load(Path(a.data) / 'targets.npy', mmap_mode='r')
    pool = np.random.default_rng(a.seed).choice(np.arange(holdout, len(features)), 2 * a.seqs, replace=False)
    batches = {name: np.sort(pool[i * a.seqs:(i + 1) * a.seqs]) for i, name in enumerate('AB')}
    data = {k: (torch.from_numpy(np.asarray(features[i], dtype=np.float32)),
                torch.from_numpy(np.asarray(targets[i], dtype=np.float32))) for k, i in batches.items()}

    def loss_of(pred, label, skip, rows):
        label = torch.clamp(label, -2, 2)
        weight = label.abs()
        loss = args['dist_mse'] * weighted_mse(pred[:, rows], label[:, rows], weight[:, rows])
        index = torch.bucketize(label.contiguous(), mids)
        ce = 0.0
        for j, logit in enumerate(model.reg_head.last_logits):
            lg = logit[:, skip:][:, rows]
            ce = ce + torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                                        index[:, rows, j].reshape(-1))
        return loss + ce / len(model.reg_head.last_logits)

    def grad(batch, t0, replay, rows=slice(None)):
        x, y = data[batch]
        hidden = model.zero_state(x.shape[0], 'cpu')
        with torch.no_grad():
            if t0 - replay > 0:
                _, *hidden = model(x[:, :t0 - replay], *hidden)
        pred, *_ = model(x[:, t0 - replay:t0 + chunk], *[h.detach() for h in hidden])
        g = torch.autograd.grad(loss_of(pred[:, replay:], y[:, t0:t0 + chunk], replay, rows), params)
        return torch.cat([t.detach().reshape(-1) for t in g]).double()

    def versus(g, ref):
        return {'cos': float(g @ ref / (g.norm() * ref.norm())), 'rel_err': float((g - ref).norm() / ref.norm())}

    report = {'run': a.run, 'stem': a.stem, 'code_hash': log.get('code_hash'), 'chunk': chunk, 'ref': a.ref,
              'sequences': {k: v.tolist() for k, v in batches.items()}, 'starts': {}}
    for t0 in (int(s) for s in a.starts.split(',')):
        if t0 % chunk or t0 < a.ref:
            raise SystemExit(f'начало чанка {t0}: кратно {chunk} и не меньше --ref')
        ref = grad('A', t0, a.ref)
        g0 = grad('A', t0, 0)
        res = {'batch_noise_cos_A_vs_B': versus(g0, grad('B', t0, 0))['cos']}
        for replay in (int(r) for r in a.replays.split(',')):
            res[f'R={replay}'] = versus(g0 if replay == 0 else grad('A', t0, replay), ref)
        for name, rows in (('first64', slice(0, 64)), ('last64', slice(chunk - 64, chunk))):
            sub_ref = grad('A', t0, a.ref, rows)
            res[name] = {f'R={r}': versus(grad('A', t0, r, rows), sub_ref) for r in (0, 128)}
        report['starts'][t0] = res
        print(t0, json.dumps(res), flush=True)
    out = ROOT / 'runs/tbptt_bias'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.run}__{a.stem}.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
