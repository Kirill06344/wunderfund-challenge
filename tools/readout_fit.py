"""Нелинейная голова на замороженном стволе: даёт ли MLP-голова больше линейной на тех же данных.

    .venv/bin/python tools/head_probe.py D=wnn-reslstm3-d96-distmse-full:model --every 1 --save-h   # выход ствола
    .venv/bin/python tools/readout_fit.py D=wnn-reslstm3-d96-distmse-full:model --every 1

Строки — выгрузка valid (`dump_preds.selection`), выход ствола — из `head_probe.py --save-h`. Посл. делятся
пополам по порядку (чётные места — подбор, нечётные — проверка). На подборе с одного старта (исходная голова)
учатся две головы тем же лоссом, что в обучении (CE по корзинам + wMSE на декодированный прогноз): линейная (как
исходная) и линейная + MLP 64 с нулевым выходом на старте. Обе видят период valid, поэтому сравнивать их надо
между собой: разница — цена нелинейности при том же сдвиге периода. Исходная голова — для порядка величин.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from dump_preds import OUT as PREDS  # noqa: E402
from utils import weighted_pearson  # noqa: E402


class Readout(nn.Module):
    def __init__(self, heads: nn.ModuleList, values: torch.Tensor, hidden: int):
        super().__init__()
        self.linear = nn.ModuleList(nn.Linear(h.in_features, h.out_features) for h in heads)
        for new, old in zip(self.linear, heads):
            new.load_state_dict(old.state_dict())
        self.mlp = None
        if hidden:
            width = heads[0].in_features
            self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(width, hidden), nn.SiLU(),
                                                   nn.Linear(hidden, heads[0].out_features)) for _ in heads)
            for m in self.mlp:
                nn.init.zeros_(m[2].weight)
                nn.init.zeros_(m[2].bias)
        self.register_buffer('values', values.clone())

    def forward(self, h):
        logits = [lin(h) + (self.mlp[j](h) if self.mlp is not None else 0) for j, lin in enumerate(self.linear)]
        weight, moment = self.values.abs(), self.values.abs() * self.values
        preds = [(torch.softmax(l, -1) * moment).sum(-1) / ((torch.softmax(l, -1) * weight).sum(-1) + 1e-6)
                 for l in logits]
        return logits, torch.stack(preds, -1)


def gwp(y, p, rows):
    return float(np.mean([weighted_pearson(y[rows, k], np.clip(p[rows, k], -2, 2)) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('member', help='ИМЯ=слаг[:чекпойнт], как у head_probe.py')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    name, _, run = a.member.partition('=')
    slug, _, stem = run.partition(':')
    h = np.load(ROOT / 'runs' / 'probe' / f'{name}-{run.replace(":", "__")}-e{a.every}-h.npy')
    state = torch.load(ROOT / 'runs' / slug / 'model' / f'{stem or "model_last"}.pt', map_location='cpu',
                       weights_only=True)
    bins = state['reg_head.values'].numel()
    heads = nn.ModuleList(nn.Linear(h.shape[1], bins) for _ in range(2))
    for j, lin in enumerate(heads):
        lin.weight.data.copy_(state[f'reg_head.heads.{j}.weight'])
        lin.bias.data.copy_(state[f'reg_head.heads.{j}.bias'])
    values = state['reg_head.values'].float()
    meta = np.load(PREDS / 'meta.npz')
    seq = meta['seq']
    starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
    ends = np.r_[starts[1:], len(seq)]
    groups = list(range(0, len(starts), a.every))
    take = np.concatenate([np.arange(starts[g], ends[g]) for g in groups])
    place = np.concatenate([np.full(ends[g] - starts[g], i) for i, g in enumerate(groups)])
    if len(take) != len(h):
        raise SystemExit(f'строк выгрузки {len(take)}, выхода ствола {len(h)}')
    y = np.clip(meta['y'][take].astype(np.float64), -2, 2)
    scored = meta['scored'][take]
    fit, test = place % 2 == 0, place % 2 == 1
    mids = (values[1:] + values[:-1]) / 2
    H = torch.from_numpy(h.astype(np.float32))
    Y = torch.from_numpy(y.astype(np.float32))
    idx = torch.bucketize(Y.contiguous(), mids)
    fit_rows = torch.from_numpy(np.flatnonzero(fit))
    report = {}
    with torch.no_grad():
        _, base = Readout(heads, values, 0)(H[test])
    report['исходная голова'] = base.numpy()
    for label, hidden in (('линейная, переподбор', 0), (f'линейная + MLP {a.hidden}', a.hidden)):
        model = Readout(heads, values, hidden)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        for epoch in range(a.epochs):
            perm = fit_rows[torch.randperm(len(fit_rows))]
            for i in range(0, len(perm), 8192):
                b = perm[i:i + 8192]
                logits, pred = model(H[b])
                ce = sum(nn.functional.cross_entropy(l, idx[b, j]) for j, l in enumerate(logits)) / 2
                w = Y[b].abs()
                loss = ce + (w * (pred - Y[b]) ** 2).sum() / w.sum().clamp_min(1e-9)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            report[label] = model(H[test])[1].numpy()
    yt, st = y[test], scored[test]
    print(f'{name}: подбор {int(fit.sum())} строк, проверка {int(test.sum())} строк ({len(groups) // 2} посл.)')
    print('| голова | скоримые | вне маски |')
    for label, p in report.items():
        print(f'| {label} | {gwp(yt, p, st):.5f} | {gwp(yt, p, ~st):.5f} |')


if __name__ == '__main__':
    main()
