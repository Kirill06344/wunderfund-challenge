"""Нелинейная голова на замороженном стволе: даёт ли MLP-голова больше линейной на тех же данных.

    .venv/bin/python tools/head_probe.py D=wnn-reslstm3-d96-distmse-full:model --every 1 --save-h   # выход ствола
    .venv/bin/python tools/readout_fit.py D=wnn-reslstm3-d96-distmse-full:model --every 1

Строки — выгрузка valid (`dump_preds.selection`), выход ствола — из `head_probe.py --save-h`. Посл. по порядку:
нечётные места — проверка, чётные — подбор и остановка поровну. С одного старта (исходная голова) учатся две головы
тем же лоссом, что в обучении (CE по корзинам + wMSE на декодированный прогноз), на одних и тех же батчах: линейная
и линейная + MLP с нулевым выходом на старте. Нескоримые строки в выгрузке — каждая 10-я, поэтому в обоих лоссах
их вес 10. Эпоха каждой головы — лучшая по остановке. Печатает лосс подбора по эпохам и Δ на проверке с 95% по
посл. Обе головы видят период valid, поэтому разница MLP − линейная — цена нелинейности, а линейная − исходная —
подгонка под период.
"""
from __future__ import annotations

import argparse
import copy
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


def boot_delta(y, scored, seq_of_row, base, var, n, seed=20261002):
    """Δ GWP var − base и 95% по посл. (парный bootstrap по моментам посл., как `half_eval.py --boot`)."""
    _, q = np.unique(seq_of_row, return_inverse=True)
    nq = q.max() + 1
    counts = np.random.default_rng(seed).multinomial(nq, np.full(nq, 1 / nq), size=n)

    def moments(pr, sel):
        p = np.clip(pr, -2, 2)
        w = np.abs(y) * sel[:, None]
        return np.stack([np.stack([np.bincount(q, c[:, t], nq) for c in (w, w * y, w * p, w * y * y, w * p * p,
                                                                          w * y * p)], -1) for t in range(2)], 1)

    def score(m):
        w, sy, sp, syy, spp, syp = np.moveaxis(m, -1, 0)
        return ((syp - sy * sp / w) / np.sqrt((syy - sy * sy / w) * (spp - sp * sp / w))).mean(-1)

    out = []
    for sel in (scored, ~scored):
        mb, mv = moments(base, sel), moments(var, sel)
        d = score(np.einsum('bq,qtk->btk', counts, mv)) - score(np.einsum('bq,qtk->btk', counts, mb))
        lo, hi = np.quantile(d, [0.025, 0.975])
        out.append(f'{score(mv.sum(0)) - score(mb.sum(0)):+.5f} [{lo:+.5f}; {hi:+.5f}]')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('member', help='ИМЯ=слаг[:чекпойнт], как у head_probe.py')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--boot', type=int, default=1000)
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
    # Посл.: нечётные места — проверка, чётные — подбор (place % 4 == 0) и остановка (place % 4 == 2).
    fit, stop, test = place % 4 == 0, place % 4 == 2, place % 2 == 1
    mids = (values[1:] + values[:-1]) / 2
    H = torch.from_numpy(h.astype(np.float32))
    Y = torch.from_numpy(y.astype(np.float32))
    idx = torch.bucketize(Y.contiguous(), mids)
    # Выгрузка — все скоримые и каждая 10-я нескоримая: вес 10 возвращает строкам долю, как в полном valid.
    R = torch.from_numpy(np.where(scored, 1.0, 10.0).astype(np.float32))
    fit_rows = torch.from_numpy(np.flatnonzero(fit))
    gen = torch.Generator().manual_seed(0)
    perms = [fit_rows[torch.randperm(len(fit_rows), generator=gen)] for _ in range(a.epochs)]   # общие для голов

    def predict(model, rows):
        with torch.no_grad():
            return np.concatenate([model(H[rows[i:i + 65536]])[1].numpy() for i in range(0, len(rows), 65536)])

    test_rows = np.flatnonzero(test)
    stop_rows = np.flatnonzero(stop)
    report = {'исходная голова': predict(Readout(heads, values, 0), test_rows)}
    print(f'{name}: подбор {int(fit.sum())} строк, остановка {int(stop.sum())}, проверка {len(test_rows)} строк '
          f'({int(np.unique(place[test]).size)} посл.); вес нескоримых 10, lr {a.lr}', flush=True)
    for label, hidden in (('линейная', 0), (f'линейная + MLP {a.hidden}', a.hidden)):
        model = Readout(heads, values, hidden)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        best = (gwp(y[stop], predict(model, stop_rows), scored[stop]), 0, copy.deepcopy(model.state_dict()))
        print(f'{label}: эпоха 0, остановка {best[0]:.5f}', flush=True)
        for epoch, perm in enumerate(perms, 1):
            total = norm = 0.0
            for i in range(0, len(perm), 8192):
                b = perm[i:i + 8192]
                r = R[b]
                logits, pred = model(H[b])
                ce = sum((nn.functional.cross_entropy(l, idx[b, j], reduction='none') * r).sum() / r.sum()
                         for j, l in enumerate(logits)) / 2
                w = Y[b].abs() * r[:, None]
                loss = ce + (w * (pred - Y[b]) ** 2).sum() / w.sum().clamp_min(1e-9)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(b)
                norm += len(b)
            s = gwp(y[stop], predict(model, stop_rows), scored[stop])
            print(f'{label}: эпоха {epoch}, лосс подбора {total / norm:.5f}, остановка {s:.5f}', flush=True)
            if s > best[0]:
                best = (s, epoch, copy.deepcopy(model.state_dict()))
        model.load_state_dict(best[2])
        print(f'{label}: берём эпоху {best[1]}', flush=True)
        report[label] = predict(model, test_rows)
    yt, st, qt = y[test], scored[test], place[test]
    print('| голова | скоримые | вне маски |')
    for label, p in report.items():
        print(f'| {label} | {gwp(yt, p, st):.5f} | {gwp(yt, p, ~st):.5f} |')
    labels = list(report)
    for base, var in ((labels[0], labels[1]), (labels[1], labels[2])):
        d = boot_delta(yt, st, qt, report[base], report[var], a.boot)
        print(f'Δ {var} − {base}, 95% по посл.: скоримые {d[0]}, вне маски {d[1]}')


if __name__ == '__main__':
    main()
