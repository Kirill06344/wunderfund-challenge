"""Recheck the current ensemble on saved valid predictions.

- leave-one-member-out on scored rows and on the off-mask sample of the dump (every 10th unscored row),
  per target and per instrument class (class from the labels: a diagnostic, not a causal gate);
- provenance: the C int8 candidate against the fp32 mean of the member dumps and against the same mean
  with one member swapped for another checkpoint of it (the labelled set must be the closest);
- the weakest slot (rGd) replaced by already trained full-train models, and the same models as a sixth.

Uses saved predictions only, with bounded per-sequence working memory.
Bootstrap intervals condition on these checkpoints, not new training seeds.

    .venv/bin/python tools/hypothesis_audit.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from review_audit import moments, scores

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {
    'D': 'wnn-reslstm3-d96-distmse-full__model',
    'B2': 'wnn-reslstm2-distmse-full__model',
    'G': 'wnn-resgru1-distmse-full',
    'M': 'wnn-mlp256-distmse-full',
    'W': 'wnn-reslstm1-h256-distmse-full',
}
# Other checkpoints of the same members: the C candidate must be closer to MEMBERS than to any of these.
ALTERNATIVES = {
    'D': ['wnn-reslstm3-d96-distmse-full__last', 'wnn-reslstm3-d96-distmse-full__avg',
          'wnn-reslstm3-d96-distmse-s2-full__model'],
    'B2': ['wnn-reslstm2-distmse-full', 'wnn-reslstm2-distmse-full__avg'],
    'G': ['wnn-resgru1-distmse-full__avg', 'wnn-resgru1-full'],
    'M': ['wnn-mlp256-distmse-full__avg', 'wnn-mlp256-full'],
    'W': ['wnn-reslstm1-h256-distmse-full__avg'],
}
SLOT = 'G'
SUBSTITUTES = {
    'D2': 'wnn-reslstm3-d96-distmse-s2-full__model',
    'D3swa': 'wnn-reslstm3-d96-distmse-s3-swa-full__swa',
    'D3last': 'wnn-reslstm3-d96-distmse-s3-swa-full__last',
    'R': 'wnn-reslstm1-distmse-full',
    'P': 'wnn-gru96-distmse-full',
    'dL': 'wnn-lstm96-distmse-full',
}
TICKS = np.array([0.1254, 0.2413, 0.4685, 0.6569])
PARTS = ('scored', 'offmask')


def per_target(s):
    """Weighted Pearson per target from the six moments; `scores` is its mean over targets."""
    w, sy, sp, syy, spp, syp = np.moveaxis(s, -1, 0)
    w = np.maximum(w, 1e-30)
    vy, vp = np.maximum(syy - sy * sy / w, 0), np.maximum(spp - sp * sp / w, 0)
    return (syp - sy * sp / w) / np.maximum(np.sqrt(vy * vp), 1e-30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/hypothesis_audit_2026_10_02')
    parser.add_argument('--bootstrap', type=int, default=4000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    source = ROOT / 'runs/preds'
    meta = np.load(source / 'meta.npz')
    seq, target, mask, steps = (meta[k] for k in ('seq', 'y', 'scored', 'step'))
    if np.any(np.diff(seq) < 0) or np.any(steps < 99):
        raise ValueError('metadata must contain ordered required rows')
    starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
    ends = np.r_[starts[1:], len(seq)]
    subs = {k: v for k, v in SUBSTITUTES.items() if (source / f'{v}.npy').exists()}
    alts = {k: [v for v in names if (source / f'{v}.npy').exists()] for k, names in ALTERNATIVES.items()}
    paths = {**MEMBERS, 'C8': 'dbgmw-c8', **{'sub_' + k: v for k, v in subs.items()},
             **{f'alt_{k}_{v}': v for k, names in alts.items() for v in names}}
    arrays = {k: np.load(source / f'{v}.npy', mmap_mode='r') for k, v in paths.items()}
    if any(a.shape != target.shape for a in arrays.values()):
        raise ValueError('prediction/metadata shapes differ')
    labels = [*MEMBERS, 'ensemble_fp32', 'C8', *['without_' + k for k in MEMBERS],
              *[f'swap_{SLOT}_{k}' for k in subs], *[f'six_{k}' for k in subs]]
    sums = np.empty((len(labels), len(starts), len(PARTS), 2, 6), np.float64)
    classes = np.empty(len(starts), np.int64)
    prov = {'labelled': 0.0, **{f'{k} -> {v}': 0.0 for k, names in alts.items() for v in names}}
    for i, (lo, hi) in enumerate(zip(starts, ends)):
        raw = target[lo:hi].astype(np.float64)
        nonzero = np.abs(raw)[np.abs(raw) > 1e-6]
        classes[i] = np.abs(TICKS - (nonzero.min() if len(nonzero) else 0)).argmin()
        y = np.clip(raw, -2, 2)
        p = {k: np.asarray(a[lo:hi], dtype=np.float64) for k, a in arrays.items()}
        total = sum(p[k] for k in MEMBERS)
        p['ensemble_fp32'] = total / len(MEMBERS)
        p.update({'without_' + k: (total - p[k]) / (len(MEMBERS) - 1) for k in MEMBERS})
        for k in subs:
            p[f'swap_{SLOT}_{k}'] = (total - p[SLOT] + p['sub_' + k]) / len(MEMBERS)
            p[f'six_{k}'] = (total + p['sub_' + k]) / (len(MEMBERS) + 1)
        prov['labelled'] += float(((p['C8'] - p['ensemble_fp32']) ** 2).sum())
        for k, names in alts.items():
            for v in names:
                swapped = (total - p[k] + p[f'alt_{k}_{v}']) / len(MEMBERS)
                prov[f'{k} -> {v}'] += float(((p['C8'] - swapped) ** 2).sum())
        rows = mask[lo:hi]
        for j, label in enumerate(labels):
            if not np.isfinite(p[label]).all():
                raise ValueError(f'nonfinite predictions: {label}')
            clipped = np.clip(p[label], -2, 2)
            sums[j, i, 0] = moments(y, clipped, rows)
            sums[j, i, 1] = moments(y, clipped, ~rows)
    n = len(starts)
    score = {part: {k: float(scores(sums[j, :, s].sum(0))) for j, k in enumerate(labels)}
             for s, part in enumerate(PARTS)}
    counts = np.random.default_rng(20261002).multinomial(n, np.full(n, 1 / n), size=args.bootstrap)
    boot = {part: {k: scores(np.einsum('bq,qtk->btk', counts, sums[j, :, s])) for j, k in enumerate(labels)}
            for s, part in enumerate(PARTS)}

    def compare(pairs, part):
        out = {}
        for base, variant in pairs:
            delta = boot[part][variant] - boot[part][base]
            out[f'{variant} minus {base}'] = {
                'delta': score[part][variant] - score[part][base],
                'ci95_sequences': np.quantile(delta, [0.025, 0.975]).tolist(),
            }
        return out

    loo = [('without_' + k, 'ensemble_fp32') for k in MEMBERS]
    slot = [('ensemble_fp32', f'swap_{SLOT}_{k}') for k in subs] + [('ensemble_fp32', f'six_{k}') for k in subs]
    by_class, by_target = {}, {}
    for k in MEMBERS:
        five, four = sums[labels.index('ensemble_fp32'), :, 0], sums[labels.index('without_' + k), :, 0]
        by_target[k] = (per_target(five.sum(0)) - per_target(four.sum(0))).tolist()
        by_class[k] = {f'u={TICKS[c]}': float(scores(five[classes == c].sum(0)) - scores(four[classes == c].sum(0)))
                       for c in range(len(TICKS))}
    rows_total = len(target)
    provenance = {k: float(np.sqrt(v / (rows_total * 2))) for k, v in prov.items()}
    nearest = min(provenance, key=provenance.get)

    from src.config import load_config, train_argv
    from src.train import build_parser
    configs = {}
    for name in ('mlp256-distmse-vol-swa', 'reslstm1-h256-distmse-diff-swa', 'reslstm3-d96-distmse'):
        cfg = load_config(ROOT / f'configs/full/{name}.yaml')
        resolved = build_parser().parse_args(train_argv(build_parser(), cfg['train']))
        configs[name] = {k: getattr(resolved, k) for k in
                         ('seed', 'swa_start', 'diff_input', 'vol_scales', 'holdout', 'epochs')}
    report = {'domain': 'all scored required rows in saved valid predictions; off-mask = every 10th unscored row',
              'sequences': n, 'scored_rows': int(mask.sum()), 'offmask_sample_rows': int((~mask).sum()),
              'class_sequences': np.bincount(classes, minlength=len(TICKS)).tolist(),
              'bootstrap': args.bootstrap, 'bootstrap_seed': 20261002, 'prediction_files': paths,
              'scores': score['scored'], 'scores_offmask': score['offmask'],
              'comparisons': compare([('D', 'ensemble_fp32'), ('ensemble_fp32', 'C8'), *loo], 'scored'),
              'comparisons_offmask': compare(loo, 'offmask'),
              'loo_scored_by_target_t0_t1': by_target, 'loo_scored_by_class': by_class,
              'slot_substitutions_scored': compare(slot, 'scored'),
              'slot_substitutions_offmask': compare(slot, 'offmask'),
              'provenance_rms_c8_minus_mean': provenance, 'provenance_nearest': nearest,
              'resolved_configs_without_cli_overrides': configs,
              'limitation': 'No checkpoint hash sidecars; provenance is the nearest-set check above.'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez(args.out / 'moments.npz', labels=np.array(labels), parts=np.array(PARTS), seq=seq[starts],
             classes=classes, moments=sums)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
