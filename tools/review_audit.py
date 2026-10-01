"""Reproduce the 2026-10-01 review using saved predictions and source data.

No training, network access, or changes to existing runs. Memory is bounded by
the prediction metadata and a sequence at a time. Bootstrap units are complete
sequences; the intervals do not include training-seed or period uncertainty.

    .venv/bin/python tools/review_audit.py --out runs/review_2026_10_01
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import weighted_pearson


def moments(y, p, inclusion):
    w = np.abs(y) * inclusion[:, None]
    return np.stack([w.sum(0), (w*y).sum(0), (w*p).sum(0),
                     (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)], -1)


def scores(s):
    w, sy, sp, syy, spp, syp = np.moveaxis(s, -1, 0)
    w = np.maximum(w, 1e-30)
    vy, vp = np.maximum(syy-sy*sy/w, 0), np.maximum(spp-sp*sp/w, 0)
    return np.mean((syp-sy*sp/w) / np.maximum(np.sqrt(vy*vp), 1e-30), -1)


def raw_structure(out, sequence_ids, classes, per_class):
    """Diagnostic sample from original float32 parquet, never model inputs."""
    import pyarrow.parquet as pq
    from utils import FEATURE_COLUMNS
    pf = pq.ParquetFile(ROOT/'datasets/valid.parquet')
    rng = np.random.default_rng(20261001)
    counts = np.zeros((4, 7), np.int64)
    selected = []
    for c in range(4):
        ids = rng.choice(sequence_ids[classes == c], per_class, replace=False)
        selected.append(ids.tolist())
        for g in ids:
            table = pf.read_row_group(int(g), columns=FEATURE_COLUMNS+['t0', 't1'], use_threads=False)
            x = np.column_stack([table[k].to_numpy() for k in FEATURE_COLUMNS])
            y = np.column_stack([table[k].to_numpy() for k in ['t0', 't1']])
            x16 = x.astype(np.float16).astype(np.float32)
            event = (np.diff(x[:, :22], axis=0) != 0).any(1)
            event16 = (np.diff(x16[:, :22], axis=0) != 0).any(1)
            dy = (np.diff(y, axis=0) != 0).any(1)
            dx = np.diff(x, axis=0) != 0
            dx16 = np.diff(x16, axis=0) != 0
            counts[c] += [len(event), event.sum(), dy.sum(), (dy & ~event).sum(),
                          (event & ~event16).sum(), dx.sum(), (dx & ~dx16).sum()]
    report = {'rows_per_class': per_class*20000, 'seed': 20261001,
              'columns': ['transitions', 'i0_price_changes', 'target_changes',
                          'target_changes_without_i0_price_change', 'i0_price_changes_lost_to_f16',
                          'feature_element_changes', 'feature_element_changes_lost_to_f16'],
              'counts': counts.tolist(), 'row_groups_by_class': selected}
    (out/'structure.json').write_text(json.dumps(report, indent=2)+'\n')


def train_pair_structure(out):
    source = ROOT/'data/subset_10607/targets.npy'
    targets = np.load(source, mmap_mode='r')
    ticks = np.array([.1254, .2413, .4685, .6569])
    counts = np.zeros((4, 8), np.int64)
    for i in range(len(targets)):
        raw = np.asarray(targets[i, 99:])
        absolute = np.abs(raw)
        u = absolute[absolute > 1e-6].min()
        c = int(np.argmin(np.abs(ticks-u)))
        k = np.rint(raw/u).astype(np.int32)
        pos0, pos1 = k[:, 0] > 0, k[:, 1] > 0
        counts[c] += [1, len(k), (pos0 & pos1).sum(), (k.sum(1) > 0).sum(),
                      pos0.sum(), (k[pos0, 1] == -3).sum(),
                      pos1.sum(), (k[pos1, 0] == -3).sum()]
    report = {'source': str(source.relative_to(ROOT)), 'includes_training_holdout': True,
              'domain': 'all required, mask unavailable',
              'columns': ['sequences', 'rows', 'both_positive', 'sum_positive',
                          't0_positive', 't1_minus_three_given_t0_positive_count',
                          't1_positive', 't0_minus_three_given_t1_positive_count'],
              'counts': counts.tolist()}
    (out/'train_structure.json').write_text(json.dumps(report, indent=2)+'\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'runs/review_2026_10_01')
    ap.add_argument('--bootstrap', type=int, default=4000)
    ap.add_argument('--raw-sequences-per-class', type=int, default=32,
                    help='0 skips the original-parquet structural diagnostic')
    ap.add_argument('--check-train-pairs', action='store_true',
                    help='also scan all original training targets after warm-up')
    args = ap.parse_args()
    source = ROOT/'runs/preds'
    meta = np.load(source/'meta.npz')
    raw, seq, mask = meta['y'], meta['seq'], meta['scored']
    assert np.all(np.diff(seq) >= 0)
    assert np.all(meta['step'] >= 99)
    starts = np.r_[0, np.flatnonzero(np.diff(seq))+1]
    ends = np.r_[starts[1:], len(seq)]
    labels = ['D1', 'D2', 'D3last', 'D3swa', 'B2', 'ensemble_fp32',
              'ensemble_D3swa', 'ensemble_int8']
    names = {
        'D1': 'wnn-reslstm3-d96-distmse-full__model',
        'D2': 'wnn-reslstm3-d96-distmse-s2-full__model',
        'D3last': 'wnn-reslstm3-d96-distmse-s3-swa-full__last',
        'D3swa': 'wnn-reslstm3-d96-distmse-s3-swa-full__swa',
        'B2': 'wnn-reslstm2-distmse-full__model',
        'G': 'wnn-resgru1-distmse-full',
        'M': 'wnn-mlp256-distmse-full',
        'W': 'wnn-reslstm1-h256-distmse-full',
        'ensemble_int8': 'dbgmw-c8',
    }
    arrays = {k: np.load(source/(v+'.npy'), mmap_mode='r') for k, v in names.items()}
    assert all(a.shape == raw.shape for a in arrays.values())
    n = len(starts)
    sums = np.zeros((n, len(labels), 2, 6), np.float64)
    domains = np.zeros((3, 2, 6), np.float64)
    classes = np.empty(n, np.int32)
    tick_refs = np.array([.1254, .2413, .4685, .6569])
    # Class summaries: rows, sum>0, both>0, clipping, W0, W1,
    # positive-sum W0, positive-sum W1.
    diagnostic = np.zeros((4, 8), np.float64)
    positive_pairs = np.zeros((4, 2, 2), np.int64)
    pair_counts = [Counter() for _ in range(4)]
    first_checked = False
    for q, (lo, hi) in enumerate(zip(starts, ends)):
        r = raw[lo:hi].astype(np.float64)
        y = np.clip(r, -2, 2)
        scored = mask[lo:hi]
        u = np.abs(r)[np.abs(r) > 1e-6].min()
        c = int(np.argmin(np.abs(tick_refs-u)))
        classes[q] = c
        ticks = np.rint(r[scored]/u).astype(np.int32)
        pairs, counts = np.unique(ticks, axis=0, return_counts=True)
        pair_counts[c].update({tuple(pair): int(count) for pair, count in zip(pairs, counts)})
        for side in range(2):
            positive = ticks[:, side] > 0
            positive_pairs[c, side] += [positive.sum(),
                                        (ticks[positive, 1-side] == -3).sum()]
        pos = (r.sum(1) > u/2) & scored
        both = (r > u/2).all(1) & scored
        clip = (np.abs(r) > 2).any(1) & scored
        diagnostic[c] += np.r_[scored.sum(), pos.sum(), both.sum(), clip.sum(),
                                np.abs(y[scored]).sum(0), np.abs(y[pos]).sum(0)]
        pred = {k: np.asarray(a[lo:hi], dtype=np.float64) for k, a in arrays.items()}
        other = pred['B2'] + pred['G'] + pred['M'] + pred['W']
        pred['ensemble_fp32'] = (pred['D1']+other)/5
        pred['ensemble_D3swa'] = (pred['D3swa']+other)/5
        for j, k in enumerate(labels):
            p = np.clip(pred[k], -2, 2)
            assert np.isfinite(p).all()
            sums[q, j] = moments(y, p, scored)
        p = np.clip(pred['ensemble_int8'], -2, 2)
        # Every 10th unscored row is retained. This is an estimate, not an exact
        # all-required score: restore the sequence's actual unscored row count.
        inverse = np.ones(hi-lo)
        inverse[~scored] = (19901-int(scored.sum())) / int((~scored).sum())
        domains[0] += moments(y, p, np.ones(hi-lo))
        domains[1] += moments(y, p, inverse)
        domains[2] += moments(y, p, ~scored)
        if scored.any() and not first_checked:
            ref = np.mean([weighted_pearson(r[scored, k], p[scored, k]) for k in range(2)])
            assert abs(scores(moments(y, p, scored))-ref) < 1e-12
            first_checked = True

    point = scores(sums.sum(0))
    rng = np.random.default_rng(20261001)
    boots = []
    for offset in range(0, args.bootstrap, 128):
        size = min(128, args.bootstrap-offset)
        counts = rng.multinomial(n, np.full(n, 1/n), size=size)
        total = (counts @ sums.reshape(n, -1)).reshape(size, len(labels), 2, 6)
        boots.append(scores(total))
    boot = np.concatenate(boots)
    pairs = [('D1', 'D2'), ('D1', 'B2'), ('D3swa', 'D3last'),
             ('ensemble_D3swa', 'ensemble_fp32'), ('ensemble_int8', 'ensemble_fp32')]
    differences = []
    for a, b in pairs:
        i, j = labels.index(a), labels.index(b)
        delta = boot[:, i]-boot[:, j]
        differences.append({'variant': a, 'control': b, 'delta': float(point[i]-point[j]),
                            'ci95_sequence_only': np.quantile(delta, [.025, .975]).tolist()})
    per_class = []
    for c in range(4):
        d = diagnostic[c]
        total = sums[classes == c].sum(0)
        per_class.append({'tick': float(tick_refs[c]), 'sequences': int((classes == c).sum()),
                          'scored_rows': int(d[0]), 'positive_raw_sum_fraction': float(d[1]/d[0]),
                          'both_positive_fraction': float(d[2]/d[0]),
                          'any_target_clipped_fraction': float(d[3]/d[0]),
                          'positive_sum_weight_share_by_target': (d[6:8]/d[4:6]).tolist(),
                          'opposite_minus_three_given_positive_by_target':
                              (positive_pairs[c, :, 1]/positive_pairs[c, :, 0]).tolist(),
                          'top_raw_tick_pairs': [{'pair': [int(v) for v in pair], 'rows': count}
                                                for pair, count in pair_counts[c].most_common(12)],
                          'scores': dict(zip(labels, scores(total).tolist()))})
    # Effective number of independent sequences by raw metric weight. This is
    # a concentration diagnostic, not a claim about the true sampling ESS.
    seq_weight = sums[:, labels.index('ensemble_int8'), :, 0]
    ess = (seq_weight.sum(0)**2 / (seq_weight**2).sum(0)).tolist()
    result = {'bootstrap_seed': 20261001, 'bootstrap_replicates': args.bootstrap,
              'bootstrap_unit': 'whole sequence; conditional on fitted predictions',
              'sequences': n, 'dump_rows': len(seq), 'scored_rows': int(mask.sum()),
              'scored_fraction_in_dump': float(mask.mean()),
              'scored_fraction_in_required': float(mask.sum()/(n*19901)),
              'scores': dict(zip(labels, point.tolist())),
              'dump_mixed_score': float(scores(domains[0])),
              'estimated_all_required_score': float(scores(domains[1])),
              'sampled_unscored_score': float(scores(domains[2])),
              'weight_concentration_effective_sequences_by_target': ess,
              'paired_differences': differences, 'classes': per_class}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez(args.out/'sequence_moments.npz', sums=sums, classes=classes,
             labels=np.asarray(labels), seq=seq[starts])
    if args.raw_sequences_per_class:
        raw_structure(args.out, seq[starts], classes, args.raw_sequences_per_class)
    if args.check_train_pairs:
        train_pair_structure(args.out)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
