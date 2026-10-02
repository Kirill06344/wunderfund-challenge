"""Recheck saved 02.10 head probes without training or regenerating predictions.

    .venv/bin/python tools/review_followup_audit.py

Intervals resample complete validation sequences, conditional on trained models.
The saved probes contain every second sequence and a sample of unscored rows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from review_audit import moments, scores


def main():
    meta = np.load(ROOT / 'runs/preds/meta.npz')
    seq = meta['seq']
    starts = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
    ends = np.r_[starts[1:], len(seq)]
    groups = np.arange(0, len(starts), 2)
    take = np.concatenate([np.arange(starts[g], ends[g]) for g in groups])
    lengths = ends[groups] - starts[groups]
    edges = np.r_[0, lengths.cumsum()]
    y = np.clip(meta['y'][take].astype(np.float64), -2, 2)
    scored = meta['scored'][take]
    counts = np.random.default_rng(20261002).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=4000)

    def sequence_sums(p, mask):
        return np.stack([moments(y[lo:hi], np.clip(p[lo:hi], -2, 2), mask[lo:hi])
                         for lo, hi in zip(edges[:-1], edges[1:])])

    def compare(base, variant):
        result = {}
        for name, mask in [('scored', scored), ('unscored_sample', ~scored)]:
            b, v = sequence_sums(base, mask), sequence_sums(variant, mask)
            delta = scores(np.einsum('bq,qtk->btk', counts, v)) - scores(
                np.einsum('bq,qtk->btk', counts, b))
            result[name] = {'base': float(scores(b.sum(0))),
                            'variant': float(scores(v.sum(0))),
                            'delta': float(scores(v.sum(0)) - scores(b.sum(0))),
                            'ci95': np.quantile(delta, [.025, .975]).tolist()}
        return result

    members = [
        ('D', 'wnn-reslstm3-d96-distmse-full__model'),
        ('B2', 'wnn-reslstm2-distmse-full__model'),
        ('G', 'wnn-resgru1-distmse-full__model_last'),
        ('M', 'wnn-mlp256-distmse-full__model_last'),
        ('W', 'wnn-reslstm1-h256-distmse-full__model_last'),
    ]
    report = {'sequences': len(groups), 'bootstrap': 4000, 'members': {}}
    total = np.zeros((len(take), 2, 4), dtype=np.float64)
    sum_pred = np.zeros((len(take), 2), dtype=np.float64)
    sum_masked_pred = np.zeros_like(sum_pred)
    ratios = []
    for name, stem in members:
        with np.load(ROOT / 'runs/probe' / f'{name}-{stem}-e2.npz') as cache:
            m = cache['m']
        assert m.shape == total.shape and np.isfinite(m).all()
        p, pm = m[..., 0] / m[..., 1], m[..., 2] / m[..., 3]
        retained = m[..., 3] / m[..., 1]
        report['members'][name] = compare(p, pm)
        report['members'][name]['removed_abs_weight_mass_scored'] = {
            'mean': float((1 - retained[scored]).mean()),
            'q50_q90_q99': np.quantile(1 - retained[scored], [.5, .9, .99]).tolist()}
        total += m
        sum_pred += p
        sum_masked_pred += pm
        ratios.append(m[..., 1].copy())
        del m, p, pm, retained
    mean = sum_pred / len(members)
    mix = total[..., 0] / total[..., 1]
    report['mixture'] = compare(mean, mix)
    report['ensemble_support'] = compare(mean, sum_masked_pred / len(members))
    abs_means = np.stack(ratios)
    spread = abs_means.std(0) / abs_means.mean(0)
    report['between_members_abs_mean_cv_scored'] = {
        'mean': float(spread[scored].mean()),
        'q50_q90_q99': np.quantile(spread[scored], [.5, .9, .99]).tolist()}
    fit = np.concatenate([np.full(n, i % 2 == 0) for i, n in enumerate(lengths)])
    n_scored, n_unscored = int(scored[fit].sum()), int((~scored & fit).sum())
    report['readout_fit_selection'] = {
        'scored_rows': n_scored, 'sampled_unscored_rows': n_unscored,
        'scored_share_in_fit': n_scored / (n_scored + n_unscored),
        'estimated_scored_share_before_sampling': n_scored / (n_scored + 10 * n_unscored),
        'scored_vs_unscored_relative_sampling_factor': 10,
    }
    a = json.loads((ROOT / 'data/subset_2000/manifest.json').read_text())
    b = json.loads((ROOT / 'data/subset_2000b_f32/manifest.json').read_text())
    report['f32_manifest_same_sequences_and_order'] = all(
        a[k] == b[k] for k in ('row_groups', 'seq_ix', 'feature_columns', 'target_columns'))
    full_y = np.clip(meta['y'].astype(np.float64), -2, 2)
    full_mask = meta['scored']
    full_sums = []
    for stem in ('dbgmw-c8', 'dbgmw-c8-f16in'):
        p = np.load(ROOT / 'runs/preds' / f'{stem}.npy', mmap_mode='r')
        full_sums.append(np.stack([
            moments(full_y[lo:hi], np.clip(p[lo:hi].astype(np.float64), -2, 2), full_mask[lo:hi])
            for lo, hi in zip(starts, ends)]))
    full_counts = np.random.default_rng(20261002).multinomial(
        len(starts), np.full(len(starts), 1 / len(starts)), size=4000)
    delta = scores(np.einsum('bq,qtk->btk', full_counts, full_sums[1])) - scores(
        np.einsum('bq,qtk->btk', full_counts, full_sums[0]))
    report['f16_inference'] = {
        'delta': float(scores(full_sums[1].sum(0)) - scores(full_sums[0].sum(0))),
        'ci95': np.quantile(delta, [.025, .975]).tolist()}
    base_path = ROOT / 'runs/preds/wnn-res-2000-b1-l96-distmse.npy'
    f32_path = ROOT / 'runs/preds/wnn-res-2000-b1-l96-distmse-f32.npy'
    if f32_path.exists():
        sums = []
        for path in (base_path, f32_path):
            p = np.load(path, mmap_mode='r')
            sums.append(np.stack([
                moments(full_y[lo:hi], np.clip(p[lo:hi].astype(np.float64), -2, 2), full_mask[lo:hi])
                for lo, hi in zip(starts, ends)]))
        delta = scores(np.einsum('bq,qtk->btk', full_counts, sums[1])) - scores(
            np.einsum('bq,qtk->btk', full_counts, sums[0]))
        report['f32_training_scored'] = {
            'base': float(scores(sums[0].sum(0))), 'variant': float(scores(sums[1].sum(0))),
            'delta': float(scores(sums[1].sum(0)) - scores(sums[0].sum(0))),
            'ci95': np.quantile(delta, [.025, .975]).tolist()}
    xf16 = np.load(ROOT / 'data/subset_2000/features.npy', mmap_mode='r')
    xf32 = np.load(ROOT / 'data/subset_2000b_f32/features.npy', mmap_mode='r')
    yf16 = np.load(ROOT / 'data/subset_2000/targets.npy', mmap_mode='r')
    yf32 = np.load(ROOT / 'data/subset_2000b_f32/targets.npy', mmap_mode='r')
    slots = [0, 99, 100, 1000, 1999]
    report['f32_data_spot_check'] = {
        'slots': slots,
        'f32_rounds_exactly_to_f16': all(np.array_equal(xf32[i].astype(np.float16), xf16[i]) for i in slots),
        'targets_bitwise_identical': all(np.array_equal(yf16[i], yf32[i]) for i in slots)}
    out = ROOT / 'runs/review_2026_10_02'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'head_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
