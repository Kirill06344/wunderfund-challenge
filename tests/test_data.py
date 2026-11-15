"""Данные: перевеска последовательностей, статистики эмбеддингов, склейка memmap'ов."""
import numpy as np

from src.data import (A6_INDEX, ConcatRows, embedding_stats, sequence_energy,
                           sequence_weights)


def features(n=12, t=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, t, 112)).astype(np.float32)
    x[:, :, A6_INDEX] *= np.linspace(0.5, 3, n)[:, None]
    return x


def test_sequence_weights_rank_and_geometric_mean():
    weight, volatility = sequence_weights(features())
    assert np.all(np.diff(weight[np.argsort(volatility)]) > 0)
    np.testing.assert_allclose([weight.min(), weight.max()], [0.4, 2.5])
    np.testing.assert_allclose(np.exp(np.log(weight).mean()), 1.0, atol=1e-9)


def test_energy_ignores_warmup_and_clips():
    y = np.zeros((2, 300, 2), np.float32)
    y[0, :99] = 100.0  # warm-up не считается
    y[1, 99:] = 10.0   # клип в ±2 → |y|^3 = 8
    energy = sequence_energy(y)
    np.testing.assert_allclose(energy, [1e-6, 8.0])


def test_ple_bins_are_quantiles():
    lo, inv, rows = embedding_stats(features(), 'ple', 4, stride=1)
    assert lo.shape == inv.shape == (4, 112) and rows > 0
    assert np.all(np.diff(lo, axis=0) >= 0) and np.all(inv > 0)


def test_concat_rows_matches_numpy():
    a, b = features(3, 50, 1), features(2, 50, 2)
    joined = ConcatRows([a, b])
    full = np.concatenate([a, b])
    assert len(joined) == 5
    np.testing.assert_array_equal(np.asarray(joined[[0, 3, 4]]), full[[0, 3, 4]])
    np.testing.assert_array_equal(np.asarray(joined[1:4]), full[1:4])


def test_concat_rows_subset_of_added_sequences():
    # --add-data-seqs: выборка посл. добавленного набора лениво, вложенно в склейку с train
    a, b = features(3, 50, 1), features(6, 50, 2)
    keep = np.array([0, 2, 5])
    joined = ConcatRows([a, ConcatRows([b[i:i + 1] for i in keep])])
    full = np.concatenate([a, b[keep]])
    assert joined.shape == full.shape
    np.testing.assert_array_equal(np.asarray(joined[[1, 3, 5]]), full[[1, 3, 5]])
    np.testing.assert_array_equal(np.asarray(joined[2:6]), full[2:6])
    np.testing.assert_array_equal(joined[4, 10:20], full[4, 10:20])


def test_valid_folds_cover_valid_once():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'src' / 'seqsplits'
    halves = [np.load(root / f'valid_half{k}.npy') for k in range(2)]
    joined = np.concatenate(halves)
    assert len(joined) == 1873 and len(np.unique(joined)) == 1873
    assert all(np.all(np.diff(h) > 0) for h in halves)
