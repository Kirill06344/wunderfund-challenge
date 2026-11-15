"""Рычаги рецепта напарника: вес глубины полосы, повтор valid, маска train + valid, wd на матрицы, член Пирсона.

Выключенный ключ не меняет обучение: при нулевой силе рычага веса совпадают с контролем побитово.
Мини-обучение на локальной `data/subset_20` (в git её нет — без неё тест пропускается)."""
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT
from src.data import epoch_order, stretch_factor
from src.losses import weighted_pearson_loss

DATA = ROOT / 'data' / 'subset_20'
COMMON = ['--data', str(DATA), '--epochs', '1', '--batch', '4', '--chunk', '512', '--seed', '1', '--holdout', '2',
          '--sequences', '6', '--steps-per-sequence', '1200', '--dist', '--dist-mse', '1', '--seq-weight',
          '--arch', 'res-lstm', '--layers', '1', '--hidden', '8', '--d-model', '8', '--ffn', '16', '--lr', '2e-3']


def test_stretch_factor_counts_rows_since_price_change():
    x = np.zeros((1, 8, 112), np.float32)
    x[0, 3:, 5] = 1.0          # изменение цены i0 на строке 3
    x[0, 6:, 40] = 2.0         # объём i0 — не событие полосы
    x[0, 7:, 0] = 1.0          # снова цена — строка 7
    got = stretch_factor(x, width=2.0, power=1.0)[0]
    pos = np.array([0, 1, 2, 0, 1, 2, 3, 0])
    np.testing.assert_allclose(got, 1.0 / (1.0 + pos / 2.0), rtol=1e-6)
    assert np.all(stretch_factor(x, 50.0, 0.0) == 1.0)


def test_epoch_order_repeat_keeps_length_and_oversamples_added():
    plain = epoch_order(np.random.default_rng(3), 10, None, 3)
    np.testing.assert_array_equal(plain, np.random.default_rng(3).permutation(10))
    np.testing.assert_array_equal(epoch_order(np.random.default_rng(3), 10, 6, 1), plain)
    counts = np.zeros(1000)
    rng = np.random.default_rng(0)
    for _ in range(200):
        order = epoch_order(rng, 1000, 900, 3)
        assert len(order) == 1000 and order.max() < 1000
        np.add.at(counts, order, 1)
    # 900 основных + 3·100 добавленных = 1200 элементов, берём 1000: ожидание 200·1000/1200 и втрое больше
    assert abs(counts[:900].mean() - 200 / 1.2) < 3 and abs(counts[900:].mean() - 600 / 1.2) < 8


def test_weighted_pearson_loss_matches_numpy():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(3, 50, 2)).astype(np.float32)
    p = (0.5 * y + rng.normal(size=y.shape)).astype(np.float32)
    w = (np.abs(y) * rng.uniform(0.1, 1, size=y.shape)).astype(np.float32)
    rho = []
    for k in range(2):
        yy, pp, ww = y[..., k].ravel(), p[..., k].ravel(), w[..., k].ravel()
        my, mp = np.average(yy, weights=ww), np.average(pp, weights=ww)
        rho.append(np.average((yy - my) * (pp - mp), weights=ww)
                   / np.sqrt(np.average((yy - my) ** 2, weights=ww) * np.average((pp - mp) ** 2, weights=ww)))
    got = weighted_pearson_loss(torch.from_numpy(p), torch.from_numpy(y), torch.from_numpy(w))
    assert abs(float(got) - (1 - np.mean(rho))) < 1e-5
    scaled = weighted_pearson_loss(torch.from_numpy(3 * p + 1), torch.from_numpy(y), torch.from_numpy(w))
    assert abs(float(scaled) - float(got)) < 1e-5


def run(out, extra, common=COMMON):
    done = subprocess.run([sys.executable, '-m', 'src.train', *common, '--out', str(out), *extra], cwd=ROOT,
                          capture_output=True, text=True, env={'OMP_NUM_THREADS': '2', 'PATH': ''})
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    return torch.load(out / 'model_last.pt', weights_only=True)


@pytest.mark.skipif(not DATA.exists(), reason='нет data/subset_20')
def test_zero_strength_levers_are_identity(tmp_path):
    base = run(tmp_path / 'base', [])
    got = run(tmp_path / 'zero', ['--stretch-w', '50', '--stretch-pow', '0'])
    assert all(torch.equal(base[k], got[k]) for k in base)
    nowd = run(tmp_path / 'nowd', ['--weight-decay', '0'])
    groups = run(tmp_path / 'groups', ['--weight-decay', '0', '--wd-matrices-only'])
    assert all(torch.equal(nowd[k], groups[k]) for k in nowd)


@pytest.mark.skipif(not DATA.exists(), reason='нет data/subset_20')
def test_all_levers_with_added_valid_mask_train(tmp_path):
    # --add-data не совмещается с --steps-per-sequence: полные 20 000 строк, добавленный набор — 2 посл.
    features = np.load(DATA / 'features.npy', mmap_mode='r')
    added = tmp_path / 'added'
    added.mkdir()
    np.save(added / 'features.npy', np.asarray(features[6:8]))
    np.save(added / 'targets.npy', np.asarray(np.load(DATA / 'targets.npy', mmap_mode='r')[6:8]))
    (tmp_path / 'p').mkdir()
    np.save(tmp_path / 'p' / 'mask_p.npy', np.full(features.shape[:2], 0.1, np.float16))
    (tmp_path / 'scored').mkdir()
    np.save(tmp_path / 'scored' / 'mask.npy', np.random.default_rng(0).random((2, features.shape[1])) < 0.1)
    common = [a for a in COMMON if a not in ('--steps-per-sequence', '1200')]
    got = run(tmp_path / 'all', ['--add-data', str(added), '--add-data-repeat', '3',
                                 '--loss-mask', str(tmp_path / 'p'), '--add-data-mask', str(tmp_path / 'scored'),
                                 '--mask-floor', '0.05', '--mask-apply', 'both', '--stretch-w', '50',
                                 '--stretch-pow', '2', '--pearson-weight', '1', '--wmse-eps', '0.05',
                                 '--weight-decay', '0.1', '--wd-matrices-only'], common)
    assert all(torch.isfinite(v).all() for v in got.values() if v.dtype.is_floating_point)
