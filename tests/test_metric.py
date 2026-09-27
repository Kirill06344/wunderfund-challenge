"""Наша метрика обязана совпадать с вендорской utils.weighted_pearson."""
import numpy as np

import utils
from training.losses import global_weighted_pearson


def test_matches_vendor_metric_per_target():
    rng = np.random.default_rng(0)
    y = np.clip(rng.standard_t(3, size=(5000, 2)), -4, 4).astype(np.float32)
    y[rng.random(y.shape) < 0.2] = 0.0
    p = (0.6 * y + rng.normal(size=y.shape)).astype(np.float32)
    ours, sides = global_weighted_pearson(y, p)
    vendor = [utils.weighted_pearson(y[:, k], p[:, k]) for k in range(2)]
    np.testing.assert_allclose(sides, vendor, rtol=1e-6)
    np.testing.assert_allclose(ours, np.mean(vendor), rtol=1e-6)


def test_constant_prediction_scores_zero():
    y = np.random.default_rng(1).normal(size=(100, 2))
    assert global_weighted_pearson(y, np.ones_like(y))[0] == 0.0
