"""Веса train-последовательностей по «похожести на период valid» (adversarial validation).

Статистики каждой последовательности (среднее, std и средний |Δ| каждой из 112 колонок по шагам
≥ 99, каждый 4-й шаг) → LightGBM «train или valid» → p(valid) для каждой train-посл. вне своего
фолда (5 фолдов, у каждой посл. прогноз модели, которая её не видела). Вес — как у перевески по
std a6: ранг p → 0.4…2.5 лог-линейно, геометрическое среднее 1. Периоды различимы почти
идеально (AUC 0.993, 28.09), похожих на valid train-посл. ~6–9% — вес их поднимает.

    .venv/bin/python tools/domain_weights.py data/subset_2000 src/seqweights/dom_2000b.npy

Выход — float32 длины «число посл. в features.npy», в порядке файла; трейнер берёт его
через `--seq-weight-file` (отложка — первые посл. файла, их веса отбрасываются).
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOW, HIGH = 0.4, 2.5


def sequence_stats(path: Path) -> np.ndarray:
    data = np.load(path, mmap_mode='r')
    out = np.empty((len(data), 336), np.float32)
    for i in range(len(data)):
        x = np.asarray(data[i, 99::4], dtype=np.float32)
        out[i] = np.concatenate([x.mean(0), x.std(0), np.abs(np.diff(x, axis=0)).mean(0)])
    return out


def main():
    subset, out = Path(sys.argv[1]), Path(sys.argv[2])
    train = sequence_stats(subset / 'features.npy')
    valid = sequence_stats(ROOT / 'data/valid_full/features.npy')
    X = np.concatenate([train, valid])
    y = np.r_[np.zeros(len(train)), np.ones(len(valid))]
    fold = np.random.default_rng(1).integers(0, 5, len(y))
    oof = np.zeros(len(y))
    params = dict(objective='binary', learning_rate=0.05, num_leaves=15, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.5, verbose=-1, num_threads=4, seed=1)
    for k in range(5):
        booster = lgb.train(params, lgb.Dataset(X[fold != k], y[fold != k]), 300)
        oof[fold == k] = booster.predict(X[fold == k])
    p = oof[:len(train)]
    rank = np.argsort(np.argsort(p, kind='stable'), kind='stable') / max(1, len(p) - 1)
    weight = (LOW * (HIGH / LOW) ** rank).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, weight)
    print(f'{out}: {len(weight)} посл., p(valid) > 0.5 у {(p > 0.5).mean():.3f}, '
          f'вес {weight.min():.2f}…{weight.max():.2f}')


if __name__ == '__main__':
    main()
