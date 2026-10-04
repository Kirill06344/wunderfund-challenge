"""--mask-apply (H14): при маске из единиц множитель ровно 1 — любой режим совпадает с обучением без маски.

Мини-обучение на локальной `data/subset_20` (в git её нет — без неё тест пропускается)."""
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT

DATA = ROOT / 'data' / 'subset_20'
COMMON = ['--data', str(DATA), '--epochs', '1', '--batch', '4', '--chunk', '512', '--seed', '1', '--holdout', '2',
          '--sequences', '6', '--steps-per-sequence', '1200', '--dist', '--dist-mse', '1', '--seq-weight',
          '--arch', 'res-lstm', '--layers', '1', '--hidden', '8', '--d-model', '8', '--ffn', '16', '--lr', '2e-3']


def run(out, extra):
    done = subprocess.run([sys.executable, '-m', 'src.train', *COMMON, '--out', str(out), *extra], cwd=ROOT,
                          capture_output=True, text=True, env={'OMP_NUM_THREADS': '2', 'PATH': ''})
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    return torch.load(out / 'model_last.pt', weights_only=True)


@pytest.mark.skipif(not DATA.exists(), reason='нет data/subset_20')
def test_unit_mask_is_identity_for_every_part(tmp_path):
    shape = np.load(DATA / 'features.npy', mmap_mode='r').shape[:2]
    (tmp_path / 'ones').mkdir()
    np.save(tmp_path / 'ones' / 'mask_p.npy', np.ones(shape, np.float16))
    base = run(tmp_path / 'none', [])
    for part in ('ce', 'both'):
        got = run(tmp_path / part, ['--loss-mask', str(tmp_path / 'ones'), '--mask-floor', '0.25', '--mask-apply', part])
        assert all(torch.equal(base[k], got[k]) for k in base)
