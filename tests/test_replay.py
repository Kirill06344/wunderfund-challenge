"""--replay (H04): при lr = 0 веса не меняются, и пересчёт состояния на границе обязан дать ровно то же, что перенос.

Мини-обучение на локальной `data/subset_20` (в git её нет — без неё тест пропускается)."""
import json
import subprocess
import sys

import pytest
import torch

from conftest import ROOT

DATA = ROOT / 'data' / 'subset_20'
COMMON = ['--data', str(DATA), '--epochs', '1', '--batch', '4', '--chunk', '512', '--seed', '1', '--holdout', '2',
          '--sequences', '6', '--steps-per-sequence', '1600', '--dist', '--dist-mse', '1', '--seq-weight',
          '--arch', 'res-lstm', '--layers', '2', '--hidden', '8', '--d-model', '8', '--ffn', '16', '--lr', '0']


def run(tmp, name, extra):
    out = tmp / name
    done = subprocess.run([sys.executable, '-m', 'src.train', *COMMON, '--out', str(out), *extra], cwd=ROOT,
                          capture_output=True, text=True, env={'OMP_NUM_THREADS': '2', 'PATH': ''})
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    return out


@pytest.mark.skipif(not DATA.exists(), reason='нет data/subset_20')
def test_replay_at_zero_lr_matches_carried_state(tmp_path):
    base = run(tmp_path, 'base', [])
    loss = json.loads((base / 'training_log.json').read_text())['history'][0]['train_loss']
    for name, extra in (('nograd', ['--replay', '512']), ('grad', ['--replay', '1024', '--replay-grad'])):
        out = run(tmp_path, name, extra)
        assert json.loads((out / 'training_log.json').read_text())['history'][0]['train_loss'] == loss
        a = torch.load(base / 'model_last.pt', weights_only=True)
        b = torch.load(out / 'model_last.pt', weights_only=True)
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_replay_must_be_multiple_of_chunk(tmp_path):
    if not DATA.exists():
        pytest.skip('нет data/subset_20')
    done = subprocess.run([sys.executable, '-m', 'src.train', *COMMON, '--out', str(tmp_path / 'x'),
                           '--replay', '300'], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and 'кратное --chunk' in (done.stdout + done.stderr)
