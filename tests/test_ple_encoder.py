"""Кодировщик входа res-* (рецепт напарника): PLE на 44 колонки i0 + входной MLP со склейкой.

C-шаг считает то же, что torch, и на дискретных колонках, где края бинов лежат ровно на уровнях: вход PLE
округляется до float16 в обоих путях, поэтому float32-шум сервера поверх уровней train не сдвигает коды."""
import importlib.util
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT
from src.cexport import export
from src.data import ple_edges
from src.models import build
from src.models.residual import PLE_COLUMNS

DATA = ROOT / 'data' / 'subset_20'


def load_solution():
    spec = importlib.util.spec_from_file_location('solution_c', ROOT / 'submission' / 'solution_c.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['solution_c'] = module
    spec.loader.exec_module(module)
    return module


def train_like(rng, n_seq, steps):
    """Train хранится во float16; колонки 0…9 — несколько уровней (как дискретные цены грубого тика)."""
    x = rng.standard_normal((n_seq, steps, 112)).astype(np.float32)
    x[..., :10] = rng.choice(np.float32([0.1, 0.6, 1.1]), size=x[..., :10].shape, p=[0.8, 0.15, 0.05])
    return x.astype(np.float16)


def encoder_model(arch, rng, **extra):
    torch.manual_seed(3)
    model = build(arch, hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, **extra)
    model.reg_head.set_values(torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0]))
    if model.ple_k:
        lo, iw, mu = ple_edges(train_like(rng, 8, 400), PLE_COLUMNS, model.ple_k, stride=1)
        assert (iw.max(1) >= 999).sum() >= 10          # у дискретных колонок есть ступеньки
        model.set_ple_stats(torch.from_numpy(lo), torch.from_numpy(iw), torch.from_numpy(mu))
    return model.eval()


def torch_sequence(model, features):
    with torch.no_grad():
        return model(features, *model.zero_state(1, 'cpu'))[0][0].numpy()


@pytest.mark.skipif(shutil.which('gcc') is None, reason='нет gcc')
@pytest.mark.parametrize('quant', [0, 1, 2])
def test_c_encoder_matches_torch(tmp_path, quant):
    rng = np.random.default_rng(0)
    models = [encoder_model('res-lstm', rng, ple_k=3, in_mlp=(10, 6), diff_input=True),
              encoder_model('res-gru', rng, ple_k=4),
              encoder_model('res-lstm', rng, in_mlp=(7,), diff_input=True),
              encoder_model('res-lstm', rng, ple_k=2, in_mlp=(9, 5))]
    blend = [0.4, 0.2, 0.2, 0.2]
    plan, weights, blend_arr = export(models, blend, quant=quant)
    np.savez(tmp_path / 'cstep.npz', plan=plan, weights=weights, blend=blend_arr)
    shutil.copy(ROOT / 'submission' / 'cstep.c', tmp_path / 'cstep.c')
    engine = load_solution().CEnsemble(tmp_path)
    # Сервер: float32 — уровни train плюс шум ниже половины шага float16.
    features = train_like(rng, 1, 300).astype(np.float32)
    features[..., :44] *= 1 + rng.uniform(-2e-4, 2e-4, features[..., :44].shape).astype(np.float32)
    reference = [torch_sequence(m, torch.from_numpy(features)) for m in models]
    engine.reset()
    got = np.stack([engine.step(row).copy() for row in features[0]])
    expected = sum(w * r for w, r in zip(blend, reference))
    assert np.abs(got - expected).max() < (1e-4, 0.02, 0.05)[quant]
    if not quant:
        out = np.zeros(2, np.float32)
        for i, ref in enumerate(reference):
            engine.reset()
            rows = []
            for row in features[0]:
                engine.x[:] = row
                engine.lib.cstep_member(i, engine.x_ptr, out.ctypes.data)
                rows.append(out.copy())
            assert np.abs(np.stack(rows) - ref).max() < 1e-4, i


def test_encoder_rounds_ple_input_to_half():
    """float32-шум ниже половины шага float16 не меняет коды PLE: вход PLE — x.half()."""
    rng = np.random.default_rng(1)
    model = encoder_model('res-lstm', rng, ple_k=3)
    x16 = torch.from_numpy(train_like(rng, 1, 50).astype(np.float32))
    noisy = x16.clone()
    noisy[..., :44] *= 1 + 2e-4            # относительный шум меньше половины шага float16 (2^-11)
    assert torch.equal(model.encode(x16)[..., 112:], model.encode(noisy)[..., 112:])


@pytest.mark.skipif(not DATA.exists(), reason='нет data/subset_20')
def test_training_with_encoder_exports(tmp_path):
    common = ['--data', str(DATA), '--epochs', '1', '--batch', '4', '--chunk', '512', '--seed', '1', '--holdout', '2',
              '--sequences', '6', '--steps-per-sequence', '1200', '--dist', '--dist-mse', '1', '--seq-weight',
              '--arch', 'res-lstm', '--layers', '1', '--hidden', '8', '--d-model', '8', '--ffn', '16',
              '--diff-input', '--ple-i0', '4', '--in-mlp', '12,6']
    done = subprocess.run([sys.executable, '-m', 'src.train', *common, '--out', str(tmp_path)], cwd=ROOT,
                          capture_output=True, text=True, env={'OMP_NUM_THREADS': '2', 'PATH': ''})
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert 'PLE i0: 44 колонок × 4 рамп' in done.stdout
    state = torch.load(tmp_path / 'model_last.pt', weights_only=True)
    assert state['ple_iw'].shape == (44, 4) and float(state['ple_iw'].min()) > 0
    assert (tmp_path / 'model_last.onnx').exists()
