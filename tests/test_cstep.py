"""C-шаг (`submission/cstep.c`) считает то же, что PyTorch, — по участнику и в смеси.

Компилируется локальным gcc теми же флагами, что на сервере; без компилятора тест пропускается.
"""
import ctypes
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import ROOT, make_model
from src.cexport import export
from src.models import build

pytestmark = pytest.mark.skipif(shutil.which('gcc') is None, reason='нет gcc')


def load_solution():
    spec = importlib.util.spec_from_file_location('solution_c', ROOT / 'submission' / 'solution_c.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['solution_c'] = module
    spec.loader.exec_module(module)
    return module


def small(arch, **extra):
    torch.manual_seed(1)
    model = build(arch, hidden=8, d_model=6, ffn=8, dist_bins=5, **extra)
    model.reg_head.set_values(torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0]))
    return model.eval()


def with_attention(model):
    """Выход внимания инициализирован нулём (блок — тождество): без шума тест проверял бы тождество."""
    torch.manual_seed(2)
    with torch.no_grad():
        for layer in model.attn:
            torch.nn.init.normal_(layer.out.weight, std=0.3)
            torch.nn.init.normal_(layer.lag_bias)
    return model


def members():
    mlp = make_model('mlp-dist')
    mlp.set_input_stats(torch.linspace(-0.5, 0.5, mlp.input_width), torch.linspace(0.5, 2.0, mlp.input_width))
    vol = make_model('mlp-vol')
    vol.set_input_stats(torch.linspace(-0.5, 0.5, vol.input_width), torch.linspace(0.5, 2.0, vol.input_width))
    plain_gru = build('gru', hidden=8, layers=2, dist_bins=5)
    plain_gru.reg_head.set_values(torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0]))
    # Окна 4 и 48 короче тестовой посл. (300): кольцо окна проворачивается; dim 5 — хвост не кратен 8.
    return [make_model('res-lstm-dist'), small('res-gru', layers=1), small('res-lstm', layers=2), mlp,
            make_model('lstm-dist'), plain_gru.eval(),
            with_attention(small('res-lstm', layers=2, attn_window=4, attn_dim=5)),
            with_attention(small('res-gru', layers=1, attn_window=48, attn_dim=8)), vol,
            small('res-lstm', layers=2, diff_input=True),
            with_attention(small('res-gru', layers=1, attn_window=6, attn_dim=4, diff_input=True))]


def torch_sequence(model, features):
    with torch.no_grad():
        return model(features, *model.zero_state(1, 'cpu'))[0][0].numpy()


def test_c_step_matches_torch_per_member_and_blend(tmp_path):
    solution = load_solution()
    models = members()
    blend = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]
    plan, weights, blend_arr = export(models, blend)
    np.savez(tmp_path / 'cstep.npz', plan=plan, weights=weights, blend=blend_arr)
    shutil.copy(ROOT / 'submission' / 'cstep.c', tmp_path / 'cstep.c')
    engine = solution.CEnsemble(tmp_path)
    assert engine.origin.startswith('gcc')

    rng = np.random.default_rng(0)
    features = rng.standard_normal((1, 300, 112)).astype(np.float32)
    reference = [torch_sequence(m, torch.from_numpy(features)) for m in models]

    for repeat in range(2):          # второй проход — после creset: состояние обнулилось целиком
        engine.reset()
        got = np.stack([engine.step(row).copy() for row in features[0]])
        expected = sum(w * r for w, r in zip(blend, reference))
        assert np.abs(got - expected).max() < 1e-4, repeat

    # По участнику: cstep_member на свежем состоянии.
    out = np.zeros(2, np.float32)
    for i, ref in enumerate(reference):
        engine.reset()
        rows = []
        for row in features[0]:
            engine.x[:] = row
            engine.lib.cstep_member(i, engine.x_ptr, out.ctypes.data)
            rows.append(out.copy())
        # cstep_member двигает состояние только своего участника — остальные стоят на нуле, это и нужно.
        assert np.abs(np.stack(rows) - ref).max() < 1e-4, i


def test_solution_contract_with_c_engine(tmp_path):
    solution = load_solution()
    plan, weights, blend = export([make_model('res-lstm-dist')], [1.0])
    np.savez(tmp_path / 'cstep.npz', plan=plan, weights=weights, blend=blend)
    shutil.copy(ROOT / 'submission' / 'cstep.c', tmp_path / 'cstep.c')
    solution.HERE = tmp_path
    model = solution.PredictionModel()
    assert isinstance(model.engine, solution.CEnsemble)

    class Point:
        def __init__(self, seq, step, state):
            self.seq_ix, self.step_in_seq, self.need_prediction, self.state = seq, step, step >= 99, state

    rng = np.random.default_rng(1)
    rows = rng.standard_normal((120, 112)).astype(np.float32)
    first = [model.predict(Point(7, s, rows[s])) for s in range(120)]
    second = [model.predict(Point(8, s, rows[s])) for s in range(120)]
    assert all(v is None for v in first[:99])
    assert all(v.shape == (2,) and np.isfinite(v).all() for v in first[99:])
    assert all(np.array_equal(a, b) for a, b in zip(first[99:], second[99:]))   # сброс на новой посл.
    with pytest.raises(ValueError):
        model.predict(Point(8, 121, rows[0]))


def test_c_step_int8_weights_close_to_torch(tmp_path):
    """int8-веса с масштабом на выход: не бит в бит, но близко — ошибка только округления весов."""
    solution = load_solution()
    models = members()
    blend = [1 / len(models)] * len(models)
    plan, weights, blend_arr = export(models, blend, quant=True)
    np.savez(tmp_path / 'cstep.npz', plan=plan, weights=weights, blend=blend_arr)
    shutil.copy(ROOT / 'submission' / 'cstep.c', tmp_path / 'cstep.c')
    engine = solution.CEnsemble(tmp_path)
    features = np.random.default_rng(2).standard_normal((1, 300, 112)).astype(np.float32)
    expected = sum(w * torch_sequence(m, torch.from_numpy(features)) for w, m in zip(blend, models))
    engine.reset()
    got = np.stack([engine.step(row).copy() for row in features[0]])
    assert np.abs(got - expected).max() < 0.02
    assert np.corrcoef(got.ravel(), expected.ravel())[0, 1] > 0.999


@pytest.mark.parametrize('arch, extra', [('res-lstm', dict(d_model=6, ffn=8)), ('lstm', {})])
def test_export_refuses_input_embedding(arch, extra):
    """C получает 112 сырых чисел и эмбеддинг a7 не считает: план с шириной входа 116 читал бы за концом строки."""
    model = build(arch, hidden=8, layers=1, a7_embed=4, a7_count=3, dist_bins=5, **extra)
    model.reg_head.set_values(torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0]))
    with pytest.raises(ValueError, match='эмбеддингов входа'):
        export([model.eval()], [1.0])


def int8_act_engine(tmp_path, models, blend, march=None):
    """Движок в режиме 2 (int8-веса, u8-вход); march — собрать под этот набор инструкций, а не -march=native."""
    solution = load_solution()
    plan, weights, blend_arr = export(models, blend, quant=2)
    np.savez(tmp_path / 'cstep.npz', plan=plan, weights=weights, blend=blend_arr)
    shutil.copy(ROOT / 'submission' / 'cstep.c', tmp_path / 'cstep.c')
    if march:
        target = tmp_path / f'cstep_{march}.so'
        flags = [f for f in solution.FLAGS if not f.startswith('-march')] + [f'-march={march}']
        subprocess.run(['gcc', *flags, '-o', str(target), str(tmp_path / 'cstep.c'), '-lm'], check=True)
        solution.build_library = lambda source, prebuilt: (ctypes.CDLL(str(target)), march)
    return solution.CEnsemble(tmp_path)


def test_c_step_int8_act_close_to_torch(tmp_path):
    """Режим 2: ошибка — округление весов и квантование входа каждого слоя в u8 по его min/max."""
    models = members()
    blend = [1 / len(models)] * len(models)
    engine = int8_act_engine(tmp_path, models, blend)
    features = np.random.default_rng(2).standard_normal((1, 300, 112)).astype(np.float32)
    expected = sum(w * torch_sequence(m, torch.from_numpy(features)) for w, m in zip(blend, models))
    engine.reset()
    got = np.stack([engine.step(row).copy() for row in features[0]])
    assert np.abs(got - expected).max() < 0.05
    assert np.corrcoef(got.ravel(), expected.ravel())[0, 1] > 0.995


@pytest.mark.parametrize('march', ['x86-64-v3', 'x86-64'])
def test_c_step_int8_act_paths_agree(tmp_path, march):
    """Целочисленные суммы точные на любом пути (VNNI под -march=native, AVX2 pmaddwd, скалярный): сборки
    расходятся только во float-части (FMA под -ffast-math), то есть на порядки меньше ошибки квантования."""
    models = members()
    blend = [1 / len(models)] * len(models)
    features = np.random.default_rng(3).standard_normal((300, 112)).astype(np.float32)
    runs = []
    for sub, arch in (('native', None), (march, march)):
        (tmp_path / sub).mkdir()
        engine = int8_act_engine(tmp_path / sub, models, blend, arch)
        engine.reset()
        runs.append(np.stack([engine.step(row).copy() for row in features]))
    assert np.abs(runs[0] - runs[1]).max() < 2e-3
