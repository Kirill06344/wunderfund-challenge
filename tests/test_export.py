"""Шаговый ONNX-граф = torch-модель, и батчевый скорер видит тот же граф."""
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from conftest import ROOT, make_model
from src.export import check_ema_scan, export_batch_onnx, export_onnx, export_tcn_batch_onnx

sys.path.insert(0, str(ROOT / 'tools'))
from score_batch import BatchRunner, batchify  # noqa: E402

# EMA-граф и TCN для батча нужны отдельные *_batch.onnx — здесь только шаговые.
STEP = ['gru', 'lstm', 'lstm-ple', 'lstm-relu', 'lstm-plp', 'lstm-fc', 'lstm-a7', 'res-lstm',
        'res-gru', 'milstm', 'lstm-side', 'lstm-heads', 'lstm-dist', 'res-lstm-dist',
        'res-lstm-regime']
# Рекуррентность развёрнута в обычные узлы: батчевый скорер такой граф не берёт (и должен
# отказать громко, а не посчитать чепуху) — valid для них считает построчный скорер.
UNROLLED = {'milstm'}


@pytest.mark.parametrize('name', STEP)
def test_step_graph_matches_torch_and_batchifies(name, tmp_path):
    model = make_model(name)
    path = tmp_path / 'model.onnx'
    export_onnx(model, path, torch.device('cpu'))
    model.eval()
    torch.manual_seed(3)
    x = torch.randn(1, 40, 112)
    with torch.no_grad():
        expected = model(x, *model.zero_state(1, 'cpu'))[0][0].numpy()

    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    names = [i.name for i in session.get_inputs()]
    states = [s.numpy() for s in model.zero_state(1, 'cpu')]
    rows = []
    for t in range(40):
        out = session.run(None, dict(zip(names, [x[:, t:t + 1].numpy(), *states])))
        rows.append(out[0][0, 0])
        states = out[1:]
    np.testing.assert_allclose(np.stack(rows), expected, rtol=1e-4, atol=1e-5)

    if name in UNROLLED:
        with pytest.raises(ValueError, match='не принадлежат ни одному op RNN'):
            batchify(path)
        return
    batch = ort.InferenceSession(batchify(path), providers=['CPUExecutionProvider'])
    zeros = [np.repeat(s.numpy(), 2, axis=1) for s in model.zero_state(1, 'cpu')]
    both = np.concatenate([x.numpy(), x.numpy()])
    out = batch.run(None, dict(zip(names, [both, *zeros])))[0]
    np.testing.assert_allclose(out[0], expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(out[1], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('name', ['lstm-ema', 'mlp', 'mlp-dist', 'mlp-res', 'mlp-vol', 'res-lstm-diff', 'res-lstm-vol',
                                  'res-lstm-cross', 'res-lstm-bin', 'res-lstm-cross-bin', 'mlplob',
                                  'res-lstm-clock', 'gdn', 'slstm'])
def test_step_graph_with_ema_state_matches_torch(name, tmp_path):
    """EMA-состояние — вход/выход шагового графа наравне со скрытыми; батчем такие не гоняют."""
    model = make_model(name)
    path = tmp_path / 'model.onnx'
    export_onnx(model, path, torch.device('cpu'))
    model.eval()
    torch.manual_seed(4)
    x = torch.randn(1, 40, 112)
    with torch.no_grad():
        expected = model(x, *model.zero_state(1, 'cpu'))[0][0].numpy()
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    names = [i.name for i in session.get_inputs()]
    states = [s.numpy() for s in model.zero_state(1, 'cpu')]
    rows = []
    for t in range(40):
        out = session.run(None, dict(zip(names, [x[:, t:t + 1].numpy(), *states])))
        rows.append(out[0][0, 0])
        states = out[1:]
    np.testing.assert_allclose(np.stack(rows), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('name', ['mlp', 'mlp-vol', 'res-lstm-vol'])
def test_batch_graph_with_numpy_augment_matches_torch(name, tmp_path):
    """Батчевый граф MLP берёт расширенный вход снаружи: numpy-augment скорера (EMA-отклонения
    и EMA-волатильность) обязан совпасть с тем, что модель считает сама; скан — с циклом."""
    model = make_model(name)
    assert check_ema_scan(model, torch.device('cpu')) < 1e-4
    path = tmp_path / 'model_batch.onnx'
    export_batch_onnx(model, path, torch.device('cpu'))
    model.eval()
    torch.manual_seed(7)
    x = torch.randn(2, 60, 112) * 1.5 + 0.5
    with torch.no_grad():
        expected = model(x, *model.zero_state(2, 'cpu'))[0].numpy()
    runner = BatchRunner(path, threads=1)
    assert runner.width == model.input_width
    np.testing.assert_allclose(runner.run(x.numpy()), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('name', ['res-lstm-attn', 'res-gru-attn-dist', 'tcn'])
def test_state_buffers_step_and_zero_state_batch_graphs_match_torch(name, tmp_path):
    """Буферы (окно внимания, TCN) — не op RNN: шаговый граф построчно и отдельный батчевый граф
    с нулями внутри, прогнанный через batchify, как в скорере, обязаны совпасть с torch."""
    model = make_model(name)
    step, batch_path = tmp_path / 'model.onnx', tmp_path / 'model_batch.onnx'
    export_onnx(model, step, torch.device('cpu'))
    export_tcn_batch_onnx(model, batch_path, torch.device('cpu'))
    model.eval()
    torch.manual_seed(5)
    x = torch.randn(2, 70, 112)
    with torch.no_grad():
        expected = model(x, *model.zero_state(2, 'cpu'))[0].numpy()

    session = ort.InferenceSession(str(step), providers=['CPUExecutionProvider'])
    names = [i.name for i in session.get_inputs()]
    states = [s.numpy() for s in model.zero_state(1, 'cpu')]
    rows = []
    for t in range(70):
        out = session.run(None, dict(zip(names, [x[:1, t:t + 1].numpy(), *states])))
        rows.append(out[0][0, 0])
        states = out[1:]
    np.testing.assert_allclose(np.stack(rows), expected[0], rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError, match='не принадлежат ни одному op RNN'):
        batchify(step)
    batch = ort.InferenceSession(batchify(batch_path), providers=['CPUExecutionProvider'])
    out = batch.run(None, {'features': x.numpy()})[0]
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('name', ['mamba', 'mamba-dist', 'res-lstm-attn', 'res-lstm-diff', 'res-lstm-cross',
                                  'res-lstm-bin', 'mlplob', 'res-lstm-clock', 'gdn', 'slstm'])
def test_lockstep_runner_on_step_graph_matches_torch(name, tmp_path):
    """Графы с буферами вне op RNN скорер гоняет в ногу: B посл. шаг за шагом тем же шаговым графом."""
    model = make_model(name)
    path = tmp_path / 'model.onnx'
    export_onnx(model, path, torch.device('cpu'))
    model.eval()
    torch.manual_seed(6)
    x = torch.randn(3, 50, 112)
    with torch.no_grad():
        expected = model(x, *model.zero_state(3, 'cpu'))[0].numpy()
    runner = BatchRunner(path, threads=1)
    assert runner.lockstep
    np.testing.assert_allclose(runner.run(x.numpy()), expected, rtol=1e-4, atol=1e-5)
