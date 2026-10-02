"""Событийная память (`event`): отрезки, обновление только на событиях, обучение чанками = шаг = ONNX."""
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from conftest import ROOT, make_model
from src.export import export_onnx
from src.models.event import PRICE_COLUMNS

sys.path.insert(0, str(ROOT / 'tools'))
from score_batch import BatchRunner  # noqa: E402


def sparse_events(batch=2, steps=90, rate=0.15, seed=0):
    """Цены i0 кусочно-постоянны (смена с вероятностью `rate`), остальные колонки шумят каждую строку."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, steps, 112)).astype(np.float32)
    prices = rng.standard_normal((batch, 1, PRICE_COLUMNS)).astype(np.float32) + 3.0
    for b in range(batch):
        for t in range(steps):
            if t and rng.random() < rate:
                prices[b, 0, rng.integers(PRICE_COLUMNS)] += 1.0
            x[b, t, :PRICE_COLUMNS] = prices[b, 0]
    return torch.from_numpy(x)


def ready(name):
    model = make_model(name)
    torch.manual_seed(5)
    width = model.in_shift.numel()
    model.set_input_stats(torch.randn(width) * 0.1, torch.rand(width) + 0.5)
    for p in model.event_rnn.parameters():   # заметный вклад памяти, иначе тест проверял бы малое
        torch.nn.init.normal_(p, std=0.5)
    return model.eval()


def run(model, x, chunk):
    states = model.zero_state(x.shape[0], 'cpu')
    pieces = []
    with torch.no_grad():
        for at in range(0, x.shape[1], chunk):
            out, *states = model(x[:, at:at + chunk], *states)
            pieces.append(out)
    return torch.cat(pieces, 1), states


def test_segments_by_hand():
    """События на шагах 0, 3, 7: возраст, Σ|Δx| и строка события — по определению, в обеих ветках."""
    model = ready('event-plain')
    x = torch.zeros(1, 10, 112)
    x[0, :, :PRICE_COLUMNS] = 1.0
    x[0, 3:, 0] = 2.0
    x[0, 7:, 1] = 2.0
    x[0, :, 50] = torch.arange(10, dtype=torch.float32) ** 2     # объём растёт: |Δ| = 2t − 1
    state = model.zero_state(1, 'cpu')
    whole = model.segments(x, *state[:4])
    assert whole[1][0, :, 0].tolist() == [t in (0, 3, 7) for t in range(10)]
    assert whole[4][0, :, 0].tolist() == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2]
    assert whole[3][0, :, 50].tolist() == [0, 1, 4, 0, 7, 16, 27, 0, 15, 32]
    assert torch.equal(whole[2][0, 5], x[0, 3]) and torch.equal(whole[2][0, 9], x[0, 7])
    prev, xev, segabs, age = state[:4]
    for t in range(10):
        _, _, xev, segabs, age, *_ = model.segments(x[:, t:t + 1], prev, xev, segabs, age)
        prev = x[:, t:t + 1]
        assert torch.equal(xev[0, 0], whole[2][0, t]) and torch.equal(age[0, 0], whole[4][0, t])
        torch.testing.assert_close(segabs[0, 0], whole[3][0, t])


@pytest.mark.parametrize('name', ['event', 'event-plain'])
def test_chunks_and_steps_match_one_pass(name):
    model = ready(name)
    x = sparse_events()
    whole, end = run(model, x, x.shape[1])
    for chunk in (32, 1):
        pieces, states = run(model, x, chunk)
        torch.testing.assert_close(pieces, whole, rtol=1e-5, atol=1e-5)
        for a, b in zip(states, end):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_memory_changes_only_on_events():
    model = ready('event-plain')
    x = sparse_events(batch=1)
    states = model.zero_state(1, 'cpu')
    _, event, *_ = model.segments(x, *states[:4])
    with torch.no_grad():
        for t in range(x.shape[1]):
            h_before = states[-2]
            _, *states = model(x[:, t:t + 1], *states)
            assert bool(event[0, t, 0]) == (not torch.equal(states[-2], h_before))


@pytest.mark.parametrize('name', ['event', 'event-plain'])
def test_step_graph_and_lockstep_runner_match_torch(name, tmp_path):
    """Шаговый ONNX = torch по строке; скорер гоняет его в ногу по нескольким посл. (так считается valid)."""
    model = ready(name)
    path = tmp_path / 'model.onnx'
    export_onnx(model, path, torch.device('cpu'))
    model.eval()
    x = sparse_events(batch=3, steps=60, seed=1)
    with torch.no_grad():
        expected = model(x, *model.zero_state(3, 'cpu'))[0].numpy()
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    names = [i.name for i in session.get_inputs()]
    states = [s.numpy() for s in model.zero_state(1, 'cpu')]
    rows = []
    for t in range(60):
        out = session.run(None, dict(zip(names, [x[:1, t:t + 1].numpy(), *states])))
        rows.append(out[0][0, 0])
        states = out[1:]
    np.testing.assert_allclose(np.stack(rows), expected[0], rtol=1e-4, atol=1e-5)
    runner = BatchRunner(path, threads=1)
    assert runner.lockstep
    np.testing.assert_allclose(runner.run(x.numpy()), expected, rtol=1e-4, atol=1e-5)
