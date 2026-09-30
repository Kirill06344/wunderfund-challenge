"""Контракт архитектур: причинность, перенос состояния, форма выхода."""
import torch

from conftest import make_model


def run(model, x):
    with torch.no_grad():
        return model(x, *model.zero_state(x.shape[0], x.device))


def test_future_cannot_change_past_predictions(model_name):
    model = make_model(model_name)
    torch.manual_seed(1)
    x = torch.randn(2, 120, 112)
    changed = x.clone()
    changed[:, 70:] = torch.randn(2, 50, 112) * 5
    a, b = run(model, x)[0], run(model, changed)[0]
    assert torch.equal(a[:, :70], b[:, :70])
    assert not torch.allclose(a[:, 70:], b[:, 70:])


def test_chunked_state_carry_equals_one_pass(model_name):
    """Обучение идёт чанками TBPTT, инференс — по строке: оба обязаны совпасть с одним проходом."""
    model = make_model(model_name)
    torch.manual_seed(2)
    x = torch.randn(2, 96, 112)
    whole = run(model, x)[0]
    states = model.zero_state(2, x.device)
    pieces = []
    with torch.no_grad():
        for at in range(0, 96, 32):
            out, *states = model(x[:, at:at + 32], *states)
            pieces.append(out)
    torch.testing.assert_close(torch.cat(pieces, 1), whole, rtol=1e-5, atol=1e-5)


def test_state_names_match_states(model_name):
    model = make_model(model_name)
    outputs = run(model, torch.zeros(1, 3, 112))
    assert outputs[0].shape == (1, 3, 2)
    assert len(outputs) - 1 == len(model.state_names()) == len(model.zero_state(1, 'cpu'))


def test_drop_inputs_blind_after_training():
    """Выкинутые колонки не влияют на прогноз и после шагов AdamW с распадом веса."""
    from src.models.base import drop_inputs
    for name in ('res-lstm-dist', 'lstm'):
        model = make_model(name)
        drop_inputs(model, 'i1')
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
        torch.manual_seed(3)
        for _ in range(3):
            out = model(torch.randn(2, 16, 112), *model.zero_state(2, 'cpu'))[0]
            opt.zero_grad()
            out.pow(2).mean().backward()
            opt.step()
        x = torch.randn(1, 20, 112)
        changed = x.clone()
        changed[..., 52:104] = torch.randn(1, 20, 52) * 5
        torch.testing.assert_close(run(model, x)[0], run(model, changed)[0], rtol=0, atol=0)
        changed[..., :52] += 1.0
        assert not torch.allclose(run(model, x)[0], run(model, changed)[0])
