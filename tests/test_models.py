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


def test_cross_control_pairs_with_variant():
    """H10: контроль и вариант — одни и те же веса при одном сиде; у контроля слот произведения выключен."""
    ctl, var = make_model('res-lstm-cross-ctl'), make_model('res-lstm-cross')
    for (name, a), (_, b) in zip(ctl.state_dict().items(), var.state_dict().items()):
        if name != 'cross_gate':
            assert torch.equal(a, b), name
    torch.manual_seed(7)
    x = torch.randn(2, 40, 112)
    k = ctl.cross_dim
    with torch.no_grad():
        base = run(ctl, x)[0]
        ctl.inp.weight[:, -k:] += 3.0  # веса слота произведения контролю безразличны
        assert torch.equal(run(ctl, x)[0], base)
        assert not torch.allclose(run(var, x)[0], base)


def test_bin_modes_pair_and_window_stats():
    """H23: off/learned — одни веса при одном сиде; off слепа к ветке; z ветки = z-score окна 32 строк."""
    from src.models.base import BIN_WINDOW
    off, learned = make_model('res-lstm-bin-off'), make_model('res-lstm-bin')
    for (name, a), (_, b) in zip(off.state_dict().items(), learned.state_dict().items()):
        if name != 'bin_gate':
            assert torch.equal(a, b), name
    assert not off.bin_gt.requires_grad and learned.bin_gt.requires_grad
    torch.manual_seed(8)
    x = torch.randn(1, 80, 112) * 3 + 1
    window = torch.zeros(1, BIN_WINDOW - 1, 112)
    with torch.no_grad():
        branch, _ = learned.bin_features(x, window)
        full = torch.cat([window, x], 1)
        t = 60
        rows = full[:, t:t + BIN_WINDOW]
        z = (x[:, t] - rows.mean(1)) / torch.sqrt(rows.var(1, unbiased=False) + 1e-6)
        torch.testing.assert_close(branch[:, t], z.clamp(-8, 8), rtol=1e-4, atol=1e-4)
        base = run(off, x)[0]
        off.inp.weight[:, -112:] += 3.0
        assert torch.equal(run(off, x)[0], base)


def test_clock_age_rates_and_pairing():
    """H24: возраст = строк с последнего изменения (наивный цикл), различия мельче float16 — не событие,
    ctl/use — одни веса, ctl слепа к ветке."""
    from src.models.base import CLOCK_LOG
    ctl, use = make_model('res-lstm-clock-ctl'), make_model('res-lstm-clock')
    for (name, a), (_, b) in zip(ctl.state_dict().items(), use.state_dict().items()):
        if name != 'clock_gate':
            assert torch.equal(a, b), name
    torch.manual_seed(9)
    steps = 70
    x = (torch.randn(1, steps // 5, 112) * 3).round().repeat_interleave(5, dim=1)  # сериями по 5 строк
    x[..., :20] = x[:, :1, :20]                            # часть колонок не меняется вовсе
    x = x.abs() + 2.0 + torch.rand_like(x) * 1e-5          # шум мельче шага float16 (|x| ≥ 2)
    half = x.to(torch.float16).float()
    prev = torch.zeros(1, 1, 112)
    shifted = torch.cat([prev, x[:, :-1]], 1)
    feat, last_age, _ = use.clock_features(x, shifted, torch.zeros(1, 1, 112), torch.zeros(1, 1, 224))
    ages, age = [], torch.zeros(1, 112)
    prev_h = torch.zeros(1, 112).to(torch.float16).float()
    for t in range(steps):
        changed = (half[:, t] != prev_h).float()
        age = (age + 1) * (1 - changed)
        ages.append(age.clone())
        prev_h = half[:, t]
    expected = torch.log1p(torch.stack(ages, 1)) / CLOCK_LOG
    torch.testing.assert_close(feat[..., :112], expected)
    torch.testing.assert_close(last_age, torch.stack(ages, 1)[:, -1:])
    assert torch.equal(last_age[0, 0, :20], torch.full((20,), float(steps - 1)))  # шум 1e-5 — не событие
    assert float(feat[..., 112:].max()) <= 1.0 and float(feat[..., 112:].min()) >= 0.0
    with torch.no_grad():
        base = run(ctl, x)[0]
        ctl.inp.weight[:, -336:] += 3.0
        assert torch.equal(run(ctl, x)[0], base)


def test_gated_delta_chunk_equals_recurrent():
    """H16: блочная форма Gated DeltaNet (обучение) = пошаговой (инференс), с хвостом и градиентами, float64."""
    import math
    from src.models.gdn import _l2norm, gated_delta_chunk, gated_delta_recurrent
    torch.manual_seed(10)
    shape = (2, 3, 150)
    leaves = [_l2norm(torch.randn(*shape, 8, dtype=torch.float64)) / math.sqrt(8),
              _l2norm(torch.randn(*shape, 8, dtype=torch.float64)), torch.randn(*shape, 6, dtype=torch.float64),
              -torch.rand(*shape, dtype=torch.float64) * 0.5, torch.rand(*shape, dtype=torch.float64),
              torch.randn(2, 3, 8, 6, dtype=torch.float64)]
    results = []
    for fn in (gated_delta_recurrent, lambda *a: gated_delta_chunk(*a, chunk=32)):
        xs = [x.clone().requires_grad_() for x in leaves]
        o, state = fn(*xs)
        (o.square().sum() + state.square().sum()).backward()
        results.append((o, state, [x.grad for x in xs]))
    (o1, s1, g1), (o2, s2, g2) = results
    torch.testing.assert_close(o1, o2)
    torch.testing.assert_close(s1, s2)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b)
