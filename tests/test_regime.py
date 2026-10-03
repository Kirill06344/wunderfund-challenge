"""Совместная голова H07 (RegimeDistHead): носитель режимов, маргиналь, декодер, лосс и экспорт."""
import pytest
import torch

from conftest import make_model
from src.models import build
from src.models.base import REGIME_POSITIVE, RegimeDistHead

VALUES = torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0])


def head_with_values(seed=0):
    torch.manual_seed(seed)
    head = RegimeDistHead(6, len(VALUES))
    head.set_values(VALUES)
    return head.eval()


def parts(head, h):
    regime = torch.softmax(head.gate(h), -1)
    cond = [[torch.softmax(head.heads[r * 2 + k](h) + head.support[r, k], -1) for k in range(2)]
            for r in range(3)]
    return regime, cond


def test_conditionals_live_on_regime_support():
    head = head_with_values()
    regime, cond = parts(head, torch.randn(50, 6) * 3)
    positive = VALUES > 0
    for r, sides in enumerate(REGIME_POSITIVE):
        for k, pos in enumerate(sides):
            outside = ~positive if pos else positive
            assert float(cond[r][k][:, outside].sum(-1).max()) < 1e-12
    # P(t0 > 0) = P(ход вверх), P(t1 > 0) = P(ход вниз): ограничение маргиналей — ровно режимы
    for k in range(2):
        marginal = sum(regime[:, r:r + 1] * cond[r][k] for r in range(3))
        torch.testing.assert_close(marginal[:, positive].sum(-1), regime[:, k])


def test_prediction_is_weighted_pearson_optimum_of_marginal():
    head = head_with_values(1)
    h = torch.randn(40, 6)
    regime, cond = parts(head, h)
    with torch.no_grad():
        out = head(h)
    for k in range(2):
        marginal = sum(regime[:, r:r + 1] * cond[r][k] for r in range(3))
        expected = (marginal * VALUES.abs() * VALUES).sum(-1) / ((marginal * VALUES.abs()).sum(-1) + 1e-6)
        torch.testing.assert_close(out[:, k], expected)


def test_regime_index_from_label_bins():
    head = head_with_values()
    bins = torch.tensor([[3, 0], [1, 4], [2, 1], [0, 2], [4, 1]])   # (0.7, −2) (−0.5, 2) (0, −0.5) (−2, 0) (2, −0.5)
    assert head.regime_index(bins).tolist() == [0, 1, 2, 2, 0]


def test_trunk_init_matches_plain_dist_head():
    """Ствол строится до головы: тот же сид даёт ту же инициализацию общей части, что у D."""
    spec = dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8, dist_bins=5)
    torch.manual_seed(5)
    plain = build(**spec)
    torch.manual_seed(5)
    joint = build(**spec, dist_regime=True)
    a, b = plain.state_dict(), joint.state_dict()
    trunk = [k for k in a if not k.startswith('reg_head.')]
    assert trunk and all(torch.equal(a[k], b[k]) for k in trunk)


def test_regime_needs_dist_bins():
    with pytest.raises(ValueError, match='--dist-regime'):
        build('res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_regime=True)


def test_train_step_and_export_after_it(tmp_path):
    from src.export import export_onnx
    model = make_model('res-lstm-regime').train()
    out = model(torch.randn(2, 16, 112), *model.zero_state(2, torch.device('cpu')))[0]
    gate, cond = model.reg_head.last_logits
    assert gate.shape == (2, 16, 3) and len(cond) == 3 and cond[0][0].shape == (2, 16, 5)
    out.sum().backward()
    assert model.reg_head.gate.weight.grad is not None
    export_onnx(model, tmp_path / 'regime.onnx', torch.device('cpu'))


def test_c_export_refuses_regime_head():
    from src.cexport import export
    with pytest.raises(ValueError, match='H07'):
        export([make_model('res-lstm-regime')], [1.0])
