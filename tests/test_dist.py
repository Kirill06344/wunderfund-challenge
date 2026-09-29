"""Распределительная голова: декодирование — оптимум взвешенного Пирсона, метки — точные корзины."""
import numpy as np
import torch

from src.models.base import DistHead


def test_decode_is_weighted_mean_of_values():
    torch.manual_seed(0)
    values = torch.tensor([-2.0, -0.6569, 0.0, 0.4685, 2.0])
    head = DistHead(3, len(values)).eval()
    head.set_values(values)
    out = torch.randn(4, 7, 3)
    with torch.no_grad():
        pred = head(out)
        for j, lin in enumerate(head.heads):
            prob = torch.softmax(lin(out), -1)
            expect = (prob * values.abs() * values).sum(-1) / ((prob * values.abs()).sum(-1) + 1e-6)
            np.testing.assert_allclose(pred[..., j].numpy(), expect.numpy(), rtol=1e-5, atol=1e-6)
    assert pred.abs().max() <= 2.0 + 1e-5


def test_labels_map_exactly_to_vocabulary():
    values = torch.tensor([-2.0, -1.9706, -0.6569, -0.1254, 0.0, 0.1254, 0.6569, 2.0])
    mids = (values[1:] + values[:-1]) / 2
    idx = torch.bucketize(values.contiguous(), mids)
    assert torch.equal(idx, torch.arange(len(values)))


def test_export_after_training_step(tmp_path):
    """После шага обучения DistHead держит логиты с графом автоградa — экспорт не должен падать."""
    from src.export import export_onnx
    from tests.conftest import SMALL
    from src.models import build
    for name in ('lstm-dist', 'mlp-dist'):
        model = build(**SMALL[name])
        model.reg_head.set_values(torch.linspace(-2, 2, 5))
        model.train()
        x = torch.randn(2, 16, 112)
        out = model(x, *model.zero_state(2, torch.device('cpu')))[0]
        out.sum().backward()
        assert model.reg_head.last_logits is not None
        export_onnx(model, tmp_path / f'{name}.onnx', torch.device('cpu'))


def test_ordinal_nll_matches_threshold_bce_and_prefers_near_misses():
    """Порядковый лосс = сумма BCE по порогам на CDF из softmax; промах на соседа дешевле дальнего."""
    from src.losses import ordinal_nll
    torch.manual_seed(1)
    logits = torch.randn(6, 5, dtype=torch.float64)
    target = torch.tensor([0, 1, 2, 3, 4, 2])
    prob = torch.softmax(logits, -1)
    gt = torch.flip(torch.cumsum(torch.flip(prob, [-1]), -1), [-1])[:, 1:]      # P(y > v_k)
    above = (target.unsqueeze(-1) > torch.arange(4)).double()
    manual = -(above * gt.log() + (1 - above) * (1 - gt).log()).sum(-1)
    np.testing.assert_allclose(ordinal_nll(logits, target).numpy(), manual.numpy(), rtol=1e-9)
    # Вся масса на корзине 1: истина 2 (сосед) дешевле, чем истина 4 (дальняя). У CE они равны.
    sharp = torch.full((1, 5), -30.0, dtype=torch.float64)
    sharp[0, 1] = 0.0
    near, far = ordinal_nll(sharp, torch.tensor([2])), ordinal_nll(sharp, torch.tensor([4]))
    assert near < far
