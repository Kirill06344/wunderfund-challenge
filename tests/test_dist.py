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
