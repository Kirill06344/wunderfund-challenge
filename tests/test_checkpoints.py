"""Экспорт должен восстанавливать ту же архитектуру и прогноз из лога обучения."""
import json

import pytest
import torch

from conftest import SMALL, make_model
from src.checkpoints import load_model


@pytest.mark.parametrize('name', [
    'lstm-dist', 'res-lstm-dist', 'res-lstm-regime', 'res-lstm-diff',
    'res-lstm-cross', 'res-lstm-cross-ctl', 'res-lstm-bin', 'res-lstm-bin-off',
    'res-lstm-cross-bin', 'res-lstm-vol', 'res-gru-attn-dist',
    'mlp-dist', 'mlp-res', 'mlp-vol', 'mlplob', 'event', 'ssm', 'tcn',
])
def test_checkpoint_roundtrip(tmp_path, name):
    model = make_model(name)
    spec = SMALL[name]
    args = dict(arch=spec['arch'], hidden=spec.get('hidden', 8), layers=spec['layers'])
    renames = {'res_blocks': 'mlp_res', 'window': 'lob_window',
               'time_hidden': 'lob_time_hidden', 'feat_hidden': 'ffn'}
    for key, value in spec.items():
        if key == 'dist_bins':
            args['dist'] = True
        elif key in ('ema_scales', 'vol_scales'):
            args[key] = ','.join(map(str, value))
        else:
            args[renames.get(key, key)] = value
    (tmp_path / 'training_log.json').write_text(json.dumps({'args': args}))
    torch.save(model.state_dict(), tmp_path / 'model_swa.pt')

    restored = load_model(tmp_path, 'model_swa')
    assert not restored.training
    torch.manual_seed(11)
    x = torch.randn(2, 37, 112)
    with torch.no_grad():
        expected = model(x, *model.zero_state(2, 'cpu'))
        actual = restored(x, *restored.zero_state(2, 'cpu'))
    assert model.state_names() == restored.state_names()
    assert len(expected) == len(actual)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
