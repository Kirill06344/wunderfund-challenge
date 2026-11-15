import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import build  # noqa: E402

# Маленькие версии всех архитектур реестра: тесты проверяют контракт, а не качество.
SMALL = {
    'gru': dict(arch='gru', hidden=8, layers=2),
    'lstm': dict(arch='lstm', hidden=8, layers=2),
    'lstm-ema': dict(arch='lstm', hidden=8, layers=1, ema_scales=(4.0, 16.0)),
    'lstm-ple': dict(arch='lstm', hidden=8, layers=1, num_embed='ple3'),
    'lstm-relu': dict(arch='lstm', hidden=8, layers=1, num_embed='relu2'),
    'lstm-plp': dict(arch='lstm', hidden=8, layers=1, num_embed='plp3'),
    'lstm-fc': dict(arch='lstm', hidden=8, layers=1, num_embed='fc6'),
    'milstm': dict(arch='milstm', hidden=8, layers=2),
    'lstm-side': dict(arch='lstm', hidden=8, layers=2, side_mlp=6),
    'lstm-heads': dict(arch='lstm', hidden=8, layers=1, head_hidden=4, heads=3),
    'lstm-dist': dict(arch='lstm', hidden=8, layers=2, dist_bins=5),
    'res-lstm-dist': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5),
    'lstm-a7': dict(arch='lstm', hidden=8, layers=1, a7_embed=3, a7_count=5),
    'res-lstm': dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8),
    'res-gru': dict(arch='res-gru', hidden=8, layers=1, d_model=6, ffn=8),
    'res-lstm-regime': dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8, dist_bins=5, dist_regime=True),
    'res-lstm-diff': dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8, dist_bins=5, diff_input=True),
    'res-lstm-cross': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                           cross_dim=3, cross_product=True),
    'res-lstm-cross-ctl': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5,
                               diff_input=True, cross_dim=3),
    'res-lstm-bin': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                         bin_mode='learned'),
    'res-lstm-bin-off': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                             bin_mode='off'),
    'res-lstm-clock': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                           clock_mode='use'),
    'res-lstm-clock-ctl': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                               clock_mode='ctl'),
    'res-lstm-cross-bin': dict(arch='res-lstm', hidden=8, layers=1, d_model=6, ffn=8, dist_bins=5, diff_input=True,
                               cross_dim=3, cross_product=True, bin_mode='fixed'),
    'res-lstm-vol': dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8, dist_bins=5, ema_scales=(4.0,),
                         vol_scales=(8.0, 32.0), vol_only=True),
    # Окно 4 — короче чанка теста переноса (32), окно 48 — длиннее.
    'res-lstm-attn': dict(arch='res-lstm', hidden=8, layers=2, d_model=6, ffn=8,
                          attn_window=4, attn_dim=5),
    'res-gru-attn-dist': dict(arch='res-gru', hidden=8, layers=1, d_model=6, ffn=8,
                              attn_window=48, attn_dim=5, dist_bins=5),
    'mamba': dict(arch='mamba', hidden=0, layers=2, d_model=6, expand=2, state=3, kernel=3),
    'mamba-dist': dict(arch='mamba', hidden=0, layers=1, d_model=6, expand=2, state=3, dist_bins=5),
    'ssm': dict(arch='ssm', hidden=8, layers=1, state_dim=8, memory_out=4),
    'tcn': dict(arch='tcn', hidden=8, layers=2, kernel=2),
    'mlp': dict(arch='mlp', hidden=16, layers=2, ema_scales=(4.0, 16.0)),
    'mlp-dist': dict(arch='mlp', hidden=16, layers=2, ema_scales=(4.0, 16.0), dist_bins=5),
    'mlp-res': dict(arch='mlp', hidden=16, layers=2, ema_scales=(4.0, 16.0), dist_bins=5, res_blocks=2, ffn=8),
    'mlp-vol': dict(arch='mlp', hidden=16, layers=2, ema_scales=(4.0, 16.0), vol_scales=(8.0, 32.0),
                    dist_bins=5),
    'event': dict(arch='event', hidden=16, layers=2, ema_scales=(4.0, 16.0), dist_bins=5, event_hidden=6,
                  event_in=4),
    'event-plain': dict(arch='event', hidden=16, layers=2, event_hidden=6, event_in=4),
    'gdn': dict(arch='gdn', hidden=0, layers=2, d_model=6, mem_heads=2, head_dim=4, ffn=8, dist_bins=5,
                diff_input=True),
    'slstm': dict(arch='slstm', hidden=0, layers=2, d_model=6, mem_heads=2, head_dim=4, ffn=8, dist_bins=5,
                  diff_input=True),
    'mlplob': dict(arch='mlplob', hidden=0, layers=2, window=5, d_model=6, time_hidden=4, feat_hidden=8, dist_bins=5),
}


def make_model(name):
    torch.manual_seed(0)
    spec = dict(SMALL[name])
    model = build(spec.pop('arch'), **spec)
    if getattr(model, 'num_embed', ''):
        k = model.embed_stat_rows
        lo = torch.linspace(-1, 1, k).view(k, 1).repeat(1, 112)
        model.set_embedding_stats(lo=lo, inv=torch.full((k, 112), 2.0))
    if hasattr(model.reg_head, 'set_values'):
        model.reg_head.set_values(torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0]))
    if getattr(model, 'side', None) is not None:
        model.set_side_stats(torch.linspace(-1, 1, 112), torch.full((112,), 2.0))
    if getattr(model, 'attn', None) is not None:
        # Выход внимания инициализирован нулём — без этого тесты проверяли бы тождество.
        for layer in model.attn:
            torch.nn.init.normal_(layer.out.weight)
            torch.nn.init.normal_(layer.lag_bias)
    if getattr(model, 'a7_linear', None) is not None:
        model.set_embedding_stats(a7_values=torch.linspace(-2, 2, SMALL[name]['a7_count']))
    return model.eval()


@pytest.fixture(params=sorted(SMALL))
def model_name(request):
    return request.param
