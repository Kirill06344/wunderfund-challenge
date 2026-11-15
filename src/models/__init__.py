"""Реестр архитектур.

Добавить новую — значит написать наследника `StackBase` (контракт описан там)
и вписать фабрику сюда. Параметры CLI и восстановления checkpoint задаются
в train.py и checkpoints.py; поддержку C-экспорта проверять отдельно в cexport.py.
"""
from __future__ import annotations

from .base import N_FEATURES, N_TARGETS, DistHead, MultiHead, RegimeDistHead, SplitHead, StackBase
from .recurrent import CELLS, RecurrentStack
from .event import EventStack
from .mamba import MambaStack
from .mlp import MLPStack
from .mlplob import MLPLOBStack
from .gdn import GDNStack
from .slstm import SLSTMStack
from .residual import ResidualStack
from .ssm import SSMStack, diagonal_scan
from .tcn import TCNStack, ZeroStateWrapper

ARCHITECTURES = ('gru', 'lstm', 'milstm', 'ssm', 'ssm-lstm', 'tcn', 'res-lstm', 'res-gru', 'mlp', 'mamba', 'event', 'mlplob', 'gdn', 'slstm')


def build(arch: str, hidden: int, layers: int, standardize: bool = False,
          ema_scales: tuple = (), head_hidden: int = 0, dropout: float = 0.0,
          num_embed: str = '', a7_embed: int = 0, a7_count: int = 0, side_mlp: int = 0,
          heads: int = 1, dist_bins: int = 0, **extra) -> StackBase:
    """`extra` — ключи, специфичные для архитектуры (`state_dim`, `memory_out`…)."""
    if arch in CELLS:
        if extra:
            raise ValueError(f'{arch} не принимает {sorted(extra)}')
        return RecurrentStack(cell=arch, hidden=hidden, layers=layers,
                              standardize=standardize, ema_scales=ema_scales,
                              head_hidden=head_hidden, dropout=dropout,
                              num_embed=num_embed, a7_embed=a7_embed, a7_count=a7_count,
                              side_mlp=side_mlp, heads=heads, dist_bins=dist_bins)
    if arch == 'mamba':
        if standardize or ema_scales or head_hidden or dropout or num_embed or a7_embed or side_mlp or heads > 1:
            raise ValueError('mamba: только --d-model, --layers, --mamba-expand, --mamba-state, --dist')
        return MambaStack(layers=layers, dist_bins=dist_bins, **extra)
    if arch == 'event':
        if standardize or head_hidden or dropout or num_embed or a7_embed or side_mlp or heads > 1 \
                or set(extra) - {'vol_scales', 'event_hidden', 'event_in'}:
            raise ValueError('event: только --hidden, --layers, --ema-scales, --vol-scales, --event-hidden, '
                             '--event-in, --dist')
        return EventStack(hidden=hidden, layers=layers, ema_scales=ema_scales, dist_bins=dist_bins, **extra)
    if arch == 'slstm':
        if standardize or ema_scales or head_hidden or dropout or num_embed or a7_embed or side_mlp or heads > 1 \
                or set(extra) - {'d_model', 'ffn', 'mem_heads', 'head_dim', 'diff_input'}:
            raise ValueError('slstm: только --layers, --d-model, --ffn, --gdn-heads, --gdn-head-dim, --diff-input, --dist')
        return SLSTMStack(layers=layers, dist_bins=dist_bins, **extra)
    if arch == 'gdn':
        if standardize or ema_scales or head_hidden or dropout or num_embed or a7_embed or side_mlp or heads > 1 \
                or set(extra) - {'d_model', 'ffn', 'mem_heads', 'head_dim', 'diff_input'}:
            raise ValueError('gdn: только --layers, --d-model, --ffn, --gdn-heads, --gdn-head-dim, --diff-input, --dist')
        return GDNStack(layers=layers, dist_bins=dist_bins, **extra)
    if arch == 'mlplob':
        if standardize or ema_scales or head_hidden or dropout or num_embed or a7_embed or side_mlp or heads > 1 \
                or set(extra) - {'window', 'd_model', 'time_hidden', 'feat_hidden'}:
            raise ValueError('mlplob: только --lob-window, --d-model, --layers, --lob-time-hidden, --ffn, --dist')
        return MLPLOBStack(layers=layers, dist_bins=dist_bins, **extra)
    if side_mlp or heads > 1 or (dist_bins and not arch.startswith('res-') and arch != 'mlp'):
        raise ValueError(f'{arch}: --side-mlp и --heads есть только у gru/lstm/milstm, --dist — ещё у res-* и mlp')
    if arch == 'mlp':
        if standardize or head_hidden or num_embed or a7_embed or set(extra) - {'res_blocks', 'ffn', 'vol_scales'}:
            raise ValueError('mlp: только --hidden, --layers, --ema-scales, --vol-scales, --dropout, --mlp-res, --ffn')
        return MLPStack(hidden=hidden, layers=layers, ema_scales=ema_scales, dropout=dropout,
                        dist_bins=dist_bins, **extra)
    if arch in ('res-lstm', 'res-gru'):
        if (ema_scales and not extra.get('vol_only')) or head_hidden or dropout or standardize:
            # standardize свернуть некуда: у res нет общего с RNN first_linear, и
            # экспорт упал бы уже после обучения.
            raise ValueError(f'{arch}: без --ema-scales/--head-hidden/--dropout/--standardize')
        return ResidualStack(cell=arch[4:], hidden=hidden, layers=layers, ema_scales=ema_scales,
                             standardize=standardize, num_embed=num_embed,
                             a7_embed=a7_embed, a7_count=a7_count, **extra, dist_bins=dist_bins)
    if num_embed or a7_embed:
        raise ValueError(f'{arch}: эмбеддинги входа есть только у gru/lstm')
    if dropout:
        raise ValueError(f'{arch}: dropout есть только у gru/lstm')
    if arch in ('ssm', 'ssm-lstm'):
        return SSMStack(hidden=hidden, layers=layers,
                        cell='lstm' if arch == 'ssm-lstm' else 'gru',
                        standardize=standardize, ema_scales=ema_scales,
                        head_hidden=head_hidden, **extra)
    if arch == 'tcn':
        return TCNStack(hidden=hidden, layers=layers, standardize=standardize,
                        ema_scales=ema_scales, head_hidden=head_hidden, **extra)
    raise ValueError(f'неизвестная архитектура {arch!r}, есть {ARCHITECTURES}')


__all__ = ['ARCHITECTURES', 'EventStack', 'MambaStack', 'GDNStack', 'MLPLOBStack', 'SLSTMStack', 'MLPStack', 'N_FEATURES', 'N_TARGETS', 'RecurrentStack', 'ResidualStack',
           'RegimeDistHead', 'SSMStack', 'SplitHead', 'StackBase', 'TCNStack', 'ZeroStateWrapper', 'build',
           'diagonal_scan']
