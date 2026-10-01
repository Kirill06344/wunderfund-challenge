"""MLP без рекуррентности на причинных признаках: сырые 112 + отклонения от EMA.

Память модели — только EMA-состояние входного конвейера (`--ema-scales`), то есть
несколько экспонент с фиксированными спанами; всё остальное — функция текущей
строки. Другое семейство, чем RNN: у рекуррентных ячеек память учится, здесь она
задана руками, а нелинейность — только по признакам одного шага. Смысл —
разнообразие ансамбля: ошибки RNN между собой коррелируют на 0.976…0.986.

Колонки различаются по масштабу до ×74, а EMA-отклонения ещё сильнее, поэтому на
входе стоит фиксированная нормировка по статистикам train (`set_input_stats`,
считает трейнер). В графе это два узла; вшивать в первый слой не стали — у MLP
нет общего с RNN `first_linear`, а два узла на 560 чисел ничего не стоят.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import N_TARGETS, DistHead, StackBase
from .residual import RMSNorm


class FFNBlock(nn.Module):
    """x + down(GLU_SiLU(up(RMSNorm(x)))) — FFN-половина блока R, без RNN."""

    def __init__(self, width: int, ffn: int):
        super().__init__()
        if ffn % 2:
            raise ValueError('ffn делится пополам на значение и гейт')
        self.norm = RMSNorm(width)
        self.up = nn.Linear(width, ffn)
        self.down = nn.Linear(ffn // 2, width)

    def forward(self, x):
        # Срезы весов вместо chunk — как в ResidualStack, ради свёртки в ORT.
        z, half = self.norm(x), self.down.in_features
        value = nn.functional.linear(z, self.up.weight[:half], self.up.bias[:half])
        gate = nn.functional.linear(z, self.up.weight[half:], self.up.bias[half:])
        return x + self.down(value * nn.functional.silu(gate))


class MLPStack(StackBase):
    def __init__(self, hidden: int = 512, layers: int = 2, ema_scales: tuple = (),
                 dropout: float = 0.0, dist_bins: int = 0, res_blocks: int = 0, ffn: int = 256,
                 vol_scales: tuple = ()):
        if not ema_scales:
            raise ValueError('mlp без памяти бессмысленен: задайте --ema-scales')
        super().__init__(standardize=False, ema_scales=ema_scales, vol_scales=vol_scales)
        self.dropout = dropout
        widths = [self.input_width] + [max(8, hidden // 4 ** i) for i in range(layers)]
        body = []
        for a, b in zip(widths, widths[1:]):
            body += [nn.Linear(a, b), nn.ReLU()]
            if dropout > 0:
                body.append(nn.Dropout(dropout))
        self.body = nn.Sequential(*body)
        # Глубина без потери обучаемости: residual FFN-блоки на выходе тела (--mlp-res).
        self.blocks = nn.Sequential(*(FFNBlock(widths[-1], ffn) for _ in range(res_blocks)))
        # Распределительная голова (--dist) — та же, что у RecurrentStack; иначе прежний Linear.
        self.reg_head = DistHead(widths[-1], dist_bins) if dist_bins else nn.Linear(widths[-1], N_TARGETS)
        self.register_buffer('in_shift', torch.zeros(self.input_width))
        self.register_buffer('in_scale', torch.ones(self.input_width))

    def set_input_stats(self, shift, scale) -> None:
        with torch.no_grad():
            self.in_shift.copy_(torch.as_tensor(shift))
            self.in_scale.copy_(torch.as_tensor(scale))

    @property
    def n_net_states(self) -> int:
        return 0

    @property
    def first_linear(self):
        raise NotImplementedError('mlp: --standardize не нужен, нормировка своя')

    def state_names(self) -> tuple:
        return self.ema_state_names()

    def zero_state(self, batch: int, device) -> tuple:
        return self.ema_zero_state(batch, device)

    def forward_net(self, out, states):
        out = (out - self.in_shift) * self.in_scale
        return self.reg_head(self.blocks(self.body(out))), []

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        prediction, _ = self.forward_net(out, states)
        return (prediction, *trailing)
