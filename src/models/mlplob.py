"""MLPLOB (H22): MLP-смешивание окна последних строк по времени и по признакам, без attention и рекуррентности.

Вход строки — [x, Δx] (224) с фиксированной нормировкой по статистикам train (`set_input_stats`, как у Md);
каждая строка проецируется в D, окно последних W строк (W × D) проходит L блоков: смешивание по моментам окна
(MLP W → Ht → W на каждый признак) и по признакам (MLP D → Hf → D на каждый момент), оба с RMSNorm и остатком;
затем окно целиком (W·D) — в распределительную голову. Память — только окно: состояние `lwin` (B, W − 1, 224) из
нормированных строк плюс `prev` для Δx. Кандидат на замену Md: другой способ видеть историю, чем EMA-сводки.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import N_FEATURES, N_TARGETS, DistHead, StackBase
from .residual import RMSNorm


class MixBlock(nn.Module):
    """x + MLP по оси окна, затем x + MLP по оси признаков; x — (…, W, D)."""

    def __init__(self, window: int, width: int, time_hidden: int, feat_hidden: int):
        super().__init__()
        self.norm_t = RMSNorm(width)
        self.time_up = nn.Linear(window, time_hidden)
        self.time_down = nn.Linear(time_hidden, window)
        self.norm_f = RMSNorm(width)
        self.feat_up = nn.Linear(width, feat_hidden)
        self.feat_down = nn.Linear(feat_hidden, width)

    def forward(self, x):
        z = self.norm_t(x).transpose(-1, -2)                       # (…, D, W)
        x = x + self.time_down(nn.functional.silu(self.time_up(z))).transpose(-1, -2)
        return x + self.feat_down(nn.functional.silu(self.feat_up(self.norm_f(x))))


class MLPLOBStack(StackBase):
    def __init__(self, window: int = 16, d_model: int = 32, layers: int = 2, time_hidden: int = 32,
                 feat_hidden: int = 64, dist_bins: int = 0):
        super().__init__(diff_input=True)
        self.window = window
        self.width = 2 * N_FEATURES
        self.proj = nn.Linear(self.width, d_model)
        self.blocks = nn.ModuleList(MixBlock(window, d_model, time_hidden, feat_hidden) for _ in range(layers))
        self.reg_head = DistHead(window * d_model, dist_bins) if dist_bins else nn.Linear(window * d_model, N_TARGETS)
        self.register_buffer('in_shift', torch.zeros(self.width))
        self.register_buffer('in_scale', torch.ones(self.width))

    def set_input_stats(self, shift, scale) -> None:
        with torch.no_grad():
            self.in_shift.copy_(torch.as_tensor(shift))
            self.in_scale.copy_(torch.as_tensor(scale))

    def stat_input(self, x):
        """[x, Δx] посл. с нулевого состояния — по нему трейнер считает нормировку (`augmented_statistics`)."""
        return self.prepare_input(x, (torch.zeros(1, 1, N_FEATURES, device=x.device),))[0]

    @property
    def n_net_states(self) -> int:
        return 0

    @property
    def first_linear(self):
        raise NotImplementedError('mlplob: нормировка своя')

    def state_names(self) -> tuple:
        return ('prev', 'lwin')

    def zero_state(self, batch: int, device) -> tuple:
        return (torch.zeros((batch, 1, N_FEATURES), device=device),
                torch.zeros((batch, self.window - 1, self.width), device=device))

    def batch_zero_state(self, features) -> list:
        batch = features.shape[0]
        return [features.new_zeros(batch, 1, N_FEATURES), features.new_zeros(batch, self.window - 1, self.width)]

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)        # [x, Δx], хвост — prev
        z = (out - self.in_shift) * self.in_scale
        full = torch.cat([states[1], z], 1)                         # (B, W − 1 + T, 224)
        e = self.proj(full)
        steps = z.shape[1]
        # Окно строки t — строки t … t + W − 1 полного ряда; на шаге (T = 1) это весь ряд.
        x = e.unsqueeze(1) if steps == 1 else e.unfold(1, self.window, 1).transpose(-1, -2)  # (B, T, W, D)
        for block in self.blocks:
            x = block(x)
        prediction = self.reg_head(x.flatten(-2))
        return (prediction, *trailing, full[:, full.shape[1] - (self.window - 1):])
