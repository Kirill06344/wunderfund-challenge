"""sLSTM (H16, xLSTM): LSTM с экспоненциальным входным гейтом, стабилизатором и нормирующим состоянием.

Beck и др., «xLSTM: Extended Long Short-Term Memory», 2024. На голову (рекуррентная матрица блочно-диагональная):

    [z̃, ĩ, f̃, õ] = W x_t + R h_{t−1} + b,   log f = log σ(f̃),   m_t = max(log f + m_{t−1}, ĩ),
    i' = exp(ĩ − m_t),   f' = exp(log f + m_{t−1} − m_t),   c_t = f' c_{t−1} + i' tanh(z̃),   n_t = f' n_{t−1} + i',
    h_t = σ(õ) ⊙ c_t / n_t.

Экспоненциальный вход позволяет резко переписать память по важному событию, стабилизатор m держит exp в границах,
n нормирует память. Параллельной формы нет: обучение — цикл по строкам чанка (`torch.jit.script`), шаг инференса
(T = 1) — та же функция без компиляции; совпадение проверяет тест. Блок как у R: RMSNorm → sLSTM → RMSNorm головы →
проекция в d_model, остаток; затем FFN. Состояния h, c, n, m — (B, 1, hidden) на блок.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .base import N_TARGETS, DistHead, StackBase
from .mlp import FFNBlock
from .residual import RMSNorm

SLSTM_EPS = 1e-6


def slstm_steps(pre: torch.Tensor, rec: torch.Tensor, h: torch.Tensor, c: torch.Tensor, n: torch.Tensor,
                m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """pre: (B, T, 4, H, D) — входная часть гейтов [z, i, f, o]; rec: (H, D, 4·D); h, c, n, m: (B, H, D)."""
    heads, dim = h.shape[1], h.shape[2]
    outs: List[torch.Tensor] = []
    for t in range(pre.shape[1]):
        r = (h.unsqueeze(-2) @ rec).squeeze(-2).reshape(-1, heads, 4, dim).transpose(1, 2)   # (B, 4, H, D)
        g = pre[:, t] + r
        log_f = torch.nn.functional.logsigmoid(g[:, 2])
        m_new = torch.maximum(log_f + m, g[:, 1])
        i_p = torch.exp(g[:, 1] - m_new)
        f_p = torch.exp(log_f + m - m_new)
        c = f_p * c + i_p * torch.tanh(g[:, 0])
        n = f_p * n + i_p
        m = m_new
        h = torch.sigmoid(g[:, 3]) * c / (n + 1e-6)   # = SLSTM_EPS: TorchScript не видит глобальных float
        outs.append(h)
    return torch.stack(outs, 1), h, c, n, m


slstm_scan = torch.jit.script(slstm_steps)


class SLSTMCell(nn.Module):
    def __init__(self, d_model: int, heads: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        hidden = heads * head_dim
        self.w = nn.Linear(d_model, 4 * hidden)
        # Рекуррентные веса с нуля (как в xLSTM): связь по времени модель выучит сама; гейт забывания со сдвигом
        # 3…6 — долгая память на старте, вход без сдвига.
        self.rec = nn.Parameter(torch.zeros(heads, head_dim, 4 * head_dim))
        with torch.no_grad():
            bias = self.w.bias.view(4, heads, head_dim)
            bias.zero_()
            bias[2] = torch.linspace(3.0, 6.0, hidden).view(heads, head_dim)

    def forward(self, x, h, c, n, m):
        steps = x.shape[1]
        pre = self.w(x).reshape(-1, steps, 4, self.heads, self.head_dim)
        split = lambda s: s.reshape(-1, self.heads, self.head_dim)
        fn = slstm_steps if steps == 1 or torch.onnx.is_in_onnx_export() else slstm_scan
        out, h, c, n, m = fn(pre, self.rec, split(h), split(c), split(n), split(m))
        flat = lambda s: s.reshape(-1, 1, self.heads * self.head_dim)
        return out, flat(h), flat(c), flat(n), flat(m)                    # out: (B, T, H, D)


class SLSTMBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, head_dim: int, ffn: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.cell = SLSTMCell(d_model, heads, head_dim)
        self.head_norm = RMSNorm(head_dim)
        self.proj = nn.Linear(heads * head_dim, d_model)
        self.ffn = FFNBlock(d_model, ffn)

    def forward(self, x, h, c, n, m):
        out, h, c, n, m = self.cell(self.norm1(x), h, c, n, m)
        z = self.head_norm(out).reshape(-1, x.shape[1], out.shape[2] * out.shape[3])
        return self.ffn(x + self.proj(z)), h, c, n, m


class SLSTMStack(StackBase):
    """Как R (residual-блок + FFN + распределительная голова, вход [x, Δx]), но вместо LSTM — sLSTM."""

    def __init__(self, layers: int = 1, d_model: int = 64, mem_heads: int = 4, head_dim: int = 24, ffn: int = 256,
                 dist_bins: int = 0, diff_input: bool = True):
        if not diff_input:
            raise ValueError('slstm: только с --diff-input (контроль — R + поток)')
        super().__init__(diff_input=True)
        self.hidden = mem_heads * head_dim
        self.inp = nn.Linear(self.input_width, d_model)
        self.blocks = nn.ModuleList(SLSTMBlock(d_model, mem_heads, head_dim, ffn) for _ in range(layers))
        self.reg_head = DistHead(d_model, dist_bins) if dist_bins else nn.Linear(d_model, N_TARGETS)

    @property
    def n_net_states(self) -> int:
        return 4 * len(self.blocks)

    @property
    def first_linear(self):
        raise NotImplementedError('slstm: --standardize не поддержан')

    def state_names(self) -> tuple:
        return tuple(f'{s}_{i}' for i in range(len(self.blocks)) for s in ('sh', 'sc', 'sn', 'sm')) \
            + self.trailing_state_names()

    def zero_state(self, batch: int, device) -> tuple:
        return tuple(torch.zeros((batch, 1, self.hidden), device=device)
                     for _ in range(self.n_net_states)) + self.trailing_zero_state(batch, device)

    def batch_zero_state(self, features) -> list:
        batch = features.shape[0]
        return ([features.new_zeros(batch, 1, self.hidden) for _ in range(self.n_net_states)]
                + [features.new_zeros(batch, 1, features.shape[-1])])

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        x = self.inp(out)
        outgoing = []
        for i, block in enumerate(self.blocks):
            x, *nxt = block(x, *states[4 * i:4 * i + 4])
            outgoing += nxt
        return (self.reg_head(x), *outgoing, *trailing)
