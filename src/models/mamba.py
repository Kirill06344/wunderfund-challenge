"""Селективный SSM (блок Mamba): вход → d_model → N × [x ← x + Mamba(RMSNorm(x))] → голова.

Блок (Mamba-1, расширение E = expand·d, состояние N на канал, свёртка K):

    u, g   = Linear(d → E)(z), Linear(d → E)(z)           # поток и гейт
    u      = SiLU(каузальная depthwise-свёртка_K(u))
    Δ, B, C = softplus(W_Δ u + b_Δ), W_B u, W_C u        # селективность: всё зависит от входа
    h_t    = exp(Δ ⊙ A) ⊙ h_{t-1} + Bᵀ ⊗ (Δ ⊙ u)          # (N, E), A < 0 — затухание
    y      = C · h_t + D ⊙ u
    out    = Linear(E → d)(y ⊙ SiLU(g))

Отличие от `ssm.py` (диагональный SSM 22.09, проиграл): там затухание фиксированное, здесь Δ, B, C
считаются из текущего входа, и модель на каждом шаге сама решает, что забыть и что записать.
Отличие от LSTM: рекурсия линейна по h (гейты не видят состояния) — зато состояние N·E, а не 96.

Состояния на блок (батч по нулевой оси, в шаговом графе нет Transpose от раскладки):
буфер свёртки `[batch, K−1, E]` и состояние `[batch, N, E]`. Низкоранговая проекция Δ из
оригинала свёрнута в одну матрицу E → E: при E = 128 это дешевле, чем два Gemm.

Два пути одной функции, как у TCN и внимания:
* T = 1 (экспорт, инференс) — шаг по формуле;
* T > 1 (обучение, батчевый граф) — свёртка K срезами и скан Хиллиса–Стила по (a, b) с оператором
  (a₂, b₂)∘(a₁, b₁) = (a₂a₁, a₂b₁ + b₂): log2(T) уровней, устойчиво (все a ∈ (0, 1), без exp(−ΣlogA)).

Батчевого графа нет: скан на 20 000 шагах держит log2(T) тензоров (T, N, E) и не помещается в память, а число
уровней зашивается при трассировке. Valid считается тем же шаговым графом, что уходит в сабмит, — много посл.
в ногу (`tools/score_batch.py`, режим lockstep).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import DistHead, N_TARGETS, StackBase
from .residual import RMSNorm


def selective_scan(a, b, h0):
    """h_t = a_t ⊙ h_{t−1} + b_t. a, b — (B, T, N, E), h0 — (B, N, E) → все h и последнее.

    Сдвиг на span — дополнением (b нулями, a единицами), а не срезом [:T − span]: уровень с span ≥ T
    остаётся тождеством, а не режет с другого края.
    """
    steps = a.shape[1]
    span = 1
    while span < steps:
        b_prev = torch.cat([torch.zeros_like(b[:, :span]), b[:, :-span]], 1)
        a_prev = torch.cat([torch.ones_like(a[:, :span]), a[:, :-span]], 1)
        b = b + a * b_prev
        a = a * a_prev
        span *= 2
    h = b + a * h0.unsqueeze(1)
    return h, h[:, -1]


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, expand: int = 2, state: int = 16, kernel: int = 4):
        super().__init__()
        inner = expand * d_model
        self.inner, self.state, self.kernel = inner, state, kernel
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * inner)
        self.conv_weight = nn.Parameter(torch.randn(kernel, inner) / math.sqrt(kernel))
        self.conv_bias = nn.Parameter(torch.zeros(inner))
        self.x_proj = nn.Linear(inner, inner + 2 * state)   # → Δ (E), B (N), C (N)
        self.out_proj = nn.Linear(inner, d_model)
        # A = −exp(A_log), инициализация S4D-real: A_n = −(n + 1); Δ — log-равномерно в [1e-3, 1e-1].
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32))
                                  .view(state, 1).repeat(1, inner))
        self.D = nn.Parameter(torch.ones(inner))
        dt = torch.exp(torch.rand(inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.x_proj.bias[:inner] = dt + torch.log(-torch.expm1(-dt))  # softplus⁻¹(dt)

    def step(self, z, conv_buf, h):
        """z (B, 1, d), conv_buf (B, K−1, E), h (B, N, E) → y (B, 1, d), buf, h."""
        E, N = self.inner, self.state
        u = nn.functional.linear(z, self.in_proj.weight[:E], self.in_proj.bias[:E])
        gate = nn.functional.linear(z, self.in_proj.weight[E:], self.in_proj.bias[E:])
        window = torch.cat([conv_buf, u], 1)                           # (B, K, E)
        u = nn.functional.silu((window * self.conv_weight).sum(1, keepdim=True) + self.conv_bias)
        dt = nn.functional.softplus(nn.functional.linear(u, self.x_proj.weight[:E], self.x_proj.bias[:E]))
        b = nn.functional.linear(u, self.x_proj.weight[E:E + N], self.x_proj.bias[E:E + N])
        c = nn.functional.linear(u, self.x_proj.weight[E + N:], self.x_proj.bias[E + N:])
        decay = torch.exp(dt * -torch.exp(self.A_log))                 # (B, N, E)
        h = decay * h + b.transpose(1, 2) * (dt * u)                   # (B, N, E)
        y = torch.matmul(c, h) + self.D * u                            # (B, 1, E)
        y = y * nn.functional.silu(gate)
        return nn.functional.linear(y, self.out_proj.weight, self.out_proj.bias), window[:, 1:], h

    def forward(self, x, conv_buf, h):
        z = self.norm(x)
        steps = x.shape[1]
        if steps == 1:
            out, conv_buf, h = self.step(z, conv_buf, h)
            return x + out, conv_buf, h
        E, N, K = self.inner, self.state, self.kernel
        u = nn.functional.linear(z, self.in_proj.weight[:E], self.in_proj.bias[:E])
        gate = nn.functional.linear(z, self.in_proj.weight[E:], self.in_proj.bias[E:])
        full = torch.cat([conv_buf, u], 1)                              # (B, K−1+T, E)
        conv = self.conv_bias + full[:, :steps] * self.conv_weight[0]
        for k in range(1, K):
            conv = conv + full[:, k:k + steps] * self.conv_weight[k]
        u = nn.functional.silu(conv)
        dt = nn.functional.softplus(nn.functional.linear(u, self.x_proj.weight[:E], self.x_proj.bias[:E]))
        b = nn.functional.linear(u, self.x_proj.weight[E:E + N], self.x_proj.bias[E:E + N])
        c = nn.functional.linear(u, self.x_proj.weight[E + N:], self.x_proj.bias[E + N:])
        decay = torch.exp(dt.unsqueeze(2) * -torch.exp(self.A_log))     # (B, T, N, E)
        inject = b.unsqueeze(3) * (dt * u).unsqueeze(2)                 # (B, T, N, E)
        hs, h = selective_scan(decay, inject, h)
        y = (c.unsqueeze(3) * hs).sum(2) + self.D * u                   # (B, T, E)
        y = y * nn.functional.silu(gate)
        out = nn.functional.linear(y, self.out_proj.weight, self.out_proj.bias)
        return x + out, full[:, full.shape[1] - (K - 1):], h


class MambaStack(StackBase):
    def __init__(self, d_model: int = 64, layers: int = 1, expand: int = 2, state: int = 16,
                 kernel: int = 4, dist_bins: int = 0):
        super().__init__()
        self.d_model = d_model
        self.inp = nn.Linear(self.input_width, d_model)
        self.blocks = nn.ModuleList(MambaBlock(d_model, expand, state, kernel) for _ in range(layers))
        self.norm_out = RMSNorm(d_model)
        self.reg_head = DistHead(d_model, dist_bins) if dist_bins else nn.Linear(d_model, N_TARGETS)

    @property
    def n_net_states(self) -> int:
        return 2 * len(self.blocks)

    @property
    def first_linear(self):
        raise NotImplementedError('--standardize для mamba не поддержан')

    def state_names(self) -> tuple:
        return tuple(name for i in range(len(self.blocks)) for name in (f'conv_{i}', f'ssm_{i}'))

    def zero_state(self, batch: int, device) -> tuple:
        states = []
        for block in self.blocks:
            states += [torch.zeros((batch, block.kernel - 1, block.inner), device=device),
                       torch.zeros((batch, block.state, block.inner), device=device)]
        return tuple(states)

    def batch_zero_state(self, features) -> list:
        batch = features.shape[0]
        states = []
        for block in self.blocks:
            states += [features.new_zeros(batch, block.kernel - 1, block.inner),
                       features.new_zeros(batch, block.state, block.inner)]
        return states

    def forward_net(self, out, states):
        x = self.inp(out)
        outgoing = []
        for i, block in enumerate(self.blocks):
            x, conv_buf, h = block(x, states[2 * i], states[2 * i + 1])
            outgoing += [conv_buf, h]
        return self.reg_head(self.norm_out(x)), outgoing

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        prediction, outgoing = self.forward_net(out, states)
        return (prediction, *outgoing, *trailing)
