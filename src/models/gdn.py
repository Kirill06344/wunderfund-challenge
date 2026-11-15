"""Gated DeltaNet (H16): матричная ассоциативная память вместо LSTM в residual-блоке.

Память головы — матрица S (Dk × Dv). На каждой строке: забыть долю (гейт α_t ∈ (0, 1)), стереть то, что было
записано под ключом k_t, и записать значение v_t с силой β_t (правило дельты); ответ — чтение запросом q_t:

    S_t = α_t S_{t−1} + k_t u_tᵀ,   u_t = β_t (v_t − α_t S_{t−1}ᵀ k_t),   o_t = S_tᵀ q_t.

Эквивалентно S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ (Yang, Kautz, Hatamizadeh, «Gated Delta Networks»,
ICLR 2025). `gated_delta_recurrent` — пошаговая форма: эталон и шаг инференса (T = 1). `gated_delta_chunk` — та же
рекурсия блоками по C строк для обучения: внутри блока u = T (βV − βγK S_0) с T = (I + A)⁻¹ (нижнетреугольная,
A_ti = β_t γ_t/γ_i k_tᵀ k_i при i < t, γ — накопленный α от начала блока), тогда
O = (γ ⊙ Q) S_0 + (M ⊙ QKᵀ) U и S_C = γ_C S_0 + (K ⊙ γ_C/γ)ᵀ U, M_ti = γ_t/γ_i при i ≤ t.
Совпадение форм проверяет тест; блок без короткой свёртки q/k/v из статьи (первая проверка механизма памяти).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import N_TARGETS, DistHead, StackBase
from .mlp import FFNBlock
from .residual import RMSNorm


def gated_delta_recurrent(q, k, v, g, beta, state):
    """q, k: (B, H, T, Dk), v: (B, H, T, Dv), g = log α и beta: (B, H, T), state: (B, H, Dk, Dv)."""
    outs = []
    for t in range(q.shape[2]):
        state = g[:, :, t, None, None].exp() * state
        k_t = k[:, :, t].unsqueeze(-2)                                   # (B, H, 1, Dk)
        u = beta[:, :, t, None, None] * (v[:, :, t].unsqueeze(-2) - k_t @ state)
        state = state + k_t.transpose(-1, -2) @ u
        outs.append(q[:, :, t].unsqueeze(-2) @ state)
    return torch.cat(outs, 2), state


def gated_delta_chunk(q, k, v, g, beta, state, chunk: int):
    """Та же рекурсия блоками по `chunk` строк; хвост T mod chunk — пошагово."""
    batch, heads, steps, dk = k.shape
    dv = v.shape[-1]
    n = steps // chunk
    outs = []
    if n:
        shape = (batch, heads, n, chunk)
        qc, kc, vc = (x[:, :, :n * chunk].reshape(*shape, x.shape[-1]) for x in (q, k, v))
        gc = g[:, :, :n * chunk].reshape(shape).cumsum(-1)               # log γ от начала блока
        bc = beta[:, :, :n * chunk].reshape(shape)
        lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
        decay = torch.where(lower, gc[..., :, None] - gc[..., None, :], float('-inf')).exp()   # M, ноль над диагональю
        strict = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril(-1)
        a = (bc[..., :, None] * (kc @ kc.transpose(-1, -2)) * decay).masked_fill(~strict, 0.0)
        eye = torch.eye(chunk, dtype=q.dtype, device=q.device)
        rhs = torch.cat([bc[..., None] * vc, (bc * gc.exp())[..., None] * kc], -1)
        solved = torch.linalg.solve_triangular(a + eye, rhs, upper=False, unitriangular=True)
        u0, w = solved[..., :dv], solved[..., dv:]
        qk = (qc @ kc.transpose(-1, -2)) * decay
        for c in range(n):
            u = u0[:, :, c] - w[:, :, c] @ state
            outs.append((qc[:, :, c] * gc[:, :, c, :, None].exp()) @ state + qk[:, :, c] @ u)
            last = gc[:, :, c, -1]
            state = (last.exp()[..., None, None] * state
                     + (kc[:, :, c] * (last[..., None] - gc[:, :, c]).exp()[..., None]).transpose(-1, -2) @ u)
    if steps > n * chunk:
        tail, state = gated_delta_recurrent(q[:, :, n * chunk:], k[:, :, n * chunk:], v[:, :, n * chunk:],
                                            g[:, :, n * chunk:], beta[:, :, n * chunk:], state)
        outs.append(tail)
    return torch.cat(outs, 2), state


def _l2norm(x, eps: float = 1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


class GatedDeltaMixer(nn.Module):
    """q/k/v = SiLU(W x), L2-нормированные q, k; α = exp(−exp(A_log)·softplus(W_a x + dt_bias)) (как в Mamba-2),
    β = σ(W_β x); выход головы — RMSNorm, затем гейт SiLU(W_g x) и проекция обратно в d_model."""

    def __init__(self, d_model: int, heads: int, head_dim: int, chunk: int = 64):
        super().__init__()
        inner = heads * head_dim
        self.heads, self.head_dim, self.chunk = heads, head_dim, chunk
        self.q = nn.Linear(d_model, inner, bias=False)
        self.k = nn.Linear(d_model, inner, bias=False)
        self.v = nn.Linear(d_model, inner, bias=False)
        self.gate = nn.Linear(d_model, inner, bias=False)
        self.beta = nn.Linear(d_model, heads)
        self.dt = nn.Linear(d_model, heads, bias=False)
        # Таймскейлы памяти: A ∈ [1, 16], dt ∈ [1e−3, 0.1] → α от ~0.2 до ~0.999 на старте (инициализация Mamba-2).
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1.0, 16.0)))
        dt = torch.exp(torch.empty(heads).uniform_(math.log(1e-3), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.norm = RMSNorm(head_dim)
        self.out = nn.Linear(inner, d_model, bias=False)

    def forward(self, x, state):
        steps = x.shape[1]
        # Батч — через −1: шаговый граф трассируется при батче 1, а прогон valid идёт многими посл. в ногу.
        split = lambda t: t.reshape(-1, steps, self.heads, self.head_dim).transpose(1, 2)   # (B, H, T, D)
        q = _l2norm(split(nn.functional.silu(self.q(x)))) / math.sqrt(self.head_dim)
        k = _l2norm(split(nn.functional.silu(self.k(x))))
        v = split(nn.functional.silu(self.v(x)))
        g = (-self.A_log.exp() * nn.functional.softplus(self.dt(x) + self.dt_bias)).transpose(1, 2)   # (B, H, T)
        beta = torch.sigmoid(self.beta(x)).transpose(1, 2)
        if steps == 1:
            o, state = gated_delta_recurrent(q, k, v, g, beta, state)
        else:
            o, state = gated_delta_chunk(q, k, v, g, beta, state, self.chunk)
        o = self.norm(o).transpose(1, 2).reshape(-1, steps, self.heads * self.head_dim)
        return self.out(o * nn.functional.silu(self.gate(x))), state


class GDNBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, head_dim: int, ffn: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = GatedDeltaMixer(d_model, heads, head_dim)
        self.ffn = FFNBlock(d_model, ffn)

    def forward(self, x, state):
        z, state = self.mixer(self.norm1(x), state)
        return self.ffn(x + z), state


class GDNStack(StackBase):
    """Как R (residual-блоки + FFN + распределительная голова, вход [x, Δx]), но вместо LSTM — Gated DeltaNet."""

    def __init__(self, layers: int = 1, d_model: int = 64, mem_heads: int = 4, head_dim: int = 32, ffn: int = 256,
                 dist_bins: int = 0, diff_input: bool = True):
        if not diff_input:
            raise ValueError('gdn: только с --diff-input (контроль — R + поток)')
        super().__init__(diff_input=True)
        self.heads, self.head_dim = mem_heads, head_dim
        self.inp = nn.Linear(self.input_width, d_model)
        self.blocks = nn.ModuleList(GDNBlock(d_model, mem_heads, head_dim, ffn) for _ in range(layers))
        self.reg_head = DistHead(d_model, dist_bins) if dist_bins else nn.Linear(d_model, N_TARGETS)

    @property
    def n_net_states(self) -> int:
        return len(self.blocks)

    @property
    def first_linear(self):
        raise NotImplementedError('gdn: --standardize не поддержан')

    def state_names(self) -> tuple:
        return tuple(f'memory_{i}' for i in range(len(self.blocks))) + self.trailing_state_names()

    def zero_state(self, batch: int, device) -> tuple:
        memory = tuple(torch.zeros((batch, self.heads, self.head_dim, self.head_dim), device=device)
                       for _ in self.blocks)
        return memory + self.trailing_zero_state(batch, device)

    def batch_zero_state(self, features) -> list:
        batch = features.shape[0]
        return ([features.new_zeros(batch, self.heads, self.head_dim, self.head_dim) for _ in self.blocks]
                + [features.new_zeros(batch, 1, features.shape[-1])])

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        x = self.inp(out)
        outgoing = []
        for i, block in enumerate(self.blocks):
            x, memory = block(x, states[i])
            outgoing.append(memory)
        return (self.reg_head(x), *outgoing, *trailing)
