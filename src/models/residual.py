"""Residual-блоки с рекуррентной ячейкой внутри: вход → d_model → N × блок → голова.

Блок (pre-norm, как в трансформере, только вместо внимания по времени — RNN):

    x = x + Linear(hidden → d)(RNN(RMSNorm(x)))        # время
    x = x + Linear(ffn/2 → d)(GLU_SiLU(Linear(d → ffn)(RMSNorm(x))))   # по признакам

Отличие от `RecurrentStack` — не ширина, а форма: skip-связи и нормировка
дают глубокому стеку учиться как неглубокому, RNN шире потока `d_model`
(как `rnn_multiplier`), а FFN добавляет нелинейность на шаге без памяти.
Голый стек из 3 слоёв у нас проигрывал (docs/results/training.md), этот — не проверялся.

RMSNorm написан руками: `nn.RMSNorm` в opset 17 не экспортируется. Форма записи
подобрана под слияние узлов в ORT (такт — узлы, а не FLOPs, docs/results/latency.md);
своего Reshape нет — батчевый скорер делает оси графа динамическими без зашитых форм.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import DistHead, N_TARGETS, StackBase
from .recurrent import CELLS


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        # Pow → ReduceMean → Add → Sqrt → Div: ровно этот шаблон ORT сворачивает в один
        # узел SimplifiedLayerNormalization (с rsqrt и x·x — шесть узлов на норму).
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ResidualBlock(nn.Module):
    def __init__(self, cell: str, d_model: int, hidden: int, ffn: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.rnn = CELLS[cell](d_model, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, d_model)
        self.norm2 = RMSNorm(d_model)
        self.up = nn.Linear(d_model, ffn)
        self.down = nn.Linear(ffn // 2, d_model)


class ResidualStack(StackBase):
    def __init__(self, cell: str = 'lstm', hidden: int = 96, layers: int = 2,
                 d_model: int = 64, ffn: int = 256, standardize: bool = False,
                 num_embed: str = '', a7_embed: int = 0, a7_count: int = 0, dist_bins: int = 0):
        if cell not in CELLS:
            raise ValueError(f'неизвестная ячейка {cell!r}')
        if ffn % 2:
            raise ValueError('ffn делится пополам на значение и гейт')
        super().__init__(standardize=standardize, num_embed=num_embed, a7_embed=a7_embed)
        self.cell = cell
        self.hidden = hidden
        self.inp = nn.Linear(self.input_width, d_model)
        self.blocks = nn.ModuleList(ResidualBlock(cell, d_model, hidden, ffn)
                                    for _ in range(layers))
        # Распределительная голова (--dist) — та же, что у RecurrentStack; иначе прежний Linear.
        self.reg_head = DistHead(d_model, dist_bins) if dist_bins else nn.Linear(d_model, N_TARGETS)
        self.build_embeddings(a7_count)

    @property
    def states_per_layer(self) -> int:
        return 2 if self.cell == 'lstm' else 1

    @property
    def n_net_states(self) -> int:
        return len(self.blocks) * self.states_per_layer

    @property
    def first_linear(self):
        raise NotImplementedError('--standardize для res-* не поддержан')

    def state_names(self) -> tuple:
        names = []
        for i in range(len(self.blocks)):
            names.append(f'hidden_{i}')
            if self.states_per_layer == 2:
                names.append(f'cell_{i}')
        return tuple(names)

    def zero_state(self, batch: int, device) -> tuple:
        return tuple(torch.zeros((1, batch, self.hidden), device=device)
                     for _ in range(self.n_net_states))

    def forward_net(self, out, states):
        x = self.inp(out)
        outgoing = []
        for i, block in enumerate(self.blocks):
            z = block.norm1(x)
            if self.states_per_layer == 2:
                z, (h, c) = block.rnn(z, (states[2 * i], states[2 * i + 1]))
                outgoing += [h, c]
            else:
                z, h = block.rnn(z, states[i])
                outgoing.append(h)
            x = x + block.proj(z)
            # Два матмула с постоянными срезами весов вместо chunk: chunk в графе —
            # Shape/Gather/Slice на каждом шаге, срез параметра сворачивается в константу.
            z, half = block.norm2(x), block.down.in_features
            value = nn.functional.linear(z, block.up.weight[:half], block.up.bias[:half])
            gate = nn.functional.linear(z, block.up.weight[half:], block.up.bias[half:])
            x = x + block.down(value * nn.functional.silu(gate))
        return self.reg_head(x), outgoing

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        prediction, outgoing = self.forward_net(out, states)
        return (prediction, *outgoing, *trailing)
