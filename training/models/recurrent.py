"""Стек однослойных рекуррентных ячеек + линейная голова: GRU и LSTM.

Слои держим отдельными модулями (а не одним многослойным `nn.GRU`), чтобы
каждое состояние было своим входом и выходом графа: `solution.py` обязан
переносить их между строками сам.

Разница между ячейками — только в числе состояний на слой: у GRU одно (`h`),
у LSTM два (`h` и `c`). Всё остальное совпадает, поэтому реализация одна.
У LSTM на ту же ширину приходится четыре гейта вместо трёх, то есть примерно
на треть больше весов и такта: LSTM-112×2 ≈ GRU-128×2 по цене.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import N_TARGETS, StackBase

CELLS = {'gru': nn.GRU, 'lstm': nn.LSTM}


class RecurrentStack(StackBase):
    def __init__(self, cell: str = 'gru', hidden: int = 128, layers: int = 2,
                 standardize: bool = False, ema_scales: tuple = (),
                 head_hidden: int = 0, dropout: float = 0.0, num_embed: str = '',
                 a7_embed: int = 0, a7_count: int = 0):
        if cell not in CELLS:
            raise ValueError(f'неизвестная ячейка {cell!r}, есть {sorted(CELLS)}')
        super().__init__(standardize=standardize, ema_scales=ema_scales,
                         num_embed=num_embed, a7_embed=a7_embed)
        self.cell = cell
        self.hidden = hidden
        # Dropout на выходе каждого слоя (между слоями и перед головой); только в
        # обучении, в графе его нет. При 0 RNG не трогается — прошлые прогоны те же.
        self.dropout = dropout
        # Порядок создания подмодулей фиксирован: сначала ячейки, потом голова.
        # Он определяет порядок выборки из RNG, то есть весь прогон при данном сиде.
        self.cells = nn.ModuleList(
            CELLS[cell](self.input_width if i == 0 else hidden, hidden, batch_first=True)
            for i in range(layers))
        self.reg_head = self.make_head(hidden, head_hidden)
        self.build_embeddings(a7_count)

    # ── контракт ────────────────────────────────────────────────────────────

    @property
    def states_per_layer(self) -> int:
        return 2 if self.cell == 'lstm' else 1

    @property
    def n_net_states(self) -> int:
        return len(self.cells) * self.states_per_layer

    @property
    def first_linear(self):
        return self.cells[0]

    def state_names(self) -> tuple:
        names = []
        for i in range(len(self.cells)):
            names.append(f'hidden_{i}')
            if self.states_per_layer == 2:
                names.append(f'cell_{i}')
        return (*names, *self.ema_state_names())

    def zero_state(self, batch: int, device) -> tuple:
        shape = (1, batch, self.hidden)
        states = [torch.zeros(shape, device=device)
                  for _ in range(self.n_net_states)]
        return (*states, *self.ema_zero_state(batch, device))

    # ── прогон ──────────────────────────────────────────────────────────────

    def forward_net(self, out, states):
        outgoing = []
        for i, layer in enumerate(self.cells):
            if self.states_per_layer == 2:
                h, c = states[2 * i], states[2 * i + 1]
                out, (h, c) = layer(out, (h, c))
                outgoing += [h, c]
            else:
                out, h = layer(out, states[i])
                outgoing.append(h)
            if self.dropout > 0 and self.training:
                out = nn.functional.dropout(out, self.dropout, training=True)
        if self.aux_head is not None and self.training:
            self.last_aux = self.aux_head(out)
        return self.reg_head(out), outgoing

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        prediction, outgoing = self.forward_net(out, states)
        # Порядок выходов повторяет порядок входов (состояния сети, затем EMA),
        # поэтому `prediction, *states = model(x, *states)` переносит состояния
        # между чанками, не разбираясь, что там внутри.
        return (prediction, *outgoing, *trailing)

    # ── инициализация под длинную память ────────────────────────────────────

    def chrono_init(self, max_timescale: float, generator: torch.Generator):
        """Смещения удерживающего гейта по log-равномерным таймскейлам.

        В `nn.GRU` гейты идут (r, z, n) и `h_t = (1−z)·n + z·h_{t−1}`, поэтому
        большое смещение z удерживает состояние: юнит с `b_z = log(T)` помнит
        порядка T шагов. У `nn.LSTM` порядок (i, f, g, o), и удерживает
        forget-гейт — он стоит в том же срезе `[size:2·size]`, так что код
        общий. Семантика чуть другая: у LSTM нет связки `(1−z)`, вход и
        удержание независимы.
        """
        with torch.no_grad():
            for layer in self.cells:
                size = layer.hidden_size
                timescale = torch.rand(size, generator=generator) * np.log(max_timescale - 1)
                layer.bias_hh_l0[size:2 * size] = timescale
                layer.bias_ih_l0[size:2 * size] = 0.0
