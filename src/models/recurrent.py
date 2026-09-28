"""Стек однослойных рекуррентных ячеек + линейная голова: GRU и LSTM.

Слои держим отдельными модулями (а не одним многослойным `nn.GRU`), чтобы
каждое состояние было своим входом и выходом графа: `solution.py` обязан
переносить их между строками сам.

Разница между ячейками — только в числе состояний на слой: у GRU одно (`h`),
у LSTM два (`h` и `c`). Всё остальное совпадает, поэтому реализация одна.
У LSTM на ту же ширину приходится четыре гейта вместо трёх, то есть примерно
на треть больше весов и такта: LSTM-112×2 ≈ GRU-128×2 по цене.

`milstm` — LSTM с multiplicative integration (Wu et al., 2016): предактивации гейтов
`α⊙Wx⊙Uh + β₁⊙Uh + β₂⊙Wx + b` вместо `Wx + Uh + b`. Вход и состояние взаимодействуют
внутри гейта, а не только складываются; параметров сверх LSTM — 3·4H.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import N_FEATURES, N_TARGETS, StackBase



@torch.jit.script
def _mi_scan(gain, shift, h, c, w_hh):
    """Цикл MI-LSTM по чанку. gain = α⊙Wx + β₁, shift = β₂⊙Wx + b: (B, T, 4H).

    Предактивация на шаге — `Uh ⊙ gain_t + shift_t`: всё, что зависит только от
    входа, посчитано заранее одним батчем, в цикле остаются матмул и поэлементное.
    """
    outs = []
    for t in range(gain.size(1)):
        g = torch.mm(h, w_hh.t()) * gain[:, t] + shift[:, t]
        i, f, n, o = g.chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(n)
        h = torch.sigmoid(o) * torch.tanh(c)
        outs.append(h)
    return torch.stack(outs, 1), h, c


class MILSTM(nn.Module):
    """Однослойная MI-LSTM с интерфейсом `nn.LSTM(batch_first=True)`.

    Имена и формы весов — как у `nn.LSTM` (`weight_ih_l0`, …, гейты i, f, g, o), и
    инициализируются они в том же порядке и из того же распределения: при α = 0,
    β = 1 это ровно LSTM с теми же весами, что у контроля при том же сиде. Старт —
    α = β₁ = β₂ = 1: LSTM плюс малый мультипликативный член (произведение двух
    малых проекций).

    При T = 1 (экспорт, инференс) шаг считается без jit — трассировка даёт плоский
    граф без Loop. Такой граф батчевый скорер не берёт (рекуррентность развёрнута
    в обычные узлы) — valid считать `tools/score_rowwise.py`.
    """

    def __init__(self, input_size: int, hidden_size: int, batch_first: bool = True):
        super().__init__()
        if not batch_first:
            raise ValueError('MILSTM: только batch_first')
        self.hidden_size = hidden_size
        gates = 4 * hidden_size
        self.weight_ih_l0 = nn.Parameter(torch.empty(gates, input_size))
        self.weight_hh_l0 = nn.Parameter(torch.empty(gates, hidden_size))
        self.bias_ih_l0 = nn.Parameter(torch.empty(gates))
        self.bias_hh_l0 = nn.Parameter(torch.empty(gates))
        bound = 1.0 / hidden_size ** 0.5
        for weight in (self.weight_ih_l0, self.weight_hh_l0, self.bias_ih_l0, self.bias_hh_l0):
            nn.init.uniform_(weight, -bound, bound)
        self.alpha = nn.Parameter(torch.ones(gates))
        self.beta1 = nn.Parameter(torch.ones(gates))
        self.beta2 = nn.Parameter(torch.ones(gates))

    def forward(self, x, state):
        h, c = state[0][0], state[1][0]
        wx = torch.matmul(x, self.weight_ih_l0.t())
        gain = self.alpha * wx + self.beta1
        shift = self.beta2 * wx + (self.bias_ih_l0 + self.bias_hh_l0)
        if x.shape[1] == 1:
            g = torch.matmul(h, self.weight_hh_l0.t()) * gain[:, 0] + shift[:, 0]
            i, f, n, o = g.chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(n)
            h = torch.sigmoid(o) * torch.tanh(c)
            out = h.unsqueeze(1)
        else:
            out, h, c = _mi_scan(gain, shift, h, c, self.weight_hh_l0)
        return out, (h.unsqueeze(0), c.unsqueeze(0))


CELLS = {'gru': nn.GRU, 'lstm': nn.LSTM, 'milstm': MILSTM}


class RecurrentStack(StackBase):
    def __init__(self, cell: str = 'gru', hidden: int = 128, layers: int = 2,
                 standardize: bool = False, ema_scales: tuple = (),
                 head_hidden: int = 0, dropout: float = 0.0, num_embed: str = '',
                 a7_embed: int = 0, a7_count: int = 0, side_mlp: int = 0, heads: int = 1,
                 dist_bins: int = 0):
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
        # Параллельная MLP-ветка по текущему шагу: голова видит [h_t, MLP(x̂_t)] —
        # текущий вход напрямую и нелинейно, в обход рекуррентности (в отличие от
        # fcN перед RNN и FFN residual-блока после неё). Создаётся после ячеек:
        # их веса при том же сиде те же, что у контроля; голова шире на side_mlp.
        self.side_mlp = side_mlp
        self.reg_head = self.make_head(hidden + side_mlp, head_hidden, heads, dist_bins)
        self.side = None
        if side_mlp:
            self.side = nn.Sequential(nn.Linear(N_FEATURES, side_mlp), nn.SiLU(),
                                      nn.Linear(side_mlp, side_mlp), nn.SiLU())
            # Стандартизация входа ветки: статистики train ставит трейнер.
            self.register_buffer('side_shift', torch.zeros(N_FEATURES))
            self.register_buffer('side_scale', torch.ones(N_FEATURES))
        self.build_embeddings(a7_count)

    # ── контракт ────────────────────────────────────────────────────────────

    @property
    def states_per_layer(self) -> int:
        return 1 if self.cell == 'gru' else 2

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

    def set_side_stats(self, shift, scale) -> None:
        with torch.no_grad():
            self.side_shift.copy_(torch.as_tensor(shift))
            self.side_scale.copy_(torch.as_tensor(scale))

    def forward_net(self, out, states):
        net_input = out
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
        if self.side is not None:
            # Первые 112 колонок подготовленного входа — сами признаки шага
            # (эмбеддинги и EMA-отклонения дописываются справа).
            current = (net_input[..., :N_FEATURES] - self.side_shift) * self.side_scale
            out = torch.cat([out, self.side(current)], -1)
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
