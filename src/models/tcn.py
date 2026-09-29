"""Каузальная свёрточная сеть (TCN): память конечной длины вместо рекуррентной.

Зачем: все наши модели рекуррентные, их прогнозы коррелируют на 0.97–0.98,
и третий участник ансамбля из того же семейства почти ничего не добавляет
(results, 25.09). Непохожий вход уже окупился: GRU с EMA-входами при 0.6762
в одиночку почти догнала в тройке GRU-128 с 0.6806. У TCN непохожа сама
память — окно фиксированной длины, без затухания, каждый прошлый шаг
в окне доступен напрямую.

Слой: `x ← x + relu(W · [x_{t-(K-1)d}, …, x_{t-d}, x_t] + b)`, дилатации
`K^i` — при K = 4 и четырёх слоях окно 256 шагов.

Инференс построчный, поэтому состояние слоя — буфер его последних `(K-1)·d`
входов, `[batch, span, C]` (батч по нулевой оси, как у SSM: в шаговом графе
нет Transpose). Каждый узел шагового графа стоит ~0.65 мкс (docs/results/latency.md),
поэтому слой собран в восемь узлов: Concat, Gather отводов, Reshape, MatMul,
Add, Relu, Add, Slice. Два пути одной и той же функции:

* T = 1 (экспорт) — отводы одним Gather из `[буфер, x]`, свёртка как Linear;
* T > 1 (обучение и батчевый граф) — `conv1d` с дилатацией по тому же
  `[буфер, x]`, без паддинга.

Батчевый граф (`export_batch_onnx`) состояний не принимает: нулевой буфер
создаётся внутри, и свёртка идёт по всей последовательности сразу. Нулевой
буфер на старте — ровно то, что делает построчный путь после сброса.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import N_FEATURES, StackBase


class TCNStack(StackBase):
    def __init__(self, hidden: int = 96, layers: int = 4, kernel: int = 4,
                 standardize: bool = False, ema_scales: tuple = (), head_hidden: int = 0):
        if ema_scales:
            raise ValueError('tcn и --ema-scales вместе не собраны')
        super().__init__(standardize=standardize, ema_scales=())
        self.hidden = hidden
        self.kernel = kernel
        self.dilations = tuple(kernel ** i for i in range(layers))
        # Порядок создания подмодулей фиксирован — он задаёт выборку из RNG.
        self.in_proj = nn.Linear(N_FEATURES, hidden)
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, kernel, dilation=d)
                                   for d in self.dilations)
        self.reg_head = self.make_head(hidden, head_hidden)

    # ── контракт ────────────────────────────────────────────────────────────

    def spans(self):
        return tuple((self.kernel - 1) * d for d in self.dilations)

    @property
    def n_net_states(self) -> int:
        return len(self.convs)

    @property
    def first_linear(self):
        raise NotImplementedError('--standardize для tcn не собран')

    def state_names(self) -> tuple:
        return tuple(f'buffer_{i}' for i in range(len(self.convs)))

    def zero_state(self, batch: int, device) -> tuple:
        return tuple(torch.zeros((batch, span, self.hidden), device=device)
                     for span in self.spans())

    def batch_zero_state(self, features) -> list:
        """Нулевые буферы внутри батчевого графа (`ZeroStateWrapper`): батч из входа."""
        return [features.new_zeros(features.shape[0], span, self.hidden) for span in self.spans()]

    @property
    def receptive_field(self) -> int:
        return 1 + sum(self.spans())

    # ── прогон ──────────────────────────────────────────────────────────────

    def layer(self, conv, dilation, x, buffer):
        """(B, T, C), (B, span, C) -> (B, T, C), (B, span, C)."""
        span = buffer.shape[1]
        full = torch.cat([buffer, x], 1)
        if x.shape[1] == 1:
            # Отводы [0, d, …, (K-1)d] из окна длины span + 1; порядок совпадает
            # с порядком ядра conv1d: отвод k умножается на weight[:, :, k].
            taps = torch.arange(0, span + 1, dilation, device=x.device)
            window = full.index_select(1, taps).reshape(x.shape[0], 1, -1)
            weight = conv.weight.permute(0, 2, 1).reshape(conv.out_channels, -1)
            out = F.linear(window, weight, conv.bias)
        else:
            out = conv(full.transpose(1, 2)).transpose(1, 2)
        return x + torch.relu(out), full[:, full.shape[1] - span:]

    def forward_net(self, out, states):
        outgoing = []
        for conv, dilation, buffer in zip(self.convs, self.dilations, states):
            out, buffer = self.layer(conv, dilation, out, buffer)
            outgoing.append(buffer)
        return self.reg_head(out), outgoing

    def forward(self, features, *states):
        out = features
        if self.standardize:
            out = (out - self.feat_shift) * self.feat_scale
        prediction, outgoing = self.forward_net(self.in_proj(out), states)
        return (prediction, *outgoing)


class ZeroStateWrapper(nn.Module):
    """Батчевый граф: вся последовательность за вызов, состояния нулевые внутри.

    Для моделей, чьё состояние — не только op RNN (буферы TCN, окно внимания `res-*`): их
    `batch_zero_state(features)` строит нули с батчем из входа.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return self.model(features, *self.model.batch_zero_state(features))[0]
