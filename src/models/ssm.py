"""Диагональный линейный SSM как память на входе рекуррентной сети.

Мотив — из наших же замеров. `ema3` добавил к 112 сырым признакам их отклонения
от EMA на горизонтах 16/128/1024 (вход 448) и дал паритет; диагноз в PLAN был:
«GRU-128×2 сам по себе — 256 экспоненциальных накопителей с обучаемыми
постоянными времени, и 336 фиксированных ничего к ним не добавляют». Здесь
проверяется другая половина этого утверждения: что будет, если накопителей
станет не 256, а тысяча, и постоянные времени у них **обучаемые**.

Это дёшево именно потому, что рекурсия диагональная:

    x_t = a ⊙ x_{t-1} + u_t,   u_t = W_in · features_t

стоит O(d) на шаг, а не O(d²), как у GRU. За цену одного слоя GRU-128
(~49k умножений на шаг) можно держать 512–1024 канала памяти. Всё, что стоит
O(d²), — это проекции по краям, и их размер выбирается отдельно от глубины
памяти.

`a` параметризуем через постоянную времени: `a = exp(-1/tau)`, `tau` учится в
логарифме, поэтому всегда положительна, а `a` всегда в (0, 1) — устойчивость
рекурсии не нужно стеречь клипом. Инициализация log-равномерная по
`tau ∈ [tau_min, tau_max]`: часть каналов с рождения помнит единицы шагов,
часть — тысячи. Это та же идея, что в хроно-инициализации, но здесь она не
подталкивает градиент, а прямо задаёт горизонт, который от градиента не зависит.

Два режима прогона, как у `StackBase.augment`:
* T = 1 (экспорт и инференс) — прямо по формуле, четыре узла графа;
* T > 1 (обучение) — скан Хиллиса–Стила за log2(T) векторных операций.

Батчевому скореру рекурсию считают снаружи: она линейная, поэтому
воспроизводится тем же сканом по всей последовательности, а в граф приходит
уже посчитанной — ровно так, как устроен батчевый вариант `ema3`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import N_TARGETS, StackBase
from .recurrent import CELLS


def diagonal_scan(u, decay, state):
    """x_t = decay ⊙ x_{t-1} + u_t. (B, T, D) -> (B, T, D), плюс последнее x.

    `state` — (B, 1, D), продолжается между чанками и между строками.
    """
    steps = u.shape[1]
    if steps == 1:
        outgoing = decay * state + u
        return outgoing, outgoing
    running = u
    span = 1
    while span < steps:
        running = torch.cat([running[:, :span],
                             running[:, span:] + decay.pow(span) * running[:, :steps - span]], 1)
        span *= 2
    power = torch.arange(1, steps + 1, device=u.device, dtype=u.dtype).view(1, steps, 1)
    running = running + state * decay.pow(power)
    return running, running[:, -1:]


class SSMStack(StackBase):
    """Вход → проекция → диагональная память → смешивание → стек GRU → голова.

    Память конкатенируется с сырыми признаками, а не заменяет их: сырые колонки
    несут сигнал до 0.24 по взвешенному Пирсону (docs/results/data.md), терять их незачем.
    """

    def __init__(self, hidden: int = 128, layers: int = 2, state_dim: int = 512,
                 memory_out: int = 112, tau_min: float = 2.0, tau_max: float = 2048.0,
                 cell: str = 'gru', standardize: bool = False, ema_scales: tuple = (),
                 head_hidden: int = 0):
        if ema_scales:
            raise ValueError('--ema-scales и ssm вместе бессмысленны: '
                             'это два способа сделать одно и то же')
        super().__init__(standardize=standardize, ema_scales=())
        self.hidden = hidden
        self.state_dim = state_dim
        self.memory_out = memory_out
        self.cell = cell
        # Порядок создания подмодулей фиксирован — он задаёт порядок выборки из RNG.
        self.in_proj = nn.Linear(self.input_width, state_dim, bias=False)
        self.memory_proj = nn.Linear(state_dim, memory_out)
        self.cells = nn.ModuleList(
            CELLS[cell](self.input_width + memory_out if i == 0 else hidden,
                        hidden, batch_first=True)
            for i in range(layers))
        self.reg_head = self.make_head(hidden, head_hidden)
        # log-равномерные постоянные времени; параметр — log(tau), a = exp(-1/tau).
        log_tau = torch.linspace(float(np.log(tau_min)), float(np.log(tau_max)), state_dim)
        self.log_tau = nn.Parameter(log_tau)

    # ── контракт ────────────────────────────────────────────────────────────

    @property
    def decay(self):
        return torch.exp(-torch.exp(-self.log_tau)).view(1, 1, -1)

    @property
    def states_per_layer(self) -> int:
        return 2 if self.cell == 'lstm' else 1

    @property
    def n_net_states(self) -> int:
        return len(self.cells) * self.states_per_layer

    @property
    def first_linear(self):
        raise NotImplementedError('стандартизация сворачивается в первый слой, '
                                  'а у SSM их два (in_proj и cells[0]) — '
                                  'используйте --standardize только с gru/lstm')

    def state_names(self) -> tuple:
        names = []
        for i in range(len(self.cells)):
            names.append(f'hidden_{i}')
            if self.states_per_layer == 2:
                names.append(f'cell_{i}')
        return (*names, 'ssm')

    def zero_state(self, batch: int, device) -> tuple:
        shape = (1, batch, self.hidden)
        states = [torch.zeros(shape, device=device) for _ in range(self.n_net_states)]
        # Батч по нулевой оси — так в шаговом графе нет ни одного Transpose.
        return (*states, torch.zeros((batch, 1, self.state_dim), device=device))

    # ── прогон ──────────────────────────────────────────────────────────────

    def memory(self, features, state):
        """(B, T, вход), (B, 1, D) -> (B, T, memory_out), (B, 1, D)."""
        carried, outgoing = diagonal_scan(self.in_proj(features), self.decay, state)
        return torch.tanh(self.memory_proj(carried)), outgoing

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
        return self.reg_head(out), outgoing

    def forward(self, features, *states):
        out = features
        if self.standardize:
            out = (out - self.feat_shift) * self.feat_scale
        carried, next_ssm = self.memory(out, states[self.n_net_states])
        prediction, outgoing = self.forward_net(torch.cat([out, carried], -1), states)
        return (prediction, *outgoing, next_ssm)
