"""Residual-блоки с рекуррентной ячейкой внутри: вход → d_model → N × блок → голова.

Блок (pre-norm, как в трансформере, только вместо внимания по времени — RNN):

    x = x + Linear(hidden → d)(RNN(RMSNorm(x)))        # время
    x = x + Linear(ffn/2 → d)(GLU_SiLU(Linear(d → ffn)(RMSNorm(x))))   # по признакам

Отличие от `RecurrentStack` — не ширина, а форма: skip-связи и нормировка
дают глубокому стеку учиться как неглубокому, RNN шире потока `d_model`
(как `rnn_multiplier`), а FFN добавляет нелинейность на шаге без памяти.
Голый стек из 3 слоёв у нас проигрывал (docs/results/training.md), этот — не проверялся.

Опционально (`attn_window > 0`) после RNN в каждом блоке — внимание по окну последних W шагов
потока (`WindowAttention`): прямой доступ к недавнему прошлому вместо одного сжатого состояния.

RMSNorm написан руками: `nn.RMSNorm` в opset 17 не экспортируется. Форма записи
подобрана под слияние узлов в ORT (такт — узлы, а не FLOPs, docs/results/latency.md);
своего Reshape нет — батчевый скорер делает оси графа динамическими без зашитых форм.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BIN_WINDOW, CLOCK_SCALES, DistHead, N_TARGETS, RegimeDistHead, StackBase

# Колонки PLE: 22 цены и 22 объёма i0 (FEATURE_COLUMNS 0…43) — как у напарника.
PLE_COLUMNS = tuple(range(44))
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


class WindowAttention(nn.Module):
    """Одна голова внимания по окну последних W шагов, включая текущий: x ← x + out(attn(norm(x))).

    Состояние — пары [ключ, значение] W последних шагов одним буфером `[batch, W, 2·dim]` (батч по
    нулевой оси, как у TCN: в шаговом графе нет Transpose), старые в начале окна. Позиция —
    обучаемое смещение логита на каждый лаг. Нулевой буфер до начала последовательности даёт
    логит = смещение и нулевой вклад — одинаково в обучении, построчно и в батчевом графе.

    Ключи и значения в одном буфере — ради узлов графа (такт — узлы, а не FLOPs): запрос
    дополнен нулями на половине значений, поэтому Σ(буфер·запрос) — это k·q; смесь окна —
    [Σπk, Σπv], и выходная проекция берёт только вторую половину. Один Gemm, один Concat и один
    Slice вместо двух; нулевые половины весов ORT сворачивает в константы.

    `out` инициализирован нулём: в начале обучения блок — тождество, модель стартует ровно как без
    внимания, а веса остальных слоёв при том же сиде те же (модули внимания создаются последними).

    Два пути одной функции, как у TCN: T = 1 — сдвиг окна и свёртка по нему; T > 1 — W срезов по
    `[буфер, пары]`, без unfold и Reshape: так батчевый граф экспортируется с динамическими осями.
    """

    def __init__(self, d_model: int, dim: int, window: int):
        super().__init__()
        self.window = window
        self.dim = dim
        self.scale = dim ** -0.5
        self.norm = RMSNorm(d_model)
        self.query = nn.Linear(d_model, dim)
        self.key = nn.Linear(d_model, dim)
        self.value = nn.Linear(d_model, dim)
        self.out = nn.Linear(dim, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.lag_bias = nn.Parameter(torch.zeros(window))  # по позиции окна: [старейший … текущий]

    def forward(self, x, pairs):
        z = self.norm(x)
        q_pad = self.query.weight.new_zeros(self.dim, self.query.in_features)
        # Масштаб — в веса запроса: ORT сворачивает произведение параметра на константу.
        q = nn.functional.linear(z, torch.cat([self.query.weight * self.scale, q_pad]),
                                 torch.cat([self.query.bias * self.scale, self.query.bias.new_zeros(self.dim)]))
        kv = nn.functional.linear(z, torch.cat([self.key.weight, self.value.weight]),
                                  torch.cat([self.key.bias, self.value.bias]))
        out_weight = torch.cat([self.out.weight.new_zeros(self.out.out_features, self.dim),
                                self.out.weight], 1)
        full = torch.cat([pairs, kv], 1)
        steps = x.shape[1]
        if steps == 1:
            window = full[:, 1:]
            logits = (window * q).sum(-1, keepdim=True) + self.lag_bias.view(1, -1, 1)
            mixed = (torch.softmax(logits, 1) * window).sum(1, keepdim=True)
            return x + nn.functional.linear(mixed, out_weight, self.out.bias), window
        if not torch.onnx.is_in_onnx_export():
            return self.banded(x, q, full, out_weight, steps)
        # Позиция окна i ↔ шаг t − (W − 1 − i); в `full` это срез [i + 1, i + 1 + T).
        logits = torch.stack([(full[:, i + 1:i + 1 + steps] * q).sum(-1)
                              for i in range(self.window)], -1) + self.lag_bias
        weights = torch.softmax(logits, -1)
        mixed = weights[..., :1] * full[:, 1:1 + steps]
        for i in range(1, self.window):
            mixed = mixed + weights[..., i:i + 1] * full[:, i + 1:i + 1 + steps]
        return (x + nn.functional.linear(mixed, out_weight, self.out.bias),
                full[:, full.shape[1] - self.window:])


    def banded(self, x, q, full, out_weight, steps):
        """Тот же T > 1 двумя матмулами по ленте вместо цикла по W позициям — для обучения.

        Шаг t видит в `full` индексы j = t + 1 … t + W (позиция окна j − t − 1); остальные логиты —
        −inf. Считается T × (W + T) логитов вместо T × W, но это два больших матмула вместо 2·W
        поэлементных проходов (на GPU цикл стоил ×9 к обучению B3). В граф не попадает: экспорт
        идёт циклом (ось T динамическая, лента T × (W + T) на 20 000 шагов не влезла бы в память).
        """
        logits = torch.matmul(q, full.transpose(1, 2))
        j = torch.arange(full.shape[1], device=x.device)
        lag = j.view(1, -1) - torch.arange(steps, device=x.device).view(-1, 1) - 1
        inside = (lag >= 0) & (lag < self.window)
        bias = self.lag_bias[lag.clamp(0, self.window - 1)].masked_fill(~inside, float('-inf'))
        mixed = torch.matmul(torch.softmax(logits + bias, -1), full)
        return (x + nn.functional.linear(mixed, out_weight, self.out.bias),
                full[:, full.shape[1] - self.window:])


class ResidualStack(StackBase):
    def __init__(self, cell: str = 'lstm', hidden: int = 96, layers: int = 2,
                 d_model: int = 64, ffn: int = 256, standardize: bool = False,
                 num_embed: str = '', a7_embed: int = 0, a7_count: int = 0, dist_bins: int = 0,
                 attn_window: int = 0, attn_dim: int = 32, diff_input: bool = False,
                 ema_scales: tuple = (), vol_scales: tuple = (), vol_only: bool = False,
                 dist_regime: bool = False, cross_dim: int = 0, cross_product: bool = False, bin_mode: str = '',
                 clock_mode: str = '', ple_k: int = 0, in_mlp: tuple = ()):
        if cell not in CELLS:
            raise ValueError(f'неизвестная ячейка {cell!r}')
        if ffn % 2:
            raise ValueError('ffn делится пополам на значение и гейт')
        if ema_scales and not vol_only:
            raise ValueError('res-*: EMA-вход только как скользящий масштаб (--vol-only)')
        super().__init__(standardize=standardize, num_embed=num_embed, a7_embed=a7_embed,
                         diff_input=diff_input, ema_scales=ema_scales, vol_scales=vol_scales, vol_only=vol_only,
                         cross_dim=cross_dim, cross_product=cross_product, bin_mode=bin_mode,
                         clock_mode=clock_mode)
        self.cell = cell
        self.hidden = hidden
        # Кодировщик входа (рецепт напарника): к [x, (Δx)] — PLE по PLE_K рампам на 44 колонки i0 (цены и объёмы),
        # центрированный средним train, и входной MLP с ReLU по всему этому, приклеенный сбоку: [enc, MLP(enc)].
        if (ple_k or in_mlp) and (ema_scales or num_embed or a7_embed or standardize or cross_dim or bin_mode
                                  or clock_mode):
            raise ValueError('--ple-i0/--in-mlp — без EMA-входа, эмбеддингов, стандартизации и веток H10/H23/H24')
        self.ple_k = int(ple_k)
        self.in_mlp = tuple(int(w) for w in in_mlp)
        self.enc_width = self.input_width + len(PLE_COLUMNS) * self.ple_k
        self.inp = nn.Linear(self.enc_width + (self.in_mlp[-1] if self.in_mlp else 0), d_model)
        self.blocks = nn.ModuleList(ResidualBlock(cell, d_model, hidden, ffn)
                                    for _ in range(layers))
        # Распределительная голова (--dist) — та же, что у RecurrentStack; иначе прежний Linear.
        # --dist-regime (H07): gate режима + условные распределения; ствол до неё — та же выборка из RNG.
        if dist_regime and not dist_bins:
            raise ValueError('--dist-regime — только с --dist')
        self.reg_head = (RegimeDistHead(d_model, dist_bins) if dist_regime
                         else DistHead(d_model, dist_bins) if dist_bins else nn.Linear(d_model, N_TARGETS))
        self.build_embeddings(a7_count)
        # Последними: без внимания выборка из RNG та же, что до его появления.
        self.attn_window = attn_window
        self.attn_dim = attn_dim
        self.attn = (nn.ModuleList(WindowAttention(d_model, attn_dim, attn_window)
                                   for _ in range(layers)) if attn_window else None)
        self.build_cross()
        self.build_bin()
        self.build_clock()
        # Кодировщик — последним: без него выборка весов ствола из RNG та же, что раньше.
        if self.ple_k:
            shape = (len(PLE_COLUMNS), self.ple_k)
            self.register_buffer('ple_lo', torch.zeros(shape))
            self.register_buffer('ple_iw', torch.ones(shape))
            self.register_buffer('ple_mu', torch.zeros(shape))
        self.mlp = None
        if self.in_mlp:
            widths = (self.enc_width, *self.in_mlp)
            self.mlp = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        # Масштаб признаков разный до ×74, у EMA-волатильности ещё больше: как у MLP — фиксированная
        # нормировка по статистикам train (`set_input_stats`). Буферы только при EMA-входе.
        if self.ema_scales:
            self.register_buffer('in_shift', torch.zeros(self.input_width))
            self.register_buffer('in_scale', torch.ones(self.input_width))

    def set_ple_stats(self, lo, iw, mu) -> None:
        with torch.no_grad():
            self.ple_lo.copy_(torch.as_tensor(lo))
            self.ple_iw.copy_(torch.as_tensor(iw))
            self.ple_mu.copy_(torch.as_tensor(mu))

    def encode(self, out):
        """[x, (Δx)] → [x, (Δx), PLE − μ, (MLP)]. PLE считается по x, округлённому до float16: train хранится во
        float16, сервер даёт float32, а края бинов дискретных колонок лежат ровно на их уровнях."""
        parts = [out]
        if self.ple_k:
            z = out[..., :len(PLE_COLUMNS)].half().float().unsqueeze(-1)
            codes = ((z - self.ple_lo) * self.ple_iw).clamp(0.0, 1.0) - self.ple_mu
            parts.append(codes.flatten(-2))
        enc = torch.cat(parts, -1) if len(parts) > 1 else out
        if self.mlp is None:
            return enc
        hidden = enc
        for layer in self.mlp:
            hidden = torch.relu(layer(hidden))
        return torch.cat([enc, hidden], -1)

    def set_input_stats(self, shift, scale) -> None:
        with torch.no_grad():
            self.in_shift.copy_(torch.as_tensor(shift))
            self.in_scale.copy_(torch.as_tensor(scale))

    @property
    def states_per_layer(self) -> int:
        return 2 if self.cell == 'lstm' else 1

    @property
    def n_rnn_states(self) -> int:
        return len(self.blocks) * self.states_per_layer

    @property
    def n_net_states(self) -> int:
        return self.n_rnn_states + (len(self.blocks) if self.attn is not None else 0)

    @property
    def first_linear(self):
        raise NotImplementedError('--standardize для res-* не поддержан')

    def state_names(self) -> tuple:
        names = []
        for i in range(len(self.blocks)):
            names.append(f'hidden_{i}')
            if self.states_per_layer == 2:
                names.append(f'cell_{i}')
        if self.attn is not None:
            names += [f'pairs_{i}' for i in range(len(self.blocks))]
        return tuple(names) + self.trailing_state_names()

    def zero_state(self, batch: int, device) -> tuple:
        rnn = tuple(torch.zeros((1, batch, self.hidden), device=device)
                    for _ in range(self.n_rnn_states))
        attn = () if self.attn is None else tuple(
            torch.zeros((batch, self.attn_window, 2 * self.attn_dim), device=device) for _ in self.blocks)
        return rnn + attn + self.trailing_zero_state(batch, device)

    def batch_zero_state(self, features) -> list:
        """Нулевые состояния внутри батчевого графа (`ZeroStateWrapper`): батч из входа."""
        batch = features.shape[0]
        rnn = [features.new_zeros(1, batch, self.hidden) for _ in range(self.n_rnn_states)]
        attn = [features.new_zeros(batch, self.attn_window, 2 * self.attn_dim)
                for _ in range(self.n_net_states - self.n_rnn_states)]
        prev = [features.new_zeros(batch, 1, features.shape[-1])] if self.diff_input else []
        mem = [features.new_zeros(batch, 1, self.cross_dim)] if self.cross_dim else []
        win = [features.new_zeros(batch, BIN_WINDOW - 1, features.shape[-1])] if self.bin_mode else []
        clock = ([features.new_zeros(batch, 1, features.shape[-1]),
                  features.new_zeros(batch, 1, features.shape[-1] * len(CLOCK_SCALES))] if self.clock_mode else [])
        return rnn + attn + prev + mem + win + clock

    def forward_net(self, out, states):
        if self.ema_scales:
            out = (out - self.in_shift) * self.in_scale
        if self.ple_k or self.mlp is not None:
            out = self.encode(out)
        x = self.inp(out)
        outgoing, attn_out = [], []
        for i, block in enumerate(self.blocks):
            z = block.norm1(x)
            if self.states_per_layer == 2:
                z, (h, c) = block.rnn(z, (states[2 * i], states[2 * i + 1]))
                outgoing += [h, c]
            else:
                z, h = block.rnn(z, states[i])
                outgoing.append(h)
            x = x + block.proj(z)
            if self.attn is not None:
                x, pairs = self.attn[i](x, states[self.n_rnn_states + i])
                attn_out.append(pairs)
            # Два матмула с постоянными срезами весов вместо chunk: chunk в графе —
            # Shape/Gather/Slice на каждом шаге, срез параметра сворачивается в константу.
            z, half = block.norm2(x), block.down.in_features
            value = nn.functional.linear(z, block.up.weight[:half], block.up.bias[:half])
            gate = nn.functional.linear(z, block.up.weight[half:], block.up.bias[half:])
            x = x + block.down(value * nn.functional.silu(gate))
        return self.reg_head(x), outgoing + attn_out

    def forward(self, features, *states):
        out, trailing = self.prepare_input(features, states)
        prediction, outgoing = self.forward_net(out, states)
        return (prediction, *outgoing, *trailing)
