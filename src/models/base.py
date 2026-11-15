"""Контракт, которому обязана подчиняться любая архитектура этого проекта.

Инференс построчный: платформа зовёт `predict(row)` по одной строке, состояние
переносим сами, на смене последовательности обнуляем. Поэтому архитектура —
это **чистая функция** `(features, *states) -> (prediction, *next_states)`
с O(1) работой на шаг, и ничего больше. Всё, что ниже по конвейеру, про
конкретную сеть не знает:

* `export_onnx` берёт имена состояний из `state_names()` и формы из
  `zero_state()`;
* `submission/solution.py` читает раскладку **из графа** — сколько угодно
  состояний, любых форм и имён (`[spec for spec in session.get_inputs()
  if spec.name != 'features']`), поэтому новая архитектура не требует
  ни строчки правок в сабмите;
* `tools/score_batch.py` так же выводит раскладку из графа.

Единственное жёсткое требование к порядку: **выходы идут в том же порядке,
что входы**, иначе позиционный zip в `solution.py` перепутает буферы.

Здесь же живёт общий входной конвейер — стандартизация и отклонения от EMA, —
потому что он не зависит от того, что стоит за ним.

Порядок создания подмодулей в `__init__` наследника менять нельзя: веса
инициализируются из глобального RNG, и любая перестановка меняет прогон при
том же сиде. Буферы этого класса RNG не трогают (`zeros`/`ones`/`tensor`),
поэтому `super().__init__()` первым вызовом безопасен.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

N_FEATURES = 112
I0_WIDTH = 52  # колонки i0 — 0…51, i1 — 52…103 (utils.FEATURE_COLUMNS)
CROSS_KEEP = 15.0 / 16.0  # β EMA потока i1 в ветке H10
BIN_WINDOW, BIN_EPS, BIN_CLIP = 32, 1e-6, 8.0  # окно, eps и клип z ветки BiN (H23)
CLOCK_SCALES, CLOCK_LOG = (16.0, 256.0), math.log1p(20000.0)  # горизонты частот и нормировка возраста (H24)
N_TARGETS = 2
A7_INDEX = 111  # a7 в utils.FEATURE_COLUMNS: дискретный, 108 значений на valid
PLP_DIM = 4     # выходов на колонку у `plpK`


class SplitHead(nn.Module):
    """По своему нелинейному считывателю на каждый таргет, ствол общий.

    Сейчас оба таргета обязаны быть линейными функциями одного вектора
    состояния. Здесь это ограничение снимается: каждый достаёт из состояния
    свою нелинейную комбинацию. Расчёт на то, что t0 слабее t1 на всех
    восемнадцати прогонах (0.6734 против 0.6816, docs/results/training.md), а линейная
    пересборка голов постфактум уже проверена и дала −0.0001 — значит
    линейно там выжато всё.
    """

    def __init__(self, hidden: int, head_hidden: int):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, head_hidden), nn.Tanh(),
                          nn.Linear(head_hidden, 1))
            for _ in range(N_TARGETS))

    def forward(self, out):
        return torch.cat([head(out) for head in self.heads], -1)


class MultiHead(nn.Module):
    """K нелинейных голов на общем стволе, выход — их среднее.

    Каждая голова учится на свой лосс (трейнер берёт `last_heads` в обучении и
    усредняет MSE по головам), поэтому это ансамбль считывателей, а не одна
    широкая голова: усреднение K независимо обученных голов снижает разброс.
    В графе — среднее K выходов.
    """

    def __init__(self, hidden: int, head_hidden: int, heads: int):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, head_hidden), nn.SiLU(),
                          nn.Linear(head_hidden, N_TARGETS))
            for _ in range(heads))
        self.last_heads = None

    def forward(self, out):
        each = torch.stack([head(out) for head in self.heads])
        if self.training:
            self.last_heads = each
        return each.mean(0)


class DistHead(nn.Module):
    """Распределение по дискретным значениям таргета вместо точечного прогноза.

    Таргеты — целое число × единица инструмента (4 инструмента, 63 значения после клипа ±2),
    поэтому голова выдаёт по таргету V логитов над словарём значений `values` (буфер, его
    ставит трейнер по train). Учится кросс-энтропией на всех строках — и на строках с y = 0,
    которые в weighted MSE не дают градиента вовсе. Точечный прогноз — оптимум взвешенного
    Пирсона с весами |y|: E[|y|·y | x] / E[|y| | x] = Σπ·|v|·v / Σπ·|v|. Выход (…, 2), как у
    обычной головы, — экспорт, скореры и `solution.py` его не отличают.
    """

    def __init__(self, hidden: int, bins: int):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(hidden, bins) for _ in range(N_TARGETS))
        self.register_buffer('values', torch.zeros(bins))
        # tilted (`--dist-loss tilted`): голова учит сразу взвешенное распределение q ∝ |v|·π — CE с весом
        # строки |y| по ненулевым корзинам, — и прогноз — просто Σq·v. Флаг лежит в state_dict, поэтому
        # экспорт, собирающий модель по чекпойнту, его не теряет.
        self.tilted = False
        self.register_buffer('tilted_flag', torch.zeros(()))
        self.last_logits = None

    def set_values(self, values) -> None:
        with torch.no_grad():
            self.values.copy_(torch.as_tensor(values, dtype=torch.float32))

    def set_tilted(self, tilted: bool) -> None:
        self.tilted = bool(tilted)
        self.tilted_flag.fill_(float(tilted))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + 'tilted_flag'
        state_dict.setdefault(key, torch.zeros(()))   # чекпойнты до 02.10 — обычная голова
        self.tilted = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, out):
        logits = [head(out) for head in self.heads]
        if self.training:
            self.last_logits = logits
        if self.tilted:
            keep = self.values != 0
            values = self.values[keep].unsqueeze(-1)
            return torch.cat([torch.matmul(torch.softmax(logit[..., keep], -1), values)
                              for logit in logits], -1)
        weight = self.values.abs().unsqueeze(-1)            # (V, 1): |v|
        moment = (self.values.abs() * self.values).unsqueeze(-1)   # (V, 1): |v|·v
        preds = []
        for logit in logits:
            prob = torch.softmax(logit, -1)
            preds.append(torch.matmul(prob, moment) / (torch.matmul(prob, weight) + 1e-6))
        return torch.cat(preds, -1)

    def fused(self) -> 'FusedDistHead':
        """Та же голова для инференса в 7 узлов графа вместо 13 (см. FusedDistHead)."""
        return FusedDistHead(self)


class FusedDistHead(nn.Module):
    """Декодирование DistHead, свёрнутое для шагового графа: по таргету Gemm → Softmax → MatMul.

    Σπ·|v|·v / Σπ·|v| = Σ softmax(l + log|v|)·v по корзинам с v ≠ 0: вес |v| уходит в смещение
    логитов, нулевая корзина выпадает (её вклад в обе суммы — ноль). 7 узлов вместо 13, формы
    динамические (Reshape запёк бы размер батча). Отличие от DistHead — только отсутствие
    ε = 1e-6 в знаменателе. У tilted-головы log|v| не добавляется: она уже выдаёт q ∝ |v|·π.
    Только для экспорта.
    """

    def __init__(self, head: DistHead):
        super().__init__()
        keep = head.values != 0
        values = head.values[keep]
        shift = torch.zeros_like(values) if head.tilted else values.abs().log()
        self.heads = nn.ModuleList()
        for h in head.heads:
            lin = nn.Linear(h.in_features, int(keep.sum()))
            with torch.no_grad():
                lin.weight.copy_(h.weight[keep])
                lin.bias.copy_(h.bias[keep] + shift)
            self.heads.append(lin)
        self.register_buffer('values', values.clone().unsqueeze(-1))

    def forward(self, out):
        return torch.cat([torch.matmul(torch.softmax(h(out), -1), self.values) for h in self.heads], -1)


# Режимы пары (docs/results/data.md, «три режима»): ход вверх t0 > 0, ход вниз t1 > 0, хода нет — обе ≤ 0.
# Обе стороны > 0 в train не встречаются ни разу. Носитель условного распределения стороны k в режиме r:
# True — только v > 0, False — только v ≤ 0. Режим определён знаком меток, поэтому это определение, а не модель.
REGIME_POSITIVE = ((True, False), (False, True), (False, False))


class RegimeDistHead(nn.Module):
    """Совместная голова (H07): общий gate режима и условные распределения сторон внутри режима.

    P(r | h) — softmax на 3 режима; π_rk(v | h) — softmax по корзинам словаря, ограниченный носителем режима
    (REGIME_POSITIVE). Маргиналь стороны π_k = Σ_r P(r)·π_rk, прогноз — тот же оптимум взвешенного Пирсона, что
    у DistHead: Σπ_k·|v|·v / Σπ_k·|v|. Знаменатели складываются по режимам до деления, а не уже декодированные
    условные средние по P(r). Маргиналь может быть любой с P(t0 > 0) + P(t1 > 0) ≤ 1 — это верно в данных,
    так что ограничения на прогноз голова не вносит; меняется обучение: лосс — совместное
    −log P(r) − log π_r0(y0) − log π_r1(y1), gate учат все строки, а не две маргинали по отдельности.
    """

    def __init__(self, hidden: int, bins: int):
        super().__init__()
        self.gate = nn.Linear(hidden, len(REGIME_POSITIVE))
        self.heads = nn.ModuleList(nn.Linear(hidden, bins)
                                   for _ in range(len(REGIME_POSITIVE) * N_TARGETS))   # индекс r·2 + k
        self.register_buffer('values', torch.zeros(bins))
        self.register_buffer('support', torch.zeros(len(REGIME_POSITIVE), N_TARGETS, bins))   # 0 / −1e9
        self.last_logits = None

    def set_values(self, values) -> None:
        with torch.no_grad():
            self.values.copy_(torch.as_tensor(values, dtype=torch.float32))
            positive = self.values > 0
            for r, sides in enumerate(REGIME_POSITIVE):
                for k, pos in enumerate(sides):
                    keep = positive if pos else ~positive
                    self.support[r, k] = torch.where(keep, 0.0, -1e9)

    def regime_index(self, label_bins):
        """Номер режима по корзинам меток (…, 2) — по знаку значения словаря, как маска носителя."""
        up = self.values[label_bins[..., 0]] > 0
        down = self.values[label_bins[..., 1]] > 0
        return torch.where(up, 0, torch.where(down, 1, 2))

    def forward(self, out):
        gate = self.gate(out)
        cond = [[self.heads[r * N_TARGETS + k](out) + self.support[r, k] for k in range(N_TARGETS)]
                for r in range(len(REGIME_POSITIVE))]
        if self.training:
            self.last_logits = (gate, cond)
        regime = torch.softmax(gate, -1)
        weight = self.values.abs().unsqueeze(-1)                       # (V, 1): |v|
        moment = (self.values.abs() * self.values).unsqueeze(-1)       # (V, 1): |v|·v
        preds = []
        for k in range(N_TARGETS):
            marginal = sum(regime[..., r:r + 1] * torch.softmax(cond[r][k], -1)
                           for r in range(len(REGIME_POSITIVE)))
            preds.append(torch.matmul(marginal, moment) / (torch.matmul(marginal, weight) + 1e-6))
        return torch.cat(preds, -1)


class StackBase(nn.Module):
    """Входной конвейер плюс контракт состояний. Сама сеть — в наследнике."""

    def __init__(self, standardize: bool = False, ema_scales: tuple = (),
                 num_embed: str = '', a7_embed: int = 0, vol_scales: tuple = (), diff_input: bool = False,
                 vol_only: bool = False, cross_dim: int = 0, cross_product: bool = False, bin_mode: str = '',
                 clock_mode: str = ''):
        super().__init__()
        # Часы событий (`--clock-mode`, H24): на колонку — log1p(строк с её последнего изменения)/CLOCK_LOG и EMA
        # индикатора изменения на горизонтах CLOCK_SCALES. Изменение — по значениям, округлённым до float16: train
        # хранится во float16, valid и сервер — float32, иначе на инференсе событий больше, чем в обучении.
        # `ctl` — та же ветка × 0 (контроль с той же шириной и весами), `use` — включена. Состояния `cage`, `crate`.
        if clock_mode not in ('', 'ctl', 'use'):
            raise ValueError(f'--clock-mode: ctl или use, а не {clock_mode!r}')
        if clock_mode and not diff_input:
            raise ValueError('--clock-mode — только с --diff-input')
        self.clock_mode = clock_mode
        # Причинная BiN (`--bin-mode`, H23): к входу — ветка 112 по окну последних BIN_WINDOW строк (включая
        # текущую): z = clip((x − mean)/sqrt(var + eps)), затем `learned` — γ_t·z + β_t и нормировка того же z по
        # каналам строки γ_f·ẑ + β_f, смешанные λ; `fixed` — только z (параметры заморожены в тождестве);
        # `off` — ветка × 0 (контроль с той же шириной и весами). Окно — состояние `nwin` (B, W − 1, 112).
        if bin_mode not in ('', 'off', 'fixed', 'learned'):
            raise ValueError(f'--bin-mode: off, fixed или learned, а не {bin_mode!r}')
        if bin_mode and not diff_input:
            raise ValueError('--bin-mode — только с --diff-input')
        self.bin_mode = bin_mode
        # Ветка i1 → i0 (`--cross-dim`, H10): проекция текущей i0 [x, Δx] → K, причинная EMA (β = 15/16)
        # проекции потока i1 Δx → K; на вход сети — [p0, m_{t−1}, gate·p0 ⊙ m_{t−1}]. Контроль
        # (`cross_product` выкл.) — та же ширина и те же веса, слот произведения умножен на 0.
        # Модули ветки создаёт `build_cross()` после ствола.
        if cross_dim and not diff_input:
            raise ValueError('--cross-dim — только с --diff-input')
        self.cross_dim = cross_dim
        self.cross_product = cross_product
        self.cross_i0 = None
        self.cross_i1 = None
        # Только масштаб (`--vol-only`): к сырым признакам — одна EMA-волатильность, без отклонений от EMA
        # (отклонения у RNN давали паритет). Уровень EMA первой шкалы живёт в состоянии лишь ради |x − EMA|.
        self.vol_only = vol_only
        # Поток (`--diff-input`): к 112 признакам строки — их приращения Δx_t = x_t − x_{t−1}, стационарный
        # «поток ордеров» по каждой колонке. Прошлая строка — состояние `prev` (нули в начале посл.).
        self.diff_input = diff_input
        if diff_input and (ema_scales or num_embed or a7_embed or standardize):
            raise ValueError('--diff-input — без EMA-входа, эмбеддингов и стандартизации')
        self.ema_scales = tuple(float(s) for s in ema_scales)
        # EMA-волатильность (`--vol-scales`): EMA от |x − EMA| самой короткой шкалы, по 112 на
        # шкалу — режим посл. без уровня признака. Живёт в том же состоянии `ema` после EMA-шкал.
        self.vol_scales = tuple(float(s) for s in vol_scales)
        if self.vol_scales and (not self.ema_scales or self.ema_scales[0] != min(self.ema_scales)):
            raise ValueError('--vol-scales: нужна --ema-scales, самая короткая шкала — первой')
        if vol_only and not self.vol_scales:
            raise ValueError('--vol-only без --vol-scales бессмыслен')
        # Эмбеддинг чисел: к 112 сырым признакам добавляется нелинейное
        # преобразование каждой колонки по отдельности. `pleK` — кусочно-линейное
        # кодирование по K квантильным бинам колонки (без параметров: первый слой
        # сети сам собирает из бинов свою кривую на колонку); `reluK` — K
        # обучаемых relu(a·x̂ + b) на колонку по стандартизованному x̂. У каждой
        # колонки своё неизвестное преобразование анонимизации, а первый слой
        # рекуррентной ячейки линеен по входу — распрямлять его приходится внутри.
        # `plpK` — исправленный ple (28.09): ple8 недоучивался — 896 входов в [0, 1]
        # без центрирования насыщали гейты. Здесь коды бинов центрированы (−0.5…0.5)
        # и сжаты обучаемой проекцией K → PLP_DIM на колонку с ReLU (PLE-Linear-ReLU).
        # `fcN` — нелинейный кросс-колоночный энкодер SiLU(Linear(112 → N)) по
        # стандартизованному входу: колонки смешиваются до рекуррентности.
        # Параметры создаются в `build_embeddings()` после всех модулей сети,
        # чтобы веса ствола выбирались из RNG как в контроле.
        if ema_scales and (num_embed or a7_embed):
            raise ValueError('эмбеддинги входа с --ema-scales не поддержаны')
        if standardize and (num_embed or a7_embed):
            raise ValueError('эмбеддинги входа с --standardize не поддержаны')
        self.num_embed = num_embed
        self.embed_kind = num_embed.rstrip('0123456789')
        self.embed_k = int(num_embed[len(self.embed_kind):] or 0)
        if self.embed_kind not in ('', 'ple', 'relu', 'plp', 'fc') or (num_embed and self.embed_k < 1):
            raise ValueError(f'--num-embed: pleK, reluK, plpK или fcN, а не {num_embed!r}')
        self.a7_embed = a7_embed
        self.num_embed_params = None
        self.plp_weight = None
        self.plp_bias = None
        self.fc_in = None
        self.a7_linear = None
        # Буферы заполняет трейнер статистиками train (`set_embedding_stats`).
        # Только при включённом эмбеддинге: иначе у старых чекпойнтов не
        # хватило бы ключей в state_dict.
        if num_embed:
            self.register_buffer('embed_lo', torch.zeros(self.embed_stat_rows, N_FEATURES))
            self.register_buffer('embed_inv', torch.ones(self.embed_stat_rows, N_FEATURES))
        if a7_embed:
            self.register_buffer('a7_values', torch.zeros(1))
        # Буферы, а не параметры: статистики фиксированы данными и не учатся.
        # При экспорте они вшиваются в веса и из графа исчезают.
        self.standardize = standardize
        self.register_buffer('feat_shift', torch.zeros(N_FEATURES))
        self.register_buffer('feat_scale', torch.ones(N_FEATURES))
        # `keep = 1 - alpha` по одному числу на шкалу, растянутое на 112 признаков:
        # все шкалы живут одним тензором (B, T, 336), чтобы в шаговом графе было
        # пять узлов на весь препроцессинг, а не по четыре на шкалу.
        keep = torch.tensor([1.0 - 1.0 / s for s in self.ema_scales], dtype=torch.float32)
        self.register_buffer('ema_keep', keep.repeat_interleave(N_FEATURES).view(1, 1, -1))
        if self.vol_scales:
            vkeep = torch.tensor([1.0 - 1.0 / s for s in self.vol_scales], dtype=torch.float32)
            self.register_buffer('vol_keep', vkeep.repeat_interleave(N_FEATURES).view(1, 1, -1))
        # Голова вспомогательных горизонтов. Её нет при сборке: она навешивается
        # после `__init__` (`attach_aux`), поэтому веса ствола при том же сиде
        # выбираются из RNG ровно так же, как в контрольном прогоне, и
        # сравнение остаётся парным. В графе её не бывает: считается только
        # под `self.training`, а экспорт и отложка идут в `eval()`.
        self.aux_head = None
        self.last_aux = None

    # ── вход ────────────────────────────────────────────────────────────────

    @property
    def embed_stat_rows(self) -> int:
        """Строк в буферах статистик: у `fc` одна (среднее и 1/std), у остальных по K."""
        return 1 if self.embed_kind == 'fc' else self.embed_k

    @property
    def embed_width(self) -> int:
        if self.embed_kind == 'plp':
            return N_FEATURES * PLP_DIM
        if self.embed_kind == 'fc':
            return self.embed_k
        return N_FEATURES * self.embed_k

    @property
    def input_width(self) -> int:
        deviations = 0 if self.vol_only else len(self.ema_scales)
        return (N_FEATURES * (1 + deviations + len(self.vol_scales) + int(self.diff_input))
                + self.embed_width + self.a7_embed + 3 * self.cross_dim + (N_FEATURES if self.bin_mode else 0)
                + (N_FEATURES * (1 + len(CLOCK_SCALES)) if self.clock_mode else 0))

    def build_clock(self) -> None:
        """Буферы часов событий (параметров нет) — после всех модулей ствола."""
        if not self.clock_mode:
            return
        keep = torch.tensor([1.0 - 1.0 / s for s in CLOCK_SCALES], dtype=torch.float32)
        self.register_buffer('clock_keep', keep.repeat_interleave(N_FEATURES).view(1, 1, -1))
        self.register_buffer('clock_gate', torch.tensor(1.0 if self.clock_mode == 'use' else 0.0))

    def clock_features(self, out, shifted, age, rate):
        """[log1p(возраст)/CLOCK_LOG, частоты изменений] и хвосты состояний (B, 1, 112), (B, 1, 112·K)."""
        half = lambda t: t.to(torch.float16).to(t.dtype)
        changed = (half(out) != half(shifted)).to(out.dtype)
        steps = out.shape[1]
        if steps == 1:
            new_age = (age + 1.0) * (1.0 - changed)
        else:
            # Возраст на шаге t чанка: t − позиция последнего изменения ≤ t, а без изменений — возраст до чанка + t.
            pos = torch.arange(1, steps + 1, device=out.device, dtype=out.dtype).view(1, steps, 1)
            last = torch.cummax(changed * pos, dim=1).values
            new_age = torch.where(last > 0, pos - last, age + pos)
        rates, next_rate = self.ema_run(torch.cat([changed] * len(CLOCK_SCALES), -1), rate, self.clock_keep)
        feat = torch.cat([torch.log1p(new_age) / CLOCK_LOG, rates], -1) * self.clock_gate
        return feat, new_age[:, -1:], next_rate

    def build_bin(self) -> None:
        """Параметры ветки BiN — после всех модулей ствола; у `fixed`/`off` заморожены в тождестве."""
        if not self.bin_mode:
            return
        learn = self.bin_mode == 'learned'
        self.bin_gt = nn.Parameter(torch.ones(N_FEATURES), requires_grad=learn)
        self.bin_bt = nn.Parameter(torch.zeros(N_FEATURES), requires_grad=learn)
        self.bin_gf = nn.Parameter(torch.ones(N_FEATURES), requires_grad=learn)
        self.bin_bf = nn.Parameter(torch.zeros(N_FEATURES), requires_grad=learn)
        self.bin_mix = nn.Parameter(torch.tensor([1.0, 0.0]), requires_grad=learn)
        self.register_buffer('bin_gate', torch.tensor(0.0 if self.bin_mode == 'off' else 1.0))

    def bin_features(self, out, window):
        """Ветка BiN по окну [хвост состояния, чанк] и новый хвост (B, W − 1, 112)."""
        full = torch.cat([window, out], 1)
        steps = out.shape[1]
        # Статистики окна — константы данных (вход без градиента); на шаге (T = 1) окно — весь `full`.
        with torch.no_grad():
            if steps == 1:
                mean = full.mean(1, keepdim=True)
                var = ((full - mean) ** 2).mean(1, keepdim=True)
            else:
                rows = full.unfold(1, BIN_WINDOW, 1)  # (B, T, 112, W) — вид без копии
                mean = rows.mean(-1)
                var = ((rows - mean.unsqueeze(-1)) ** 2).mean(-1)
        z = ((out - mean) * torch.rsqrt(var + BIN_EPS)).clamp(-BIN_CLIP, BIN_CLIP)
        zt = self.bin_gt * z + self.bin_bt
        zm = z.mean(-1, keepdim=True)
        zf = (z - zm) * torch.rsqrt(((z - zm) ** 2).mean(-1, keepdim=True) + BIN_EPS)
        zf = self.bin_gf * zf + self.bin_bf
        branch = self.bin_gate * (self.bin_mix[0] * zt + self.bin_mix[1] * zf)
        return branch, full[:, full.shape[1] - (BIN_WINDOW - 1):]

    def build_cross(self) -> None:
        """Модули ветки i1 → i0 — после всех модулей ствола (см. `__init__`)."""
        if not self.cross_dim:
            return
        self.cross_i0 = nn.Linear(2 * I0_WIDTH, self.cross_dim)
        self.cross_i1 = nn.Linear(I0_WIDTH, self.cross_dim, bias=False)
        self.register_buffer('cross_keep', torch.full((1, 1, self.cross_dim), CROSS_KEEP))
        self.register_buffer('cross_gate', torch.tensor(1.0 if self.cross_product else 0.0))

    def cross_features(self, out, delta, mem):
        """[p0, m_{t−1}, gate·p0 ⊙ m_{t−1}] и хвост EMA потока i1 (B, 1, K)."""
        p0 = self.cross_i0(torch.cat([out[..., :I0_WIDTH], delta[..., :I0_WIDTH]], -1))
        u = self.cross_i1(delta[..., I0_WIDTH:2 * I0_WIDTH])
        running, next_mem = self.ema_run(u, mem, self.cross_keep)
        before = torch.cat([mem, running[:, :-1]], 1) if u.shape[1] > 1 else mem
        return torch.cat([p0, before, self.cross_gate * p0 * before], -1), next_mem

    def build_embeddings(self, a7_count: int = 0) -> None:
        """Параметры эмбеддингов — после всех модулей сети (см. `__init__`)."""
        if self.embed_kind == 'relu':
            self.num_embed_params = nn.Parameter(torch.cat([
                torch.randn(1, self.embed_k, N_FEATURES),
                torch.rand(1, self.embed_k, N_FEATURES) * 2 - 1]))
        if self.embed_kind == 'plp':
            self.plp_weight = nn.Parameter(
                torch.randn(PLP_DIM, self.embed_k, N_FEATURES) / self.embed_k ** 0.5)
            self.plp_bias = nn.Parameter(torch.zeros(PLP_DIM, N_FEATURES))
        if self.embed_kind == 'fc':
            self.fc_in = nn.Linear(N_FEATURES, self.embed_k)
        if self.a7_embed:
            if a7_count < 1:
                raise ValueError('a7_embed: нужно число значений a7')
            self.a7_values = torch.zeros(a7_count)
            self.a7_linear = nn.Linear(a7_count, self.a7_embed, bias=False)

    def set_embedding_stats(self, lo=None, inv=None, a7_values=None) -> None:
        with torch.no_grad():
            if lo is not None:
                self.embed_lo.copy_(torch.as_tensor(lo))
                self.embed_inv.copy_(torch.as_tensor(inv))
            if a7_values is not None:
                self.a7_values.copy_(torch.as_tensor(a7_values))

    def embed(self, features):
        """[x, эмбеддинги]. Без Reshape: K срезов склеиваются по последней оси,
        так батчевый скорер делает оси графа динамическими без зашитых форм."""
        parts = [features]
        if self.embed_kind == 'ple':
            for k in range(self.embed_k):
                parts.append(torch.clamp((features - self.embed_lo[k]) * self.embed_inv[k],
                                         0.0, 1.0))
        elif self.embed_kind == 'relu':
            scaled = (features - self.embed_lo[0]) * self.embed_inv[0]
            weight, bias = self.num_embed_params[0], self.num_embed_params[1]
            for k in range(self.embed_k):
                parts.append(torch.relu(scaled * weight[k] + bias[k]))
        elif self.embed_kind == 'plp':
            codes = [torch.clamp((features - self.embed_lo[k]) * self.embed_inv[k], 0.0, 1.0) - 0.5
                     for k in range(self.embed_k)]
            for j in range(PLP_DIM):
                mixed = self.plp_bias[j]
                for k in range(self.embed_k):
                    mixed = mixed + codes[k] * self.plp_weight[j, k]
                parts.append(torch.relu(mixed))
        elif self.embed_kind == 'fc':
            scaled = (features - self.embed_lo[0]) * self.embed_inv[0]
            parts.append(nn.functional.silu(self.fc_in(scaled)))
        if self.a7_linear is not None:
            distance = torch.abs(features[..., A7_INDEX:A7_INDEX + 1] - self.a7_values)
            onehot = (distance <= distance.min(-1, keepdim=True).values).float()
            parts.append(self.a7_linear(onehot))
        return torch.cat(parts, -1) if len(parts) > 1 else features

    @property
    def ema_width(self) -> int:
        return N_FEATURES * (len(self.ema_scales) + len(self.vol_scales))

    @staticmethod
    def ema_run(signal, state, keep):
        """EMA сигнала (B, T, W) от состояния (B, 1, W): (значения после обновления, хвост).

        При T = 1 — `dev = (x − ema)·keep`, `ema' = x − dev` (тот же порядок операций, что в
        numpy-скорере); при T > 1 — скан Хиллиса–Стила, см. `augment`.
        """
        steps = signal.shape[1]
        if steps == 1:
            running = signal - (signal - state) * keep
            return running, running
        running = (1.0 - keep) * signal
        span = 1
        while span < steps:
            running = torch.cat([running[:, :span],
                                 running[:, span:] + keep.pow(span) * running[:, :steps - span]], 1)
            span *= 2
        decay = torch.arange(1, steps + 1, device=signal.device,
                             dtype=signal.dtype).view(1, steps, 1)
        running = running + state * keep.pow(decay)
        return running, running[:, -1:]

    def augment(self, features, ema):
        """Вход 112 → 448: сырые признаки плюс отклонения от EMA трёх горизонтов.

        `ema` — состояние (B, 1, 336), продолжается между чанками и между
        строками на инференсе, обнуляется на старте последовательности.
        Отклонение берётся от EMA *после* обновления: `dev = (x − ema)·keep`,
        `ema' = x − dev`. Это та же рекурсия `ema' = ema + alpha·(x − ema)`,
        но на два узла графа короче.

        При T = 1 (экспорт и инференс) считается прямо по формуле; при T > 1
        (обучение) — сканом Хиллиса–Стила за log2(T) векторных операций:
        рекурсия линейная с постоянным коэффициентом, поэтому её можно
        развернуть параллельно. Пошаговый цикл на GPU стоил бы 512 запусков
        ядра на чанк. Расхождение со строгим циклом проверяет `check_ema_scan`.
        """
        keep = self.ema_keep
        wide = torch.cat([features] * len(self.ema_scales), -1)
        steps = features.shape[1]
        level = ema[..., :wide.shape[-1]] if self.vol_scales else ema
        if steps == 1:
            deviation = (wide - level) * keep
            outgoing = wide - deviation
        else:
            running, outgoing = self.ema_run(wide, level, keep)
            deviation = wide - running
        if not self.vol_scales:
            return torch.cat([features, deviation], -1), outgoing
        # Волатильность — EMA модуля отклонения самой короткой шкалы, после её обновления.
        size = torch.abs(deviation[..., :N_FEATURES])
        vol, vol_out = self.ema_run(torch.cat([size] * len(self.vol_scales), -1),
                                    ema[..., wide.shape[-1]:], self.vol_keep)
        parts = [features, vol] if self.vol_only else [features, deviation, vol]
        return torch.cat(parts, -1), torch.cat([outgoing, vol_out], -1)

    def prepare_input(self, features, states):
        """Стандартизация и расширение входа. Возвращает (вход, хвост состояний).

        Хвост — то, что надо вернуть из `forward` **после** состояний сети:
        EMA-состояние, если оно есть. Наследнику достаточно прокинуть его
        в конец кортежа выходов.
        """
        out = features
        if self.standardize:
            out = (out - self.feat_shift) * self.feat_scale
        if self.num_embed or self.a7_embed:
            return self.embed(out), ()
        if self.diff_input:
            prev = states[self.n_net_states]
            shifted = torch.cat([prev, out[:, :-1]], 1) if out.shape[1] > 1 else prev
            delta = out - shifted
            parts, trailing, at = [out, delta], [out[:, -1:]], self.n_net_states + 1
            if self.cross_dim:
                cross, next_mem = self.cross_features(out, delta, states[at])
                parts.append(cross)
                trailing.append(next_mem)
                at += 1
            if self.bin_mode:
                branch, next_window = self.bin_features(out, states[at])
                parts.append(branch)
                trailing.append(next_window)
                at += 1
            if self.clock_mode:
                clock, next_age, next_rate = self.clock_features(out, shifted, states[at], states[at + 1])
                parts.append(clock)
                trailing += [next_age, next_rate]
            return torch.cat(parts, -1), tuple(trailing)
        if not self.ema_scales:
            return out, ()
        out, next_ema = self.augment(out, states[self.n_net_states])
        return out, (next_ema,)

    def ema_zero_state(self, batch: int, device):
        if not self.ema_scales:
            return ()
        # Батч по нулевой оси, а не по первой, как у рекуррентных слоёв: так
        # в шаговом графе не появляется ни одного Transpose, а каждый узел
        # там стоит ~0.65 мкс.
        return (torch.zeros((batch, 1, self.ema_width), device=device),)

    def ema_state_names(self):
        return ('ema',) if self.ema_scales else ()

    def trailing_state_names(self):
        """Состояния входного конвейера после состояний сети: EMA или прошлая строка для потока."""
        if self.diff_input:
            return (('prev',) + (('xmem',) if self.cross_dim else ()) + (('nwin',) if self.bin_mode else ())
                    + (('cage', 'crate') if self.clock_mode else ()))
        return self.ema_state_names()

    def trailing_zero_state(self, batch: int, device):
        if self.diff_input:
            prev = (torch.zeros((batch, 1, N_FEATURES), device=device),)
            mem = (torch.zeros((batch, 1, self.cross_dim), device=device),) if self.cross_dim else ()
            win = (torch.zeros((batch, BIN_WINDOW - 1, N_FEATURES), device=device),) if self.bin_mode else ()
            clock = ((torch.zeros((batch, 1, N_FEATURES), device=device),
                      torch.zeros((batch, 1, N_FEATURES * len(CLOCK_SCALES)), device=device))
                     if self.clock_mode else ())
            return prev + mem + win + clock
        return self.ema_zero_state(batch, device)

    # ── голова ──────────────────────────────────────────────────────────────

    @staticmethod
    def make_head(hidden: int, head_hidden: int, heads: int = 1, dist_bins: int = 0) -> nn.Module:
        """Общая голова `Linear(hidden, 2)` либо по нелинейной голове на таргет.

        ⚠️ Два `Linear(hidden, 1)` вместо одного `Linear(hidden, 2)` — это **та
        же самая функция** с тем же числом параметров, просто матрица записана
        двумя столбцами. Разделять голову имеет смысл только вместе с
        нелинейностью, иначе прогон вернёт ноль и закроет гипотезу впустую.

        При `head_hidden == 0` возвращается ровно `nn.Linear(hidden, N_TARGETS)`,
        то есть прежний граф и прежний порядок выборки из RNG.
        """
        if dist_bins:
            if heads > 1 or head_hidden:
                raise ValueError('--dist-bins не совмещается с --heads/--head-hidden')
            return DistHead(hidden, dist_bins)
        if heads > 1:
            if head_hidden <= 0:
                raise ValueError('--heads > 1: нужна ширина голов --head-hidden')
            return MultiHead(hidden, head_hidden, heads)
        if head_hidden <= 0:
            return nn.Linear(hidden, N_TARGETS)
        return SplitHead(hidden, head_hidden)

    def attach_aux(self, hidden: int, outputs: int) -> None:
        """Учить ствол заодно предсказывать таргеты на будущих горизонтах.

        Таргеты гладкие (автокорреляция 0.83 на 20 шагах, 0.51 на 100,
        docs/results/data.md), поэтому `y[t+k]` — это бесплатная дополнительная
        супервизия на тех же данных: никаких новых признаков, а ствол обязан
        держать в состоянии больше, чем нужно для одного шага. На инференсе
        не стоит ничего — головы в графе нет.
        """
        self.aux_head = nn.Linear(hidden, outputs)

    # ── контракт, который обязан реализовать наследник ──────────────────────

    @property
    def n_net_states(self) -> int:
        """Сколько состояний у самой сети, без EMA-хвоста."""
        raise NotImplementedError

    @property
    def first_linear(self):
        """Слой, в чьи `weight_ih_l0`/`bias_ih_l0` вшивается стандартизация."""
        raise NotImplementedError

    def state_names(self) -> tuple:
        """Имена входов графа после `features`, в порядке входов = выходов."""
        raise NotImplementedError

    def forward_net(self, out, states):
        """Сама сеть, без входного конвейера: (вход, состояния) -> (прогноз, состояния).

        Отдельно от `forward`, потому что батчевому скореру нужен граф, куда
        расширенный вход приходит снаружи уже посчитанным (EMA-рекуррентности
        в таком графе быть не может). `AugmentedInput` в трейнере зовёт именно
        этот метод и поэтому тоже не знает, что за сеть внутри.
        """
        raise NotImplementedError

    def zero_state(self, batch: int, device) -> tuple:
        raise NotImplementedError


# Группы входных колонок для `drop_inputs`: i1 — стакан, трейды и dp/dv второго инструмента.
INPUT_GROUPS = {'i1': range(52, 104), 'a': range(104, 112)}


def drop_inputs(model: nn.Module, groups: str) -> list[int]:
    """Модель не видит колонки групп: их веса в первом слое обнуляются и не учатся.

    Нули держатся сами: градиент по этим весам глушится хуком, а у AdamW при нулевом градиенте
    нулевой шаг, и распад веса нуль не сдвигает. Поэтому граф и C-шаг не меняются — ноль-столбцы
    просто вклада не дают. Отклонения от EMA — копии колонок, выкидываются вместе с ними.
    """
    cols = sorted({c for g in groups.split(',') if g.strip() for c in INPUT_GROUPS[g.strip()]})
    if getattr(model, 'num_embed', '') or getattr(model, 'a7_embed', 0):
        raise ValueError('drop_inputs с эмбеддингами входа не поддержан')
    if hasattr(model, 'inp'):
        weight = model.inp.weight
    elif hasattr(model, 'cells'):
        weight = model.cells[0].weight_ih_l0
    else:
        raise ValueError(f'drop_inputs не знает {type(model).__name__}')
    copies = 1 + len(getattr(model, 'ema_scales', ()))
    idx = torch.tensor([k * N_FEATURES + c for k in range(copies) for c in cols], device=weight.device)
    mask = torch.ones(weight.shape[1], device=weight.device)
    mask[idx] = 0.0
    with torch.no_grad():
        weight.mul_(mask)
    weight.register_hook(lambda grad: grad * mask)
    return cols
