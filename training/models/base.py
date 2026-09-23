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

import torch
import torch.nn as nn

N_FEATURES = 112
N_TARGETS = 2


class SplitHead(nn.Module):
    """По своему нелинейному считывателю на каждый таргет, ствол общий.

    Сейчас оба таргета обязаны быть линейными функциями одного вектора
    состояния. Здесь это ограничение снимается: каждый достаёт из состояния
    свою нелинейную комбинацию. Расчёт на то, что t0 слабее t1 на всех
    восемнадцати прогонах (0.6734 против 0.6816, RESULTS §2), а линейная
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


class StackBase(nn.Module):
    """Входной конвейер плюс контракт состояний. Сама сеть — в наследнике."""

    def __init__(self, standardize: bool = False, ema_scales: tuple = ()):
        super().__init__()
        self.ema_scales = tuple(float(s) for s in ema_scales)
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
        # Голова вспомогательных горизонтов. Её нет при сборке: она навешивается
        # после `__init__` (`attach_aux`), поэтому веса ствола при том же сиде
        # выбираются из RNG ровно так же, как в контрольном прогоне, и
        # сравнение остаётся парным. В графе её не бывает: считается только
        # под `self.training`, а экспорт и отложка идут в `eval()`.
        self.aux_head = None
        self.last_aux = None

    # ── вход ────────────────────────────────────────────────────────────────

    @property
    def input_width(self) -> int:
        return N_FEATURES * (1 + len(self.ema_scales))

    @property
    def ema_width(self) -> int:
        return N_FEATURES * len(self.ema_scales)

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
        if steps == 1:
            deviation = (wide - ema) * keep
            outgoing = wide - deviation
        else:
            running = (1.0 - keep) * wide
            span = 1
            while span < steps:
                running = torch.cat([running[:, :span],
                                     running[:, span:] + keep.pow(span) * running[:, :steps - span]], 1)
                span *= 2
            decay = torch.arange(1, steps + 1, device=features.device,
                                 dtype=features.dtype).view(1, steps, 1)
            running = running + ema * keep.pow(decay)
            deviation = wide - running
            outgoing = running[:, -1:]
        return torch.cat([features, deviation], -1), outgoing

    def prepare_input(self, features, states):
        """Стандартизация и расширение входа. Возвращает (вход, хвост состояний).

        Хвост — то, что надо вернуть из `forward` **после** состояний сети:
        EMA-состояние, если оно есть. Наследнику достаточно прокинуть его
        в конец кортежа выходов.
        """
        out = features
        if self.standardize:
            out = (out - self.feat_shift) * self.feat_scale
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

    # ── голова ──────────────────────────────────────────────────────────────

    @staticmethod
    def make_head(hidden: int, head_hidden: int) -> nn.Module:
        """Общая голова `Linear(hidden, 2)` либо по нелинейной голове на таргет.

        ⚠️ Два `Linear(hidden, 1)` вместо одного `Linear(hidden, 2)` — это **та
        же самая функция** с тем же числом параметров, просто матрица записана
        двумя столбцами. Разделять голову имеет смысл только вместе с
        нелинейностью, иначе прогон вернёт ноль и закроет гипотезу впустую.

        При `head_hidden == 0` возвращается ровно `nn.Linear(hidden, N_TARGETS)`,
        то есть прежний граф и прежний порядок выборки из RNG.
        """
        if head_hidden <= 0:
            return nn.Linear(hidden, N_TARGETS)
        return SplitHead(hidden, head_hidden)

    def attach_aux(self, hidden: int, outputs: int) -> None:
        """Учить ствол заодно предсказывать таргеты на будущих горизонтах.

        Таргеты гладкие (автокорреляция 0.83 на 20 шагах, 0.51 на 100,
        RESULTS §6), поэтому `y[t+k]` — это бесплатная дополнительная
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
