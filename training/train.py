"""Обучение рекуррентной сети под метрику Global Weighted Pearson.

Запускается и на Kaggle (GPU), и локально на CPU для смоук-теста. Запускать
модулем, а не файлом, — трейнер импортирует пакет `training.models`:

    python -m training.train --data data/subset_200 --out runs/gru_v1 \
        --epochs 1 --sequences 8 --steps-per-sequence 2000   # смоук, секунды
    python -m training.train --data /kaggle/input/wnn-subset-200 \
        --out /kaggle/working/gru_v1 --epochs 8              # Kaggle

`--arch` выбирает архитектуру из реестра `training/models/__init__.py`
(`gru` по умолчанию — два однослойных GRU-128 плюс линейная голова, как
baseline; `lstm` — та же схема на ячейках LSTM, у неё два состояния на слой),
`--hidden`/`--layers` меняют ёмкость. Трейнер про архитектуру ничего не знает:
имена и формы состояний он берёт из `state_names()`/`zero_state()`, а
`submission/solution.py` читает раскладку прямо из графа. Цена архитектуры
в мкс/строку — только замером.

Лосс — взвешенный MSE с весами `w = |clip(y, -2, 2)|`, ровно теми, которыми
метрика взвешивает корреляцию: строки с нулевым таргетом на скор не влияют.
Альтернатива `--loss corr` оптимизирует саму метрику (взвешенную корреляцию)
с односторонним штрафом на масштаб прогноза — метрика клипует прогноз в
[-2, 2], и только это ограничивает его сверху.

`--standardize` стандартизует вход по признакам: у сырых фич std гуляет от
0.04 до 2.8, и GRU почти не видит узкие. На инференсе это бесплатно —
аффинное преобразование вшивается в веса первого слоя при экспорте.

`--ema` ведёт экспоненциальное среднее весов и экспортирует его отдельно:
усреднение снижает дисперсию, а на инференсе это та же одна модель.

`--ema-scales 16,128,1024` добавляет к 112 сырым признакам их отклонения от
экспоненциальных средних на этих горизонтах (вход 112 → 448). Линейный зонд
даёт на них +13% относительно к сырым признакам, а GRU до такой памяти сам
не доучивается: градиент усечён 512 шагами. Считается всё внутри графа —
в Python это стоило бы 6.49 мкс/строку из 32.6 (docs/RESULTS.md §3).
Экспортируется два графа из одних весов: `model.onnx` (шаговый, с EMA
отдельным состоянием-входом — его и сабмитим) и `model_batch.onnx` для
батчевого скорера, который принимает расширенный вход уже посчитанным.

`--seq-weight` домножает вес строки на вес её последовательности: ранг по
`std a6` среди обучающих последовательностей → вес 0.4…2.5. Метрика берёт
только 9.4% строк, и распределены они по последовательностям крайне неровно:
половину скора дают 25% последовательностей, а градиента они получают четверть
(`corr(вес в лоссе, вес в метрике)` = +0.030). `std a6` коррелирует с логарифмом
доли скоримых на +0.768 и поднимает это выравнивание до +0.660, забирая из
скрытой маски ровно **одно** число (docs/RESULTS.md §6). Отложка не
взвешивается: её кривая должна сравниваться с прошлыми прогонами.

`--teacher DIR` — дистилляция: цель `α·y + (1−α)·учитель`, где учитель —
прогнозы ансамбля на тех же последовательностях (`tools/make_teacher.py`),
α = `--teacher-mix`. Веса строк остаются `|clip(y)|`. Ансамбль из трёх сетей
даёт на valid +0.0026 к лучшей одиночной, но не влезает по такту; ученик
получает его знание по цене одной сети.

`--loss-mask DIR` — вес строки `|y| · (floor + (1−floor)·p)`, где `p` —
прогноз `is_scored` по признакам (`mask_p.npy`, предсказатель обучен на
valid). Скоримые строки — отдельный режим (у пары 0.684 на них против 0.487
вне маски), а train маски не несёт; перевеска по `std a6` берёт из неё одно
число на последовательность, эта — по строке.

`--chrono-init` задаёт смещения гейта обновления по log-равномерным таймскейлам
(Tallec & Ollivier): часть юнитов с рождения помнит сотни шагов, а не единицы.
Линейный зонд показал, что отклонения признаков от их EMA на горизонтах
16–1024 дают +13% относительно к сырым признакам — значит длинная память
в задаче есть, и вопрос в том, доучивается ли до неё GRU из обычного нуля.
На инференсе это просто другие числа в тех же весах.

Сиды фиксируются с первого запуска: верификация топ-8 требует воспроизводимого
кода обучения.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn as nn

from training.codehash import package_hash
from training.models import ARCHITECTURES, N_FEATURES, N_TARGETS, ZeroStateWrapper, build
from training.models.base import A7_INDEX

WARMUP = 99
METRIC_CLIP = 2.0
HIDDEN = 128
# `a6` в FEATURE_COLUMNS: 104 — это a0, значит 110 — a6. Сверяется на старте
# с `feature_columns` из manifest.json подвыборки, если он рядом.
A6_INDEX = 110
A6_NAME = 'a6'
# Границы веса последовательности. Не подобраны под маску: геометрическое
# среднее sqrt(0.4 * 2.5) == 1, то есть перевеска центрирована. Это
# единственная степень свободы во всём правиле, и она фиксирована здесь,
# а не вынесена в ключ — тем и держится «одно число из маски».
SEQ_WEIGHT_LOW = 0.4
SEQ_WEIGHT_HIGH = 2.5


def weighted_mse(prediction, target, weight):
    total = weight.sum()
    if total <= 0:
        return prediction.sum() * 0.0
    return (weight * (prediction - target) ** 2).sum() / total


def weighted_corr_loss(prediction, target, weight, scale_cap: float, scale_penalty: float):
    """Минус взвешенная корреляция на чанке + предохранитель на масштаб.

    Метрика — корреляция, ей безразличен масштаб прогноза, поэтому чистый
    `-corr` его не определяет. Ограничивает масштаб только клип метрики
    в [-2, 2], и штраф здесь односторонний: пока взвешенный std прогноза
    ниже `scale_cap` от std таргета, он ничего не тянет.
    """
    p = prediction.reshape(-1, N_TARGETS)
    y = target.reshape(-1, N_TARGETS)
    w = weight.reshape(-1, N_TARGETS)
    total = w.sum(0)
    if float(total.min()) <= 0:
        return prediction.sum() * 0.0
    yc = y - (w * y).sum(0) / total
    pc = p - (w * p).sum(0) / total
    sy = torch.sqrt((w * yc * yc).sum(0) / total + 1e-8)
    sp = torch.sqrt((w * pc * pc).sum(0) / total + 1e-8)
    corr = (w * yc * pc).sum(0) / total / (sy * sp)
    overshoot = torch.relu(sp / sy - scale_cap)
    return -corr.mean() + scale_penalty * (overshoot ** 2).mean()


class GlobalCorr:
    """Взвешенная корреляция против бегущих сумм по пройденным чанкам.

    `--loss corr` считал корреляцию внутри чанка (32 посл. × 512 шагов): свои
    средние у каждого чанка, и расхождение уровней прогноза между чанками и
    последовательностями лосс не видит — а глобальная метрика наказывает
    именно его. Здесь суммы Σw, Σwy, Σwp, Σwy², Σwp², Σwyp копятся с
    затуханием `decay` (память ~1/(1−decay) чанков) без градиента, текущий
    чанк входит с градиентом. Множитель W_всего / W_чанка возвращает градиенту
    масштаб одного чанка — иначе он таял бы по мере накопления.
    """

    def __init__(self, decay: float):
        self.decay = decay
        self.sums = None

    def __call__(self, prediction, target, weight):
        p = prediction.reshape(-1, N_TARGETS)
        y = target.reshape(-1, N_TARGETS)
        w = weight.reshape(-1, N_TARGETS)
        chunk = torch.stack([w.sum(0), (w * y).sum(0), (w * p).sum(0), (w * y * y).sum(0),
                             (w * p * p).sum(0), (w * y * p).sum(0)])
        total = chunk if self.sums is None else self.decay * self.sums + chunk
        self.sums = total.detach()
        sw, sy, sp, syy, spp, syp = total
        if float(sw.min()) <= 0:
            return prediction.sum() * 0.0
        cov = syp / sw - (sy / sw) * (sp / sw)
        vy = syy / sw - (sy / sw) ** 2
        vp = spp / sw - (sp / sw) ** 2
        corr = cov / torch.sqrt(vy * vp + 1e-8)
        scale = (sw / chunk[0].clamp_min(1e-8)).detach()
        return -(corr * scale).mean()


def feature_statistics(features, stride: int, limit: int = 400):
    """Среднее и std по признакам на прореженной выборке обучающих строк.

    Прореживание по шагам, а не по последовательностям: признаки сильно
    различаются между последовательностями (до 85% дисперсии межсеквенсной),
    и выборка обязана покрыть их все.
    """
    total = np.zeros(N_FEATURES, dtype=np.float64)
    square = np.zeros(N_FEATURES, dtype=np.float64)
    seen = 0
    step = max(1, len(features) // limit) if limit else 1
    for i in range(0, len(features), step):
        piece = np.asarray(features[i, ::stride], dtype=np.float32)
        total += piece.sum(0, dtype=np.float64)
        square += (piece.astype(np.float64) ** 2).sum(0)
        seen += len(piece)
    mean = total / seen
    std = np.sqrt(np.maximum(square / seen - mean ** 2, 0.0))
    # Признак-константа делил бы на ноль; оставляем его как есть (scale = 1).
    scale = np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0)
    return mean.astype(np.float32), scale.astype(np.float32), seen


I0_WIDTH = 52  # i0: 22 p, 22 v, 4 dp, 4 dv — колонки 0…51
DELTA_CLIP = 5.0


def future_delta_scales(features, horizons, stride: int, limit: int = 400):
    """1/std изменения x[t+k] − x[t] по каждой колонке i0 и горизонту: (K·52,).

    Колонки нормированы организаторами каждая по-своему, а их изменения за k
    шагов различаются ещё сильнее; без нормировки лосс головы взяли бы
    несколько самых шумных колонок.
    """
    square = np.zeros((len(horizons), I0_WIDTH), dtype=np.float64)
    seen = np.zeros(len(horizons), dtype=np.float64)
    step = max(1, len(features) // limit) if limit else 1
    for i in range(0, len(features), step):
        x = np.asarray(features[i, :, :I0_WIDTH], dtype=np.float32)
        for j, k in enumerate(horizons):
            delta = (x[k::stride] - x[:-k:stride][:len(x[k::stride])]).astype(np.float64)
            square[j] += (delta ** 2).sum(0)
            seen[j] += len(delta)
    std = np.sqrt(square / seen[:, None])
    return np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0).reshape(-1).astype(np.float32)


def future_delta_loss(output, x, at: int, chunk: int, horizons, scale,
                      batch_weight, device):
    """MSE головы против нормированного x[t+k] − x[t] для колонок i0.

    Хвост, где t+k выходит за последовательность, и warm-up в лосс не идут.
    Вес строки один на все колонки (не |y|): здесь учим динамику стакана,
    а не метрику; перевеска последовательностей сохраняется, чтобы голова
    тянула ствол туда же, куда основной лосс.
    """
    steps = x.shape[1]
    stop = min(at + chunk, steps)
    rows = torch.arange(at, stop)
    base = x[:, at:stop, :I0_WIDTH]
    targets, valid = [], []
    for k in horizons:
        ahead = torch.clamp(rows + k, max=steps - 1)
        targets.append(x[:, ahead, :I0_WIDTH] - base)
        valid.append((rows + k < steps) & (rows >= WARMUP))
    target = torch.cat(targets, -1).to(device) * scale
    target = torch.clamp(target, -DELTA_CLIP, DELTA_CLIP)
    mask = torch.stack(valid, -1).to(device, torch.float32)          # (T, K)
    mask = mask.repeat_interleave(I0_WIDTH, -1).unsqueeze(0)          # (1, T, K·52)
    weight = mask.expand_as(target)
    if batch_weight is not None:
        weight = weight * batch_weight
    total = weight.sum()
    if total <= 0:
        return output.sum() * 0.0
    return (weight * (output - target) ** 2).sum() / total


def noise_rng_needed(args) -> bool:
    return args.input_noise > 0


def train_windows(model, optimizer, scheduler, train_x, train_y, seq_weight, rng,
                  steps: int, args, device):
    """Эпоха на случайных окнах: батч — `--batch` окон длины `--window`.

    Каждое окно — случайная посл. и случайное начало; состояние в начале окна
    нулевое, первые `--burn-in` шагов его разгоняют и в лосс не идут (у окна
    с начала посл. — как на инференсе, только warm-up 99). Соседние шаги
    оптимизатора видят разные посл., а не 40 кусков одних и тех же 32.
    """
    length, total = args.window, train_x.shape[1]
    running, seen = 0.0, 0
    for _ in range(steps):
        index = rng.integers(0, len(train_x), args.batch)
        starts = rng.integers(0, total - length + 1, args.batch)
        x = torch.from_numpy(np.stack([np.asarray(train_x[i, a:a + length], dtype=np.float32)
                                       for i, a in zip(index, starts)])).to(device)
        y = torch.from_numpy(np.stack([np.asarray(train_y[i, a:a + length], dtype=np.float32)
                                       for i, a in zip(index, starts)])).to(device)
        label = torch.clamp(y, -METRIC_CLIP, METRIC_CLIP)
        weight = label.abs()
        step = torch.from_numpy(starts).to(device).view(-1, 1) + torch.arange(length, device=device)
        skip = torch.arange(length, device=device).view(1, -1) < args.burn_in
        skip = skip & (torch.from_numpy(starts).to(device).view(-1, 1) > 0)
        keep = (~skip) & (step >= WARMUP)
        weight = weight * keep.unsqueeze(-1)
        if seq_weight is not None:
            weight = weight * torch.from_numpy(
                seq_weight[index].astype(np.float32)).to(device).view(-1, 1, 1)
        hiddens = model.zero_state(args.batch, device)
        prediction, *_ = model(x, *hiddens)
        loss = weighted_mse(prediction, label, weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += float(loss.detach()) * args.batch
        seen += args.batch
    return running, seen


def sequence_weights(features, index: int = A6_INDEX,
                     low: float = SEQ_WEIGHT_LOW, high: float = SEQ_WEIGHT_HIGH):
    """Вес каждой обучающей последовательности по её волатильности.

    `std a6` по шагам от 99-го (warm-up не скорится) → ранг среди
    последовательностей → вес от `low` до `high` лог-линейно по рангу.

    Ранг, а не сама величина: он свободен от масштаба, поэтому правило,
    выбранное на valid, переносится на train без калибровки — на train маски
    нет и подгонять там нечего. Лог-линейная сетка даёт геометрическое среднее
    ровно `sqrt(low * high)` = 1; арифметическое 1.15, но лоссу это безразлично:
    `weighted_mse` делит на сумму весов, так что и масштаб градиента, и порог
    `clip_grad_norm_` остаются теми же, что в прошлых прогонах.
    """
    count = len(features)
    volatility = np.empty(count, dtype=np.float64)
    for i in range(count):  # по одной: колонка из mmap всё равно тянет её блок
        volatility[i] = np.asarray(features[i, WARMUP:, index], dtype=np.float32).std()
    order = np.argsort(volatility, kind='stable')
    rank = np.empty(count, dtype=np.float64)
    rank[order] = np.arange(count) / max(1, count - 1)
    return low * (high / low) ** rank, volatility


def embedding_stats(features, kind: str, bins: int, stride: int, limit: int = 400):
    """Буферы эмбеддинга по прореженной выборке train: (lo, inv), оба (K, 112).

    ple: границы K бинов — квантили колонки; бин k кодируется как
    clamp((x − q_k)/(q_{k+1} − q_k), 0, 1). У дискретных колонок соседние
    квантили совпадают — ширина бина снизу ограничена 1e-6 от std колонки.
    relu: одна строка — среднее и 1/std, эмбеддинг обучаемый.
    """
    step = max(1, len(features) // limit) if limit else 1
    rows = np.concatenate([np.asarray(features[i, WARMUP::stride], dtype=np.float32)
                           for i in range(0, len(features), step)])
    std = rows.std(0) + 1e-6
    if kind == 'relu':
        lo = np.repeat(rows.mean(0)[None], bins, 0)
        inv = np.repeat((1.0 / std)[None], bins, 0)
        return lo.astype(np.float32), inv.astype(np.float32), len(rows)
    edges = np.quantile(rows, np.linspace(0, 1, bins + 1), axis=0)  # (K+1, 112)
    width = np.maximum(np.diff(edges, axis=0), 1e-6 * std)
    return edges[:-1].astype(np.float32), (1.0 / width).astype(np.float32), len(rows)


def a7_vocabulary(features, stride: int, limit: int = 400) -> np.ndarray:
    step = max(1, len(features) // limit) if limit else 1
    values = np.concatenate([np.asarray(features[i, ::stride, A7_INDEX], dtype=np.float32)
                             for i in range(0, len(features), step)])
    return np.unique(values)


def sequence_energy(targets) -> np.ndarray:
    """Средняя энергия weighted MSE каждой посл.: mean |clip y|^3 по шагам ≥ 99.

    С весом строки |y| лосс нулевого прогноза на посл. равен Σ|y|·y², поэтому
    бурные посл. берут градиента кратно больше тихих. Вес E^(-1) уравнивает
    их, как нормировка лосса на энергию отдельно по каждой единице данных.
    """
    energy = np.empty(len(targets), dtype=np.float64)
    for i in range(len(targets)):
        y = np.clip(np.asarray(targets[i, WARMUP:], dtype=np.float32), -METRIC_CLIP, METRIC_CLIP)
        energy[i] = (np.abs(y) ** 3).mean(dtype=np.float64)
    return np.maximum(energy, 1e-6)


def check_a6_index(data: Path) -> None:
    """Сверить A6_INDEX с порядком колонок, которым собрана подвыборка."""
    manifest = data / 'manifest.json'
    if not manifest.exists():
        print(f'! рядом с данными нет manifest.json: индекс a6 = {A6_INDEX} не сверен',
              flush=True)
        return
    columns = json.loads(manifest.read_text()).get('feature_columns') or []
    if len(columns) != N_FEATURES or columns[A6_INDEX] != A6_NAME:
        raise SystemExit(f'manifest.json: под индексом {A6_INDEX} не {A6_NAME}, '
                         f'а {columns[A6_INDEX] if len(columns) > A6_INDEX else "ничего"}')


def fold_standardization(model):
    """Вшить `(x - shift) * scale` в веса первого слоя — точно, без остатка.

    Рекуррентный слой видит вход только как `W_ih @ x + b_ih`, поэтому
    `W_ih @ ((x - m) * s) + b_ih == (W_ih * s) @ x + (b_ih - W_ih @ (m * s))`.
    После свёртки граф ONNX совпадает с baseline по числу операций, и
    измеренный бюджет 32.6 мкс/строку остаётся в силе.
    """
    if not model.standardize:
        return model
    folded = copy.deepcopy(model)
    with torch.no_grad():
        weight = folded.first_linear.weight_ih_l0
        bias = folded.first_linear.bias_ih_l0
        shift, scale = folded.feat_shift, folded.feat_scale
        bias -= weight @ (shift * scale)
        weight *= scale
        folded.feat_shift.zero_()
        folded.feat_scale.fill_(1.0)
    folded.standardize = False
    return folded


def check_folding(model, folded, device):
    """Свёртка обязана быть побитово-эквивалентной с точностью float32."""
    sample = torch.randn(1, 64, N_FEATURES, device=device) * 1.5
    zeros = model.zero_state(1, device)
    with torch.no_grad():
        before = model(sample, *zeros)[0]
        after = folded(sample, *zeros)[0]
    gap = float((before - after).abs().max())
    if gap > 1e-4:
        raise SystemExit(f'свёртка стандартизации разошлась с моделью: max|Δ| = {gap:.2e}')
    return gap


def check_ema_scan(model, device, steps: int = 600):
    """Скан обязан совпасть с пошаговой рекурсией — иначе обучение и инференс
    видят разные признаки. Допуск на порядок строже шума float16 в данных
    (0.16% от std признака), которым эти признаки всё равно порождены."""
    if not model.ema_scales:
        return 0.0
    sample = torch.randn(3, steps, N_FEATURES, device=device) * 1.5 + 1.0
    start = torch.randn(3, 1, model.ema_width, device=device) * 0.5
    with torch.no_grad():
        scanned, scan_tail = model.augment(sample, start)
        rows, state = [], start
        for at in range(steps):
            row, state = model.augment(sample[:, at:at + 1], state)
            rows.append(row)
        stepwise = torch.cat(rows, 1)
    gap = float((scanned - stepwise).abs().max())
    tail = float((scan_tail - state).abs().max())
    if max(gap, tail) > 1e-4:
        raise SystemExit(f'скан EMA разошёлся с пошаговой рекурсией: {gap:.2e} / {tail:.2e}')
    return max(gap, tail)


def global_weighted_pearson(target, prediction):
    """Та же формула, что в utils.weighted_pearson, по всем строкам сразу."""
    target = np.clip(target, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    prediction = np.clip(prediction, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    scores = []
    for side in range(target.shape[1]):
        y, p = target[:, side], prediction[:, side]
        w = np.abs(y)
        total = w.sum()
        if total < 1e-8:
            scores.append(0.0)
            continue
        yc = y - np.sum(w * y) / total
        pc = p - np.sum(w * p) / total
        sy = np.sqrt(np.sum(w * yc * yc) / total)
        sp = np.sqrt(np.sum(w * pc * pc) / total)
        scores.append(0.0 if sy <= 1e-8 or sp <= 1e-8
                      else float(np.sum(w * yc * pc) / total / (sy * sp)))
    return float(np.mean(scores)), scores


def resolve_data(path: Path) -> Path:
    """Найти папку с features.npy.

    На Kaggle датасет монтируется не всегда по ожидаемому слагу, поэтому если
    по указанному пути файла нет — ищем его под /kaggle/input, а не падаем.
    """
    if (path / 'features.npy').exists():
        return path
    for root in (path, Path('/kaggle/input')):
        if root.exists():
            found = sorted(root.rglob('features.npy'))
            # С --add-data под /kaggle/input два набора: берём тот, чей путь
            # содержит слаг запрошенного, а при неоднозначности — падаем.
            named = [f for f in found if path.name in f.parts]
            if named or len(found) == 1:
                pick = (named or found)[0]
                print(f'features.npy найден в {pick.parent}', flush=True)
                return pick.parent
            if found:
                raise SystemExit(f'{path}: несколько features.npy и ни один не по слагу: '
                                 f'{[str(f) for f in found]}')
    for root in (path, Path('/kaggle/input')):
        print(f'содержимое {root}:',
              [str(p) for p in root.rglob('*')][:40] if root.exists() else 'нет такого пути',
              flush=True)
    raise SystemExit(f'не нашёл features.npy под {path}')


class ConcatRows:
    """Несколько memmap'ов [N_i, T, C] как один по оси 0 — без копирования.

    `--add-data`: train (47 ГБ) + valid (8 ГБ) в память не влезают, поэтому
    склейка ленивая. Поддержано ровно то, чем трейнер индексирует данные:
    срез по оси 0 (снова ConcatRows), целое и отсортированный массив индексов
    (готовый ndarray), кортеж «строки, остальные оси».
    """

    def __init__(self, parts):
        self.parts = [p for p in parts if len(p)]
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.offsets[-1]), *self.parts[0].shape[1:])
        self.dtype = self.parts[0].dtype

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        out = np.concatenate([np.asarray(p) for p in self.parts])
        return out if dtype is None else out.astype(dtype, copy=False)

    def _rows(self, index):
        index = np.asarray(index)
        part = np.searchsorted(self.offsets, index, side='right') - 1
        return part, index - self.offsets[part]

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1 or rest:
                raise NotImplementedError('ConcatRows: срез с шагом или по другим осям')
            parts = []
            for p, lo in zip(self.parts, self.offsets[:-1]):
                a, b = max(start - lo, 0), min(stop - lo, len(p))
                if a < b:
                    parts.append(p[a:b])
            return ConcatRows(parts)
        if np.ndim(key) == 0:
            part, local = self._rows(int(key))
            return self.parts[int(part)][(int(local), *rest)]
        part, local = self._rows(key)
        return np.stack([self.parts[int(q)][(int(i), *rest)] for q, i in zip(part, local)])


def resolve_file(path: Path, name: str) -> Path:
    """Найти name: по пути, иначе под /kaggle/input (как resolve_data)."""
    if (path / name).exists():
        return path / name
    for root in (path, Path('/kaggle/input')):
        if root.exists():
            found = sorted(root.rglob(name))
            if found:
                print(f'{name} найден в {found[0].parent}', flush=True)
                return found[0]
    raise SystemExit(f'не нашёл {name} под {path}')


def resolve_teacher(path: Path) -> Path:
    return resolve_file(path, 'teacher.npy')


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, features, targets, device, chunk: int, batch: int):
    """Прогон отложенных последовательностей с переносом состояния по чанкам."""
    model.eval()
    collected_y, collected_p = [], []
    with torch.no_grad():
        for start in range(0, len(features), batch):
            x = torch.from_numpy(np.array(features[start:start + batch], dtype=np.float32))
            y = torch.from_numpy(np.array(targets[start:start + batch], dtype=np.float32))
            hiddens = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], chunk):
                piece = x[:, at:at + chunk].to(device)
                prediction, *hiddens = model(piece, *hiddens)
                keep = slice(max(0, WARMUP - at), None)
                if prediction[:, keep].numel():
                    collected_p.append(prediction[:, keep].reshape(-1, N_TARGETS).cpu().numpy())
                    collected_y.append(y[:, at:at + chunk][:, keep].reshape(-1, N_TARGETS).numpy())
    model.train()
    return global_weighted_pearson(np.concatenate(collected_y), np.concatenate(collected_p))


class AugmentedInput(nn.Module):
    """Тот же стек, но расширенный вход приходит снаружи — для батчевого скорера.

    Батчевый прогон разворачивает 20 000 шагов внутри одной операции ORT, и
    EMA-состояния в таком графе быть не может: рекуррентен там только сам слой.
    Поэтому отклонения считает `tools/score_batch.py` по всей последовательности
    сразу, той же формулой и в том же порядке операций, что шаговый граф.
    """

    def __init__(self, stack):
        super().__init__()
        self.stack = stack

    def forward(self, features, *states):
        prediction, outgoing = self.stack.forward_net(features, states)
        return (prediction, *outgoing)


def prepare_export(model, device):
    model.eval()
    folded = fold_standardization(model)
    if folded is not model:
        check_folding(model, folded, device)
    folded.eval()
    return folded


def export_onnx(model, path: Path, device):
    """Шаговый граф: батч 1, один шаг за вызов. Его и сабмитим.

    Стандартизация входа сворачивается в веса; EMA-состояние (если есть) —
    обычный вход/выход графа наравне со скрытыми состояниями GRU, и
    `submission/solution.py` подхватывает его сам, раскладку он читает из графа.
    """
    folded = prepare_export(model, device)
    # Формы и имена — из контракта архитектуры. `zero_state(1, …)` даёт ровно
    # те тензоры, что ждёт шаговый граф, включая EMA-хвост, если он есть.
    names = list(folded.state_names())
    dummy = [torch.zeros(1, 1, N_FEATURES, device=device), *folded.zero_state(1, device)]
    torch.onnx.export(
        folded, tuple(dummy), str(path), opset_version=17,
        input_names=['features', *names],
        output_names=['prediction', *(f'next_{n}' for n in names)],
        dynamo=False,
    )
    model.train()


def export_batch_onnx(model, path: Path, device):
    """Граф для батчевого скорера: вход уже расширен до 448, EMA-входа нет.

    Веса те же самые, что в шаговом графе, — модуль один. Рядом кладётся
    `*.meta.json` со шкалами: по нему скорер считает отклонения ровно так же.
    """
    folded = prepare_export(model, device)
    wrapper = AugmentedInput(folded).eval()
    width = N_FEATURES + folded.ema_width
    # Только состояния сети: EMA-вход батчевому графу не нужен, отклонения
    # ему считают заранее по всей последовательности.
    keep = folded.n_net_states
    names = list(folded.state_names())[:keep]
    dummy = (torch.zeros(1, 1, width, device=device),
             *folded.zero_state(1, device)[:keep])
    torch.onnx.export(
        wrapper, dummy, str(path), opset_version=17,
        input_names=['features', *names],
        output_names=['prediction', *(f'next_{n}' for n in names)],
        dynamo=False,
    )
    path.with_suffix('.meta.json').write_text(json.dumps({
        'ema_scales': list(folded.ema_scales), 'n_features': N_FEATURES,
    }, indent=2))
    model.train()


def export_tcn_batch_onnx(model, path: Path, device):
    """TCN для батчевого скорера: вся последовательность за вызов, без входов-состояний.

    Шаговый граф держит буферы свёрток входами — батчевый скорер умеет
    подставлять нули только в op RNN, поэтому здесь нулевой буфер создаётся
    внутри графа, а оси batch и seq динамические с самого экспорта.
    """
    folded = prepare_export(model, device)
    wrapper = ZeroStateWrapper(folded).eval()
    torch.onnx.export(
        wrapper, (torch.zeros(2, 64, N_FEATURES, device=device),), str(path), opset_version=17,
        input_names=['features'], output_names=['prediction'],
        dynamic_axes={'features': {0: 'batch', 1: 'seq'}, 'prediction': {0: 'batch', 1: 'seq'}},
        dynamo=False,
    )
    model.train()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/kaggle/input/wnn-subset-200',
                        help='папка с features.npy/targets.npy')
    parser.add_argument('--out', default='/kaggle/working/model')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=16, help='последовательностей в батче')
    parser.add_argument('--chunk', type=int, default=512, help='шагов на один backward (TBPTT)')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20, help='последовательностей на отложку')
    parser.add_argument('--sequences', type=int, default=0, help='0 = все (для смоук-теста)')
    parser.add_argument('--steps-per-sequence', type=int, default=0, help='0 = все 20000')
    parser.add_argument('--window', type=int, default=0,
                        help='>0: учить на случайных окнах этой длины из случайных посл. '
                             '(батч --batch окон, BPTT на всё окно) вместо целых посл.')
    parser.add_argument('--burn-in', type=int, default=200,
                        help='--window: первые шагов окна только разгоняют состояние, в лосс не идут')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--arch', choices=ARCHITECTURES, default='gru',
                        help='архитектура из реестра training/models')
    parser.add_argument('--hidden', type=int, default=HIDDEN, help='ширина слоя')
    parser.add_argument('--layers', type=int, default=2, help='число рекуррентных слоёв')
    parser.add_argument('--state-dim', type=int, default=384,
                        help='ssm: каналов диагональной памяти (цена O(d) на шаг)')
    parser.add_argument('--memory-out', type=int, default=64,
                        help='ssm: сколько каналов памяти подмешивается ко входу')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='gru/lstm: dropout на выходе каждого слоя, только в обучении')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='AdamW weight decay (0.01 — умолчание torch, как раньше)')
    parser.add_argument('--head-hidden', type=int, default=0,
                        help='своя нелинейная голова на каждый таргет шириной N '
                             '(0 — общая Linear(hidden, 2), как сейчас)')
    parser.add_argument('--gcorr-weight', type=float, default=0.0,
                        help='wmse + w·(−глобальная корреляция, GlobalCorr)')
    parser.add_argument('--gcorr-decay', type=float, default=0.98)
    parser.add_argument('--loss', choices=('wmse', 'corr'), default='wmse',
                        help='wmse — взвешенный MSE, corr — сама метрика')
    parser.add_argument('--scale-cap', type=float, default=0.8,
                        help='--loss corr: до какой доли std таргета масштаб прогноза свободен')
    parser.add_argument('--scale-penalty', type=float, default=1.0,
                        help='--loss corr: вес одностороннего штрафа за масштаб')
    parser.add_argument('--standardize', action='store_true',
                        help='стандартизовать вход по признакам (на инференсе бесплатно)')
    parser.add_argument('--stats-stride', type=int, default=25,
                        help='--standardize: шаг прореживания при счёте статистик')
    parser.add_argument('--ema-scales', default='',
                        help='горизонты EMA через запятую, напр. 16,128,1024; '
                             'вход графа растёт до 112*(1+число шкал)')
    parser.add_argument('--aux-horizons', default='',
                        help='через запятую: учить заодно предсказывать y[t+k], '
                             'головы в граф не попадают')
    parser.add_argument('--aux-features', default='',
                        help='через запятую: учить заодно предсказывать изменение '
                             'признаков i0 x[t+k] − x[t] (52 колонки на горизонт), '
                             'головы в граф не попадают; несовместимо с --aux-horizons')
    parser.add_argument('--aux-weight', type=float, default=0.3,
                        help='вес вспомогательного лосса относительно основного')
    parser.add_argument('--input-noise', type=float, default=0.0,
                        help='шум на входе при обучении, в долях std каждой колонки')
    parser.add_argument('--seq-weight', action='store_true',
                        help='домножать вес строки на вес последовательности '
                             f'(ранг std a6 -> {SEQ_WEIGHT_LOW}...{SEQ_WEIGHT_HIGH})')
    parser.add_argument('--seq-weight-low', type=float, default=SEQ_WEIGHT_LOW,
                        help='--seq-weight: вес самой спокойной последовательности')
    parser.add_argument('--seq-weight-high', type=float, default=SEQ_WEIGHT_HIGH,
                        help='--seq-weight: вес самой бурной; low·high = 1 держит '
                             'геометрическое среднее 1')
    parser.add_argument('--d-model', type=int, default=64, help='res-*: ширина потока')
    parser.add_argument('--ffn', type=int, default=256, help='res-*: ширина FFN до GLU')
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--scheduler', choices=('onecycle', 'constant'), default='onecycle')
    parser.add_argument('--num-embed', default='',
                        help='нелинейный эмбеддинг каждой колонки к сырым 112: pleK '
                             '(кусочно-линейный по K квантильным бинам train) или reluK')
    parser.add_argument('--a7-embed', type=int, default=0,
                        help='a7 как категория: one-hot ближайшего значения train -> Linear(·, N)')
    parser.add_argument('--seq-weight-energy', type=float, default=0.0,
                        help='домножить вес посл. на E^(-α), E — средняя энергия лосса '
                             'посл. mean|clip y|^3 (шаги ≥ 99); α = 1 уравнивает вклад '
                             'последовательностей, 0 — выключено')
    parser.add_argument('--ema', type=float, default=0.0,
                        help='коэффициент EMA весов, 0 — выключено (типично 0.999)')
    parser.add_argument('--chrono-init', type=float, default=0.0,
                        help='макс. таймскейл гейта обновления, 0 — обычная инициализация')
    parser.add_argument('--kernel', type=int, default=4,
                        help='tcn: ядро свёртки; дилатации kernel**i, окно 1 + (k-1)·Σd')
    parser.add_argument('--teacher', default='',
                        help='каталог с teacher.npy (tools/make_teacher.py): дистилляция')
    parser.add_argument('--add-data', default='',
                        help='каталог со вторыми features.npy/targets.npy (valid): '
                             'подклеивается в конец обучающей части, отложка остаётся из --data')
    parser.add_argument('--add-data-weight', type=float, default=1.0,
                        help='--add-data: множитель веса его последовательностей в лоссе '
                             '(valid — другой период, ближе к тесту)')
    parser.add_argument('--loss-mask', default='',
                        help='каталог с mask_p.npy: вес строки |y|·(floor + (1−floor)·p)')
    parser.add_argument('--mask-floor', type=float, default=0.0)
    parser.add_argument('--teacher-mix', type=float, default=0.5,
                        help='доля настоящего таргета в цели: α·y + (1−α)·учитель')
    parser.add_argument('--require-gpu', action='store_true',
                        help='падать, если CUDA недоступна (ставит kaggle_train.py)')
    parser.add_argument('--expect-code-hash', default='',
                        help='падать, если пакет не той версии (ставит kaggle_train.py)')
    args = parser.parse_args(argv)

    ema_scales = tuple(float(s) for s in args.ema_scales.replace(',', ' ').split())
    if ema_scales and args.standardize:
        raise SystemExit('--standardize и --ema-scales вместе не поддержаны: '
                         'свёртка статистик в веса рассчитана на вход из 112 признаков')

    code_hash = package_hash(Path(__file__).resolve().parent)
    if args.expect_code_hash and args.expect_code_hash != code_hash:
        # Код едет на Kaggle отдельным датасетом, и его легко забыть обновить.
        # Лучше упасть на первой секунде, чем обучить не ту версию и не узнать.
        raise SystemExit(f'пакет training не той версии: ядро ждало '
                         f'{args.expect_code_hash}, на диске {code_hash}')
    print(f'хэш пакета training: {code_hash}', flush=True)

    set_seeds(args.seed)
    if args.require_gpu and not torch.cuda.is_available():
        # Kaggle при исчерпанной квоте запускает ядро без ускорителя, и обучение
        # молча уходит на CPU — те же эпохи считаются часами вместо минут.
        # Лучше упасть на первой секунде, чем узнать об этом через час.
        raise SystemExit('CUDA недоступна, а запрошен --require-gpu: '
                         'ядро получило сессию без ускорителя')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = resolve_data(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    features = np.load(data / 'features.npy', mmap_mode='r')
    targets = np.load(data / 'targets.npy', mmap_mode='r')
    if args.sequences:
        features, targets = features[:args.sequences], targets[:args.sequences]
    if args.steps_per_sequence:
        features = features[:, :args.steps_per_sequence]
        targets = targets[:, :args.steps_per_sequence]
    teacher = None
    if args.teacher:
        teacher = np.load(resolve_teacher(Path(args.teacher)), mmap_mode='r')
        if teacher.shape[0] < len(features) or teacher.shape[1] < features.shape[1]:
            raise SystemExit(f'teacher.npy {teacher.shape} не покрывает данные {features.shape}')
        teacher = teacher[:len(features), :features.shape[1]]
    mask_p = None
    if args.loss_mask:
        mask_p = np.load(resolve_file(Path(args.loss_mask), 'mask_p.npy'), mmap_mode='r')
        if mask_p.shape[0] < len(features) or mask_p.shape[1] < features.shape[1]:
            raise SystemExit(f'mask_p.npy {mask_p.shape} не покрывает данные {features.shape}')
        mask_p = mask_p[:len(features), :features.shape[1]]
    holdout = min(args.holdout, max(1, len(features) // 5))
    if args.add_data:
        if args.teacher or args.loss_mask or args.steps_per_sequence:
            raise SystemExit('--add-data с --teacher/--loss-mask/--steps-per-sequence не собран')
        extra = resolve_data(Path(args.add_data))
        extra_x = np.load(extra / 'features.npy', mmap_mode='r')
        extra_y = np.load(extra / 'targets.npy', mmap_mode='r')
        if extra_x.shape[1:] != features.shape[1:] or extra_x.dtype != features.dtype:
            raise SystemExit(f'--add-data {extra_x.shape} {extra_x.dtype} не совпадает '
                             f'с {features.shape} {features.dtype}')
        # Отложка — первые `holdout` посл. основного набора, как без --add-data:
        # её кривая сравнима с прошлыми прогонами.
        added_from = len(features) - holdout  # индекс в обучающей части, с которого идёт --add-data
        features = ConcatRows([features, extra_x])
        targets = ConcatRows([targets, extra_y])
        print(f'--add-data {extra}: +{len(extra_x)} посл. в обучение, всего {len(features)}',
              flush=True)
    train_t = None if teacher is None else teacher[holdout:]
    train_m = None if mask_p is None else mask_p[holdout:]
    if mask_p is not None:
        print(f'вес строк по маске: |y|·({args.mask_floor} + {1 - args.mask_floor:.2f}·p), '
              f'средний p {float(np.asarray(train_m[:50, WARMUP:], dtype=np.float32).mean()):.4f}',
              flush=True)
    if teacher is not None:
        print(f'дистилляция: цель {args.teacher_mix}·y + {1 - args.teacher_mix:.2f}·учитель, '
              f'веса строк по-прежнему |y|', flush=True)
    train_x, train_y = features[holdout:], targets[holdout:]
    hold_x, hold_y = features[:holdout], targets[:holdout]
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'устройство: {device}, обучение {len(train_x)} послед. x {train_x.shape[1]} шагов, '
          f'отложка {len(hold_x)}', flush=True)

    seq_weight = None
    if args.seq_weight:
        check_a6_index(data)
        started_weights = time.perf_counter()
        # Только по обучающей части: отложка не взвешивается, иначе её кривая
        # перестанет сравниваться с прошлыми прогонами.
        seq_weight, volatility = sequence_weights(train_x, low=args.seq_weight_low,
                                                  high=args.seq_weight_high)
        print(f'перевеска по std a6: std {volatility.min():.4f}…{volatility.max():.4f}, '
              f'вес {seq_weight.min():.2f}…{seq_weight.max():.2f} '
              f'(среднее {seq_weight.mean():.3f}, '
              f'геом. {np.exp(np.log(seq_weight).mean()):.3f}), '
              f'{time.perf_counter() - started_weights:.0f} с', flush=True)

    if args.seq_weight_energy:
        base = seq_weight if seq_weight is not None else np.ones(len(train_x))
        energy = sequence_energy(train_y)
        factor = energy ** -args.seq_weight_energy
        factor /= np.exp(np.log(factor).mean())
        seq_weight = base.astype(np.float64) * factor
        print(f'--seq-weight-energy {args.seq_weight_energy}: энергия посл. '
              f'{energy.min():.4f}…{energy.max():.4f}, множитель {factor.min():.2f}…'
              f'{factor.max():.2f}, итоговый вес {seq_weight.min():.2f}…{seq_weight.max():.2f}',
              flush=True)

    if args.add_data and args.add_data_weight != 1.0:
        # Множитель поверх перевески (или вместо неё): лосс делит на сумму весов,
        # так что меняется только доля --add-data в градиенте, не масштаб шага.
        base = seq_weight if seq_weight is not None else np.ones(len(train_x))
        seq_weight = base.astype(np.float64).copy()
        seq_weight[added_from:] *= args.add_data_weight
        share = seq_weight[added_from:].sum() / seq_weight.sum()
        print(f'--add-data-weight {args.add_data_weight}: доля добавленных посл. в весе '
              f'{share:.3f} (по числу {(len(train_x) - added_from) / len(train_x):.3f})', flush=True)

    extra = ({'state_dim': args.state_dim, 'memory_out': args.memory_out}
             if args.arch.startswith('ssm') else {})
    if args.arch == 'tcn':
        extra = {'kernel': args.kernel}
    if args.arch.startswith('res-'):
        extra = {'d_model': args.d_model, 'ffn': args.ffn}
    a7_values = None
    if args.a7_embed:
        a7_values = a7_vocabulary(train_x, args.stats_stride)
        extra.update(a7_embed=args.a7_embed, a7_count=len(a7_values))
        print(f'a7 как категория: {len(a7_values)} значений train '
              f'({a7_values.min():.3f}…{a7_values.max():.3f}) -> {args.a7_embed}', flush=True)
    if args.num_embed:
        extra['num_embed'] = args.num_embed
    model = build(args.arch, hidden=args.hidden, layers=args.layers,
                  standardize=args.standardize, ema_scales=ema_scales,
                  head_hidden=args.head_hidden, dropout=args.dropout, **extra).to(device)
    if args.num_embed:
        lo, inv, rows = embedding_stats(train_x, model.embed_kind, model.embed_k,
                                        args.stats_stride)
        model.set_embedding_stats(lo=torch.from_numpy(lo).to(device),
                                  inv=torch.from_numpy(inv).to(device))
        print(f'эмбеддинг чисел {args.num_embed}: по {rows} строкам, вход сети '
              f'{model.input_width}', flush=True)
    if a7_values is not None:
        model.set_embedding_stats(a7_values=torch.from_numpy(a7_values).to(device))
    scan_gap = None
    if ema_scales:
        scan_gap = check_ema_scan(model, device)
        print(f'отклонения от EMA на горизонтах {list(ema_scales)}: вход графа '
              f'{N_FEATURES + model.ema_width}, скан сходится с циклом до {scan_gap:.1e}',
              flush=True)
    if args.chrono_init > 0:
        model.chrono_init(args.chrono_init, torch.Generator().manual_seed(args.seed))
        model.to(device)
        print(f'хроно-инициализация: таймскейлы до {args.chrono_init:.0f} шагов', flush=True)
    horizons = tuple(int(h) for h in args.aux_horizons.split(',') if h.strip())
    if horizons:
        # После `build`, а не внутри: веса ствола при том же сиде выбираются
        # из RNG ровно как в контроле, поэтому сравнение остаётся парным.
        model.attach_aux(args.hidden, N_TARGETS * len(horizons))
        model.to(device)
        print(f'вспомогательные горизонты {list(horizons)}, вес {args.aux_weight}, '
              f'{N_TARGETS * len(horizons)} выходов только в обучении', flush=True)
    feature_horizons = tuple(int(h) for h in args.aux_features.split(',') if h.strip())
    delta_scale = None
    if feature_horizons:
        if horizons:
            raise SystemExit('--aux-features и --aux-horizons вместе не поддерживаются')
        delta_scale = future_delta_scales(train_x, feature_horizons, args.stats_stride)
        model.attach_aux(args.hidden, I0_WIDTH * len(feature_horizons))
        model.to(device)
        delta_scale = torch.from_numpy(delta_scale).to(device)
        print(f'предобучающая голова: изменение {I0_WIDTH} признаков i0 через '
              f'{list(feature_horizons)} шагов, вес {args.aux_weight}, '
              f'{I0_WIDTH * len(feature_horizons)} выходов только в обучении', flush=True)
    noise_sigma = None
    if args.input_noise > 0:
        mean, scale, rows = feature_statistics(train_x, args.stats_stride)
        noise_sigma = torch.from_numpy(
            (args.input_noise / scale).astype(np.float32)).to(device)
        print(f'шум на входе: {args.input_noise} std колонки, сигма '
              f'{float(noise_sigma.min()):.4f}…{float(noise_sigma.max()):.4f} '
              f'по {rows} строкам', flush=True)
    stats = None
    if args.standardize:
        started_stats = time.perf_counter()
        mean, scale, rows = feature_statistics(train_x, args.stats_stride)
        model.feat_shift.copy_(torch.from_numpy(mean).to(device))
        model.feat_scale.copy_(torch.from_numpy(scale).to(device))
        stats = {'rows': int(rows), 'mean': mean.tolist(), 'scale': scale.tolist()}
        print(f'стандартизация: {rows} строк, std признаков '
              f'{1 / scale.max():.3f}…{1 / scale.min():.3f}, '
              f'{time.perf_counter() - started_stats:.0f} с', flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay,
                                  betas=(args.beta1, args.beta2))
    batches_per_epoch = max(1, int(np.ceil(len(train_x) / args.batch)))
    chunks_per_batch = int(np.ceil(train_x.shape[1] / args.chunk))
    if args.window:
        if (train_t is not None or train_m is not None or horizons or feature_horizons
                or noise_rng_needed(args) or args.gcorr_weight > 0 or args.ema > 0):
            raise SystemExit('--window собран только для базового лосса: без учителя, маски, '
                             'aux, шума, gcorr и EMA весов')
        if not 0 <= args.burn_in < args.window <= train_x.shape[1]:
            raise SystemExit('--window: нужно 0 ≤ --burn-in < --window ≤ длины посл.')
        # «Эпоха» — столько же обучаемых строк, сколько в проходе по целым посл.
        batches_per_epoch = max(1, int(np.ceil(
            len(train_x) * train_x.shape[1] / (args.batch * (args.window - args.burn_in)))))
        chunks_per_batch = 1
        print(f'окна: {args.window} шагов, разгон {args.burn_in}, {args.batch} окон в батче, '
              f'{batches_per_epoch} шагов оптимизатора на эпоху', flush=True)
    if args.scheduler == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, pct_start=0.15,
            total_steps=max(1, args.epochs * batches_per_epoch * chunks_per_batch))
    else:  # постоянный lr: без отжига последняя эпоха не «садится», смотреть и лучшую
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    print(f'архитектура: {args.arch}, ширина {args.hidden}, слоёв {args.layers}, '
          f'состояний в графе {len(model.state_names())} '
          f'({", ".join(model.state_names())})', flush=True)
    print(f'параметров: {parameters}', flush=True)

    rng = np.random.default_rng(args.seed)
    # Отдельный генератор: шум не должен сдвигать выборку из общего потока,
    # иначе прогон с шумом отличается от контроля ещё и порядком батчей.
    noise_rng = (torch.Generator(device=device).manual_seed(args.seed)
                 if args.input_noise > 0 else None)
    history = []
    # Сохраняем и лучшую по отложке эпоху, и последнюю: OneCycle отжигает lr к
    # нулю, поэтому последняя обычно и есть лучшая, но отложка всего из 20
    # последовательностей шумит — выбор между ними делаем не здесь, а прогоном
    # обеих на полном valid.
    best_score, best_epoch, best_state = -float('inf'), 0, None
    ema = ({k: v.detach().clone() for k, v in model.state_dict().items()}
           if args.ema > 0 else None)
    started = time.perf_counter()
    gcorr = GlobalCorr(args.gcorr_decay) if args.gcorr_weight > 0 else None
    if gcorr is not None:
        print(f'лосс: wmse + {args.gcorr_weight}·(−глобальная корреляция), '
              f'затухание {args.gcorr_decay}', flush=True)
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_x))
        running, seen = 0.0, 0
        if args.window:
            running, seen = train_windows(model, optimizer, scheduler, train_x, train_y,
                                          seq_weight, rng, batches_per_epoch, args, device)
            order = order[:0]  # целые посл. в этой эпохе не идут
        for batch_start in range(0, len(order), args.batch):
            index = np.sort(order[batch_start:batch_start + args.batch])
            x = torch.from_numpy(np.array(train_x[index], dtype=np.float32))
            y = torch.from_numpy(np.array(train_y[index], dtype=np.float32))
            t = (None if train_t is None
                 else torch.from_numpy(np.array(train_t[index], dtype=np.float32)))
            m = (None if train_m is None
                 else torch.from_numpy(np.array(train_m[index], dtype=np.float32)))
            y_aux = None
            if horizons:
                # Хвост добивается нулями, а не последним значением: вес строки
                # это |y|, поэтому нулевой таргет сам себя выключает из лосса.
                y_aux = torch.cat([torch.cat([y[:, k:], torch.zeros_like(y[:, :k])], 1)
                                   for k in horizons], -1)
            batch_weight = None
            if seq_weight is not None:
                batch_weight = torch.from_numpy(
                    seq_weight[index].astype(np.float32)).to(device).view(-1, 1, 1)
            hiddens = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], args.chunk):
                piece = x[:, at:at + args.chunk].to(device)
                if noise_rng is not None:
                    piece = piece + noise_sigma * torch.randn(
                        piece.shape, generator=noise_rng, device=device, dtype=piece.dtype)
                label = torch.clamp(y[:, at:at + args.chunk].to(device), -METRIC_CLIP, METRIC_CLIP)
                # Вес — от настоящего таргета: метрика взвешивает по нему, а
                # учитель лишь сглаживает цель внутри этих весов.
                weight = label.abs()
                if t is not None:
                    label = (args.teacher_mix * label
                             + (1 - args.teacher_mix) * t[:, at:at + args.chunk].to(device))
                if m is not None:
                    weight = weight * (args.mask_floor + (1 - args.mask_floor)
                                       * m[:, at:at + args.chunk].to(device).unsqueeze(-1))
                if at < WARMUP:  # warm-up не скорится — и не учим на нём
                    weight[:, :WARMUP - at] = 0.0
                if batch_weight is not None:
                    weight = weight * batch_weight
                prediction, *hiddens = model(piece, *hiddens)
                if args.loss == 'corr':
                    loss = weighted_corr_loss(prediction, label, weight,
                                              args.scale_cap, args.scale_penalty)
                else:
                    loss = weighted_mse(prediction, label, weight)
                if gcorr is not None:
                    loss = loss + args.gcorr_weight * gcorr(prediction, label, weight)
                if horizons:
                    aux_label = torch.clamp(y_aux[:, at:at + args.chunk].to(device),
                                            -METRIC_CLIP, METRIC_CLIP)
                    aux_weight = aux_label.abs()
                    if at < WARMUP:
                        aux_weight[:, :WARMUP - at] = 0.0
                    if batch_weight is not None:
                        aux_weight = aux_weight * batch_weight
                    loss = loss + args.aux_weight * weighted_mse(
                        model.last_aux, aux_label, aux_weight)
                if feature_horizons:
                    loss = loss + args.aux_weight * future_delta_loss(
                        model.last_aux, x, at, args.chunk, feature_horizons,
                        delta_scale, batch_weight, device)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                hiddens = [h.detach() for h in hiddens]
                if ema is not None:
                    with torch.no_grad():
                        for name, value in model.state_dict().items():
                            if value.dtype.is_floating_point:
                                ema[name].mul_(args.ema).add_(value, alpha=1 - args.ema)
                            else:
                                ema[name].copy_(value)
                running += float(loss.detach()) * piece.shape[0]
                seen += piece.shape[0]
        score, sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        elapsed = time.perf_counter() - started
        history.append({'epoch': epoch + 1, 'train_loss': running / max(1, seen),
                        'holdout_gwp': score, 'holdout_t0': sides[0], 'holdout_t1': sides[1],
                        'minutes': round(elapsed / 60, 2)})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'эпоха {epoch + 1}/{args.epochs}: loss {running / max(1, seen):.5f}, '
              f'отложка GWP {score:.4f} (t0 {sides[0]:.4f} / t1 {sides[1]:.4f}), '
              f'{elapsed / 60:.1f} мин', flush=True)

    minutes = round((time.perf_counter() - started) / 60, 2)
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ema_score = None
    if ema is not None:  # отложка по EMA — пока модель ещё на GPU
        model.load_state_dict(ema)
        ema_score, ema_sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        print(f'EMA (decay {args.ema}): отложка GWP {ema_score:.4f} '
              f'(t0 {ema_sides[0]:.4f} / t1 {ema_sides[1]:.4f})', flush=True)
        model.load_state_dict(last_state)

    def save(state, stem):
        model.load_state_dict(state)
        torch.save(state, out / f'{stem}.pt')
        model.cpu()
        export_onnx(model, out / f'{stem}.onnx', torch.device('cpu'))
        if ema_scales:  # второй граф из тех же весов — только для батчевого скорера
            export_batch_onnx(model, out / f'{stem}_batch.onnx', torch.device('cpu'))
        if args.arch == 'tcn':
            export_tcn_batch_onnx(model, out / f'{stem}_batch.onnx', torch.device('cpu'))
        model.to(device)

    save(last_state, 'model_last')
    # Лучшая по отложке; если она же последняя — второй файл был бы копией.
    save(best_state if best_state is not None and best_epoch != len(history) else last_state,
         'model')
    if ema is not None:
        save(ema, 'model_ema')
    model.load_state_dict(last_state)

    (out / 'training_log.json').write_text(json.dumps({
        'args': vars(args), 'arch': args.arch, 'parameters': parameters,
        'code_hash': code_hash, 'device': str(device),
        'train_sequences': len(train_x), 'holdout_sequences': len(hold_x),
        'torch': torch.__version__, 'history': history,
        'best_epoch': best_epoch, 'best_holdout_gwp': best_score,
        'last_holdout_gwp': history[-1]['holdout_gwp'] if history else None,
        'ema_holdout_gwp': ema_score, 'feature_stats': stats,
        'ema_scales': list(ema_scales), 'ema_scan_gap': scan_gap,
        'seq_weight': None if seq_weight is None else {
            'feature': A6_NAME, 'index': A6_INDEX,
            'low': args.seq_weight_low, 'high': args.seq_weight_high,
            'mean': float(seq_weight.mean()),
            'geometric_mean': float(np.exp(np.log(seq_weight).mean())),
        },
        'minutes': minutes,
    }, indent=2))
    print(f'лучшая эпоха {best_epoch} (отложка {best_score:.4f}), '
          f'последняя {len(history)} (отложка {history[-1]["holdout_gwp"]:.4f})', flush=True)
    print(f'готово: {out}/model.onnx (лучшая), {out}/model_last.onnx (последняя)', flush=True)


if __name__ == '__main__':
    main()
