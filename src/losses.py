"""Лоссы и метрика: weighted MSE под Global Weighted Pearson и его варианты."""
from __future__ import annotations

import numpy as np
import torch

from src.data import DELTA_CLIP, I0_WIDTH, METRIC_CLIP, WARMUP
from src.models import N_TARGETS



def ordinal_nll(logits, target_idx):
    """Порядковый лосс распределительной головы: V − 1 бинарных задач «y > v_k» по кумулятивным вероятностям.

    Вероятности — тот же softmax по V упорядоченным значениям, что у DistHead (инференс не меняется),
    но штраф — сумма бинарных кросс-энтропий по всем порогам: P(y > v_k) = Σ_{j>k} π_j против 1[y > v_k].
    Промах на соседнюю корзину стоит одного порога, на дальнюю — всех между ними, а кросс-энтропия по
    классам штрафует их одинаково. Монотонность CDF — по построению (одиночные сигмоиды её не держат).
    Лог-вероятности — через logcumsumexp, без вычитания вероятностей. logits (…, V), target_idx (…) → (…).
    """
    lse = torch.logsumexp(logits, -1, keepdim=True)
    log_le = torch.logcumsumexp(logits, -1)[..., :-1] - lse                          # log P(y ≤ v_k)
    log_gt = torch.logcumsumexp(logits.flip(-1), -1).flip(-1)[..., 1:] - lse         # log P(y > v_k)
    thresholds = torch.arange(logits.shape[-1] - 1, device=logits.device)
    above = (target_idx.unsqueeze(-1) > thresholds).to(logits.dtype)
    return -(above * log_gt + (1 - above) * log_le).sum(-1)


def weighted_mse(prediction, target, weight, norm: float | None = None):
    """Σw(p − y)² / Σw по чанку, либо / norm — постоянный знаменатель (`--loss-norm global`)."""
    if norm is not None:
        return (weight * (prediction - target) ** 2).sum() / norm
    total = weight.sum()
    if total <= 0:
        return prediction.sum() * 0.0
    return (weight * (prediction - target) ** 2).sum() / total


def weighted_pearson_loss(prediction, target, weight):
    """1 − взвешенный Пирсон по всем строкам чанка, отдельно по таргетам, среднее.

    Вес — |y| с множителями строки, как в метрике; центрирование — взвешенным средним чанка.
    Вклад масштаба прогноза ноль: член учит только направление, масштаб держит MSE.
    """
    p = prediction.reshape(-1, N_TARGETS).float()
    y = target.reshape(-1, N_TARGETS).float()
    w = weight.reshape(-1, N_TARGETS).float()
    total = w.sum(0).clamp_min(1e-8)
    dy = y - (w * y).sum(0) / total
    dp = p - (w * p).sum(0) / total
    cov = (w * dy * dp).sum(0) / total
    rho = cov / torch.sqrt((w * dy * dy).sum(0) / total * ((w * dp * dp).sum(0) / total) + 1e-12)
    return (1.0 - rho).mean()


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
