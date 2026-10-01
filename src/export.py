"""Экспорт в ONNX: шаговый граф для сабмита и батчевые графы для скорера.

Перед экспортом стандартизация входа вшивается в веса первого слоя
(`fold_standardization`), а свёртка и скан EMA сверяются с моделью.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.models import N_FEATURES, DistHead, ZeroStateWrapper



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


def fuse_dist_head(model, folded, device):
    """DistHead → FusedDistHead (меньше узлов в шаговом графе); выход тот же с точностью до ε.

    Сверка — только на строках, где знаменатель Σπ·|v| старой головы не крошечный: при почти всей
    массе в нулевой корзине старая голова из-за ε = 1e-6 отдаёт ≈ 0, а свёрнутая — условное среднее
    по ненулевым корзинам (оптимум метрики). На случайном входе MLP (нормировка ×50) такое бывает,
    на данных — нет: R и dL полного train дали на полном valid тот же GWP до 8-го знака.
    """
    if not isinstance(getattr(folded, 'reg_head', None), DistHead):
        return folded
    if folded is model:
        folded = copy.deepcopy(model)
    folded.reg_head = folded.reg_head.fused()
    folded.eval()
    sample = torch.randn(1, 64, N_FEATURES, device=device) * 1.5
    captured = []
    hook = model.reg_head.register_forward_hook(lambda m, inp, out: captured.append(inp[0]))
    with torch.no_grad():
        before = model(sample, *model.zero_state(1, device))[0]
        after = folded(sample, *folded.zero_state(1, device))[0]
    hook.remove()
    head = model.reg_head
    with torch.no_grad():
        denom = torch.stack([torch.softmax(h(captured[0]), -1) @ head.values.abs() for h in head.heads], -1)
    sane = denom > 1e-3
    gap = float((before - after).abs()[sane].max()) if bool(sane.any()) else 0.0
    if gap > 1e-2:
        raise SystemExit(f'свёрнутая распределительная голова разошлась с моделью: max|Δ| = {gap:.2e}')
    return folded


def prepare_export(model, device):
    model.eval()
    # Логиты последнего шага обучения (DistHead) держат граф автоградa: deepcopy на них падает.
    if getattr(getattr(model, 'reg_head', None), 'last_logits', None) is not None:
        model.reg_head.last_logits = None
    folded = fold_standardization(model)
    if folded is not model:
        check_folding(model, folded, device)
    folded = fuse_dist_head(model, folded, device)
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
    width = folded.input_width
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
        'ema_scales': list(folded.ema_scales), 'vol_scales': list(folded.vol_scales),
        'vol_only': bool(folded.vol_only),
        'n_features': N_FEATURES,
    }, indent=2))
    model.train()


def export_tcn_batch_onnx(model, path: Path, device):
    """TCN (и `res-*` с вниманием) для батчевого скорера: вся последовательность за вызов,
    без входов-состояний.

    Шаговый граф держит буферы свёрток (окна внимания) входами — батчевый скорер умеет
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
