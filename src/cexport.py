"""Выгрузка весов ансамбля для `submission/cstep.c`: план (int32) + плоский float32-буфер.

Порядок массивов здесь — ровно порядок чтения в cstep.c (`step_res`, `step_mlp`, `head`).
Голова пишется свёрнутой (FusedDistHead): нулевая корзина выкинута, log|v| ушёл в смещение —
как в шаговом ONNX-графе, поэтому C и граф считают одно и то же.

Матрицы упакованы под `gemv` в cstep.c: блоками по BLK выходов, внутри блока — вход за входом
(транспонированный блок подряд). У LSTM входная и рекуррентная матрицы склеены в одну на [z, h]
со смещением bih + bhh; у GRU раздельно — n-гейту нужна рекуррентная часть отдельно.
"""
from __future__ import annotations

import numpy as np
import torch

from src.models.base import DistHead, FusedDistHead
from src.models.mlp import MLPStack
from src.models.recurrent import RecurrentStack
from src.models.residual import ResidualStack

PLAN = 12   # целых на участника, как в cstep.c
BLK = 64    # выходов в блоке упакованной матрицы, как в cstep.c
TYPES = {'lstm': 1, 'gru': 2}


def pack(weight: torch.Tensor) -> torch.Tensor:
    """(out, in) → блоки по BLK строк, каждый транспонирован: in × ширина блока, подряд."""
    weight = weight.detach().float()
    return torch.cat([weight[o:o + BLK].t().reshape(-1) for o in range(0, weight.shape[0], BLK)])


def _head(head, parts: list) -> int:
    if not isinstance(head, DistHead):
        raise ValueError('C-шаг поддерживает только распределительную голову')
    fused = FusedDistHead(head)
    for lin in fused.heads:
        parts += [pack(lin.weight), lin.bias]
    parts.append(fused.values.view(-1))
    return int(fused.values.numel())


def _rnn(rnn, lstm: bool, parts: list) -> None:
    if rnn.num_layers != 1:
        raise ValueError('C-шаг: по одной ячейке на слой')
    if lstm:
        parts += [pack(torch.cat([rnn.weight_ih_l0, rnn.weight_hh_l0], 1)), rnn.bias_ih_l0 + rnn.bias_hh_l0]
    else:
        parts += [pack(rnn.weight_ih_l0), rnn.bias_ih_l0, pack(rnn.weight_hh_l0), rnn.bias_hh_l0]


def member_arrays(model) -> tuple[list[int], list[torch.Tensor]]:
    """(план без смещения, массивы весов в порядке чтения)."""
    parts: list[torch.Tensor] = []
    if isinstance(model, ResidualStack):
        if model.attn is not None or model.ema_scales or model.standardize or model.num_embed:
            raise ValueError('C-шаг: residual без внимания, EMA-входа и стандартизации')
        kind = TYPES[model.cell]
        parts += [pack(model.inp.weight), model.inp.bias]
        for block in model.blocks:
            parts.append(block.norm1.weight)
            _rnn(block.rnn, kind == 1, parts)
            parts += [pack(block.proj.weight), block.proj.bias, block.norm2.weight,
                      pack(block.up.weight), block.up.bias, pack(block.down.weight), block.down.bias]
        v = _head(model.reg_head, parts)
        plan = [kind, model.inp.in_features, model.inp.out_features, model.hidden,
                model.blocks[0].up.out_features, v, len(model.blocks), 0, 0, 0]
    elif isinstance(model, MLPStack):
        linears = [m for m in model.body if isinstance(m, torch.nn.Linear)]
        if len(linears) != 2 or model.dropout:
            raise ValueError('C-шаг: MLP из двух слоёв')
        keep = model.ema_keep.view(len(model.ema_scales), -1)[:, 0]
        parts += [keep, model.in_shift, model.in_scale]
        for lin in linears:
            parts += [pack(lin.weight), lin.bias]
        v = _head(model.reg_head, parts)
        plan = [3, model.input_width, 0, 0, 0, v, 0, linears[0].out_features, linears[1].out_features,
                len(model.ema_scales)]
    elif isinstance(model, RecurrentStack):
        if (model.ema_scales or model.standardize or model.num_embed or model.side is not None
                or model.cell not in TYPES):
            raise ValueError('C-шаг: стек LSTM/GRU без EMA-входа, стандартизации и боковой ветки')
        for cell in model.cells:
            _rnn(cell, model.cell == 'lstm', parts)
        v = _head(model.reg_head, parts)
        plan = [3 + TYPES[model.cell], model.input_width, 0, model.hidden, 0, v, len(model.cells), 0, 0, 0]
    else:
        raise ValueError(f'C-шаг не знает {type(model).__name__}')
    return plan, parts


def export(models, blend) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (plan int32, weights float32, blend float32) для `cinit`."""
    if len(models) != len(blend):
        raise ValueError('по весу смешивания на участника')
    plan, chunks, offset = [len(models)], [], 0
    for model in models:
        member_plan, parts = member_arrays(model)
        flat = np.concatenate([p.detach().float().reshape(-1).numpy() for p in parts])
        plan += member_plan + [offset, 0]
        chunks.append(flat)
        offset += flat.size
    return (np.asarray(plan, np.int32), np.concatenate(chunks).astype(np.float32),
            np.asarray(blend, np.float32))
