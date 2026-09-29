"""Выгрузка весов ансамбля для `submission/cstep.c`: план (int32) + плоский float32-буфер.

Порядок массивов здесь — ровно порядок чтения в cstep.c (`step_res`, `step_mlp`, `head`).
Голова пишется свёрнутой (FusedDistHead): нулевая корзина выкинута, log|v| ушёл в смещение —
как в шаговом ONNX-графе, поэтому C и граф считают одно и то же.
"""
from __future__ import annotations

import numpy as np
import torch

from src.models.base import DistHead, FusedDistHead
from src.models.mlp import MLPStack
from src.models.residual import ResidualStack

PLAN = 12   # целых на участника, как в cstep.c
TYPES = {'lstm': 1, 'gru': 2}


def _head(head, parts: list) -> int:
    if not isinstance(head, DistHead):
        raise ValueError('C-шаг поддерживает только распределительную голову')
    fused = FusedDistHead(head)
    for lin in fused.heads:
        parts += [lin.weight, lin.bias]
    parts.append(fused.values.view(-1))
    return int(fused.values.numel())


def member_arrays(model) -> tuple[list[int], list[torch.Tensor]]:
    """(план без смещения, массивы весов в порядке чтения)."""
    parts: list[torch.Tensor] = []
    if isinstance(model, ResidualStack):
        if model.attn is not None or model.ema_scales or model.standardize or model.num_embed:
            raise ValueError('C-шаг: residual без внимания, EMA-входа и стандартизации')
        kind = TYPES[model.cell]
        parts += [model.inp.weight, model.inp.bias]
        for block in model.blocks:
            rnn = block.rnn
            if rnn.num_layers != 1:
                raise ValueError('C-шаг: одна ячейка на блок')
            parts += [block.norm1.weight, rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0,
                      block.proj.weight, block.proj.bias, block.norm2.weight,
                      block.up.weight, block.up.bias, block.down.weight, block.down.bias]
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
            parts += [lin.weight, lin.bias]
        v = _head(model.reg_head, parts)
        plan = [3, model.input_width, 0, 0, 0, v, 0, linears[0].out_features, linears[1].out_features,
                len(model.ema_scales)]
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
