"""Выгрузка весов ансамбля для `submission/cstep.c`: план (int32) + плоский float32-буфер.

Порядок массивов здесь — ровно порядок чтения в cstep.c (`step_res`, `step_plain`, `step_mlp`, `head`).
Голова пишется свёрнутой (FusedDistHead): нулевая корзина выкинута, log|v| ушёл в смещение —
как в шаговом ONNX-графе, поэтому C и граф считают одно и то же.

Линейный слой — `lin` в cstep.c: матрица упакована под `gemv` блоками по BLK выходов, внутри блока —
вход за входом (транспонированный блок подряд), затем смещение. У LSTM входная и рекуррентная
матрицы склеены в одну на [z, h] со смещением bih + bhh; у GRU раздельно — n-гейту нужна
рекуррентная часть отдельно.

`quant` — режим весов участника (в плане — последнее число): 0 — fp32; 1 (`True`) — веса матриц в int8 с
масштабом на выход (max|w| строки / 127), байты лежат в том же float32-буфере (добиты до кратного 4), активации
fp32 — ошибка только от округления весов; 2 — те же int8-веса в раскладке под целочисленное умножение
(`gemv_i8` в cstep.c: блоки по 16 выходов × 4 входа, VNNI `vpdpbusd`), активации квантуются в u8 на лету по
min/max вектора, суммы точные в int32. Голова и в режиме 2 пишется как в режиме 1: softmax по корзинам
чувствителен к ошибке входа, а весов в голове мало.
"""
from __future__ import annotations

import numpy as np
import torch

from src.models.base import DistHead, FusedDistHead
from src.models.mlp import MLPStack
from src.models.recurrent import RecurrentStack
from src.models.residual import PLE_COLUMNS, ResidualStack

PLAN = 12   # целых на участника, как в cstep.c
BLK = 64    # выходов в блоке упакованной матрицы, как в cstep.c
TYPES = {'lstm': 1, 'gru': 2}


def _np(t) -> np.ndarray:
    return t.detach().float().reshape(-1).numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)


def pack(weight: np.ndarray) -> np.ndarray:
    """(out, in) → блоки по BLK строк, каждый транспонирован: in × ширина блока, подряд."""
    return np.concatenate([weight[o:o + BLK].T.reshape(-1) for o in range(0, weight.shape[0], BLK)])


def pack_i8(q: np.ndarray) -> np.ndarray:
    """(out, in) int8 → раскладка `gemv_i8`: блоки по 16 выходов, в блоке — группы по 4 входа, в группе 16 × 4 байт
    (выход за выходом, его 4 входа подряд — одна 32-битная дорожка `vpdpbusd`). Выходы добиты до кратного 16,
    входы — до кратного 4 нулями."""
    out, n = q.shape
    gp, ng = -(-out // 16) * 16, -(-n // 4)
    padded = np.zeros((gp, ng * 4), np.int8)
    padded[:out, :n] = q
    return padded.reshape(gp // 16, 16, ng, 4).transpose(0, 2, 1, 3).reshape(-1)


def lin(weight, bias, quant: int) -> list[np.ndarray]:
    w = weight.detach().float().numpy() if isinstance(weight, torch.Tensor) else np.asarray(weight, np.float32)
    b = _np(bias)
    if not quant:
        return [pack(w).astype(np.float32), b]
    scale = np.abs(w).max(1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    if quant == 2:
        # [байты (16·⌈out/16⌉·⌈in/4⌉ float-слотов), scale (out), Σ_i q (out, целые — точно во float32), b (out)]
        raw = np.frombuffer(pack_i8(q).tobytes(), np.float32).copy()
        return [raw, scale.astype(np.float32), q.astype(np.int32).sum(1).astype(np.float32), b]
    raw = pack(q).tobytes()
    raw += b'\0' * (-len(raw) % 4)
    return [np.frombuffer(raw, np.float32).copy(), scale.astype(np.float32), b]


def _head(head, parts: list, quant: int) -> int:
    if not isinstance(head, DistHead):
        raise ValueError('C-шаг поддерживает только распределительную голову DistHead '
                         '(совместная голова H07 — пока только ONNX)')
    fused = FusedDistHead(head)
    parts.append(_np(fused.values))
    for layer in fused.heads:
        parts += lin(layer.weight, layer.bias, min(int(quant), 1))
    return int(fused.values.numel())


def _attention(attn, parts: list, quant: int) -> None:
    """WindowAttention в порядке `attention` из cstep.c: норма, смещения по лагу, запрос (масштаб
    dim^−½ вшит), [ключ; значение] одной матрицей, выход."""
    parts += [_np(attn.norm.weight), _np(attn.lag_bias)]
    parts += lin(attn.query.weight * attn.scale, attn.query.bias * attn.scale, quant)
    parts += lin(torch.cat([attn.key.weight, attn.value.weight]), torch.cat([attn.key.bias, attn.value.bias]), quant)
    parts += lin(attn.out.weight, attn.out.bias, quant)


def _rnn(rnn, lstm: bool, parts: list, quant: int) -> None:
    if rnn.num_layers != 1:
        raise ValueError('C-шаг: по одной ячейке на слой')
    if lstm:
        parts += lin(torch.cat([rnn.weight_ih_l0, rnn.weight_hh_l0], 1), rnn.bias_ih_l0 + rnn.bias_hh_l0, quant)
    else:
        parts += lin(rnn.weight_ih_l0, rnn.bias_ih_l0, quant) + lin(rnn.weight_hh_l0, rnn.bias_hh_l0, quant)


def member_arrays(model, quant: int = 0) -> tuple[list[int], list[np.ndarray]]:
    """(план без смещения, массивы в порядке чтения)."""
    parts: list[np.ndarray] = []
    # C получает 112 сырых чисел строки (у residual — ещё поток) и эмбеддингов входа не считает: их ширина
    # ушла бы в `in` плана, и первый слой читал бы за концом строки.
    if isinstance(model, ResidualStack):
        if model.ema_scales or model.standardize or model.num_embed or model.a7_embed:
            raise ValueError('C-шаг: residual без EMA-входа, стандартизации и эмбеддингов входа')
        kind = TYPES[model.cell]
        encoder = bool(model.ple_k or model.mlp is not None)
        if encoder:
            # Заголовок кодировщика (cstep.c, бит 2 в nscale): K, C, ширины MLP; затем lo, iw, μ и слои MLP.
            if len(model.in_mlp) > 2:
                raise ValueError('C-шаг: входной MLP не глубже двух слоёв')
            widths = list(model.in_mlp) + [0] * (2 - len(model.in_mlp))
            parts.append(np.array([model.ple_k, len(PLE_COLUMNS) if model.ple_k else 0, *widths], np.float32))
            if model.ple_k:
                parts += [_np(model.ple_lo), _np(model.ple_iw), _np(model.ple_mu)]
            for layer in model.mlp or ():
                parts += lin(layer.weight, layer.bias, quant)
        parts += lin(model.inp.weight, model.inp.bias, quant)
        for i, block in enumerate(model.blocks):
            parts.append(_np(block.norm1.weight))
            _rnn(block.rnn, kind == 1, parts, quant)
            parts += lin(block.proj.weight, block.proj.bias, quant)
            if model.attn is not None:
                _attention(model.attn[i], parts, quant)
            parts.append(_np(block.norm2.weight))
            parts += lin(block.up.weight, block.up.bias, quant) + lin(block.down.weight, block.down.bias, quant)
        v = _head(model.reg_head, parts, quant)
        if model.cross_dim or model.bin_mode or model.clock_mode:
            raise ValueError('C-шаг: ветки i1 → i0 (--cross-dim), BiN (--bin-mode) и часы событий (--clock-mode) '
                             'не поддержаны')
        window, dim = (model.attn_window, model.attn_dim) if model.attn is not None else (0, 0)
        # У residual поле nscale пустое — в нём биты: 1 — поток на входе [x, x − prev], 2 — кодировщик входа.
        plan = [kind, model.inp.in_features, model.inp.out_features, model.hidden,
                model.blocks[0].up.out_features, v, len(model.blocks), window, dim,
                int(model.diff_input) | (2 if encoder else 0)]
    elif isinstance(model, RecurrentStack):
        if (model.ema_scales or model.standardize or model.num_embed or model.a7_embed or model.side is not None
                or model.cell not in TYPES):
            raise ValueError('C-шаг: стек LSTM/GRU без EMA-входа, стандартизации, эмбеддингов входа и боковой ветки')
        for cell in model.cells:
            _rnn(cell, model.cell == 'lstm', parts, quant)
        v = _head(model.reg_head, parts, quant)
        plan = [3 + TYPES[model.cell], model.input_width, 0, model.hidden, 0, v, len(model.cells), 0, 0, 0]
    elif isinstance(model, MLPStack):
        linears = [m for m in model.body if isinstance(m, torch.nn.Linear)]
        if len(linears) != 2 or model.dropout or len(model.blocks):
            raise ValueError('C-шаг: MLP из двух слоёв без residual-блоков')
        keep = model.ema_keep.view(len(model.ema_scales), -1)[:, 0]
        vol = model.vol_keep.view(len(model.vol_scales), -1)[:, 0] if model.vol_scales else np.zeros(0, np.float32)
        parts += [_np(keep), _np(vol), _np(model.in_shift), _np(model.in_scale)]
        for layer in linears:
            parts += lin(layer.weight, layer.bias, quant)
        v = _head(model.reg_head, parts, quant)
        # У MLP поле d пустое — в нём число шкал волатильности (cstep.c, Member.nvol).
        plan = [3, model.input_width, len(model.vol_scales), 0, 0, v, 0, linears[0].out_features,
                linears[1].out_features, len(model.ema_scales)]
    else:
        raise ValueError(f'C-шаг не знает {type(model).__name__}')
    return plan, parts


def export(models, blend, quant: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (plan int32, weights float32, blend float32) для `cinit`."""
    if len(models) != len(blend):
        raise ValueError('по весу смешивания на участника')
    plan, chunks, offset = [len(models)], [], 0
    for model in models:
        member_plan, parts = member_arrays(model, quant)
        flat = np.concatenate(parts)
        plan += member_plan + [offset, int(quant)]
        chunks.append(flat)
        offset += flat.size
    return np.asarray(plan, np.int32), np.concatenate(chunks), np.asarray(blend, np.float32)
