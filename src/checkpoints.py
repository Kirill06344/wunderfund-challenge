"""Восстановление обученных моделей из training_log.json и checkpoint.

Общий путь для C/ONNX-экспорта и диагностик. Не читает обучающие данные
и не выбирает эпоху: вызывающий код задаёт конкретный stem.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .models import build


def rebuild(args: dict, state: dict):
    unsupported = [k for k in ('num_embed', 'a7_embed', 'side_mlp') if args.get(k)]
    if unsupported or args.get('heads', 1) > 1:
        raise SystemExit(f'переэкспорт не умеет {unsupported or ["heads"]}: нужна статистика train')
    extra = {}
    if args['arch'].startswith('res-'):
        extra = {'d_model': args['d_model'], 'ffn': args['ffn']}
        if args.get('attn_window'):
            extra.update(attn_window=args['attn_window'], attn_dim=args['attn_dim'])
        if args.get('diff_input'):
            extra['diff_input'] = True
        if args.get('dist_regime'):
            extra['dist_regime'] = True
        if args.get('cross_dim'):
            extra.update(cross_dim=args['cross_dim'], cross_product=args.get('cross_product', False))
        if args.get('bin_mode'):
            extra['bin_mode'] = args['bin_mode']
    if args['arch'] in ('ssm', 'ssm-lstm'):
        extra = {k: args[k] for k in ('state_dim', 'memory_out') if k in args}
    if args['arch'] == 'tcn' and 'kernel' in args:
        extra['kernel'] = args['kernel']
    if args['arch'] == 'mlplob':
        extra = {'window': args['lob_window'], 'd_model': args['d_model'],
                 'time_hidden': args['lob_time_hidden'], 'feat_hidden': args['ffn']}
    if args['arch'] == 'mlp' and args.get('mlp_res'):
        extra = {'res_blocks': args['mlp_res'], 'ffn': args['ffn']}
    if args['arch'] == 'mamba':
        extra = {'d_model': args['d_model'], 'expand': args['mamba_expand'], 'state': args['mamba_state']}
    if args['arch'] == 'event':
        extra = {'event_hidden': args['event_hidden'], 'event_in': args['event_in']}
    if args.get('vol_scales'):
        extra['vol_scales'] = tuple(float(s) for s in str(args['vol_scales']).replace(',', ' ').split())
        if args.get('vol_only'):
            extra['vol_only'] = True
    if args.get('dist'):
        extra['dist_bins'] = int(state['reg_head.values'].numel())
    ema_scales = tuple(float(s) for s in str(args.get('ema_scales', '')).replace(',', ' ').split())
    model = build(args['arch'], hidden=args['hidden'], layers=args['layers'],
                  standardize=args.get('standardize', False), ema_scales=ema_scales,
                  head_hidden=args.get('head_hidden', 0), dropout=args.get('dropout', 0.0), **extra)
    model.load_state_dict(state)
    return model


def load_model(model_dir: Path, stem: str = 'model_last'):
    """Загрузить конкретный checkpoint на CPU в режиме оценки."""
    model_dir = Path(model_dir)
    log = json.loads((model_dir / 'training_log.json').read_text())
    state = torch.load(model_dir / f'{stem}.pt', map_location='cpu', weights_only=True)
    return rebuild(log['args'], state).eval()
