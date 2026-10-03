"""Переэкспорт готового прогона из чекпойнта: новый граф из тех же весов, без переобучения.

    .venv/bin/python tools/reexport.py wnn-reslstm1-distmse-full [--stem model_last] [--suffix fh]

Модель собирается по `training_log.json` (аргументы обучения), веса — `<stem>.pt`, граф пишется
в `runs/<slug>-<suffix>/model/<stem>.onnx` рядом с копией лога — так новый граф идёт в
`scripts/04_candidate_ens.sh` и `03_validate.sh` как обычный прогон. Нужен, когда меняется
только экспорт (например, свёрнутая распределительная голова): веса и качество те же.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from src.export import export_batch_onnx, export_onnx, export_tcn_batch_onnx  # noqa: E402
from src.models import build  # noqa: E402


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slug')
    ap.add_argument('--stem', default='model_last')
    ap.add_argument('--suffix', default='fh')
    a = ap.parse_args()
    src = ROOT / 'runs' / a.slug / 'model'
    dst = ROOT / 'runs' / f'{a.slug}-{a.suffix}' / 'model'
    dst.mkdir(parents=True, exist_ok=True)
    log = json.loads((src / 'training_log.json').read_text())
    state = torch.load(src / f'{a.stem}.pt', map_location='cpu')
    model = rebuild(log['args'], state)
    cpu = torch.device('cpu')
    export_onnx(model, dst / f'{a.stem}.onnx', cpu)
    if model.ema_scales:
        export_batch_onnx(model, dst / f'{a.stem}_batch.onnx', cpu)
    if getattr(model, 'attn', None) is not None:
        export_tcn_batch_onnx(model, dst / f'{a.stem}_batch.onnx', cpu)
    shutil.copy(src / 'training_log.json', dst / 'training_log.json')
    print(f'{dst}/{a.stem}.onnx')


if __name__ == '__main__':
    main()
