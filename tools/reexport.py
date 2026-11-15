"""Переэкспорт готового прогона из чекпойнта: новый граф из тех же весов, без переобучения.

    .venv/bin/python tools/reexport.py wnn-reslstm1-distmse-full [--stem model_last] [--suffix fh]

Модель собирается по `training_log.json` (аргументы обучения), веса — `<stem>.pt`, граф пишется
в `runs/<slug>-<suffix>/model/<stem>.onnx` рядом с копией лога — так новый граф идёт в
`scripts/04_candidate_ens.sh` и `03_validate.sh` как обычный прогон. Нужен, когда меняется
только экспорт (например, свёрнутая распределительная голова): веса и качество те же.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from src.export import export_batch_onnx, export_onnx, export_tcn_batch_onnx  # noqa: E402
from src.checkpoints import load_model, rebuild  # noqa: E402,F401 — rebuild: совместимость старых скриптов


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slug')
    ap.add_argument('--stem', default='model_last')
    ap.add_argument('--suffix', default='fh')
    a = ap.parse_args()
    src = ROOT / 'runs' / a.slug / 'model'
    dst = ROOT / 'runs' / f'{a.slug}-{a.suffix}' / 'model'
    dst.mkdir(parents=True, exist_ok=True)
    model = load_model(src, a.stem)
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
