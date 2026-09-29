"""Пакет весов ансамбля для C-инференса (`submission/cstep.c`) из чекпойнтов прогонов.

    .venv/bin/python tools/export_c.py --out runs/candidates/rgmd-c --weights 0.4,0.35,0.25 \\
        wnn-reslstm1-distmse-full wnn-resgru1-distmse-full wnn-mlp256-distmse-full[:model]

Участник — `слаг[:stem]` (по умолчанию model_last): модель собирается по `training_log.json`,
веса — `<stem>.pt`, как в `tools/reexport.py`. Пишет `cstep.npz` (план, веса, смешивание) и копии
`cstep.c` и `solution_c.py` → `solution.py` — каталог готов для `make_submission.py --model`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from reexport import rebuild  # noqa: E402
from src.cexport import export  # noqa: E402


def load_member(spec: str):
    slug, _, stem = spec.partition(':')
    model_dir = ROOT / 'runs' / slug / 'model'
    log = json.loads((model_dir / 'training_log.json').read_text())
    state = torch.load(model_dir / f'{stem or "model_last"}.pt', map_location='cpu')
    return rebuild(log['args'], state).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('members', nargs='+')
    ap.add_argument('--weights', default='', help='веса смешивания через запятую, сумма 1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--int8', action='store_true', help='веса матриц в int8 с масштабом на выход')
    a = ap.parse_args()
    blend = [float(w) for w in a.weights.split(',')] if a.weights else [1 / len(a.members)] * len(a.members)
    if len(blend) != len(a.members) or abs(sum(blend) - 1) > 1e-6:
        raise SystemExit(f'--weights: {len(a.members)} весов с суммой 1, дано {blend}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan, weights, blend_arr = export([load_member(m) for m in a.members], blend, quant=a.int8)
    np.savez(out / 'cstep.npz', plan=plan, weights=weights, blend=blend_arr)
    shutil.copy(ROOT / 'submission' / 'cstep.c', out / 'cstep.c')
    shutil.copy(ROOT / 'submission' / 'solution_c.py', out / 'solution.py')
    (out / 'members.json').write_text(json.dumps({'members': a.members, 'weights': blend, 'int8': a.int8}, indent=1))
    print(f'{out}: {len(a.members)} участн., весов {weights.size} ({weights.nbytes / 2**20:.2f} МБ)')


if __name__ == '__main__':
    main()
