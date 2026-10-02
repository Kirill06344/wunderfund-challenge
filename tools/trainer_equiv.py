"""Тренер старого коммита против текущего: побитово ли совпадают веса на пути по умолчанию, и не сдвигает ли
`--swa-start` траекторию (`model_last`). Если да — старый полный прогон того же сида служит парным контролем
варианту с SWA: сравнивать `model_last` ↔ `model_last` (тот же порядок батчей).

    .venv/bin/python tools/trainer_equiv.py 101e1ed --arch res    # W (код 3dc9e8ca)
    .venv/bin/python tools/trainer_equiv.py 8ae3707 --arch mlp    # Md, rGd (код 2d489726)

Мини-обучение на CPU (`data/subset_20`, 10 посл. по 1100 шагов, 2 эпохи), distmse + перевеска std a6, как в
полных рецептах. Хэш кода включает игнорируемые git `src/seqweights/*.npy` и `src/init/*.pt`: в старое дерево
кладутся те, что старше коммита, — печатаемый хэш сверять с `code_hash` в training_log.json прогона.
Выход 1, если веса расходятся.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
COMMON = ['--epochs', '2', '--batch', '4', '--chunk', '512', '--lr', '2e-3', '--seed', '1', '--holdout', '2',
          '--sequences', '10', '--steps-per-sequence', '1100', '--dist', '--dist-mse', '1', '--seq-weight']
ARCH = {'res': ['--arch', 'res-lstm', '--layers', '1', '--hidden', '16', '--d-model', '16', '--ffn', '32'],
        'mlp': ['--arch', 'mlp', '--layers', '2', '--hidden', '32', '--ema-scales', '8,28,150,1250']}


def old_tree(commit: str, into: Path) -> Path:
    subprocess.run(f'git -C "{ROOT}" archive {commit} src | tar -x -C "{into}"', shell=True, check=True)
    when = int(subprocess.check_output(['git', '-C', str(ROOT), 'log', '-1', '--format=%ct', commit]))
    for sub, pattern in (('seqweights', '*.npy'), ('init', '*.pt')):
        (into / 'src' / sub).mkdir(parents=True, exist_ok=True)
        for f in (ROOT / 'src' / sub).glob(pattern):
            if f.stat().st_mtime <= when:
                shutil.copy2(f, into / 'src' / sub)
    return into


def code_hash(tree: Path) -> str:
    return subprocess.check_output([PY, '-c', 'from pathlib import Path; from src.codehash import package_hash; '
                                    'print(package_hash(Path("src")))'], cwd=tree, text=True).strip()


def train(tree: Path, out: Path, extra: list[str], data: str) -> Path:
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}
    cmd = [PY, '-m', 'src.train', '--data', data, '--out', str(out), *COMMON, *extra]
    done = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f'обучение упало ({tree.name}):\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}')
    return out / 'model_last.pt'


def compare(a: Path, b: Path) -> tuple[int, list[str], list[str]]:
    import torch
    x = torch.load(a, map_location='cpu', weights_only=True)
    y = torch.load(b, map_location='cpu', weights_only=True)
    common = sorted(set(x) & set(y))
    return len(common), [k for k in common if not torch.equal(x[k], y[k])], sorted(set(x) ^ set(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('commit', help='коммит тренера старого прогона')
    ap.add_argument('--arch', choices=sorted(ARCH), required=True)
    ap.add_argument('--data', default=str(ROOT / 'data/subset_20'))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='trainer_equiv_') as tmp:
        tmp = Path(tmp)
        (tmp / 'old').mkdir()
        old = old_tree(a.commit, tmp / 'old')
        print(f'код: {a.commit} → {code_hash(old)}, рабочее дерево → {code_hash(ROOT)}', flush=True)
        arch = ARCH[a.arch]
        base = train(old, tmp / 'out-old', arch, a.data)
        now = train(ROOT, tmp / 'out-now', arch, a.data)
        swa = train(ROOT, tmp / 'out-swa', arch + ['--swa-start', '0.5', '--swa-every', '1'], a.data)
        bad = False
        for name, (p, q) in {'старый ↔ текущий': (base, now), 'без SWA ↔ с SWA (model_last)': (now, swa)}.items():
            n, unequal, only = compare(p, q)
            bad |= bool(unequal)
            print(f'{name}: общих тензоров {n}, различаются {len(unequal)} {unequal[:5]}, только в одном: {only}')
        if not (tmp / 'out-swa' / 'model_swa.pt').exists():
            raise SystemExit('прогон с --swa-start не записал model_swa.pt')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
