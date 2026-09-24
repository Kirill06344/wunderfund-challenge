"""Прогнозы ансамбля-учителя на обучающей подвыборке — таргеты для дистилляции.

Ансамбль из трёх моделей даёт на valid 0.68419 против 0.68163 у лучшей
одиночной, но по такту не влезает. Дистилляция переносит его в одну сеть:
ученик учится на смеси `α·y + (1−α)·учитель` (`training.train --teacher`).

Прогон идёт по тем же `features.npy`, что видит тренер (float16 → float32),
в том же порядке последовательностей, поэтому индексы совпадают один в один.
Пишется `teacher.npy` float16 [N, 20000, 2] — прогноз клипуется в [-2, 2],
как и таргет в лоссе; шум округления float16 на этом диапазоне ≤ 1e-3.

    .venv/bin/python tools/make_teacher.py --data data/subset_10607 \
        --out data/teacher_3 runs/a/model/model.onnx runs/b/model/model.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import numpy as np

from score_batch import BatchRunner  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='каталог с features.npy')
    parser.add_argument('--out', required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('models', nargs='+')
    args = parser.parse_args()

    features = np.load(Path(args.data) / 'features.npy', mmap_mode='r')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    teacher = np.lib.format.open_memmap(out / 'teacher.npy', mode='w+', dtype=np.float16,
                                        shape=(features.shape[0], features.shape[1], 2))
    runners = [BatchRunner(Path(m), args.threads) for m in args.models]
    started = time.time()
    for start in range(0, len(features), args.batch):
        x = np.asarray(features[start:start + args.batch], dtype=np.float32)
        total = runners[0].run(x)
        for runner in runners[1:]:
            total = total + runner.run(x)
        teacher[start:start + len(x)] = np.clip(total / len(runners), -2, 2)
        if start % 400 == 0:
            done = start + len(x)
            eta = (time.time() - started) / done * (len(features) - done)
            print(f'{done}/{len(features)}, осталось ~{eta / 60:.0f} мин', flush=True)
    teacher.flush()
    # manifest.json — с полями `sequences` и `seed` исходной подвыборки: его
    # читает tools/kaggle_upload.py, а заодно он пришпиливает учителя к данным.
    source = json.loads((Path(args.data) / 'manifest.json').read_text())
    (out / 'manifest.json').write_text(json.dumps({
        'teacher_models': [str(Path(m).resolve().relative_to(ROOT)) for m in args.models],
        'data': str(Path(args.data)), 'sequences': source['sequences'], 'seed': source['seed'],
        'shape': list(teacher.shape), 'dtype': 'float16',
    }, indent=2, ensure_ascii=False))
    print(f'готово: {out / "teacher.npy"}, {(time.time() - started) / 60:.1f} мин')


if __name__ == '__main__':
    main()
