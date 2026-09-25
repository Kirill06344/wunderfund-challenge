"""Подвыборка train.parquet в компактные .npy для заливки на Kaggle.

`train.parquet` — 29 ГБ на диске и ~95 ГБ в развёрнутом float32 против 16 ГБ
RAM, поэтому читаем только по одному row group за раз (один row group = одна
последовательность в 20 000 строк) и пишем сразу в memmap на диск.

Признаки — float16 (шум округления 0.16% от std признака, проверено), таргеты
float32: их всего два столбца, экономить на них нечего, а веса метрики `|y|`
считаются именно по ним.

Последовательности берутся целиком: модель рекуррентная и учится на
непрерывности, прореживание по времени дало бы ей другой процесс.

    .venv/bin/python tools/make_subset.py --sequences 200 --seed 1

Воспроизводимость: сид и явный список выбранных row group'ов пишутся в
manifest.json (требование верификации топ-8).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, validate_sequence  # noqa: E402

FEATURE_DTYPE = np.float16
TARGET_DTYPE = np.float32


def git_commit() -> str:
    try:
        return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


def build(source: Path, out: Path, sequences: int, seed: int) -> dict:
    parquet = pq.ParquetFile(source)
    expected = ['seq_ix', 'step_in_seq', 'need_prediction', *FEATURE_COLUMNS, *TARGET_COLUMNS]
    # valid.parquet отличается колонкой is_scored — для обучения на train + valid
    # она не нужна, колонки читаются по именам.
    names = [n for n in parquet.schema_arrow.names if n != 'is_scored']
    if names != expected:
        raise ValueError(f'неожиданная схема {source.name}: {parquet.schema_arrow.names[:6]}…')
    total = parquet.num_row_groups
    if sequences > total:
        raise ValueError(f'запрошено {sequences} последовательностей, в файле {total}')

    rng = np.random.default_rng(seed)
    groups = np.sort(rng.choice(total, sequences, replace=False)).astype(int)

    out.mkdir(parents=True, exist_ok=True)
    features = np.lib.format.open_memmap(
        out / 'features.npy', mode='w+', dtype=FEATURE_DTYPE,
        shape=(sequences, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)))
    targets = np.lib.format.open_memmap(
        out / 'targets.npy', mode='w+', dtype=TARGET_DTYPE,
        shape=(sequences, SEQUENCE_LENGTH, len(TARGET_COLUMNS)))

    seq_ids = []
    started = time.perf_counter()
    for slot, group in enumerate(groups):
        table = parquet.read_row_group(int(group))
        seq, _ = validate_sequence(table)
        block = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        if not np.isfinite(block).all():
            raise ValueError(f'нефинитные признаки в row group {group}')
        label = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(TARGET_DTYPE)
        if not np.isfinite(label).all():
            raise ValueError(f'нефинитные таргеты в row group {group}')
        features[slot] = block.astype(FEATURE_DTYPE)
        targets[slot] = label
        seq_ids.append(seq)
        if (slot + 1) % 25 == 0 or slot + 1 == sequences:
            elapsed = time.perf_counter() - started
            print(f'[{slot + 1}/{sequences}] {elapsed:.0f} с, '
                  f'осталось ~{elapsed / (slot + 1) * (sequences - slot - 1):.0f} с', flush=True)
    features.flush()
    targets.flush()

    if len(set(seq_ids)) != sequences:
        raise ValueError('дубли seq_ix в подвыборке')

    manifest = {
        'source': source.name,
        'sequences': sequences,
        'sequence_length': SEQUENCE_LENGTH,
        'seed': seed,
        'row_groups': [int(g) for g in groups],
        'seq_ix': [int(s) for s in seq_ids],
        'feature_columns': FEATURE_COLUMNS,
        'target_columns': list(TARGET_COLUMNS),
        'features': {'file': 'features.npy', 'dtype': str(np.dtype(FEATURE_DTYPE)),
                     'shape': list(features.shape)},
        'targets': {'file': 'targets.npy', 'dtype': str(np.dtype(TARGET_DTYPE)),
                    'shape': list(targets.shape)},
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git_commit': git_commit(),
        'build_seconds': round(time.perf_counter() - started, 1),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def verify(source: Path, out: Path, manifest: dict, samples: int = 5) -> None:
    """Сверка записанного с исходным parquet на нескольких случайных слотах."""
    parquet = pq.ParquetFile(source)
    features = np.load(out / 'features.npy', mmap_mode='r')
    targets = np.load(out / 'targets.npy', mmap_mode='r')
    rng = np.random.default_rng(12345)
    slots = rng.choice(manifest['sequences'], min(samples, manifest['sequences']), replace=False)
    worst = 0.0
    for slot in slots:
        table = parquet.read_row_group(manifest['row_groups'][int(slot)])
        seq, _ = validate_sequence(table)
        if seq != manifest['seq_ix'][int(slot)]:
            raise ValueError(f'слот {slot}: seq_ix не совпал')
        block = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        label = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        if not np.array_equal(np.asarray(targets[slot]), label):
            raise ValueError(f'слот {slot}: таргеты записаны неточно')
        difference = np.abs(np.asarray(features[slot], dtype=np.float32) - block)
        expected = np.abs(block.astype(FEATURE_DTYPE).astype(np.float32) - block)
        if not np.array_equal(difference, expected):
            raise ValueError(f'слот {slot}: признаки отличаются не только округлением')
        worst = max(worst, float((difference / np.maximum(block.std(0), 1e-12)).max()))
    print(f'сверка с parquet на {len(slots)} слотах: таргеты побитово, '
          f'признаки — только округление f16 (худшее {worst:.4f} std)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=str(ROOT / 'datasets' / 'train.parquet'))
    parser.add_argument('--out', default=None, help='по умолчанию data/subset_<N>')
    parser.add_argument('--sequences', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    source = Path(args.source)
    out = Path(args.out) if args.out else ROOT / 'data' / f'subset_{args.sequences}'
    manifest = build(source, out, args.sequences, args.seed)
    verify(source, out, manifest)
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f'\n{out}: {size / 2**20:.0f} МБ, заливка ~{size / 10.8e6 / 60:.1f} мин при 10.8 МБ/с')
    for name in sorted(p.name for p in out.iterdir()):
        print(' ', name)


if __name__ == '__main__':
    main()
