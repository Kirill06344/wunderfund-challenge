"""Проверка загруженной модели: запуск по строкам, как на сервере, метрика и время на строку.

    .venv/bin/python docs/coursework/scripts/check_model.py --model models/five \
        --data datasets/valid.parquet --sequences 5

Без данных соревнования (самопроверка на синтетических строках):

    .venv/bin/python docs/coursework/scripts/check_model.py --model models/five --selftest

Модель обучена на train + valid, поэтому метрика на valid завышена (in-sample) и подтверждает
только работоспособность. Независимая оценка — публичный лидерборд.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils import (FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, DataPoint,  # noqa: E402
                   GlobalAccumulator, validate_sequence)

TEST_ROWS = 39_400_000
SELFTEST_DIR = Path(__file__).resolve().parents[1] / "selftest"


def synthetic_rows(n: int = 256) -> np.ndarray:
    """Синтетические строки без данных соревнования: N(0, 1) с фиксированным seed и несколько крайних строк."""
    x = np.random.default_rng(7).standard_normal((n, 112)).astype(np.float32)
    x[40:44] = 0.0
    x[44] *= 3.0
    return x  # строк в публичном тесте (1970 последовательностей)


def load_model(model_dir: Path):
    spec = importlib.util.spec_from_file_location("solution", model_dir / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(model_dir))
    spec.loader.exec_module(mod)
    return mod.PredictionModel()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("models/five"))
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/valid.parquet")
    ap.add_argument("--sequences", type=int, default=20, help="сколько первых последовательностей прогнать")
    ap.add_argument("--json", type=Path, help="сохранить результат в JSON")
    ap.add_argument("--selftest", action="store_true", help="проверка без данных на синтетических строках")
    ap.add_argument("--make-selftest", type=Path, help="(для автора) записать эталон самопроверки в этот файл")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = load_model(args.model.resolve())
    init_s = time.perf_counter() - t0
    backend = getattr(model, "backend", None) or getattr(getattr(model, "engine", None), "origin", "?")
    print(f"backend: {backend}; инициализация {init_s:.2f} с")
    if backend == "onnxruntime":
        print("ВНИМАНИЕ: нативный движок не прошёл самопроверку:", *model.backend_errors, sep="\n  ")

    if args.make_selftest:
        xs = synthetic_rows()
        ys = np.stack([model.predict(DataPoint(-1, i, True, row)) for i, row in enumerate(xs)])
        args.make_selftest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.make_selftest, x=xs, y=ys.astype(np.float32))
        print(f"эталон записан: {args.make_selftest}")
        return

    if args.selftest:
        own = args.model / "selftest.npz"
        # У архива GRU эталон свой и побитовый; для пятёрки эталон лежит в репозитории, а движок
        # собирается с -march=native -ffast-math, поэтому сравнение с допуском.
        ref_path, tol = (own, 1e-4) if own.exists() else (SELFTEST_DIR / f"{args.model.resolve().name}.npz", 1e-4)
        ref = np.load(ref_path)
        xs, ys = ref["x"].astype(np.float32), ref["y"].astype(np.float32)
        got = np.stack([model.predict(DataPoint(-1, i, True, row)) for i, row in enumerate(xs)])
        err = float(np.abs(got - ys).max())
        ok = bool(np.isfinite(got).all()) and err <= tol
        print(f"самопроверка: {len(xs)} строк, отклонение {err:.1e}, допуск {tol:.0e}: {'OK' if ok else 'ОШИБКА'}")
        sys.exit(0 if ok else 1)

    pf = pq.ParquetFile(args.data)
    n = min(args.sequences, pf.num_row_groups)
    acc = GlobalAccumulator()
    run_s = 0.0
    for g in range(n):
        table = pf.read_row_group(g, use_threads=False)
        seq, need = validate_sequence(table)
        x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        p = np.full((SEQUENCE_LENGTH, 2), np.nan, np.float32)
        t = time.perf_counter()
        for step in range(SEQUENCE_LENGTH):
            out = model.predict(DataPoint(seq, step, bool(need[step]), x[step]))
            if need[step]:
                p[step] = out
            elif out is not None:
                raise ValueError("на шагах прогрева модель должна возвращать None")
        run_s += time.perf_counter() - t
        acc.add(y, p, table["is_scored"].to_numpy().astype(bool) & need)
        print(f"  {g + 1}/{n}", end="\r", flush=True)

    res = acc.result()
    us = run_s / (n * SEQUENCE_LENGTH) * 1e6
    res.update(backend=backend, sequences=n, us_per_row=us,
               projected_test_min=us * TEST_ROWS / 6e7, init_s=init_s)
    print(f"\nWP {res['weighted_pearson']:.4f} (t0 {res['t0']:.4f}, t1 {res['t1']:.4f}) на {n} посл., "
          f"{res['selected_rows']} оцениваемых строк")
    print(f"{us:.1f} мкс/строку -> ~{res['projected_test_min']:.1f} мин на тест из {TEST_ROWS:,} строк (этот CPU)")
    if args.json:
        args.json.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
