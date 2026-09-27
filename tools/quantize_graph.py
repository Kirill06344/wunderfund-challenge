"""int8 для шагового графа: динамическая или статическая (с калибровкой) квантизация.

    .venv/bin/python tools/quantize_graph.py in.onnx out.onnx --mode dynamic
    .venv/bin/python tools/quantize_graph.py in.onnx out.onnx --mode static [--calib-seqs 4]

dynamic — `quantize_dynamic`: веса int8, масштаб активаций считается на каждом вызове
(DynamicQuantizeLinear + MatMulInteger + Cast + Mul — ~4 узла на матмул). Батчевый
прогон такого графа не равен построчному: масштаб берётся по всему входному тензору.

static — `quantize_static` (QOperator): масштабы активаций зафиксированы по калибровке,
матмул — один QLinearMatMul. Калибровка — реальные входы шагового графа: fp32-граф
прогоняется построчно по `--calib-seqs` последовательностям valid, каждый `--calib-every`
шаг его входы (признаки и состояния) идут в калибровку. RNN-узлы (LSTM/GRU)
статически не квантуются и остаются fp32.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,  # noqa: E402
                                      QuantType, quantize_dynamic, quantize_static)

from utils import FEATURE_COLUMNS  # noqa: E402


class StepReader(CalibrationDataReader):
    """Входы шагового графа на реальных последовательностях valid."""

    def __init__(self, model: Path, sequences: int, every: int):
        sess = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
        states = [i for i in sess.get_inputs() if i.name != 'features']
        names = [s.name for s in states]
        outs = ['prediction'] + ['next_' + n for n in names]
        pf = pq.ParquetFile(ROOT / 'datasets/valid.parquet')
        feeds = []
        for g in range(sequences):
            t = pf.read_row_group(g, columns=list(FEATURE_COLUMNS))
            x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
            st = [np.zeros(tuple(s.shape), np.float32) for s in states]
            for i in range(len(x)):
                feed = {'features': x[i].reshape(1, 1, -1), **dict(zip(names, st))}
                if i % every == 0:
                    feeds.append({k: v.copy() for k, v in feed.items()})
                st = sess.run(outs, feed)[1:]
        self.feeds = iter(feeds)
        print(f'калибровка: {len(feeds)} шагов из {sequences} посл.', flush=True)

    def get_next(self):
        return next(self.feeds, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('out')
    ap.add_argument('--mode', choices=('dynamic', 'static'), default='dynamic')
    ap.add_argument('--calib-seqs', type=int, default=4)
    ap.add_argument('--calib-every', type=int, default=20)
    a = ap.parse_args()
    if a.mode == 'dynamic':
        quantize_dynamic(a.model, a.out, weight_type=QuantType.QInt8)
    else:
        reader = StepReader(Path(a.model), a.calib_seqs, a.calib_every)
        quantize_static(a.model, a.out, reader, quant_format=QuantFormat.QOperator,
                        op_types_to_quantize=['MatMul', 'Gemm'],
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=False)
    print(f'{a.out}: {Path(a.out).stat().st_size // 1024} КБ ({a.mode})')


if __name__ == '__main__':
    main()
