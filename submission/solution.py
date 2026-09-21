"""Наше решение: stateful рекуррентный ONNX-граф, инференс на 1 vCPU.

Контракт и глушение потоков — как в baseline. Отличие одно и оно в способе
вызова: вместо `session.run(dict, ...)` на каждой строке используется
`run_with_iobinding` с буферами, привязанными один раз в конструкторе.
Граф тот же, результат побитово тот же, но 6.4 мкс/строку из 25.8 уходили
на аллокацию тензоров и разбор словаря при каждом из 39.4M вызовов.

Раскладка состояний читается из самого графа, поэтому файл не зависит от
числа слоёв и ширины GRU: `model.onnx` может быть любым, лишь бы входы звались
`features`/`hidden_*`, а выходы — `prediction`/`next_hidden_*`.
"""
from pathlib import Path
import os

# These environment limits cover common numerical runtimes.  ONNX Runtime is
# also configured explicitly below, which is the authoritative thread limit.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

N_FEATURES = 112


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(Path(__file__).resolve().parent / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        # Буферы живут всё время работы; ORT пишет и читает прямо в их память.
        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        self.prediction = np.zeros((1, 1, 2), dtype=np.float32)
        self.state_in, self.state_out = [], []
        binding = self.session.io_binding()
        bind_in = binding.bind_input
        bind_out = binding.bind_output
        bind_in("features", "cpu", 0, np.float32,
                self.features.shape, self.features.ctypes.data)
        for spec in self.session.get_inputs():
            if spec.name == "features":
                continue
            incoming = np.zeros(tuple(spec.shape), dtype=np.float32)
            outgoing = np.zeros(tuple(spec.shape), dtype=np.float32)
            bind_in(spec.name, "cpu", 0, np.float32, incoming.shape, incoming.ctypes.data)
            bind_out("next_" + spec.name, "cpu", 0, np.float32,
                     outgoing.shape, outgoing.ctypes.data)
            self.state_in.append(incoming)
            self.state_out.append(outgoing)
        bind_out("prediction", "cpu", 0, np.float32,
                 self.prediction.shape, self.prediction.ctypes.data)
        self.binding = binding
        self.run_options = ort.RunOptions()

        self.current_seq_ix = None
        self.previous_step = None

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            for buffer in self.state_in:
                buffer.fill(0.0)
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (N_FEATURES,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")
        self.features[0, 0] = state
        self.session.run_with_iobinding(self.binding, self.run_options)
        for incoming, outgoing in zip(self.state_in, self.state_out):
            incoming[:] = outgoing
        if not data_point.need_prediction:
            return None
        # Копия обязательна: буфер перезапишется на следующей строке, а скорер
        # вправе сохранить ссылку на возвращённый массив.
        return self.prediction[0, 0].copy()


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
