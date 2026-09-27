"""Наше решение: stateful рекуррентный ONNX-граф, инференс на 1 vCPU.

Контракт и глушение потоков — как в baseline. Вызов — `session.run`, и это
**измеренное** решение, а не наследство: локально `run_with_iobinding` быстрее
на треть (19.34 против 27.61 мкс/строку), но на сервере соревнования он стоит
вдвое дороже за ту же локальную микросекунду — 1.65…1.95 минуты против
0.83…0.94 у `session.run` (восемь сабмитов, docs/results/latency.md). Тот же граф
`wnn-gru-full-seqw` прошёл за 40:37 через IOBinding и за 25:51 через
`session.run` при побитово одинаковых прогнозах и одинаковом LB 0.6505.

Отличие от baseline одно: нет проверки `np.isfinite(state)`. Она стоит
1.1 мкс/строку и ни от чего не защищает — при нечисловом признаке прогон
валится и с ней (`utils.GlobalAccumulator` сам требует конечных прогнозов).
Проверка формы остаётся: она ловит тихий бродкаст 112 признаков из одного.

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

        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        states = [spec for spec in self.session.get_inputs() if spec.name != "features"]
        self.state_names = [spec.name for spec in states]
        self.output_names = ["prediction"] + ["next_" + name for name in self.state_names]
        self.zero_states = [np.zeros(tuple(spec.shape), dtype=np.float32) for spec in states]
        self.states = [buffer.copy() for buffer in self.zero_states]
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
            self.states = [buffer.copy() for buffer in self.zero_states]
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = data_point.state
        if state.shape != (N_FEATURES,):
            raise ValueError("expected 112 float32 features")
        self.features[0, 0] = state
        feeds = {"features": self.features}
        feeds.update(zip(self.state_names, self.states))
        outputs = self.session.run(self.output_names, feeds)
        self.states = outputs[1:]
        if not data_point.need_prediction:
            return None
        return outputs[0][0, 0]


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
