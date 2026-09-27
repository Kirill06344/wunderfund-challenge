"""Ансамбль: несколько stateful ONNX-графов, прогнозы усредняются поровну.

Отличий от одномодельного `solution.py` ровно два, всё остальное — тот же
код: сессия и состояния заводятся на каждый граф отдельно, а `predict`
складывает выходы и делит на их число. Каждый граф ведёт своё состояние,
сбрасываются они вместе при смене `seq_ix`.

Вызов — `session.run`, по той же причине, что и в одномодельном решении:
на сервере IOBinding стоит вдвое дороже за ту же локальную микросекунду
(docs/results/latency.md). Для ансамбля это решающе: пара `h96` через IOBinding ушла
в TIMEOUT на 69:57, а её же проекция через `session.run` — около 50 минут.

Веса берутся как `model*.onnx` из каталога рядом с файлом, в лексикографическом
порядке имён — детерминированно и без списка внутри кода. Один файл
`model.onnx` тоже подходит: тогда это в точности одномодельный путь плюс
деление на единицу.

Почему равные веса: подбирать их не на чем. Коэффициенты пришлось бы искать
на valid, а valid — единственная наша оценка качества; подгонка под него
сломает ровно ту проверку, ради которой он существует.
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


class _Member:
    """Один граф ансамбля: сессия, буферы состояния и две привязки."""

    def __init__(self, path, options, features, run_options):
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.run_options = run_options
        self.features = features
        states = [spec for spec in self.session.get_inputs() if spec.name != "features"]
        self.state_names = [spec.name for spec in states]
        self.output_names = ["prediction"] + ["next_" + name for name in self.state_names]
        self.zero_states = [np.zeros(tuple(spec.shape), dtype=np.float32) for spec in states]
        self.states = [buffer.copy() for buffer in self.zero_states]
        self.prediction = np.zeros((1, 1, 2), dtype=np.float32)
    def step(self, turn):
        feeds = {"features": self.features}
        feeds.update(zip(self.state_names, self.states))
        outputs = self.session.run(self.output_names, feeds)
        self.states = outputs[1:]
        self.prediction = outputs[0]

    def reset(self):
        self.states = [buffer.copy() for buffer in self.zero_states]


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
        self.run_options = ort.RunOptions()

        here = Path(__file__).resolve().parent
        weights = sorted(here.glob("model*.onnx"))
        if not weights:
            raise ValueError("рядом с solution.py нет ни одного model*.onnx")
        # Общий буфер входа: признаки у всех участников одни и те же, поэтому
        # привязать его можно один раз на каждый граф и больше не трогать.
        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        self.members = [_Member(path, options, self.features, self.run_options)
                        for path in weights]
        self.scale = np.float32(1.0 / len(self.members))
        self.output = np.zeros(2, dtype=np.float32)
        self.turn = 0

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
            self.turn = 0
            for member in self.members:
                member.reset()
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = data_point.state
        if state.shape != (N_FEATURES,):
            raise ValueError("expected 112 float32 features")
        self.features[0, 0] = state
        turn = self.turn
        for member in self.members:
            member.step(turn)
        self.turn = 1 - turn
        if not data_point.need_prediction:
            return None
        # Порядок слагаемых фиксирован порядком имён файлов, поэтому сумма
        # побитово воспроизводима. Новый массив возвращать обязательно: скорер
        # вправе сохранить ссылку, а буферы перезапишутся на следующей строке.
        total = self.members[0].prediction[0, 0]
        for member in self.members[1:]:
            total = total + member.prediction[0, 0]
        np.multiply(total, self.scale, out=self.output)
        return self.output.copy()


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
