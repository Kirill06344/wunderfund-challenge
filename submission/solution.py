"""Наше решение: stateful рекуррентный ONNX-граф, инференс на 1 vCPU.

Контракт и глушение потоков — как в baseline. Отличий три, все в способе
вызова, не в арифметике; прогнозы побитово те же, что у `session.run`:

1. `run_with_iobinding` вместо `session.run(dict, ...)`: буферы привязаны
   один раз в конструкторе, а не аллоцируются на каждой из 39.4M строк.
   Это −6.4 мкс/строку из 32.7.
2. Две привязки с обменом ролями буферов состояния: выход шага сразу является
   входом следующего, копировать состояние между строками не нужно.
3. Нет проверки `np.isfinite(state)`: она стоит 1.1 мкс/строку и ни от чего
   не защищает — при нечисловом признаке и она, и метрика одинаково валят
   прогон (`utils.GlobalAccumulator` сам требует конечных прогнозов).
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

        # Буферы живут всё время работы; ORT пишет и читает прямо в их память.
        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        self.prediction = np.zeros((1, 1, 2), dtype=np.float32)
        states = [spec for spec in self.session.get_inputs() if spec.name != "features"]
        # Два набора буферов состояния и две привязки: в первой ORT читает
        # набор 0 и пишет набор 1, во второй наоборот. Шаги идут через них
        # по очереди, поэтому состояние никуда не копируется.
        self.buffers = [[np.zeros(tuple(spec.shape), dtype=np.float32) for spec in states]
                        for _ in range(2)]
        self.bindings = []
        for turn in range(2):
            binding = self.session.io_binding()
            binding.bind_input("features", "cpu", 0, np.float32,
                               self.features.shape, self.features.ctypes.data)
            binding.bind_output("prediction", "cpu", 0, np.float32,
                                self.prediction.shape, self.prediction.ctypes.data)
            for spec, incoming, outgoing in zip(states, self.buffers[turn],
                                                self.buffers[1 - turn]):
                binding.bind_input(spec.name, "cpu", 0, np.float32,
                                   incoming.shape, incoming.ctypes.data)
                binding.bind_output("next_" + spec.name, "cpu", 0, np.float32,
                                    outgoing.shape, outgoing.ctypes.data)
            self.bindings.append(binding)
        self.turn = 0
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
            self.turn = 0
            for buffer in self.buffers[0]:
                buffer.fill(0.0)
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = data_point.state
        if state.shape != (N_FEATURES,):
            raise ValueError("expected 112 float32 features")
        self.features[0, 0] = state
        turn = self.turn
        self.session.run_with_iobinding(self.bindings[turn], self.run_options)
        self.turn = 1 - turn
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
