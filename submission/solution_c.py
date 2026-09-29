"""Наше решение, инференс на C: шаг ансамбля — `cstep.c`, веса — `cstep.npz` (src/cexport.py).

Почему не ONNX: в ORT каждый узел шагового графа стоит ~0.8 мкс накладных расходов, и тройка
упирается в лимит времени узлами, а не арифметикой. `cstep.c` считает ту же арифметику одним
вызовом через ctypes.

Сборка — при старте, компилятором образа скорера (`build-essential` в его Dockerfile), под его
процессор (`-march=native`). Не вышло — готовые сборки из архива (`cstep_*.so`, собраны в образе
python:3.11-slim-bookworm), не вышло и это — ONNX-граф `model.onnx`, если он лежит в архиве.
Всё это — один раз в конструкторе; прогноз от пути не зависит в пределах ~1e-5.

Контракт — как в `solution.py`: warm-up → None, состояние обнуляется на новой посл., шаги строго
подряд, 112 признаков.
"""
from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import ctypes
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
N_FEATURES = 112
FLAGS = ["-O3", "-march=native", "-ffast-math", "-shared", "-fPIC"]


def build_library(source: Path, prebuilt=()):
    """(библиотека, как получена): компиляция на месте, затем готовые сборки по порядку."""
    target = Path(tempfile.mkdtemp(prefix="cstep_")) / "cstep.so"
    for compiler in ("gcc", "cc"):
        exe = shutil.which(compiler)
        if not exe:
            continue
        try:
            done = subprocess.run([exe, *FLAGS, "-o", str(target), str(source), "-lm"],
                                  capture_output=True, timeout=300)
            if done.returncode == 0:
                return ctypes.CDLL(str(target)), f"{compiler} -march=native"
        except (OSError, subprocess.SubprocessError):
            continue
    for path in prebuilt:
        try:
            return ctypes.CDLL(str(path)), path.name
        except OSError:
            continue
    raise RuntimeError("cstep: нет ни компилятора, ни загружаемой готовой сборки")


class CEnsemble:
    def __init__(self, directory: Path):
        pack = np.load(directory / "cstep.npz")
        self.plan = np.ascontiguousarray(pack["plan"], dtype=np.int32)
        self.weights = np.ascontiguousarray(pack["weights"], dtype=np.float32)
        self.blend = np.ascontiguousarray(pack["blend"], dtype=np.float32)
        prebuilt = sorted(directory.glob("cstep_*.so"))
        self.lib, self.origin = build_library(directory / "cstep.c", prebuilt)
        ptr = ctypes.c_void_p
        self.lib.cinit.argtypes = [ptr, ptr, ptr, ptr]
        self.lib.cinit.restype = ctypes.c_int
        self.lib.cstep.argtypes = [ptr, ptr]
        self.lib.cstep.restype = None
        self.lib.creset.argtypes = []
        self.lib.creset.restype = None
        self.lib.cstep_member.argtypes = [ctypes.c_int, ptr, ptr]
        self.lib.cstep_member.restype = None
        # Размер состояния C сообщает сам; буфер с запасом, cinit вернёт точное число.
        self.state = np.zeros(1 << 16, dtype=np.float32)
        size = self.lib.cinit(self.plan.ctypes.data, self.weights.ctypes.data,
                              self.blend.ctypes.data, self.state.ctypes.data)
        if size < 0 or size > self.state.size:
            raise RuntimeError(f"cstep: cinit вернул {size}")
        self.x = np.zeros(N_FEATURES, dtype=np.float32)
        self.out = np.zeros(2, dtype=np.float32)
        self.x_ptr, self.out_ptr = self.x.ctypes.data, self.out.ctypes.data
        self.step_fn, self.reset = self.lib.cstep, self.lib.creset
        self.reset()

    def step(self, state):
        self.x[:] = state
        self.step_fn(self.x_ptr, self.out_ptr)
        return self.out


class OnnxEnsemble:
    """Запасной путь — прежний `solution.py` без изменений по сути."""

    def __init__(self, directory: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.origin = "onnx"
        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        states = [spec for spec in self.session.get_inputs() if spec.name != "features"]
        self.state_names = [spec.name for spec in states]
        self.output_names = ["prediction"] + ["next_" + name for name in self.state_names]
        self.zero_states = [np.zeros(tuple(spec.shape), dtype=np.float32) for spec in states]
        self.states = [buffer.copy() for buffer in self.zero_states]

    def reset(self):
        self.states = [buffer.copy() for buffer in self.zero_states]

    def step(self, state):
        self.features[0, 0] = state
        feeds = {"features": self.features}
        feeds.update(zip(self.state_names, self.states))
        outputs = self.session.run(self.output_names, feeds)
        self.states = outputs[1:]
        return outputs[0][0, 0]


class PredictionModel:
    def __init__(self):
        try:
            self.engine = CEnsemble(HERE)
        except Exception:
            if not (HERE / "model.onnx").exists():
                raise
            self.engine = OnnxEnsemble(HERE)
        self.current_seq_ix = None
        self.previous_step = None

    def predict(self, data_point):
        seq_ix = data_point.seq_ix
        step = data_point.step_in_seq
        if seq_ix != self.current_seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.engine.reset()
        elif step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = data_point.state
        if state.shape != (N_FEATURES,):
            raise ValueError("expected 112 float32 features")
        prediction = self.engine.step(state)
        if not data_point.need_prediction:
            return None
        return prediction.copy()


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    model = PredictionModel()
    print("движок:", model.engine.origin)
    print(ScorerStepByStep(args.validation).score(model))
