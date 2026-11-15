"""Батчевый скорер: та же метрика, что у построчного, но в ~N раз быстрее.

Построчный `tools/score_subset.py` тратит ~25 минут на полный valid, потому что
делает 37.46M вызовов `predict(DataPoint)` из Python. Здесь рекуррентность
разворачивается внутри одной операции ONNX Runtime: модели скармливается сразу
`(batch, 20000, 112)`, и она сама прогоняет 20 000 шагов в C++.

Требование к модели: она должна быть чистой рекуррентной сетью без пошаговой
логики на Python (как baseline). Если граф ждёт расширенный вход (112 сырых
признаков плюс отклонения от EMA — `model_batch.onnx`, рядом с ним
`model_batch.meta.json` со шкалами), отклонения считаются здесь по всей
последовательности сразу, той же формулой и в том же порядке операций, что
шаговый граф в `submission/solution.py`: расхождение проверяет
`tools/check_batch_equiv.py`. Статические размерности batch/seq в ONNX
переписываются в динамические на лету, файл на диске не меняется.

Метрика считается ТОЛЬКО через `utils.GlobalAccumulator` — ровно как в
построчном скорере, чтобы смена метрики подхватывалась сама.

Считается она трижды: по скоримым строкам (`weighted_pearson` — это и есть
метрика соревнования), по **всем** required-строкам (`required_*`) и по
required-строкам **вне** маски (`unscored_*`). Последние два — сито против
подгонки под видимую маску valid: маска теста скрыта, и модель, которая
растёт на скоримых строках при падении на остальных required,
специализировалась под valid. У `wnn-gru-full` это 0.671 на скоримых против
0.469 на нескоримых (docs/results/data.md); `unscored_*` — та же величина,
и она чувствительнее `required_*`, куда скоримые строки входят тоже.

    .venv/bin/python tools/score_batch.py --sequences 100
    .venv/bin/python tools/score_batch.py --onnx runs/my_model.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq

from utils import (  # noqa: E402
    FEATURE_COLUMNS, N_FEATURES, SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP,
    GlobalAccumulator, validate_sequence,
)

BATCH_DIM = 'batch'
SEQ_DIM = 'seq'
# Формы ONNX-графа, которые ломают динамический батч: размерности зашиты в
# константы, а не выводятся из входа.
SHAPE_SENSITIVE_OPS = {'Reshape', 'Expand', 'ConstantOfShape', 'Tile'}


def rnn_state_names(graph) -> set:
    """Входы/выходы-состояния op RNN: `[num_directions, batch, hidden]`, батч по оси 1."""
    names = set()
    for node in graph.node:
        # DynamicQuantizeLSTM — int8-LSTM из com.microsoft, раскладка входов та же.
        if node.op_type in ('GRU', 'LSTM', 'RNN', 'DynamicQuantizeLSTM'):
            if len(node.input) > 5 and node.input[5]:
                names.add(node.input[5])
            if len(node.input) > 6 and node.input[6]:
                names.add(node.input[6])
            names.update(name for name in node.output[1:] if name)
    return names


def orphan_states(graph, hidden_names: set) -> list:
    """Состояния-входы, не принадлежащие op RNN: буферы TCN/внимания/Mamba, EMA, матричная память (ранг 4)."""
    return [v.name for v in graph.input
            if len(v.type.tensor_type.shape.dim) >= 3
            and v.name != 'features' and v.name not in hidden_names]


def stepify(onnx_path: Path) -> bytes:
    """Шаговый граф с динамическим батчем: для прогона многих посл. в ногу, шаг за шагом.

    Ось батча — 1 у состояний op RNN, 0 у всего остального (признаки, прогноз, буферы).
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph
    del graph.value_info[:]
    hidden_names = rnn_state_names(graph)
    for value in list(graph.input) + list(graph.output):
        dims = value.type.tensor_type.shape.dim
        if len(dims) < 3:
            continue
        # Выход-состояние — с осью своего входа: у событийной памяти `next_event_h` — Where поверх Y_h, не сам Y_h.
        state = value.name[len('next_'):] if value.name.startswith('next_') else value.name
        axis = 1 if value.name in hidden_names or state in hidden_names else 0
        dims[axis].ClearField('dim_value')
        dims[axis].dim_param = BATCH_DIM
    return model.SerializeToString()


def batchify(onnx_path: Path) -> bytes:
    """Сделать оси batch и seq динамическими. Возвращает модель в памяти.

    Раскладка выводится из графа: входы GRU с номером 5 (`initial_h`) и выходы
    с номером 1 (`Y_h`) — это скрытые состояния `[num_directions, batch, hidden]`,
    у них батч по оси 1. Остальные трёхмерные входы/выходы — `[batch, seq, ...]`.
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph
    # Промежуточные формы, выведенные при батче 1 (их пишет, например,
    # quantize_dynamic), оптимизатор ORT зашивает в Reshape — в батчевой копии
    # они не нужны: ORT выведет их заново из динамических осей.
    del graph.value_info[:]

    hidden_names = rnn_state_names(graph)

    risky = sorted({n.op_type for n in graph.node if n.op_type in SHAPE_SENSITIVE_OPS})
    if risky:
        print(f'! в графе есть операции с зашитыми формами: {risky}; '
              f'сверьте результат с построчным скорером', file=sys.stderr)

    # Состояние, которое не принадлежит ни одному op RNN, — это рекуррентность,
    # развёрнутая в обычные узлы при T = 1. Сделать оси динамическими мало:
    # `decay * state + u` на T > 1 посчитается поэлементно по всем шагам сразу
    # и молча выдаст не рекурсию, а чепуху. Такой граф батчем гонять нельзя —
    # нужен отдельный `*_batch.onnx`, которому память считают снаружи
    # (как `model_batch.onnx` для отклонений от EMA), либо построчный скорер.
    orphan = orphan_states(graph, hidden_names)
    if orphan:
        raise ValueError(
            f'состояния {orphan} не принадлежат ни одному op RNN: рекуррентность '
            f'развёрнута в обычные узлы и батчем посчитается неверно. '
            f'Гоните построчный tools/score_subset.py либо экспортируйте '
            f'*_batch.onnx с памятью, посчитанной снаружи.')

    patched = []
    for value in list(graph.input) + list(graph.output):
        dims = value.type.tensor_type.shape.dim
        if len(dims) != 3:
            continue
        axes = {1: BATCH_DIM} if value.name in hidden_names else {0: BATCH_DIM, 1: SEQ_DIM}
        for axis, name in axes.items():
            dims[axis].ClearField('dim_value')
            dims[axis].dim_param = name
        patched.append(f'{value.name}:{sorted(axes)}')
    if not patched:
        raise ValueError('не нашёл трёхмерных входов/выходов — модель не того вида')
    return model.SerializeToString()


def make_session(model_bytes: bytes, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_bytes, sess_options=options,
                                providers=['CPUExecutionProvider'])


def read_ema_scales(onnx_path: Path, width: int):
    """Шкалы EMA и EMA-волатильности для расширенного входа — из `*.meta.json` рядом с графом.

    Сами коэффициенты вшиты в шаговый граф константами, в батчевом их нет,
    поэтому трейнер кладёт их отдельным файлом (`export_batch_onnx`).
    """
    meta_path = onnx_path.with_suffix('.meta.json')
    if not meta_path.exists():
        raise ValueError(f'граф ждёт {width} признаков вместо {N_FEATURES}, '
                         f'но рядом нет {meta_path.name} со шкалами EMA')
    meta = json.loads(meta_path.read_text())
    scales = [float(s) for s in meta['ema_scales']]
    vol = [float(s) for s in meta.get('vol_scales', [])]
    vol_only = bool(meta.get('vol_only', False))
    if N_FEATURES * (1 + (0 if vol_only else len(scales)) + len(vol)) != width:
        raise ValueError(f'{meta_path.name}: {len(scales)} + {len(vol)} шкал не дают вход {width}')
    return scales, vol, vol_only


class BatchRunner:
    """Прогон сразу нескольких последовательностей целиком."""

    def __init__(self, onnx_path: Path, threads: int):
        graph = onnx.load(str(onnx_path)).graph
        hidden = rnn_state_names(graph)
        # Шаговый граф с буферами вне op RNN (TCN, внимание, Mamba) развернуть во времени нельзя —
        # гоняем его как есть, B посл. в ногу по шагам: тот же граф, что уходит в сабмит.
        self.lockstep = bool(orphan_states(graph, hidden))
        if self.lockstep:
            self.session = make_session(stepify(onnx_path), threads)
            self.state_specs = [(i.name, [int(d) if isinstance(d, int) else 1 for d in i.shape],
                                 1 if i.name in hidden else 0)
                                for i in self.session.get_inputs() if i.name != 'features']
            outputs = [o.name for o in self.session.get_outputs()]
            self.prediction_name, self.state_outputs = outputs[0], outputs[1:]
            self.features_name, self.width, self.ema_scales = 'features', N_FEATURES, ()
            return
        self.session = make_session(batchify(onnx_path), threads)
        inputs = self.session.get_inputs()
        # Вход признаков ищем по имени, а не по ширине: при hidden == 112
        # скрытые состояния неотличимы от признаков по форме, и поиск по
        # размерности молча ломался на GRU-112x3.
        feature_inputs = [i for i in inputs if i.name == 'features']
        if not feature_inputs:
            feature_inputs = [i for i in inputs if i.shape[-1] == N_FEATURES]
        if len(feature_inputs) != 1 or int(feature_inputs[0].shape[-1]) % N_FEATURES:
            raise ValueError(f'ожидал вход `features`, кратный {N_FEATURES} признакам, '
                             f'нашёл {[(i.name, i.shape) for i in inputs]}')
        self.features_name = feature_inputs[0].name
        self.width = int(feature_inputs[0].shape[-1])
        self.ema_scales = ()
        if self.width != N_FEATURES:
            self.ema_scales, self.vol_scales, self.vol_only = read_ema_scales(onnx_path, self.width)
            # Порядок операций тот же, что в графе: dev = (x − ema)·keep,
            # ema' = x − dev. Побитово то же самое, что считает шаговый граф.
            self.ema_keep = np.array([1.0 - 1.0 / s for s in self.ema_scales],
                                     dtype=np.float32).reshape(1, -1, 1)
            self.vol_keep = np.array([1.0 - 1.0 / s for s in self.vol_scales],
                                     dtype=np.float32).reshape(1, -1, 1)
        # Остальные входы — начальные скрытые состояния [num_directions, batch, hidden].
        self.hidden_specs = [(i.name, int(i.shape[0]), int(i.shape[2]))
                             for i in inputs if i.name != self.features_name]
        outputs = self.session.get_outputs()
        prediction_outputs = [o for o in outputs if o.shape[-1] == len(TARGET_COLUMNS)]
        if len(prediction_outputs) != 1:
            raise ValueError(f'ожидал ровно один выход с {len(TARGET_COLUMNS)} таргетами, '
                             f'нашёл {[o.name for o in outputs]}')
        self.prediction_name = prediction_outputs[0].name

    def augment(self, features: np.ndarray) -> np.ndarray:
        """(B, T, 112) -> (B, T, 112·(1 + шкал + шкал волатильности)): сырые признаки,
        отклонения и EMA модуля отклонения первой шкалы — порядок операций как в графе."""
        batch, steps, _ = features.shape
        scales, vols = len(self.ema_scales), len(self.vol_scales)
        shown = 0 if self.vol_only else scales      # отклонения во входе (у --vol-only их нет)
        wide = np.empty((batch, steps, 1 + shown + vols, N_FEATURES), dtype=np.float32)
        wide[:, :, 0] = features
        ema = np.zeros((batch, scales, N_FEATURES), dtype=np.float32)
        vol = np.zeros((batch, vols, N_FEATURES), dtype=np.float32)
        for step in range(steps):
            row = features[:, step:step + 1]
            deviation = (row - ema) * self.ema_keep
            ema = row - deviation
            if shown:
                wide[:, step, 1:1 + shown] = deviation
            if vols:
                size = np.abs(deviation[:, :1])
                vol = size - (size - vol) * self.vol_keep
                wide[:, step, 1 + shown:] = vol
        return wide.reshape(batch, steps, -1)

    def run_lockstep(self, features: np.ndarray) -> np.ndarray:
        batch, steps, _ = features.shape
        states = {}
        for name, shape, axis in self.state_specs:
            shape = list(shape)
            shape[axis] = batch
            states[name] = np.zeros(shape, dtype=np.float32)
        names = [name for name, _, _ in self.state_specs]
        out = np.empty((batch, steps, len(TARGET_COLUMNS)), dtype=np.float32)
        for step in range(steps):
            result = self.session.run(None, {self.features_name: features[:, step:step + 1], **states})
            out[:, step] = result[0][:, 0]
            states = dict(zip(names, result[1:]))
        return out

    def run(self, features: np.ndarray) -> np.ndarray:
        """(B, T, 112) float32 -> (B, T, 2) float32."""
        if self.lockstep:
            return self.run_lockstep(features)
        batch = features.shape[0]
        if self.ema_scales:
            features = self.augment(features)
        feeds = {self.features_name: features}
        for name, directions, hidden in self.hidden_specs:
            feeds[name] = np.zeros((directions, batch, hidden), dtype=np.float32)
        prediction = self.session.run([self.prediction_name], feeds)[0]
        return np.asarray(prediction, dtype=np.float32)


def read_sequence(parquet: pq.ParquetFile, group: int):
    table = parquet.read_row_group(group)
    seq, need = validate_sequence(table)
    features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    mask = table['is_scored'].to_numpy().astype(bool) & need
    return seq, features, targets, mask, need


def score(onnx_path: Path, validation: Path, sequences: int, batch: int,
          threads: int, offset: int = 0, quiet: bool = False):
    parquet = pq.ParquetFile(validation)
    expected = ['seq_ix', 'step_in_seq', 'need_prediction', 'is_scored',
                *FEATURE_COLUMNS, *TARGET_COLUMNS]
    if parquet.schema_arrow.names != expected:
        raise ValueError('нужна размеченная схема valid')

    total = parquet.num_row_groups
    if offset >= total:
        raise ValueError(f'offset {offset} >= числа последовательностей {total}')
    last = total if sequences <= 0 else min(offset + sequences, total)
    groups = range(offset, last)

    runner = BatchRunner(onnx_path, threads)
    accumulator = GlobalAccumulator()
    # Второй аккумулятор по всем required-строкам — сито против подгонки
    # под видимую маску; на скор соревнования он не влияет.
    required_accumulator = GlobalAccumulator()
    unscored_accumulator = GlobalAccumulator()
    seen = set()
    started = time.perf_counter()

    for chunk_start in range(groups.start, groups.stop, batch):
        chunk = range(chunk_start, min(chunk_start + batch, groups.stop))
        read = [read_sequence(parquet, group) for group in chunk]
        features = np.stack([item[1] for item in read])
        predictions = runner.run(features)
        for (seq, _, targets, mask, need), prediction in zip(read, predictions):
            if seq in seen:
                raise ValueError('дубль seq_ix')
            seen.add(seq)
            # Warm-up остаётся NaN — ровно как в построчном скорере.
            block = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
            block[WARMUP:] = prediction[WARMUP:]
            accumulator.add(targets, block, mask)
            required_accumulator.add(targets, block, need)
            unscored_accumulator.add(targets, block, need & ~mask)
        if not quiet:
            done = chunk.stop - groups.start
            elapsed = time.perf_counter() - started
            rate = elapsed / done
            print(f'[{done}/{len(groups)}] {elapsed:.1f} с, '
                  f'{rate * 1e6 / SEQUENCE_LENGTH:.2f} мкс/строку, '
                  f'осталось ~{rate * (len(groups) - done):.0f} с', flush=True)

    elapsed = time.perf_counter() - started
    result = accumulator.result()
    for prefix, extra in (('required', required_accumulator), ('unscored', unscored_accumulator)):
        for key, value in extra.result().items():
            if key in ('t0', 't1', 'weighted_pearson', 'selected_rows'):
                result[f'{prefix}_{key}'] = value
    result['rows_seen'] = len(seen) * SEQUENCE_LENGTH
    result['predictions_required'] = len(seen) * (SEQUENCE_LENGTH - WARMUP)
    result['sequences'] = len(seen)
    result['elapsed_min'] = round(elapsed / 60, 2)
    result['us_per_row'] = round(elapsed * 1e6 / (len(seen) * SEQUENCE_LENGTH), 2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', default=str(ROOT / 'baseline' / 'baseline.onnx'))
    parser.add_argument('--validation', default=str(ROOT / 'datasets' / 'valid.parquet'))
    parser.add_argument('--sequences', type=int, default=0, help='0 = все')
    parser.add_argument('--offset', type=int, default=0, help='с какого row group начать')
    parser.add_argument('--batch', type=int, default=8, help='последовательностей за раз')
    parser.add_argument('--threads', type=int, default=4, help='потоки ORT (локально, не в сабмите)')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    result = score(Path(args.onnx), Path(args.validation), args.sequences,
                   args.batch, args.threads, args.offset, args.quiet)
    for key, value in result.items():
        print(f'{key}: {value}')


if __name__ == '__main__':
    main()
