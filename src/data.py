"""Данные обучения: поиск наборов, склейка memmap'ов, статистики и веса последовательностей.

Всё, что читает `features.npy`/`targets.npy` и превращает их в числа для
обучения, но ничего не учит: константы задачи, перевеска последовательностей
(`std a6`, энергия), статистики для стандартизации и эмбеддингов входа.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.models import N_FEATURES
from src.models.base import A7_INDEX

WARMUP = 99
METRIC_CLIP = 2.0
HIDDEN = 128
# `a6` в FEATURE_COLUMNS: 104 — это a0, значит 110 — a6. Сверяется на старте
# с `feature_columns` из manifest.json подвыборки, если он рядом.
A6_INDEX = 110
A6_NAME = 'a6'
# Границы веса последовательности. Не подобраны под маску: геометрическое
# среднее sqrt(0.4 * 2.5) == 1, то есть перевеска центрирована. Это
# единственная степень свободы во всём правиле, и она фиксирована здесь,
# а не вынесена в ключ — тем и держится «одно число из маски».
SEQ_WEIGHT_LOW = 0.4
SEQ_WEIGHT_HIGH = 2.5
I0_WIDTH = 52  # i0: 22 p, 22 v, 4 dp, 4 dv — колонки 0…51
DELTA_CLIP = 5.0


def feature_statistics(features, stride: int, limit: int = 400):
    """Среднее и std по признакам на прореженной выборке обучающих строк.

    Прореживание по шагам, а не по последовательностям: признаки сильно
    различаются между последовательностями (до 85% дисперсии межсеквенсной),
    и выборка обязана покрыть их все.
    """
    total = np.zeros(N_FEATURES, dtype=np.float64)
    square = np.zeros(N_FEATURES, dtype=np.float64)
    seen = 0
    step = max(1, len(features) // limit) if limit else 1
    for i in range(0, len(features), step):
        piece = np.asarray(features[i, ::stride], dtype=np.float32)
        total += piece.sum(0, dtype=np.float64)
        square += (piece.astype(np.float64) ** 2).sum(0)
        seen += len(piece)
    mean = total / seen
    std = np.sqrt(np.maximum(square / seen - mean ** 2, 0.0))
    # Признак-константа делил бы на ноль; оставляем его как есть (scale = 1).
    scale = np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0)
    return mean.astype(np.float32), scale.astype(np.float32), seen


def future_delta_scales(features, horizons, stride: int, limit: int = 400):
    """1/std изменения x[t+k] − x[t] по каждой колонке i0 и горизонту: (K·52,).

    Колонки нормированы организаторами каждая по-своему, а их изменения за k
    шагов различаются ещё сильнее; без нормировки лосс головы взяли бы
    несколько самых шумных колонок.
    """
    square = np.zeros((len(horizons), I0_WIDTH), dtype=np.float64)
    seen = np.zeros(len(horizons), dtype=np.float64)
    step = max(1, len(features) // limit) if limit else 1
    for i in range(0, len(features), step):
        x = np.asarray(features[i, :, :I0_WIDTH], dtype=np.float32)
        for j, k in enumerate(horizons):
            delta = (x[k::stride] - x[:-k:stride][:len(x[k::stride])]).astype(np.float64)
            square[j] += (delta ** 2).sum(0)
            seen[j] += len(delta)
    std = np.sqrt(square / seen[:, None])
    return np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0).reshape(-1).astype(np.float32)


def sequence_weights(features, index: int = A6_INDEX,
                     low: float = SEQ_WEIGHT_LOW, high: float = SEQ_WEIGHT_HIGH):
    """Вес каждой обучающей последовательности по её волатильности.

    `std a6` по шагам от 99-го (warm-up не скорится) → ранг среди
    последовательностей → вес от `low` до `high` лог-линейно по рангу.

    Ранг, а не сама величина: он свободен от масштаба, поэтому правило,
    выбранное на valid, переносится на train без калибровки — на train маски
    нет и подгонять там нечего. Лог-линейная сетка даёт геометрическое среднее
    ровно `sqrt(low * high)` = 1; арифметическое 1.15, но лоссу это безразлично:
    `weighted_mse` делит на сумму весов, так что и масштаб градиента, и порог
    `clip_grad_norm_` остаются теми же, что в прошлых прогонах.
    """
    count = len(features)
    volatility = np.empty(count, dtype=np.float64)
    for i in range(count):  # по одной: колонка из mmap всё равно тянет её блок
        volatility[i] = np.asarray(features[i, WARMUP:, index], dtype=np.float32).std()
    order = np.argsort(volatility, kind='stable')
    rank = np.empty(count, dtype=np.float64)
    rank[order] = np.arange(count) / max(1, count - 1)
    return low * (high / low) ** rank, volatility


def embedding_stats(features, kind: str, bins: int, stride: int, limit: int = 400):
    """Буферы эмбеддинга по прореженной выборке train: (lo, inv), оба (K, 112).

    ple: границы K бинов — квантили колонки; бин k кодируется как
    clamp((x − q_k)/(q_{k+1} − q_k), 0, 1). У дискретных колонок соседние
    квантили совпадают — ширина бина снизу ограничена 1e-6 от std колонки.
    relu, fc: среднее и 1/std (строка повторена `bins` раз), эмбеддинг обучаемый.
    plp: границы как у ple.
    """
    step = max(1, len(features) // limit) if limit else 1
    rows = np.concatenate([np.asarray(features[i, WARMUP::stride], dtype=np.float32)
                           for i in range(0, len(features), step)])
    std = rows.std(0) + 1e-6
    if kind in ('relu', 'fc'):
        lo = np.repeat(rows.mean(0)[None], bins, 0)
        inv = np.repeat((1.0 / std)[None], bins, 0)
        return lo.astype(np.float32), inv.astype(np.float32), len(rows)
    edges = np.quantile(rows, np.linspace(0, 1, bins + 1), axis=0)  # (K+1, 112)
    width = np.maximum(np.diff(edges, axis=0), 1e-6 * std)
    return edges[:-1].astype(np.float32), (1.0 / width).astype(np.float32), len(rows)


def target_vocabulary(targets) -> np.ndarray:
    """Все значения клипованного таргета после warm-up — словарь для `DistHead`.

    Таргеты дискретны: целое число × единица инструмента (0.1254, 0.2413, 0.4685, 0.6569),
    после клипа ±2 — 63 значения на train. По посл., чтобы не поднимать весь массив разом.
    """
    values = set()
    for i in range(len(targets)):
        y = np.clip(np.asarray(targets[i, WARMUP:], dtype=np.float32), -METRIC_CLIP, METRIC_CLIP)
        values.update(np.unique(y).tolist())
    return np.array(sorted(values), dtype=np.float32)


def a7_vocabulary(features, stride: int, limit: int = 400) -> np.ndarray:
    step = max(1, len(features) // limit) if limit else 1
    values = np.concatenate([np.asarray(features[i, ::stride, A7_INDEX], dtype=np.float32)
                             for i in range(0, len(features), step)])
    return np.unique(values)


def sequence_energy(targets) -> np.ndarray:
    """Средняя энергия weighted MSE каждой посл.: mean |clip y|^3 по шагам ≥ 99.

    С весом строки |y| лосс нулевого прогноза на посл. равен Σ|y|·y², поэтому
    бурные посл. берут градиента кратно больше тихих. Вес E^(-1) уравнивает
    их, как нормировка лосса на энергию отдельно по каждой единице данных.
    """
    energy = np.empty(len(targets), dtype=np.float64)
    for i in range(len(targets)):
        y = np.clip(np.asarray(targets[i, WARMUP:], dtype=np.float32), -METRIC_CLIP, METRIC_CLIP)
        energy[i] = (np.abs(y) ** 3).mean(dtype=np.float64)
    return np.maximum(energy, 1e-6)


def stretch_factor(features: np.ndarray, width: float, power: float) -> np.ndarray:
    """Вес глубины полосы `(1 + pos / width) ** -power`, features [B, T, 112] → [B, T] float32.

    pos — строк с последнего изменения любой из 22 цен i0 (колонки 0…21); первая строка посл. — изменение.
    Внутри полосы таргет почти постоянен, глубокие строки повторяют одну и ту же цель: вес снижает их долю.
    """
    prices = features[:, :, :22]
    event = np.ones(prices.shape[:2], bool)
    event[:, 1:] = (prices[:, 1:] != prices[:, :-1]).any(-1)
    steps = np.arange(prices.shape[1])
    last = np.maximum.accumulate(np.where(event, steps, 0), axis=1)
    return ((1.0 + (steps - last) / np.float32(width)) ** -np.float32(power)).astype(np.float32)


def ple_edges(features, columns, k: int, stride: int = 4, limit: int = 64):
    """Края PLE по колонкам: K-квантили (K + 1 край) на выборке train, соседние края не ближе 1e-3 — у колонки
    с малым числом уровней рампы становятся ступеньками. → (lo, iw, mu) [C, K] float32; mu — среднее кода."""
    step = max(1, len(features) // limit)
    rows = np.concatenate([np.asarray(features[i, WARMUP::stride], dtype=np.float32)[:, list(columns)]
                           for i in range(0, len(features), step)])
    edges = np.quantile(rows, np.linspace(0.0, 1.0, k + 1), axis=0).T.astype(np.float64)
    for j in range(1, k + 1):
        edges[:, j] = np.maximum(edges[:, j], edges[:, j - 1] + 1e-3)
    lo = edges[:, :-1].astype(np.float32)
    iw = (1.0 / (edges[:, 1:] - edges[:, :-1])).astype(np.float32)
    mu = np.clip((rows[::8, :, None] - lo) * iw, 0.0, 1.0).mean(0).astype(np.float32)
    return lo, iw, mu


def epoch_order(rng, n_train: int, added_from: int | None, repeat: int) -> np.ndarray:
    """Порядок посл. на эпоху. repeat > 1: посл. начиная с added_from (--add-data) берутся repeat раз,
    затем перестановка обрезается до n_train — число шагов эпохи то же, что без повтора."""
    if repeat <= 1 or added_from is None:
        return rng.permutation(n_train)
    items = np.concatenate([np.arange(added_from), np.tile(np.arange(added_from, n_train), repeat)])
    return rng.permutation(items)[:n_train]


def check_a6_index(data: Path) -> None:
    """Сверить A6_INDEX с порядком колонок, которым собрана подвыборка."""
    manifest = data / 'manifest.json'
    if not manifest.exists():
        print(f'! рядом с данными нет manifest.json: индекс a6 = {A6_INDEX} не сверен',
              flush=True)
        return
    columns = json.loads(manifest.read_text()).get('feature_columns') or []
    if len(columns) != N_FEATURES or columns[A6_INDEX] != A6_NAME:
        raise SystemExit(f'manifest.json: под индексом {A6_INDEX} не {A6_NAME}, '
                         f'а {columns[A6_INDEX] if len(columns) > A6_INDEX else "ничего"}')


def resolve_data(path: Path) -> Path:
    """Найти папку с features.npy.

    На Kaggle датасет монтируется не всегда по ожидаемому слагу, поэтому если
    по указанному пути файла нет — ищем его под /kaggle/input, а не падаем.
    """
    if (path / 'features.npy').exists():
        return path
    for root in (path, Path('/kaggle/input')):
        if root.exists():
            found = sorted(root.rglob('features.npy'))
            # С --add-data под /kaggle/input два набора: берём тот, чей путь
            # содержит слаг запрошенного, а при неоднозначности — падаем.
            named = [f for f in found if path.name in f.parts]
            if named or len(found) == 1:
                pick = (named or found)[0]
                print(f'features.npy найден в {pick.parent}', flush=True)
                return pick.parent
            if found:
                raise SystemExit(f'{path}: несколько features.npy и ни один не по слагу: '
                                 f'{[str(f) for f in found]}')
    for root in (path, Path('/kaggle/input')):
        print(f'содержимое {root}:',
              [str(p) for p in root.rglob('*')][:40] if root.exists() else 'нет такого пути',
              flush=True)
    raise SystemExit(f'не нашёл features.npy под {path}')


class ConcatRows:
    """Несколько memmap'ов [N_i, T, C] как один по оси 0 — без копирования.

    `--add-data`: train (47 ГБ) + valid (8 ГБ) в память не влезают, поэтому
    склейка ленивая. Поддержано ровно то, чем трейнер индексирует данные:
    срез по оси 0 (снова ConcatRows), целое и отсортированный массив индексов
    (готовый ndarray), кортеж «строки, остальные оси».
    """

    def __init__(self, parts):
        self.parts = [p for p in parts if len(p)]
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.offsets[-1]), *self.parts[0].shape[1:])
        self.dtype = self.parts[0].dtype

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        out = np.concatenate([np.asarray(p) for p in self.parts])
        return out if dtype is None else out.astype(dtype, copy=False)

    def _rows(self, index):
        index = np.asarray(index)
        part = np.searchsorted(self.offsets, index, side='right') - 1
        return part, index - self.offsets[part]

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1 or rest:
                raise NotImplementedError('ConcatRows: срез с шагом или по другим осям')
            parts = []
            for p, lo in zip(self.parts, self.offsets[:-1]):
                a, b = max(start - lo, 0), min(stop - lo, len(p))
                if a < b:
                    parts.append(p[a:b])
            return ConcatRows(parts)
        if np.ndim(key) == 0:
            part, local = self._rows(int(key))
            return self.parts[int(part)][(int(local), *rest)]
        part, local = self._rows(key)
        return np.stack([self.parts[int(q)][(int(i), *rest)] for q, i in zip(part, local)])


def resolve_file(path: Path, name: str) -> Path:
    """Найти name: по пути, иначе под /kaggle/input (как resolve_data)."""
    if (path / name).exists():
        return path / name
    for root in (path, Path('/kaggle/input')):
        if root.exists():
            found = sorted(root.rglob(name))
            if found:
                print(f'{name} найден в {found[0].parent}', flush=True)
                return found[0]
    raise SystemExit(f'не нашёл {name} под {path}')


def resolve_teacher(path: Path) -> Path:
    return resolve_file(path, 'teacher.npy')
