"""Обучение GRU-128x2 под метрику Global Weighted Pearson.

Запускается и на Kaggle (GPU), и локально на CPU для смоук-теста:

    python training/train_gru.py --data data/subset_200 --out runs/gru_v1 \
        --epochs 1 --sequences 8 --steps-per-sequence 2000   # смоук, секунды
    python training/train_gru.py --data /kaggle/input/wnn-subset-200 \
        --out /kaggle/working/gru_v1 --epochs 8              # Kaggle

Архитектура по умолчанию повторяет baseline (два однослойных GRU-128 +
линейная голова); `--hidden`/`--layers` меняют ёмкость. Интерфейс графа всегда
один: входы features/hidden_0…, выходы prediction/next_hidden_0…, — и
`submission/solution.py` читает раскладку состояний из графа, так что работает
с любой конфигурацией. Цена ёмкости в мкс/строку — только замером.

Лосс — взвешенный MSE с весами `w = |clip(y, -2, 2)|`, ровно теми, которыми
метрика взвешивает корреляцию: строки с нулевым таргетом на скор не влияют.
Альтернатива `--loss corr` оптимизирует саму метрику (взвешенную корреляцию)
с односторонним штрафом на масштаб прогноза — метрика клипует прогноз в
[-2, 2], и только это ограничивает его сверху.

`--standardize` стандартизует вход по признакам: у сырых фич std гуляет от
0.04 до 2.8, и GRU почти не видит узкие. На инференсе это бесплатно —
аффинное преобразование вшивается в `gru_0.weight_ih` при экспорте.

`--ema` ведёт экспоненциальное среднее весов и экспортирует его отдельно:
усреднение снижает дисперсию, а на инференсе это та же одна модель.

`--ema-scales 16,128,1024` добавляет к 112 сырым признакам их отклонения от
экспоненциальных средних на этих горизонтах (вход 112 → 448). Линейный зонд
даёт на них +13% относительно к сырым признакам, а GRU до такой памяти сам
не доучивается: градиент усечён 512 шагами. Считается всё внутри графа —
в Python это стоило бы 6.49 мкс/строку из 32.6 (docs/RESULTS.md §3).
Экспортируется два графа из одних весов: `model.onnx` (шаговый, с EMA
отдельным состоянием-входом — его и сабмитим) и `model_batch.onnx` для
батчевого скорера, который принимает расширенный вход уже посчитанным.

`--chrono-init` задаёт смещения гейта обновления по log-равномерным таймскейлам
(Tallec & Ollivier): часть юнитов с рождения помнит сотни шагов, а не единицы.
Линейный зонд показал, что отклонения признаков от их EMA на горизонтах
16–1024 дают +13% относительно к сырым признакам — значит длинная память
в задаче есть, и вопрос в том, доучивается ли до неё GRU из обычного нуля.
На инференсе это просто другие числа в тех же весах.

Сиды фиксируются с первого запуска: верификация топ-8 требует воспроизводимого
кода обучения.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn as nn

WARMUP = 99
N_FEATURES = 112
N_TARGETS = 2
METRIC_CLIP = 2.0
HIDDEN = 128


class GruStack(nn.Module):
    """Стек однослойных GRU со своими скрытыми состояниями + линейная голова.

    Слои держим отдельными модулями (а не одним многослойным nn.GRU), чтобы
    каждое состояние было своим входом и выходом графа: `solution.py` обязан
    переносить их между строками сам.
    """

    def __init__(self, hidden: int = HIDDEN, layers: int = 2, standardize: bool = False,
                 ema_scales: tuple = ()):
        super().__init__()
        self.hidden = hidden
        self.ema_scales = tuple(float(s) for s in ema_scales)
        width = N_FEATURES * (1 + len(self.ema_scales))
        self.grus = nn.ModuleList(
            nn.GRU(width if i == 0 else hidden, hidden, batch_first=True)
            for i in range(layers))
        self.reg_head = nn.Linear(hidden, N_TARGETS)
        # Буферы, а не параметры: статистики фиксированы данными и не учатся.
        # При экспорте они вшиваются в веса и из графа исчезают (fold_standardization).
        self.standardize = standardize
        self.register_buffer('feat_shift', torch.zeros(N_FEATURES))
        self.register_buffer('feat_scale', torch.ones(N_FEATURES))
        # `keep = 1 - alpha` по одному числу на шкалу, растянутое на 112 признаков:
        # все шкалы живут одним тензором (B, T, 336), чтобы в шаговом графе было
        # пять узлов на весь препроцессинг, а не по четыре на шкалу.
        keep = torch.tensor([1.0 - 1.0 / s for s in self.ema_scales], dtype=torch.float32)
        self.register_buffer('ema_keep', keep.repeat_interleave(N_FEATURES).view(1, 1, -1))

    @property
    def ema_width(self) -> int:
        return N_FEATURES * len(self.ema_scales)

    @property
    def gru_0(self):
        return self.grus[0]

    def chrono_init(self, max_timescale: float, generator: torch.Generator):
        """Смещения гейта обновления по log-равномерным таймскейлам.

        В `nn.GRU` гейты идут в порядке (r, z, n) и `h_t = (1−z)·n + z·h_{t−1}`,
        поэтому большое смещение z удерживает состояние: юнит с `b_z = log(T)`
        помнит порядка T шагов. Обычная инициализация ставит все b_z около нуля,
        то есть даёт всем юнитам сразу горизонт в единицы шагов.
        """
        with torch.no_grad():
            for gru in self.grus:
                size = gru.hidden_size
                timescale = torch.rand(size, generator=generator) * np.log(max_timescale - 1)
                gru.bias_hh_l0[size:2 * size] = timescale
                gru.bias_ih_l0[size:2 * size] = 0.0

    def augment(self, features, ema):
        """Вход 112 → 448: сырые признаки плюс отклонения от EMA трёх горизонтов.

        `ema` — состояние (B, 1, 336), продолжается между чанками и между
        строками на инференсе, обнуляется на старте последовательности.
        Отклонение берётся от EMA *после* обновления: `dev = (x − ema)·keep`,
        `ema' = x − dev`. Это та же рекурсия `ema' = ema + alpha·(x − ema)`,
        но на два узла графа короче.

        При T = 1 (экспорт и инференс) считается прямо по формуле; при T > 1
        (обучение) — сканом Хиллиса–Стила за log2(T) векторных операций:
        рекурсия линейная с постоянным коэффициентом, поэтому её можно
        развернуть параллельно. Пошаговый цикл на GPU стоил бы 512 запусков
        ядра на чанк. Расхождение со строгим циклом проверяет `check_ema_scan`.
        """
        keep = self.ema_keep
        wide = torch.cat([features] * len(self.ema_scales), -1)
        steps = features.shape[1]
        if steps == 1:
            deviation = (wide - ema) * keep
            outgoing = wide - deviation
        else:
            running = (1.0 - keep) * wide
            span = 1
            while span < steps:
                running = torch.cat([running[:, :span],
                                     running[:, span:] + keep.pow(span) * running[:, :steps - span]], 1)
                span *= 2
            decay = torch.arange(1, steps + 1, device=features.device,
                                 dtype=features.dtype).view(1, steps, 1)
            running = running + ema * keep.pow(decay)
            deviation = wide - running
            outgoing = running[:, -1:]
        return torch.cat([features, deviation], -1), outgoing

    def forward(self, features, *states):
        out = features
        if self.standardize:
            out = (out - self.feat_shift) * self.feat_scale
        trailing = []
        if self.ema_scales:
            out, next_ema = self.augment(out, states[len(self.grus)])
            trailing.append(next_ema)
        outgoing = []
        for gru, incoming in zip(self.grus, states[:len(self.grus)]):
            out, nxt = gru(out, incoming)
            outgoing.append(nxt)
        # Порядок выходов повторяет порядок входов (скрытые, затем EMA), поэтому
        # `prediction, *states = model(x, *states)` переносит состояния между
        # чанками, не разбираясь, что там внутри.
        return (self.reg_head(out), *outgoing, *trailing)

    def zero_state(self, batch: int, device):
        states = [torch.zeros((1, batch, self.hidden), device=device) for _ in self.grus]
        if self.ema_scales:
            # Батч по нулевой оси, а не по первой, как у GRU: так в шаговом графе
            # не появляется ни одного Transpose, а каждый узел там стоит ~0.65 мкс.
            states.append(torch.zeros((batch, 1, self.ema_width), device=device))
        return tuple(states)


def weighted_mse(prediction, target, weight):
    total = weight.sum()
    if total <= 0:
        return prediction.sum() * 0.0
    return (weight * (prediction - target) ** 2).sum() / total


def weighted_corr_loss(prediction, target, weight, scale_cap: float, scale_penalty: float):
    """Минус взвешенная корреляция на чанке + предохранитель на масштаб.

    Метрика — корреляция, ей безразличен масштаб прогноза, поэтому чистый
    `-corr` его не определяет. Ограничивает масштаб только клип метрики
    в [-2, 2], и штраф здесь односторонний: пока взвешенный std прогноза
    ниже `scale_cap` от std таргета, он ничего не тянет.
    """
    p = prediction.reshape(-1, N_TARGETS)
    y = target.reshape(-1, N_TARGETS)
    w = weight.reshape(-1, N_TARGETS)
    total = w.sum(0)
    if float(total.min()) <= 0:
        return prediction.sum() * 0.0
    yc = y - (w * y).sum(0) / total
    pc = p - (w * p).sum(0) / total
    sy = torch.sqrt((w * yc * yc).sum(0) / total + 1e-8)
    sp = torch.sqrt((w * pc * pc).sum(0) / total + 1e-8)
    corr = (w * yc * pc).sum(0) / total / (sy * sp)
    overshoot = torch.relu(sp / sy - scale_cap)
    return -corr.mean() + scale_penalty * (overshoot ** 2).mean()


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


def fold_standardization(model):
    """Вшить `(x - shift) * scale` в веса первого GRU — точно, без остатка.

    GRU видит вход только как `W_ih @ x + b_ih`, поэтому
    `W_ih @ ((x - m) * s) + b_ih == (W_ih * s) @ x + (b_ih - W_ih @ (m * s))`.
    После свёртки граф ONNX совпадает с baseline по числу операций, и
    измеренный бюджет 32.6 мкс/строку остаётся в силе.
    """
    if not model.standardize:
        return model
    folded = copy.deepcopy(model)
    with torch.no_grad():
        weight = folded.gru_0.weight_ih_l0
        bias = folded.gru_0.bias_ih_l0
        shift, scale = folded.feat_shift, folded.feat_scale
        bias -= weight @ (shift * scale)
        weight *= scale
        folded.feat_shift.zero_()
        folded.feat_scale.fill_(1.0)
    folded.standardize = False
    return folded


def check_folding(model, folded, device):
    """Свёртка обязана быть побитово-эквивалентной с точностью float32."""
    sample = torch.randn(1, 64, N_FEATURES, device=device) * 1.5
    zeros = model.zero_state(1, device)
    with torch.no_grad():
        before = model(sample, *zeros)[0]
        after = folded(sample, *zeros)[0]
    gap = float((before - after).abs().max())
    if gap > 1e-4:
        raise SystemExit(f'свёртка стандартизации разошлась с моделью: max|Δ| = {gap:.2e}')
    return gap


def check_ema_scan(model, device, steps: int = 600):
    """Скан обязан совпасть с пошаговой рекурсией — иначе обучение и инференс
    видят разные признаки. Допуск на порядок строже шума float16 в данных
    (0.16% от std признака), которым эти признаки всё равно порождены."""
    if not model.ema_scales:
        return 0.0
    sample = torch.randn(3, steps, N_FEATURES, device=device) * 1.5 + 1.0
    start = torch.randn(3, 1, model.ema_width, device=device) * 0.5
    with torch.no_grad():
        scanned, scan_tail = model.augment(sample, start)
        rows, state = [], start
        for at in range(steps):
            row, state = model.augment(sample[:, at:at + 1], state)
            rows.append(row)
        stepwise = torch.cat(rows, 1)
    gap = float((scanned - stepwise).abs().max())
    tail = float((scan_tail - state).abs().max())
    if max(gap, tail) > 1e-4:
        raise SystemExit(f'скан EMA разошёлся с пошаговой рекурсией: {gap:.2e} / {tail:.2e}')
    return max(gap, tail)


def global_weighted_pearson(target, prediction):
    """Та же формула, что в utils.weighted_pearson, по всем строкам сразу."""
    target = np.clip(target, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    prediction = np.clip(prediction, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    scores = []
    for side in range(target.shape[1]):
        y, p = target[:, side], prediction[:, side]
        w = np.abs(y)
        total = w.sum()
        if total < 1e-8:
            scores.append(0.0)
            continue
        yc = y - np.sum(w * y) / total
        pc = p - np.sum(w * p) / total
        sy = np.sqrt(np.sum(w * yc * yc) / total)
        sp = np.sqrt(np.sum(w * pc * pc) / total)
        scores.append(0.0 if sy <= 1e-8 or sp <= 1e-8
                      else float(np.sum(w * yc * pc) / total / (sy * sp)))
    return float(np.mean(scores)), scores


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
            if found:
                print(f'features.npy найден в {found[0].parent}', flush=True)
                return found[0].parent
    for root in (path, Path('/kaggle/input')):
        print(f'содержимое {root}:',
              [str(p) for p in root.rglob('*')][:40] if root.exists() else 'нет такого пути',
              flush=True)
    raise SystemExit(f'не нашёл features.npy под {path}')


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, features, targets, device, chunk: int, batch: int):
    """Прогон отложенных последовательностей с переносом состояния по чанкам."""
    model.eval()
    collected_y, collected_p = [], []
    with torch.no_grad():
        for start in range(0, len(features), batch):
            x = torch.from_numpy(np.array(features[start:start + batch], dtype=np.float32))
            y = torch.from_numpy(np.array(targets[start:start + batch], dtype=np.float32))
            hiddens = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], chunk):
                piece = x[:, at:at + chunk].to(device)
                prediction, *hiddens = model(piece, *hiddens)
                keep = slice(max(0, WARMUP - at), None)
                if prediction[:, keep].numel():
                    collected_p.append(prediction[:, keep].reshape(-1, N_TARGETS).cpu().numpy())
                    collected_y.append(y[:, at:at + chunk][:, keep].reshape(-1, N_TARGETS).numpy())
    model.train()
    return global_weighted_pearson(np.concatenate(collected_y), np.concatenate(collected_p))


class AugmentedInput(nn.Module):
    """Тот же стек, но расширенный вход приходит снаружи — для батчевого скорера.

    Батчевый прогон разворачивает 20 000 шагов внутри одной операции ORT, и
    EMA-состояния в таком графе быть не может: рекуррентен там только GRU.
    Поэтому отклонения считает `tools/score_batch.py` по всей последовательности
    сразу, той же формулой и в том же порядке операций, что шаговый граф.
    """

    def __init__(self, stack):
        super().__init__()
        self.stack = stack

    def forward(self, features, *hiddens):
        out = features
        outgoing = []
        for gru, incoming in zip(self.stack.grus, hiddens):
            out, nxt = gru(out, incoming)
            outgoing.append(nxt)
        return (self.stack.reg_head(out), *outgoing)


def prepare_export(model, device):
    model.eval()
    folded = fold_standardization(model)
    if folded is not model:
        check_folding(model, folded, device)
    folded.eval()
    return folded


def export_onnx(model, path: Path, device):
    """Шаговый граф: батч 1, один шаг за вызов. Его и сабмитим.

    Стандартизация входа сворачивается в веса; EMA-состояние (если есть) —
    обычный вход/выход графа наравне со скрытыми состояниями GRU, и
    `submission/solution.py` подхватывает его сам, раскладку он читает из графа.
    """
    folded = prepare_export(model, device)
    layers = len(folded.grus)
    dummy = [torch.zeros(1, 1, N_FEATURES, device=device),
             *(torch.zeros(1, 1, folded.hidden, device=device) for _ in range(layers))]
    names = [f'hidden_{i}' for i in range(layers)]
    if folded.ema_scales:
        dummy.append(torch.zeros(1, 1, folded.ema_width, device=device))
        names.append('ema')
    torch.onnx.export(
        folded, tuple(dummy), str(path), opset_version=17,
        input_names=['features', *names],
        output_names=['prediction', *(f'next_{n}' for n in names)],
        dynamo=False,
    )
    model.train()


def export_batch_onnx(model, path: Path, device):
    """Граф для батчевого скорера: вход уже расширен до 448, EMA-входа нет.

    Веса те же самые, что в шаговом графе, — модуль один. Рядом кладётся
    `*.meta.json` со шкалами: по нему скорер считает отклонения ровно так же.
    """
    folded = prepare_export(model, device)
    wrapper = AugmentedInput(folded).eval()
    width = N_FEATURES + folded.ema_width
    layers = len(folded.grus)
    dummy = (torch.zeros(1, 1, width, device=device),
             *(torch.zeros(1, 1, folded.hidden, device=device) for _ in range(layers)))
    names = [f'hidden_{i}' for i in range(layers)]
    torch.onnx.export(
        wrapper, dummy, str(path), opset_version=17,
        input_names=['features', *names],
        output_names=['prediction', *(f'next_{n}' for n in names)],
        dynamo=False,
    )
    path.with_suffix('.meta.json').write_text(json.dumps({
        'ema_scales': list(folded.ema_scales), 'n_features': N_FEATURES,
    }, indent=2))
    model.train()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/kaggle/input/wnn-subset-200',
                        help='папка с features.npy/targets.npy')
    parser.add_argument('--out', default='/kaggle/working/model')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=16, help='последовательностей в батче')
    parser.add_argument('--chunk', type=int, default=512, help='шагов на один backward (TBPTT)')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20, help='последовательностей на отложку')
    parser.add_argument('--sequences', type=int, default=0, help='0 = все (для смоук-теста)')
    parser.add_argument('--steps-per-sequence', type=int, default=0, help='0 = все 20000')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--hidden', type=int, default=HIDDEN, help='ширина GRU')
    parser.add_argument('--layers', type=int, default=2, help='число слоёв GRU')
    parser.add_argument('--loss', choices=('wmse', 'corr'), default='wmse',
                        help='wmse — взвешенный MSE, corr — сама метрика')
    parser.add_argument('--scale-cap', type=float, default=0.8,
                        help='--loss corr: до какой доли std таргета масштаб прогноза свободен')
    parser.add_argument('--scale-penalty', type=float, default=1.0,
                        help='--loss corr: вес одностороннего штрафа за масштаб')
    parser.add_argument('--standardize', action='store_true',
                        help='стандартизовать вход по признакам (на инференсе бесплатно)')
    parser.add_argument('--stats-stride', type=int, default=25,
                        help='--standardize: шаг прореживания при счёте статистик')
    parser.add_argument('--ema-scales', default='',
                        help='горизонты EMA через запятую, напр. 16,128,1024; '
                             'вход графа растёт до 112*(1+число шкал)')
    parser.add_argument('--ema', type=float, default=0.0,
                        help='коэффициент EMA весов, 0 — выключено (типично 0.999)')
    parser.add_argument('--chrono-init', type=float, default=0.0,
                        help='макс. таймскейл гейта обновления, 0 — обычная инициализация')
    parser.add_argument('--require-gpu', action='store_true',
                        help='падать, если CUDA недоступна (ставит kaggle_train.py)')
    args = parser.parse_args(argv)

    ema_scales = tuple(float(s) for s in args.ema_scales.replace(',', ' ').split())
    if ema_scales and args.standardize:
        raise SystemExit('--standardize и --ema-scales вместе не поддержаны: '
                         'свёртка статистик в веса рассчитана на вход из 112 признаков')

    set_seeds(args.seed)
    if args.require_gpu and not torch.cuda.is_available():
        # Kaggle при исчерпанной квоте запускает ядро без ускорителя, и обучение
        # молча уходит на CPU — те же эпохи считаются часами вместо минут.
        # Лучше упасть на первой секунде, чем узнать об этом через час.
        raise SystemExit('CUDA недоступна, а запрошен --require-gpu: '
                         'ядро получило сессию без ускорителя')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = resolve_data(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    features = np.load(data / 'features.npy', mmap_mode='r')
    targets = np.load(data / 'targets.npy', mmap_mode='r')
    if args.sequences:
        features, targets = features[:args.sequences], targets[:args.sequences]
    if args.steps_per_sequence:
        features = features[:, :args.steps_per_sequence]
        targets = targets[:, :args.steps_per_sequence]
    holdout = min(args.holdout, max(1, len(features) // 5))
    train_x, train_y = features[holdout:], targets[holdout:]
    hold_x, hold_y = features[:holdout], targets[:holdout]
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'устройство: {device}, обучение {len(train_x)} послед. x {train_x.shape[1]} шагов, '
          f'отложка {len(hold_x)}', flush=True)

    model = GruStack(hidden=args.hidden, layers=args.layers,
                     standardize=args.standardize, ema_scales=ema_scales).to(device)
    scan_gap = None
    if ema_scales:
        scan_gap = check_ema_scan(model, device)
        print(f'отклонения от EMA на горизонтах {list(ema_scales)}: вход графа '
              f'{N_FEATURES + model.ema_width}, скан сходится с циклом до {scan_gap:.1e}',
              flush=True)
    if args.chrono_init > 0:
        model.chrono_init(args.chrono_init, torch.Generator().manual_seed(args.seed))
        model.to(device)
        print(f'хроно-инициализация: таймскейлы до {args.chrono_init:.0f} шагов', flush=True)
    stats = None
    if args.standardize:
        started_stats = time.perf_counter()
        mean, scale, rows = feature_statistics(train_x, args.stats_stride)
        model.feat_shift.copy_(torch.from_numpy(mean).to(device))
        model.feat_scale.copy_(torch.from_numpy(scale).to(device))
        stats = {'rows': int(rows), 'mean': mean.tolist(), 'scale': scale.tolist()}
        print(f'стандартизация: {rows} строк, std признаков '
              f'{1 / scale.max():.3f}…{1 / scale.min():.3f}, '
              f'{time.perf_counter() - started_stats:.0f} с', flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batches_per_epoch = max(1, int(np.ceil(len(train_x) / args.batch)))
    chunks_per_batch = int(np.ceil(train_x.shape[1] / args.chunk))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, pct_start=0.15,
        total_steps=max(1, args.epochs * batches_per_epoch * chunks_per_batch))
    print(f'параметров: {parameters}', flush=True)

    rng = np.random.default_rng(args.seed)
    history = []
    # Сохраняем и лучшую по отложке эпоху, и последнюю: OneCycle отжигает lr к
    # нулю, поэтому последняя обычно и есть лучшая, но отложка всего из 20
    # последовательностей шумит — выбор между ними делаем не здесь, а прогоном
    # обеих на полном valid.
    best_score, best_epoch, best_state = -float('inf'), 0, None
    ema = ({k: v.detach().clone() for k, v in model.state_dict().items()}
           if args.ema > 0 else None)
    started = time.perf_counter()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_x))
        running, seen = 0.0, 0
        for batch_start in range(0, len(order), args.batch):
            index = np.sort(order[batch_start:batch_start + args.batch])
            x = torch.from_numpy(np.array(train_x[index], dtype=np.float32))
            y = torch.from_numpy(np.array(train_y[index], dtype=np.float32))
            hiddens = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], args.chunk):
                piece = x[:, at:at + args.chunk].to(device)
                label = torch.clamp(y[:, at:at + args.chunk].to(device), -METRIC_CLIP, METRIC_CLIP)
                weight = label.abs()
                if at < WARMUP:  # warm-up не скорится — и не учим на нём
                    weight[:, :WARMUP - at] = 0.0
                prediction, *hiddens = model(piece, *hiddens)
                if args.loss == 'corr':
                    loss = weighted_corr_loss(prediction, label, weight,
                                              args.scale_cap, args.scale_penalty)
                else:
                    loss = weighted_mse(prediction, label, weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                hiddens = [h.detach() for h in hiddens]
                if ema is not None:
                    with torch.no_grad():
                        for name, value in model.state_dict().items():
                            if value.dtype.is_floating_point:
                                ema[name].mul_(args.ema).add_(value, alpha=1 - args.ema)
                            else:
                                ema[name].copy_(value)
                running += float(loss.detach()) * piece.shape[0]
                seen += piece.shape[0]
        score, sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        elapsed = time.perf_counter() - started
        history.append({'epoch': epoch + 1, 'train_loss': running / max(1, seen),
                        'holdout_gwp': score, 'holdout_t0': sides[0], 'holdout_t1': sides[1],
                        'minutes': round(elapsed / 60, 2)})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'эпоха {epoch + 1}/{args.epochs}: loss {running / max(1, seen):.5f}, '
              f'отложка GWP {score:.4f} (t0 {sides[0]:.4f} / t1 {sides[1]:.4f}), '
              f'{elapsed / 60:.1f} мин', flush=True)

    minutes = round((time.perf_counter() - started) / 60, 2)
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ema_score = None
    if ema is not None:  # отложка по EMA — пока модель ещё на GPU
        model.load_state_dict(ema)
        ema_score, ema_sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        print(f'EMA (decay {args.ema}): отложка GWP {ema_score:.4f} '
              f'(t0 {ema_sides[0]:.4f} / t1 {ema_sides[1]:.4f})', flush=True)
        model.load_state_dict(last_state)

    def save(state, stem):
        model.load_state_dict(state)
        torch.save(state, out / f'{stem}.pt')
        model.cpu()
        export_onnx(model, out / f'{stem}.onnx', torch.device('cpu'))
        if ema_scales:  # второй граф из тех же весов — только для батчевого скорера
            export_batch_onnx(model, out / f'{stem}_batch.onnx', torch.device('cpu'))
        model.to(device)

    save(last_state, 'model_last')
    # Лучшая по отложке; если она же последняя — второй файл был бы копией.
    save(best_state if best_state is not None and best_epoch != len(history) else last_state,
         'model')
    if ema is not None:
        save(ema, 'model_ema')
    model.load_state_dict(last_state)

    (out / 'training_log.json').write_text(json.dumps({
        'args': vars(args), 'parameters': parameters, 'device': str(device),
        'train_sequences': len(train_x), 'holdout_sequences': len(hold_x),
        'torch': torch.__version__, 'history': history,
        'best_epoch': best_epoch, 'best_holdout_gwp': best_score,
        'last_holdout_gwp': history[-1]['holdout_gwp'] if history else None,
        'ema_holdout_gwp': ema_score, 'feature_stats': stats,
        'ema_scales': list(ema_scales), 'ema_scan_gap': scan_gap,
        'minutes': minutes,
    }, indent=2))
    print(f'лучшая эпоха {best_epoch} (отложка {best_score:.4f}), '
          f'последняя {len(history)} (отложка {history[-1]["holdout_gwp"]:.4f})', flush=True)
    print(f'готово: {out}/model.onnx (лучшая), {out}/model_last.onnx (последняя)', flush=True)


if __name__ == '__main__':
    main()
