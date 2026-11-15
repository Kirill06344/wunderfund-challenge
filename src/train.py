"""Обучение рекуррентной сети под метрику Global Weighted Pearson.

Запускается и на Kaggle (GPU), и локально на CPU для смоук-теста. Запускать
модулем, а не файлом, — трейнер импортирует пакет `src.models`:

    python -m src.train --data data/subset_200 --out runs/gru_v1 \
        --epochs 1 --sequences 8 --steps-per-sequence 2000   # смоук, секунды
    python -m src.train --data /kaggle/input/wnn-subset-200 \
        --out /kaggle/working/gru_v1 --epochs 8              # Kaggle

`--arch` выбирает архитектуру из реестра `src/models/__init__.py`
(`gru` по умолчанию — два однослойных GRU-128 плюс линейная голова, как
baseline; `lstm` — та же схема на ячейках LSTM, у неё два состояния на слой),
`--hidden`/`--layers` меняют ёмкость. Трейнер про архитектуру ничего не знает:
имена и формы состояний он берёт из `state_names()`/`zero_state()`, а
`submission/solution.py` читает раскладку прямо из графа. Цена архитектуры
в мкс/строку — только замером.

Лосс — взвешенный MSE с весами `w = |clip(y, -2, 2)|`, ровно теми, которыми
метрика взвешивает корреляцию: строки с нулевым таргетом на скор не влияют.
Альтернатива `--loss corr` оптимизирует саму метрику (взвешенную корреляцию)
с односторонним штрафом на масштаб прогноза — метрика клипует прогноз в
[-2, 2], и только это ограничивает его сверху.

`--standardize` стандартизует вход по признакам: у сырых фич std гуляет от
0.04 до 2.8, и GRU почти не видит узкие. На инференсе это бесплатно —
аффинное преобразование вшивается в веса первого слоя при экспорте.

`--ema` ведёт экспоненциальное среднее весов и экспортирует его отдельно:
усреднение снижает дисперсию, а на инференсе это та же одна модель.

`--ema-scales 16,128,1024` добавляет к 112 сырым признакам их отклонения от
экспоненциальных средних на этих горизонтах (вход 112 → 448). Линейный зонд
даёт на них +13% относительно к сырым признакам, а GRU до такой памяти сам
не доучивается: градиент усечён 512 шагами. Считается всё внутри графа —
в Python это стоило бы 6.49 мкс/строку из 32.6 (docs/results/latency.md).
Экспортируется два графа из одних весов: `model.onnx` (шаговый, с EMA
отдельным состоянием-входом — его и сабмитим) и `model_batch.onnx` для
батчевого скорера, который принимает расширенный вход уже посчитанным.

`--seq-weight` домножает вес строки на вес её последовательности: ранг по
`std a6` среди обучающих последовательностей → вес 0.4…2.5. Метрика берёт
только 9.4% строк, и распределены они по последовательностям крайне неровно:
половину скора дают 25% последовательностей, а градиента они получают четверть
(`corr(вес в лоссе, вес в метрике)` = +0.030). `std a6` коррелирует с логарифмом
доли скоримых на +0.768 и поднимает это выравнивание до +0.660, забирая из
скрытой маски ровно **одно** число (docs/results/data.md). Отложка не
взвешивается: её кривая должна сравниваться с прошлыми прогонами.

`--teacher DIR` — дистилляция: цель `α·y + (1−α)·учитель`, где учитель —
прогнозы ансамбля на тех же последовательностях (`tools/make_teacher.py`),
α = `--teacher-mix`. Веса строк остаются `|clip(y)|`. Ансамбль из трёх сетей
даёт на valid +0.0026 к лучшей одиночной, но не влезает по такту; ученик
получает его знание по цене одной сети.

`--loss-mask DIR` — вес строки `|y| · (floor + (1−floor)·p)`, где `p` —
прогноз `is_scored` по признакам (`mask_p.npy`, предсказатель обучен на
valid). Скоримые строки — отдельный режим (у пары 0.684 на них против 0.487
вне маски), а train маски не несёт; перевеска по `std a6` берёт из неё одно
число на последовательность, эта — по строке.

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
import json
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from src.codehash import package_hash
from src.models import ARCHITECTURES, N_FEATURES, N_TARGETS, build
from src.models.base import drop_inputs

from src.data import (A6_INDEX, A6_NAME, HIDDEN, METRIC_CLIP, SEQ_WEIGHT_HIGH,
                           SEQ_WEIGHT_LOW, WARMUP, ConcatRows, a7_vocabulary, check_a6_index,
                           embedding_stats, epoch_order, feature_statistics, future_delta_scales, ple_edges,
                           resolve_data, resolve_file, resolve_teacher, sequence_energy,
                           sequence_weights, stretch_factor, target_vocabulary)
from src.export import check_ema_scan, export_batch_onnx, export_onnx, export_tcn_batch_onnx
from src.losses import (I0_WIDTH, GlobalCorr, future_delta_loss, ordinal_nll, weighted_corr_loss,
                             weighted_mse, weighted_pearson_loss)
from src.loops import evaluate, noise_rng_needed, set_seeds, train_windows



def load_init(model, path: Path, device, dist_loss: str | None) -> None:
    """Стартовые веса `--init-from` и проверка, что чекпойнт не перекрыл настройки головы.

    Загрузка приносит из чекпойнта и буферы распределительной головы: словарь значений и флаг tilted.
    Обычный чекпойнт под `--dist-loss tilted` сбросил бы флаг — CE учит q, а прогноз декодируется как из π;
    tilted-чекпойнт под обычным лоссом — наоборот. Перевод π ↔ q не реализован, поэтому такое сочетание —
    отказ до обучения, а не тихое расхождение лосса и декодирования. `dist_loss` None — голова не распределительная.
    """
    head = model.reg_head if dist_loss is not None else None
    values = None if head is None else head.values.clone()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    if head is None:
        return
    if head.tilted != (dist_loss == 'tilted'):
        raise SystemExit(f'--init-from {path.name}: голова в чекпойнте {"tilted" if head.tilted else "обычная"}, '
                         f'а --dist-loss {dist_loss}; перевод π ↔ q не реализован')
    if not torch.equal(head.values, values):
        raise SystemExit(f'--init-from {path.name}: словарь значений головы не совпадает со словарём train')


def augmented_statistics(model, features, stride: int, limit: int = 64):
    """Среднее и 1/std расширенного входа (сырые + EMA-отклонения) по выборке train.

    EMA считается по всей посл. с нуля, как на инференсе; берутся строки после
    warm-up с шагом `stride`, чтобы разгон EMA не смещал статистики.
    """
    step = max(1, len(features) // limit)
    pieces = []
    with torch.no_grad():
        for i in range(0, len(features), step):
            device = model.ema_keep.device
            x = torch.from_numpy(np.asarray(features[i], dtype=np.float32)).unsqueeze(0).to(device)
            # Событийная модель досчитывает к EMA-входу сводку отрезка (`stat_input`).
            wide = (model.stat_input(x) if hasattr(model, 'stat_input')
                    else model.augment(x, torch.zeros(1, 1, model.ema_width, device=device))[0])
            pieces.append(wide[0, WARMUP::stride].cpu().numpy())
    rows = np.concatenate(pieces).astype(np.float64)
    std = rows.std(0)
    scale = np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0)
    return rows.mean(0).astype(np.float32), scale.astype(np.float32), len(rows)


def build_parser() -> argparse.ArgumentParser:
    """Все ключи трейнера. Их же принимает YAML-конфиг (`src/config.py`)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='',
                        help='YAML эксперимента: ключи трейнера в секции train; CLI перекрывает')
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
    parser.add_argument('--window', type=int, default=0,
                        help='>0: учить на случайных окнах этой длины из случайных посл. '
                             '(батч --batch окон, BPTT на всё окно) вместо целых посл.')
    parser.add_argument('--burn-in', type=int, default=200,
                        help='--window: первые шагов окна только разгоняют состояние, в лосс не идут')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--data-seed', type=int, default=None,
                        help='сид порядка посл. в батчах; по умолчанию --seed. Отдельно от него --seed '
                             'задаёт только инициализацию весов (H08: init × order)')
    parser.add_argument('--arch', choices=ARCHITECTURES, default='gru',
                        help='архитектура из реестра src/models')
    parser.add_argument('--hidden', type=int, default=HIDDEN, help='ширина слоя')
    parser.add_argument('--layers', type=int, default=2, help='число рекуррентных слоёв')
    parser.add_argument('--state-dim', type=int, default=384,
                        help='ssm: каналов диагональной памяти (цена O(d) на шаг)')
    parser.add_argument('--memory-out', type=int, default=64,
                        help='ssm: сколько каналов памяти подмешивается ко входу')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='gru/lstm: dropout на выходе каждого слоя, только в обучении')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='AdamW weight decay (0.01 — умолчание torch, как раньше)')
    parser.add_argument('--wd-matrices-only', action='store_true',
                        help='weight decay только на матрицы (ndim ≥ 2); смещения, нормы и скаляры — без него')
    parser.add_argument('--head-hidden', type=int, default=0,
                        help='своя нелинейная голова на каждый таргет шириной N '
                             '(0 — общая Linear(hidden, 2), как сейчас)')
    parser.add_argument('--gcorr-weight', type=float, default=0.0,
                        help='wmse + w·(−глобальная корреляция, GlobalCorr)')
    parser.add_argument('--gcorr-decay', type=float, default=0.98)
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
    parser.add_argument('--cross-dim', type=int, default=0,
                        help='H10, только с --diff-input: ветка i1 → i0 ширины K — [p0, m_{t−1}, p0 ⊙ m_{t−1}]')
    parser.add_argument('--cross-product', action='store_true',
                        help='--cross-dim: включить слот произведения (без флага — контроль, слот × 0)')
    parser.add_argument('--lob-window', type=int, default=16, help='mlplob: окно строк')
    parser.add_argument('--gdn-heads', type=int, default=4, help='gdn, slstm: число голов памяти')
    parser.add_argument('--gdn-head-dim', type=int, default=32,
                        help='gdn: размер ключа и значения головы; slstm: ширина головы')
    parser.add_argument('--lob-time-hidden', type=int, default=32, help='mlplob: скрытая ширина смешивания по окну')
    parser.add_argument('--clock-mode', default='', choices=('', 'ctl', 'use'),
                        help='H24, только с --diff-input: часы событий на колонку — возраст последнего изменения и '
                             'частоты изменений (ctl — контроль × 0, use — включены)')
    parser.add_argument('--bin-mode', default='', choices=('', 'off', 'fixed', 'learned'),
                        help='H23, только с --diff-input: ветка причинной BiN по окну 32 строк '
                             '(off — контроль × 0, fixed — z-score, learned — обучаемая)')
    parser.add_argument('--ple-i0', type=int, default=0,
                        help='res-*: PLE по K рампам на 44 колонки i0 (цены и объёмы), центрированный — к входу')
    parser.add_argument('--in-mlp', default='',
                        help='res-*: входной MLP с ReLU, ширины через запятую (напр. 256,128), выход приклеен к входу')
    parser.add_argument('--diff-input', action='store_true',
                        help='res-*: к 112 признакам строки — их приращения x_t − x_{t−1} (поток по колонкам)')
    parser.add_argument('--vol-only', action='store_true',
                        help='res-*: к сырым признакам — только EMA-волатильность (--vol-scales), без отклонений')
    parser.add_argument('--raw-scale', action='store_true',
                        help='res-* с --vol-only: сырые колонки без нормировки (как у базы), волатильность — '
                             'центрирована и в масштабе std своей колонки')
    parser.add_argument('--vol-scales', default='',
                        help='mlp: горизонты EMA-волатильности (EMA от |x − EMA| первой шкалы '
                             '--ema-scales), +112 входов на шкалу')
    parser.add_argument('--aux-horizons', default='',
                        help='через запятую: учить заодно предсказывать y[t+k], '
                             'головы в граф не попадают')
    parser.add_argument('--aux-features', default='',
                        help='через запятую: учить заодно предсказывать изменение '
                             'признаков i0 x[t+k] − x[t] (52 колонки на горизонт), '
                             'головы в граф не попадают; несовместимо с --aux-horizons')
    parser.add_argument('--aux-weight', type=float, default=0.3,
                        help='вес вспомогательного лосса относительно основного')
    parser.add_argument('--input-noise', type=float, default=0.0,
                        help='шум на входе при обучении, в долях std каждой колонки')
    parser.add_argument('--seq-weight-file', default='',
                        help='множитель веса посл. из src/seqweights/<файл> (npy по всем посл. '
                             'features.npy в порядке файла), см. tools/domain_weights.py')
    parser.add_argument('--init-from', default='',
                        help='стартовые веса из src/init/<файл> (state_dict той же архитектуры) — дообучение')
    parser.add_argument('--drop-inputs', default='',
                        help='res-*/gru/lstm: не видеть группы колонок через запятую (i1, a) — '
                             'их веса в первом слое нули и не учатся')
    parser.add_argument('--level-shift', type=float, default=0.0,
                        help='случайный сдвиг уровня каждой колонки, постоянный внутри посл., '
                             'в долях std колонки: против запоминания точных уровней периода train')
    parser.add_argument('--seq-weight', action='store_true',
                        help='домножать вес строки на вес последовательности '
                             f'(ранг std a6 -> {SEQ_WEIGHT_LOW}...{SEQ_WEIGHT_HIGH})')
    parser.add_argument('--seq-weight-low', type=float, default=SEQ_WEIGHT_LOW,
                        help='--seq-weight: вес самой спокойной последовательности')
    parser.add_argument('--seq-weight-high', type=float, default=SEQ_WEIGHT_HIGH,
                        help='--seq-weight: вес самой бурной; low·high = 1 держит '
                             'геометрическое среднее 1')
    parser.add_argument('--weight-power', type=float, default=1.0,
                        help='вес строки |clip y|^p; 1 — как в метрике, 0 — обычный MSE')
    parser.add_argument('--d-model', type=int, default=64, help='res-*: ширина потока')
    parser.add_argument('--ffn', type=int, default=256, help='res-* и --mlp-res: ширина FFN до GLU')
    parser.add_argument('--mlp-res', type=int, default=0,
                        help='mlp: residual FFN-блоков после тела (0 — нет)')
    parser.add_argument('--event-hidden', type=int, default=64,
                        help='event: ширина LSTM событийной памяти (обновляется только на сменах цен i0)')
    parser.add_argument('--event-in', type=int, default=32,
                        help='event: ширина проекции входа событийной LSTM (строка + сводка отрезка)')
    parser.add_argument('--attn-window', type=int, default=0,
                        help='res-*: внимание по окну последних W шагов после RNN (0 — нет)')
    parser.add_argument('--attn-dim', type=int, default=32, help='res-*: ширина ключей/значений внимания')
    parser.add_argument('--mamba-expand', type=int, default=2, help='mamba: расширение потока E = expand·d')
    parser.add_argument('--mamba-state', type=int, default=16, help='mamba: размер состояния N на канал')
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--scheduler', choices=('onecycle', 'constant', 'step'), default='onecycle',
                        help='step: lr до половины эпох, ×0.1 до 3/4, ×0.02 до конца, без разгона')
    parser.add_argument('--num-embed', default='',
                        help='нелинейный эмбеддинг входа к сырым 112: pleK (кусочно-линейный '
                             'по K квантильным бинам train), reluK, plpK (центрированный ple '
                             '+ проекция K → 4 на колонку, ReLU) или fcN (SiLU(Linear(112 → N))')
    parser.add_argument('--dist', action='store_true',
                        help='распределительная голова: вероятности 63 дискретных значений таргета, '
                             'кросс-энтропия по всем строкам, прогноз Σπ|v|v/Σπ|v| (только gru/lstm/milstm)')
    parser.add_argument('--dist-loss', choices=('ce', 'ordinal', 'tilted'), default='ce',
                        help='--dist: кросс-энтропия по корзинам, порядковый лосс (V − 1 порогов «y > v») или '
                             'tilted — CE с весом строки |y| по ненулевым корзинам: голова учит сразу q ∝ |v|·π '
                             'и декодирует Σq·v (тот же оптимум взвешенного Пирсона, другая мера обучения)')
    parser.add_argument('--dist-regime', action='store_true',
                        help='--dist (res-*): совместная голова H07 — gate режима (ход вверх / вниз / нет) и '
                             'условные распределения сторон; лосс — совместное −log P(r) − Σ log π_rk(y_k), '
                             'прогноз — тот же декодер по маргинали Σ_r P(r)·π_rk')
    parser.add_argument('--replay', type=int, default=0,
                        help='H04: перед каждым чанком заново проиграть столько предыдущих строк (кратно --chunk) из '
                             'сохранённого состояния на начале префикса — состояние на границе от текущих весов; '
                             'лосс только новых строк, шагов оптимизатора столько же')
    parser.add_argument('--replay-grad', action='store_true',
                        help='--replay: градиент и через префикс (длиннее горизонт BPTT); без флага префикс без градиента')
    parser.add_argument('--tail-merge', action='store_true',
                        help='короткий хвост посл. (20 000 = 39·512 + 32) — в предыдущий чанк, а не отдельным '
                             'шагом оптимизатора: иначе каждая его строка весит в чанк/32 = 16 раз больше')
    parser.add_argument('--loss-norm', choices=('chunk', 'global'), default='chunk',
                        help='знаменатель лосса: сумма весов своего чанка (как было) или постоянный — средний '
                             'по train для полного чанка; тогда вес строки не зависит от соседей по чанку')
    parser.add_argument('--dist-mse', type=float, default=0.0,
                        help='--dist: добавить weighted MSE на декодированный прогноз с этим весом')
    parser.add_argument('--heads', type=int, default=1,
                        help='K нелинейных голов ширины --head-hidden, выход — среднее; '
                             'каждая учится на свой MSE (только gru/lstm/milstm)')
    parser.add_argument('--amp', action='store_true',
                        help='смешанная точность fp16 в обучении (autocast + GradScaler); '
                             'отложка и экспорт — fp32')
    parser.add_argument('--side-mlp', type=int, default=0,
                        help='параллельная MLP-ветка по текущему шагу: голова видит '
                             '[h_t, MLP(x̂_t)], ширина N (только gru/lstm/milstm)')
    parser.add_argument('--a7-embed', type=int, default=0,
                        help='a7 как категория: one-hot ближайшего значения train -> Linear(·, N)')
    parser.add_argument('--seq-weight-energy', type=float, default=0.0,
                        help='домножить вес посл. на E^(-α), E — средняя энергия лосса '
                             'посл. mean|clip y|^3 (шаги ≥ 99); α = 1 уравнивает вклад '
                             'последовательностей, 0 — выключено')
    parser.add_argument('--ema', type=float, default=0.0,
                        help='коэффициент EMA весов, 0 — выключено (типично 0.999)')
    parser.add_argument('--swa-start', type=float, default=0.0,
                        help='SWA: равное среднее весов с этой доли шагов оптимизатора до конца '
                             '(0 — выключено, типично 0.75); пишется третьим чекпойнтом model_swa')
    parser.add_argument('--swa-every', type=int, default=50,
                        help='SWA: снимок весов в среднее каждые N шагов оптимизатора')
    parser.add_argument('--chrono-init', type=float, default=0.0,
                        help='макс. таймскейл гейта обновления, 0 — обычная инициализация')
    parser.add_argument('--kernel', type=int, default=4,
                        help='tcn: ядро свёртки; дилатации kernel**i, окно 1 + (k-1)·Σd')
    parser.add_argument('--teacher', default='',
                        help='каталог с teacher.npy (tools/make_teacher.py): дистилляция')
    parser.add_argument('--add-data', default='',
                        help='каталог со вторыми features.npy/targets.npy (valid): '
                             'подклеивается в конец обучающей части, отложка остаётся из --data')
    parser.add_argument('--add-data-weight', type=float, default=1.0,
                        help='--add-data: множитель веса его последовательностей в лоссе '
                             '(valid — другой период, ближе к тесту)')
    parser.add_argument('--add-data-seqs', default='',
                        help='--add-data: файл в src/seqsplits/ с индексами его посл. (int, по возрастанию) — '
                             'в обучение только они; остальные остаются для оценки (фолды valid)')
    parser.add_argument('--add-data-repeat', type=int, default=1,
                        help='--add-data: его посл. в каждой эпохе N раз; перестановка обрезается до прежнего числа '
                             'посл., шагов оптимизатора столько же')
    parser.add_argument('--add-data-mask', default='',
                        help='--add-data с --loss-mask: каталог с mask.npy (настоящий is_scored, порядок посл. '
                             'как у --add-data); его строкам вес floor + (1−floor)·is_scored, основному набору — p')
    parser.add_argument('--stretch-w', type=float, default=0.0,
                        help='>0: вес строки × (1 + pos/W)^-P, pos — строк с последнего изменения цен i0 '
                             '(и в weighted MSE, и в CE, и в --pearson-weight)')
    parser.add_argument('--stretch-pow', type=float, default=1.0, help='--stretch-w: степень P')
    parser.add_argument('--pearson-weight', type=float, default=0.0,
                        help='+ λ·(1 − взвешенный Пирсон) по строкам чанка, вес |y| × множители строки')
    parser.add_argument('--wmse-eps', type=float, default=0.0,
                        help='вес строки в weighted MSE (|y| + eps) × множители: нулевые таргеты тоже учат масштаб')
    parser.add_argument('--loss-mask', default='',
                        help='каталог с mask_p.npy: вес строки |y|·(floor + (1−floor)·p)')
    parser.add_argument('--mask-floor', type=float, default=0.0)
    parser.add_argument('--mask-apply', choices=('wmse', 'ce', 'both'), default='wmse',
                        help='--loss-mask: к какой части лосса вес floor + (1−floor)·p — weighted MSE (как было), '
                             'CE распределительной головы (H14) или к обеим')
    parser.add_argument('--teacher-mix', type=float, default=0.5,
                        help='доля настоящего таргета в цели: α·y + (1−α)·учитель')
    parser.add_argument('--require-gpu', action='store_true',
                        help='падать, если CUDA недоступна (ставит kaggle_train.py)')
    parser.add_argument('--expect-code-hash', default='',
                        help='падать, если пакет не той версии (ставит kaggle_train.py)')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config:
        # Конфиг задаёт умолчания, явные ключи командной строки их перекрывают.
        from src.config import load_config, parser_defaults
        config = load_config(Path(args.config))
        parser.set_defaults(**parser_defaults(parser, config['train']))
        args = parser.parse_args(argv)

    ema_scales = tuple(float(s) for s in args.ema_scales.replace(',', ' ').split())
    if ema_scales and args.standardize:
        raise SystemExit('--standardize и --ema-scales вместе не поддержаны: '
                         'свёртка статистик в веса рассчитана на вход из 112 признаков')

    code_hash = package_hash(Path(__file__).resolve().parent)
    if args.expect_code_hash and args.expect_code_hash != code_hash:
        # Код едет на Kaggle отдельным датасетом, и его легко забыть обновить.
        # Лучше упасть на первой секунде, чем обучить не ту версию и не узнать.
        raise SystemExit(f'пакет src не той версии: ядро ждало '
                         f'{args.expect_code_hash}, на диске {code_hash}')
    print(f'хэш пакета src: {code_hash}', flush=True)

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
    teacher = None
    if args.teacher:
        teacher = np.load(resolve_teacher(Path(args.teacher)), mmap_mode='r')
        if teacher.shape[0] < len(features) or teacher.shape[1] < features.shape[1]:
            raise SystemExit(f'teacher.npy {teacher.shape} не покрывает данные {features.shape}')
        teacher = teacher[:len(features), :features.shape[1]]
    mask_p = None
    if args.loss_mask:
        mask_p = np.load(resolve_file(Path(args.loss_mask), 'mask_p.npy'), mmap_mode='r')
        if mask_p.shape[0] < len(features) or mask_p.shape[1] < features.shape[1]:
            raise SystemExit(f'mask_p.npy {mask_p.shape} не покрывает данные {features.shape}')
        mask_p = mask_p[:len(features), :features.shape[1]]
    holdout = min(args.holdout, max(1, len(features) // 5))
    added_from = None  # индекс в обучающей части, с которого идёт --add-data
    if args.add_data_mask and not (args.add_data and args.loss_mask):
        raise SystemExit('--add-data-mask — только вместе с --add-data и --loss-mask')
    if args.add_data_repeat > 1 and not args.add_data:
        raise SystemExit('--add-data-repeat — только с --add-data')
    if args.add_data:
        if args.teacher or args.steps_per_sequence or (args.loss_mask and not args.add_data_mask):
            raise SystemExit('--add-data с --teacher/--steps-per-sequence не собран; '
                             'с --loss-mask нужна и маска добавленных посл. (--add-data-mask)')
        extra = resolve_data(Path(args.add_data))
        extra_x = np.load(extra / 'features.npy', mmap_mode='r')
        extra_y = np.load(extra / 'targets.npy', mmap_mode='r')
        if extra_x.shape[1:] != features.shape[1:] or extra_x.dtype != features.dtype:
            raise SystemExit(f'--add-data {extra_x.shape} {extra_x.dtype} не совпадает '
                             f'с {features.shape} {features.dtype}')
        if args.add_data_seqs:
            path = Path(__file__).resolve().parent / 'seqsplits' / args.add_data_seqs
            keep = np.load(path)
            if (keep.ndim != 1 or not np.issubdtype(keep.dtype, np.integer) or not len(keep)
                    or np.any(np.diff(keep) <= 0) or keep[0] < 0 or keep[-1] >= len(extra_x)):
                raise SystemExit(f'{path.name}: нужны возрастающие индексы 0…{len(extra_x) - 1}')
            print(f'--add-data-seqs {path.name}: {len(keep)} посл. из {len(extra_x)}', flush=True)
            # Лениво, по одной посл.: копия половины valid — лишние 4 ГБ RAM.
            extra_x = ConcatRows([extra_x[i:i + 1] for i in keep])
            extra_y = ConcatRows([extra_y[i:i + 1] for i in keep])
        if args.add_data_mask:
            # Маска valid — 37 МБ bool: в память целиком, как float16 рядом с p основного набора.
            scored = np.load(resolve_file(Path(args.add_data_mask), 'mask.npy'), mmap_mode='r')
            full = len(np.load(extra / 'features.npy', mmap_mode='r'))
            if scored.shape != (full, features.shape[1]) or scored.dtype != np.bool_:
                raise SystemExit(f'--add-data-mask: mask.npy {scored.shape} {scored.dtype}, '
                                 f'ждали ({full}, {features.shape[1]}) bool')
            scored = np.asarray(scored if not args.add_data_seqs else scored[keep], dtype=np.float16)
            print(f'--add-data-mask: доля скоримых в добавленных посл. {float(scored[:, WARMUP:].mean()):.4f}',
                  flush=True)
            mask_p = ConcatRows([mask_p, scored])
        # Отложка — первые `holdout` посл. основного набора, как без --add-data:
        # её кривая сравнима с прошлыми прогонами.
        added_from = len(features) - holdout  # индекс в обучающей части, с которого идёт --add-data
        features = ConcatRows([features, extra_x])
        targets = ConcatRows([targets, extra_y])
        print(f'--add-data {extra}: +{len(extra_x)} посл. в обучение, всего {len(features)}',
              flush=True)
    train_t = None if teacher is None else teacher[holdout:]
    train_m = None if mask_p is None else mask_p[holdout:]
    if train_m is not None and len(train_m) != len(features) - holdout:
        raise SystemExit(f'маска на {len(train_m) + holdout} посл., данные на {len(features)}')
    if args.mask_apply != 'wmse' and (mask_p is None or not args.dist):
        raise SystemExit('--mask-apply ce/both — только с --loss-mask и --dist')
    if mask_p is not None:
        print(f'вес строк по маске ({args.mask_apply}): ({args.mask_floor} + {1 - args.mask_floor:.2f}·p), '
              f'средний p {float(np.asarray(train_m[:50], dtype=np.float32)[:, WARMUP:].mean()):.4f}',
              flush=True)
    if teacher is not None:
        print(f'дистилляция: цель {args.teacher_mix}·y + {1 - args.teacher_mix:.2f}·учитель, '
              f'веса строк по-прежнему |y|', flush=True)
    train_x, train_y = features[holdout:], targets[holdout:]
    hold_x, hold_y = features[:holdout], targets[:holdout]
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'устройство: {device}, обучение {len(train_x)} послед. x {train_x.shape[1]} шагов, '
          f'отложка {len(hold_x)}', flush=True)

    seq_weight = None
    if args.seq_weight:
        check_a6_index(data)
        started_weights = time.perf_counter()
        # Только по обучающей части: отложка не взвешивается, иначе её кривая
        # перестанет сравниваться с прошлыми прогонами.
        seq_weight, volatility = sequence_weights(train_x, low=args.seq_weight_low,
                                                  high=args.seq_weight_high)
        print(f'перевеска по std a6: std {volatility.min():.4f}…{volatility.max():.4f}, '
              f'вес {seq_weight.min():.2f}…{seq_weight.max():.2f} '
              f'(среднее {seq_weight.mean():.3f}, '
              f'геом. {np.exp(np.log(seq_weight).mean()):.3f}), '
              f'{time.perf_counter() - started_weights:.0f} с', flush=True)

    if args.seq_weight_file:
        path = Path(__file__).resolve().parent / 'seqweights' / args.seq_weight_file
        factor = np.load(path).astype(np.float64)
        if len(factor) != len(features):
            raise SystemExit(f'{path.name}: {len(factor)} весов на {len(features)} посл. данных')
        factor = factor[holdout:]
        base = seq_weight if seq_weight is not None else np.ones(len(train_x))
        seq_weight = base.astype(np.float64) * factor
        print(f'--seq-weight-file {path.name}: множитель {factor.min():.2f}…{factor.max():.2f}, '
              f'итоговый вес {seq_weight.min():.2f}…{seq_weight.max():.2f}', flush=True)
    if args.seq_weight_energy:
        base = seq_weight if seq_weight is not None else np.ones(len(train_x))
        energy = sequence_energy(train_y)
        factor = energy ** -args.seq_weight_energy
        factor /= np.exp(np.log(factor).mean())
        seq_weight = base.astype(np.float64) * factor
        print(f'--seq-weight-energy {args.seq_weight_energy}: энергия посл. '
              f'{energy.min():.4f}…{energy.max():.4f}, множитель {factor.min():.2f}…'
              f'{factor.max():.2f}, итоговый вес {seq_weight.min():.2f}…{seq_weight.max():.2f}',
              flush=True)

    if args.add_data and args.add_data_weight != 1.0:
        # Множитель поверх перевески (или вместо неё): лосс делит на сумму весов,
        # так что меняется только доля --add-data в градиенте, не масштаб шага.
        base = seq_weight if seq_weight is not None else np.ones(len(train_x))
        seq_weight = base.astype(np.float64).copy()
        seq_weight[added_from:] *= args.add_data_weight
        share = seq_weight[added_from:].sum() / seq_weight.sum()
        print(f'--add-data-weight {args.add_data_weight}: доля добавленных посл. в весе '
              f'{share:.3f} (по числу {(len(train_x) - added_from) / len(train_x):.3f})', flush=True)

    extra = ({'state_dim': args.state_dim, 'memory_out': args.memory_out}
             if args.arch.startswith('ssm') else {})
    if args.arch == 'tcn':
        extra = {'kernel': args.kernel}
    if args.arch.startswith('res-'):
        extra = {'d_model': args.d_model, 'ffn': args.ffn}
        if args.attn_window:
            extra.update(attn_window=args.attn_window, attn_dim=args.attn_dim)
        if args.diff_input:
            extra['diff_input'] = True
        if args.cross_dim:
            extra.update(cross_dim=args.cross_dim, cross_product=args.cross_product)
        if args.bin_mode:
            extra['bin_mode'] = args.bin_mode
        if args.clock_mode:
            extra['clock_mode'] = args.clock_mode
        if args.ple_i0:
            extra['ple_k'] = args.ple_i0
        if args.in_mlp:
            extra['in_mlp'] = tuple(int(w) for w in args.in_mlp.replace(',', ' ').split())
    if (args.ple_i0 or args.in_mlp) and not args.arch.startswith('res-'):
        raise SystemExit('--ple-i0/--in-mlp — только у res-*')
    if args.clock_mode and not (args.arch.startswith('res-') and args.diff_input):
        raise SystemExit('--clock-mode — у res-* с --diff-input')
    if args.bin_mode and not (args.arch.startswith('res-') and args.diff_input):
        raise SystemExit('--bin-mode — у res-* с --diff-input')
    if (args.cross_dim or args.cross_product) and not (args.arch.startswith('res-') and args.diff_input
                                                       and args.cross_dim):
        raise SystemExit('--cross-dim/--cross-product — у res-* с --diff-input, --cross-product только с --cross-dim')
    if args.arch == 'mlp' and args.mlp_res:
        extra = {'res_blocks': args.mlp_res, 'ffn': args.ffn}
    if args.arch == 'event':
        extra = {'event_hidden': args.event_hidden, 'event_in': args.event_in}
    if args.arch in ('gdn', 'slstm'):
        extra = {'d_model': args.d_model, 'ffn': args.ffn, 'mem_heads': args.gdn_heads, 'head_dim': args.gdn_head_dim,
                 'diff_input': args.diff_input}
    if args.arch == 'mlplob':
        extra = {'window': args.lob_window, 'd_model': args.d_model, 'time_hidden': args.lob_time_hidden,
                 'feat_hidden': args.ffn}
    if args.diff_input and not (args.arch.startswith('res-') or args.arch in ('gdn', 'slstm')):
        raise SystemExit('--diff-input есть только у res-*')
    vol_scales = tuple(float(s) for s in args.vol_scales.replace(',', ' ').split())
    if vol_scales:
        if args.arch not in ('mlp', 'event') and not (args.arch.startswith('res-') and args.vol_only):
            raise SystemExit('--vol-scales: у mlp и event, у res-* — только с --vol-only')
        extra['vol_scales'] = vol_scales
        if args.vol_only:
            extra['vol_only'] = True
    if args.raw_scale and not (args.arch.startswith('res-') and args.vol_only):
        raise SystemExit('--raw-scale: только у res-* с --vol-only')
    if args.arch == 'mamba':
        extra = {'d_model': args.d_model, 'expand': args.mamba_expand, 'state': args.mamba_state}
    a7_values = None
    if args.a7_embed:
        a7_values = a7_vocabulary(train_x, args.stats_stride)
        extra.update(a7_embed=args.a7_embed, a7_count=len(a7_values))
        print(f'a7 как категория: {len(a7_values)} значений train '
              f'({a7_values.min():.3f}…{a7_values.max():.3f}) -> {args.a7_embed}', flush=True)
    if args.num_embed:
        extra['num_embed'] = args.num_embed
    if args.side_mlp:
        extra['side_mlp'] = args.side_mlp
    if args.heads > 1:
        extra['heads'] = args.heads
        if args.loss != 'wmse':
            raise SystemExit('--heads собран только для --loss wmse')
    dist_values = None
    if args.dist:
        if (args.loss != 'wmse' or args.window or args.aux_horizons or args.aux_features
                or args.gcorr_weight > 0):
            raise SystemExit('--dist собран только для базового лосса без окон, aux и gcorr')
        dist_values = target_vocabulary(train_y)
        extra['dist_bins'] = len(dist_values)
        if args.dist_regime:
            if not args.arch.startswith('res-') or args.dist_loss != 'ce' or args.loss_norm != 'chunk':
                raise SystemExit('--dist-regime собран только для res-* с --dist-loss ce и --loss-norm chunk')
            extra['dist_regime'] = True
        print(f'распределительная голова: {len(dist_values)} значений таргета '
              f'({dist_values.min():.3f}…{dist_values.max():.3f}), '
              f'+ weighted MSE × {args.dist_mse}', flush=True)
    model = build(args.arch, hidden=args.hidden, layers=args.layers,
                  standardize=args.standardize, ema_scales=ema_scales,
                  head_hidden=args.head_hidden, dropout=args.dropout, **extra).to(device)
    dist_mids = None
    if dist_values is not None:
        model.reg_head.set_values(torch.from_numpy(dist_values).to(device))
        values = torch.from_numpy(dist_values).to(device)
        dist_mids = (values[1:] + values[:-1]) / 2   # метка — ближайшее значение словаря
        if args.dist_loss == 'tilted':
            model.reg_head.set_tilted(True)
            # Номер корзины среди ненулевых: tilted-голова нулевую корзину не видит (у y = 0 вес 0).
            nonzero = values != 0
            nonzero_rank = (torch.cumsum(nonzero.long(), 0) - 1).clamp_min(0)
    elif args.dist_loss == 'tilted':
        raise SystemExit('--dist-loss tilted — только с --dist')
    elif args.dist_regime:
        raise SystemExit('--dist-regime — только с --dist')
    if args.ple_i0:
        from src.models.residual import PLE_COLUMNS
        lo, iw, mu = ple_edges(train_x, PLE_COLUMNS, args.ple_i0)
        model.set_ple_stats(torch.from_numpy(lo).to(device), torch.from_numpy(iw).to(device),
                            torch.from_numpy(mu).to(device))
        print(f'PLE i0: {len(PLE_COLUMNS)} колонок × {args.ple_i0} рамп, ступенчатых колонок '
              f'{int((iw.max(1) >= 999).sum())}', flush=True)
    if args.in_mlp:
        print(f'входной MLP {args.in_mlp}: вход сети {model.inp.in_features}', flush=True)
    if args.num_embed:
        lo, inv, rows = embedding_stats(train_x, model.embed_kind, model.embed_stat_rows,
                                        args.stats_stride)
        model.set_embedding_stats(lo=torch.from_numpy(lo).to(device),
                                  inv=torch.from_numpy(inv).to(device))
        print(f'эмбеддинг чисел {args.num_embed}: по {rows} строкам, вход сети '
              f'{model.input_width}', flush=True)
    if a7_values is not None:
        model.set_embedding_stats(a7_values=torch.from_numpy(a7_values).to(device))
    if args.side_mlp:
        shift, scale, rows = embedding_stats(train_x, 'fc', 1, args.stats_stride)
        model.set_side_stats(torch.from_numpy(shift[0]).to(device),
                             torch.from_numpy(scale[0]).to(device))
        print(f'MLP-ветка по текущему шагу: ширина {args.side_mlp}, '
              f'стандартизация по {rows} строкам', flush=True)
    scan_gap = None
    if ema_scales:
        scan_gap = check_ema_scan(model, device)
        print(f'отклонения от EMA на горизонтах {list(ema_scales)}'
              + (f', EMA-волатильность {list(vol_scales)}' if vol_scales else '') + ': вход графа '
              f'{model.input_width}, скан сходится с циклом до {scan_gap:.1e}',
              flush=True)
    if hasattr(model, 'set_input_stats') and (model.ema_scales or hasattr(model, 'stat_input')):
        started_stats = time.perf_counter()
        mean, scale, rows = augmented_statistics(model, train_x, args.stats_stride)
        if args.raw_scale:
            # Одна переменная за раз: сырые 112 — как у базы R, без нормировки (нормировка всего входа при том же
            # lr — это рост шага, 23.09); новые колонки волатильности — в масштабе std своей сырой колонки.
            raw_std = 1 / scale[:N_FEATURES]
            mean[:N_FEATURES], scale[:N_FEATURES] = 0.0, 1.0
            scale[N_FEATURES:] *= np.tile(raw_std, len(vol_scales))
        model.set_input_stats(torch.from_numpy(mean).to(device), torch.from_numpy(scale).to(device))
        print(f'нормировка входа mlp: {rows} строк, std {1 / scale.max():.4f}…'
              f'{1 / scale.min():.4f}, {time.perf_counter() - started_stats:.0f} с', flush=True)
    if args.chrono_init > 0:
        model.chrono_init(args.chrono_init, torch.Generator().manual_seed(args.seed))
        model.to(device)
        print(f'хроно-инициализация: таймскейлы до {args.chrono_init:.0f} шагов', flush=True)
    horizons = tuple(int(h) for h in args.aux_horizons.split(',') if h.strip())
    if horizons:
        # После `build`, а не внутри: веса ствола при том же сиде выбираются
        # из RNG ровно как в контроле, поэтому сравнение остаётся парным.
        model.attach_aux(args.hidden, N_TARGETS * len(horizons))
        model.to(device)
        print(f'вспомогательные горизонты {list(horizons)}, вес {args.aux_weight}, '
              f'{N_TARGETS * len(horizons)} выходов только в обучении', flush=True)
    feature_horizons = tuple(int(h) for h in args.aux_features.split(',') if h.strip())
    delta_scale = None
    if feature_horizons:
        if horizons:
            raise SystemExit('--aux-features и --aux-horizons вместе не поддерживаются')
        delta_scale = future_delta_scales(train_x, feature_horizons, args.stats_stride)
        model.attach_aux(args.hidden, I0_WIDTH * len(feature_horizons))
        model.to(device)
        delta_scale = torch.from_numpy(delta_scale).to(device)
        print(f'предобучающая голова: изменение {I0_WIDTH} признаков i0 через '
              f'{list(feature_horizons)} шагов, вес {args.aux_weight}, '
              f'{I0_WIDTH * len(feature_horizons)} выходов только в обучении', flush=True)
    noise_sigma = None
    if args.input_noise > 0:
        mean, scale, rows = feature_statistics(train_x, args.stats_stride)
        noise_sigma = torch.from_numpy(
            (args.input_noise / scale).astype(np.float32)).to(device)
        print(f'шум на входе: {args.input_noise} std колонки, сигма '
              f'{float(noise_sigma.min()):.4f}…{float(noise_sigma.max()):.4f} '
              f'по {rows} строкам', flush=True)
    level_sigma = None
    if args.level_shift > 0:
        mean, scale, rows = feature_statistics(train_x, args.stats_stride)
        level_sigma = torch.from_numpy(
            (args.level_shift / scale).astype(np.float32)).to(device)
        print(f'сдвиг уровней: {args.level_shift} std колонки на посл., сигма '
              f'{float(level_sigma.min()):.4f}…{float(level_sigma.max()):.4f} '
              f'по {rows} строкам', flush=True)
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
    if args.init_from:
        path = Path(__file__).resolve().parent / 'init' / args.init_from
        load_init(model, path, device, args.dist_loss if dist_values is not None else None)
        print(f'старт с весов {path.name}', flush=True)
    if args.drop_inputs:
        dropped = drop_inputs(model, args.drop_inputs)
        print(f'вход без групп {args.drop_inputs}: {len(dropped)} колонок обнулены в первом слое', flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    if args.wd_matrices_only:
        groups = [{'params': [p for p in model.parameters() if p.ndim >= 2], 'weight_decay': args.weight_decay},
                  {'params': [p for p in model.parameters() if p.ndim < 2], 'weight_decay': 0.0}]
        print(f'weight decay {args.weight_decay} на {sum(p.numel() for p in groups[0]["params"])} весов матриц, '
              f'{sum(p.numel() for p in groups[1]["params"])} без него', flush=True)
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(args.beta1, args.beta2))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay,
                                      betas=(args.beta1, args.beta2))
    batches_per_epoch = max(1, int(np.ceil(len(train_x) / args.batch)))
    # Границы чанков TBPTT — одни на все посл. (длина у всех одна). Без --tail-merge последний чанк —
    # остаток 20 000 − 39·512 = 32 строки со своим шагом оптимизатора и своей нормировкой лосса.
    bounds = list(range(0, train_x.shape[1], args.chunk)) + [train_x.shape[1]]
    if args.tail_merge and len(bounds) > 2 and bounds[-1] - bounds[-2] < args.chunk:
        del bounds[-2]
    chunk_bounds = list(zip(bounds[:-1], bounds[1:]))
    chunks_per_batch = len(chunk_bounds)
    replay_chunks = 0
    if args.replay or args.replay_grad:
        if args.replay <= 0 or args.replay % args.chunk:
            raise SystemExit('--replay — положительное, кратное --chunk; --replay-grad — только с ним')
        if args.window or args.input_noise > 0 or args.level_shift > 0:
            raise SystemExit('--replay не совмещается с --window, --input-noise, --level-shift')
        replay_chunks = args.replay // args.chunk
        print(f'replay: {args.replay} строк перед чанком ({replay_chunks} чанк.), '
              f'{"с градиентом" if args.replay_grad else "без градиента"} через префикс', flush=True)
    loss_norm = None
    if args.loss_norm == 'global':
        # Знаменатель чанка Σw зависит от того, насколько бурный этот кусок у этих 32 посл.: тихие куски
        # получают тот же шаг, что бурные. Постоянный знаменатель — средний Σw полного чанка по train — даёт
        # каждой строке один вес, как в глобальной метрике; средний масштаб шага тот же.
        if (args.loss != 'wmse' or train_m is not None or train_t is not None or args.weight_power != 1.0
                or args.heads > 1 or args.window or horizons or feature_horizons or args.gcorr_weight > 0):
            raise SystemExit('--loss-norm global собран только для wmse/distmse без маски, учителя, aux, '
                             'окон и нескольких голов')
        pick = np.arange(0, len(train_y), max(1, len(train_y) // 512))
        sw = np.ones(len(pick)) if seq_weight is None else np.asarray(seq_weight, dtype=np.float64)[pick]
        absy = np.abs(np.clip(np.asarray(train_y[pick, WARMUP:], dtype=np.float32), -METRIC_CLIP, METRIC_CLIP))
        row_w = (absy.mean(1) * sw[:, None]).mean(0)          # (2,): E[|y|·вес посл.] на строку
        rows = args.batch * args.chunk
        loss_norm = {'wmse': float(row_w.sum()) * rows,        # weighted_mse суммирует оба таргета
                     'ce': [float(sw.mean()) * rows] * 2,
                     'tilted': [float(w) * rows for w in row_w]}
        print(f'--loss-norm global: E[|y|·w] на строку {row_w[0]:.4f} / {row_w[1]:.4f}, средний вес посл. '
              f'{sw.mean():.3f} (по {len(pick)} посл.), чанков на батч {chunks_per_batch}', flush=True)
    if (args.stretch_w > 0 or args.pearson_weight > 0 or args.wmse_eps > 0) and (
            args.window or args.loss != 'wmse' or args.loss_norm != 'chunk'):
        raise SystemExit('--stretch-w/--pearson-weight/--wmse-eps собраны для --loss wmse, --loss-norm chunk, без окон')
    if args.stretch_w > 0:
        print(f'вес глубины полосы: (1 + pos/{args.stretch_w})^-{args.stretch_pow}', flush=True)
    if args.pearson_weight > 0 or args.wmse_eps > 0:
        print(f'лосс: + {args.pearson_weight}·(1 − взвешенный Пирсон чанка), eps веса wMSE {args.wmse_eps}',
              flush=True)
    if args.window:
        if (train_t is not None or train_m is not None or horizons or feature_horizons
                or noise_rng_needed(args) or args.gcorr_weight > 0 or args.ema > 0
                or args.weight_power != 1.0 or args.swa_start > 0):
            raise SystemExit('--window собран только для базового лосса: без учителя, маски, '
                             'aux, шума, gcorr, EMA весов и --weight-power')
        if not 0 <= args.burn_in < args.window <= train_x.shape[1]:
            raise SystemExit('--window: нужно 0 ≤ --burn-in < --window ≤ длины посл.')
        # «Эпоха» — столько же обучаемых строк, сколько в проходе по целым посл.
        batches_per_epoch = max(1, int(np.ceil(
            len(train_x) * train_x.shape[1] / (args.batch * (args.window - args.burn_in)))))
        chunks_per_batch = 1
        print(f'окна: {args.window} шагов, разгон {args.burn_in}, {args.batch} окон в батче, '
              f'{batches_per_epoch} шагов оптимизатора на эпоху', flush=True)
    if args.scheduler == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, pct_start=0.15,
            total_steps=max(1, args.epochs * batches_per_epoch * chunks_per_batch))
    elif args.scheduler == 'step':
        # Ступени по доле пройденного обучения: 1 → 0.1 → 0.02 (для 12 эпох: 1–6, 7–9, 10–12).
        total = max(1, args.epochs * batches_per_epoch * chunks_per_batch)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 1.0 if step < 0.5 * total else (0.1 if step < 0.75 * total else 0.02))
    else:  # постоянный lr: без отжига последняя эпоха не «садится», смотреть и лучшую
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    if args.amp and device.type != 'cuda':
        raise SystemExit('--amp только на GPU')
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    print(f'архитектура: {args.arch}, ширина {args.hidden}, слоёв {args.layers}, '
          f'состояний в графе {len(model.state_names())} '
          f'({", ".join(model.state_names())})', flush=True)
    print(f'параметров: {parameters}', flush=True)

    rng = np.random.default_rng(args.seed if args.data_seed is None else args.data_seed)
    # Отдельный генератор: шум не должен сдвигать выборку из общего потока,
    # иначе прогон с шумом отличается от контроля ещё и порядком батчей.
    noise_rng = (torch.Generator(device=device).manual_seed(args.seed)
                 if args.input_noise > 0 else None)
    level_rng = (torch.Generator(device=device).manual_seed(args.seed + 7919)
                 if args.level_shift > 0 else None)
    history = []
    # Сохраняем и лучшую по отложке эпоху, и последнюю: OneCycle отжигает lr к
    # нулю, поэтому последняя обычно и есть лучшая, но отложка всего из 20
    # последовательностей шумит — выбор между ними делаем не здесь, а прогоном
    # обеих на полном valid.
    best_score, best_epoch, best_state = -float('inf'), 0, None
    ema = ({k: v.detach().clone() for k, v in model.state_dict().items()}
           if args.ema > 0 else None)
    # SWA: равное среднее весов на хвосте обучения. Отложка в 100 посл. шумит, и «лучшая эпоха»
    # у сидов выпадает на разные эпохи (B3-d96: 11 и 10) — среднее хвоста от этого выбора не зависит.
    total_steps = max(1, args.epochs * batches_per_epoch * chunks_per_batch)
    swa_from = int(args.swa_start * total_steps) if args.swa_start > 0 else None
    swa, swa_count, opt_step = None, 0, 0
    started = time.perf_counter()
    gcorr = GlobalCorr(args.gcorr_decay) if args.gcorr_weight > 0 else None
    if gcorr is not None:
        print(f'лосс: wmse + {args.gcorr_weight}·(−глобальная корреляция), '
              f'затухание {args.gcorr_decay}', flush=True)
    for epoch in range(args.epochs):
        order = epoch_order(rng, len(train_x), added_from, args.add_data_repeat)
        running, seen = 0.0, 0
        if args.window:
            running, seen = train_windows(model, optimizer, scheduler, train_x, train_y,
                                          seq_weight, rng, batches_per_epoch, args, device)
            order = order[:0]  # целые посл. в этой эпохе не идут
        for batch_start in range(0, len(order), args.batch):
            index = np.sort(order[batch_start:batch_start + args.batch])
            x = torch.from_numpy(np.array(train_x[index], dtype=np.float32))
            y = torch.from_numpy(np.array(train_y[index], dtype=np.float32))
            t = (None if train_t is None
                 else torch.from_numpy(np.array(train_t[index], dtype=np.float32)))
            m = (None if train_m is None
                 else torch.from_numpy(np.array(train_m[index], dtype=np.float32)))
            stretch = (None if args.stretch_w <= 0
                       else torch.from_numpy(stretch_factor(x.numpy(), args.stretch_w, args.stretch_pow)))
            y_aux = None
            if horizons:
                # Хвост добивается нулями, а не последним значением: вес строки
                # это |y|, поэтому нулевой таргет сам себя выключает из лосса.
                y_aux = torch.cat([torch.cat([y[:, k:], torch.zeros_like(y[:, :k])], 1)
                                   for k in horizons], -1)
            batch_weight = None
            if seq_weight is not None:
                batch_weight = torch.from_numpy(
                    seq_weight[index].astype(np.float32)).to(device).view(-1, 1, 1)
            hiddens = model.zero_state(x.shape[0], device)
            level = None
            if level_rng is not None:  # один сдвиг на посл. — на все её чанки
                level = level_sigma * torch.randn((x.shape[0], 1, x.shape[2]), generator=level_rng,
                                                  device=device, dtype=torch.float32)
            starts = []   # --replay: detached-состояние на начале каждого чанка (от весов своего шага)
            for at, end in chunk_bounds:
                if replay_chunks:
                    j = len(starts) - replay_chunks
                    r0 = chunk_bounds[j][0] if j >= 0 else 0
                    hiddens = starts[j] if j >= 0 else model.zero_state(x.shape[0], device)
                    if r0 < at:
                        prefix = x[:, r0:at].to(device)
                        with torch.set_grad_enabled(args.replay_grad), \
                                torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp):
                            _, *hiddens = model(prefix, *hiddens)
                    starts.append([h.detach() for h in hiddens])
                piece = x[:, at:end].to(device)
                if level is not None:
                    piece = piece + level
                if noise_rng is not None:
                    piece = piece + noise_sigma * torch.randn(
                        piece.shape, generator=noise_rng, device=device, dtype=piece.dtype)
                label = torch.clamp(y[:, at:end].to(device), -METRIC_CLIP, METRIC_CLIP)
                # Вес — от настоящего таргета: метрика взвешивает по нему, а
                # учитель лишь сглаживает цель внутри этих весов.
                weight = label.abs()
                if args.weight_power != 1.0:
                    # |y|^p: p < 1 сдвигает градиент к мелким движениям. Не метрика —
                    # другой взгляд на те же данные, источник разнообразия ансамбля.
                    weight = weight.pow(args.weight_power)
                if args.wmse_eps > 0:
                    weight = weight + args.wmse_eps
                stretch_piece = None if stretch is None else stretch[:, at:end].to(device).unsqueeze(-1)
                if t is not None:
                    label = (args.teacher_mix * label
                             + (1 - args.teacher_mix) * t[:, at:end].to(device))
                mask_factor = (None if m is None else
                               args.mask_floor + (1 - args.mask_floor) * m[:, at:end].to(device).unsqueeze(-1))
                if mask_factor is not None and args.mask_apply != 'ce':
                    weight = weight * mask_factor
                if stretch_piece is not None:
                    weight = weight * stretch_piece
                if at < WARMUP:  # warm-up не скорится — и не учим на нём
                    weight[:, :WARMUP - at] = 0.0
                if batch_weight is not None:
                    weight = weight * batch_weight
                pearson_weight = None
                if args.pearson_weight > 0:
                    # Вес Пирсона — |y|, как в метрике (без eps), с теми же множителями строки.
                    pearson_weight = label.abs()
                    if mask_factor is not None:
                        pearson_weight = pearson_weight * mask_factor
                    if stretch_piece is not None:
                        pearson_weight = pearson_weight * stretch_piece
                    if at < WARMUP:
                        pearson_weight[:, :WARMUP - at] = 0.0
                    if batch_weight is not None:
                        pearson_weight = pearson_weight * batch_weight
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp):
                    prediction, *hiddens = model(piece, *hiddens)
                    if args.loss == 'corr':
                        loss = weighted_corr_loss(prediction, label, weight,
                                                  args.scale_cap, args.scale_penalty)
                    else:
                        loss = weighted_mse(prediction, label, weight,
                                            None if loss_norm is None else loss_norm['wmse'])
                        if args.heads > 1:  # каждая голова — на свой лосс, не на среднее
                            loss = torch.stack([weighted_mse(p, label, weight)
                                                for p in model.reg_head.last_heads]).mean()
                        if dist_mids is not None:
                            # Кросс-энтропия по всем строкам после warm-up, вес — только вес посл.:
                            # строки с y = 0 здесь учат наравне (в weighted MSE их вес ноль).
                            rows = torch.ones_like(label)
                            if at < WARMUP:
                                rows[:, :WARMUP - at] = 0.0
                            if batch_weight is not None:
                                rows = rows * batch_weight
                            if mask_factor is not None and args.mask_apply != 'wmse':
                                rows = rows * mask_factor   # H14: вес отбора и в CE
                            if stretch_piece is not None:
                                rows = rows * stretch_piece
                            if args.dist_loss == 'tilted':
                                rows = rows * label.abs()   # q ∝ |v|·π: вес строки |y|, нули не учат
                            target_idx = torch.bucketize(label.contiguous(), dist_mids)
                            ce = 0.0
                            if args.dist_regime:
                                # Совместное NLL пары: gate по режиму и условная CE каждой стороны в своём
                                # режиме; вес строки — как у CE маргиналей (все строки после warm-up).
                                gate, cond = model.reg_head.last_logits
                                regime = model.reg_head.regime_index(target_idx)
                                w = rows[..., 0].reshape(-1)
                                norm = w.sum().clamp_min(1e-9)
                                ce = (torch.nn.functional.cross_entropy(
                                    gate.reshape(-1, gate.shape[-1]).float(), regime.reshape(-1),
                                    reduction='none') * w).sum() / norm
                                for k in range(len(cond[0])):
                                    picked = torch.stack([cond[r][k] for r in range(len(cond))], -2)
                                    picked = torch.gather(picked, -2, regime[..., None, None].expand(
                                        *regime.shape, 1, picked.shape[-1])).squeeze(-2)
                                    ce = ce + (torch.nn.functional.cross_entropy(
                                        picked.reshape(-1, picked.shape[-1]).float(),
                                        target_idx[..., k].reshape(-1), reduction='none') * w).sum() / norm
                                loss = ce / len(cond[0]) + args.dist_mse * loss
                            else:
                                for j, logit in enumerate(model.reg_head.last_logits):
                                    if args.dist_loss == 'ordinal':
                                        per_row = ordinal_nll(logit.reshape(-1, logit.shape[-1]).float(),
                                                              target_idx[..., j].reshape(-1))
                                    elif args.dist_loss == 'tilted':
                                        per_row = torch.nn.functional.cross_entropy(
                                            logit[..., nonzero].reshape(-1, int(nonzero.sum())).float(),
                                            nonzero_rank[target_idx[..., j]].reshape(-1), reduction='none')
                                    else:
                                        per_row = torch.nn.functional.cross_entropy(
                                            logit.reshape(-1, logit.shape[-1]).float(),
                                            target_idx[..., j].reshape(-1), reduction='none')
                                    norm = (rows[..., j].sum().clamp_min(1e-9) if loss_norm is None
                                            else loss_norm['tilted' if args.dist_loss == 'tilted' else 'ce'][j])
                                    ce = ce + (per_row * rows[..., j].reshape(-1)).sum() / norm
                                loss = ce / len(model.reg_head.last_logits) + args.dist_mse * loss
                    if pearson_weight is not None:
                        loss = loss + args.pearson_weight * weighted_pearson_loss(prediction, label, pearson_weight)
                    if gcorr is not None:
                        loss = loss + args.gcorr_weight * gcorr(prediction, label, weight)
                    if horizons:
                        aux_label = torch.clamp(y_aux[:, at:end].to(device),
                                                -METRIC_CLIP, METRIC_CLIP)
                        aux_weight = aux_label.abs()
                        if at < WARMUP:
                            aux_weight[:, :WARMUP - at] = 0.0
                        if batch_weight is not None:
                            aux_weight = aux_weight * batch_weight
                        loss = loss + args.aux_weight * weighted_mse(
                            model.last_aux, aux_label, aux_weight)
                    if feature_horizons:
                        loss = loss + args.aux_weight * future_delta_loss(
                            model.last_aux, x, at, end - at, feature_horizons,
                            delta_scale, batch_weight, device)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                hiddens = [h.detach() for h in hiddens]
                opt_step += 1
                if swa_from is not None and opt_step >= swa_from and (opt_step - swa_from) % args.swa_every == 0:
                    with torch.no_grad():
                        if swa is None:
                            swa = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            for name, value in model.state_dict().items():
                                if value.dtype.is_floating_point:
                                    swa[name].add_(value - swa[name], alpha=1.0 / (swa_count + 1))
                                else:
                                    swa[name].copy_(value)
                    swa_count += 1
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

    swa_score = None
    if swa is not None:
        model.load_state_dict(swa)
        swa_score, swa_sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        print(f'SWA (с {args.swa_start:.2f} хода, {swa_count} снимков): отложка GWP {swa_score:.4f} '
              f'(t0 {swa_sides[0]:.4f} / t1 {swa_sides[1]:.4f})', flush=True)
        model.load_state_dict(last_state)

    def save(state, stem):
        model.load_state_dict(state)
        torch.save(state, out / f'{stem}.pt')
        model.cpu()
        export_onnx(model, out / f'{stem}.onnx', torch.device('cpu'))
        # Второй граф из тех же весов — только для батчевого скорера. У событийной памяти LSTM внутри входа:
        # снаружи не посчитать, valid идёт шаговым графом в ногу (`score_batch` lockstep).
        if ema_scales and args.arch != 'event':
            export_batch_onnx(model, out / f'{stem}_batch.onnx', torch.device('cpu'))
        if args.arch == 'tcn' or getattr(args, 'attn_window', 0):
            export_tcn_batch_onnx(model, out / f'{stem}_batch.onnx', torch.device('cpu'))
        model.to(device)

    save(last_state, 'model_last')
    # Лучшая по отложке; если она же последняя — второй файл был бы копией.
    save(best_state if best_state is not None and best_epoch != len(history) else last_state,
         'model')
    if ema is not None:
        save(ema, 'model_ema')
    if swa is not None:
        save(swa, 'model_swa')
    model.load_state_dict(last_state)

    (out / 'training_log.json').write_text(json.dumps({
        'args': vars(args), 'arch': args.arch, 'parameters': parameters,
        'code_hash': code_hash, 'device': str(device),
        'train_sequences': len(train_x), 'holdout_sequences': len(hold_x),
        'torch': torch.__version__, 'history': history,
        'best_epoch': best_epoch, 'best_holdout_gwp': best_score,
        'last_holdout_gwp': history[-1]['holdout_gwp'] if history else None,
        'ema_holdout_gwp': ema_score, 'swa_holdout_gwp': swa_score, 'swa_snapshots': swa_count,
        'feature_stats': stats,
        'ema_scales': list(ema_scales), 'vol_scales': list(vol_scales), 'vol_only': bool(args.vol_only),
        'ema_scan_gap': scan_gap,
        'seq_weight': None if seq_weight is None else {
            'feature': A6_NAME, 'index': A6_INDEX,
            'low': args.seq_weight_low, 'high': args.seq_weight_high,
            'mean': float(seq_weight.mean()),
            'geometric_mean': float(np.exp(np.log(seq_weight).mean())),
        },
        'minutes': minutes,
    }, indent=2))
    print(f'лучшая эпоха {best_epoch} (отложка {best_score:.4f}), '
          f'последняя {len(history)} (отложка {history[-1]["holdout_gwp"]:.4f})', flush=True)
    print(f'готово: {out}/model.onnx (лучшая), {out}/model_last.onnx (последняя)', flush=True)


if __name__ == '__main__':
    main()
