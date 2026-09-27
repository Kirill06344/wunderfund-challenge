# Runbook — полный цикл одной итерации

## Коротко: четыре скрипта

    scripts/01_subset.sh 2000 2                      # собрать + залить
    scripts/02_train.sh wnn-gru-2000 wnn-subset-2000 12 100
    scripts/03_validate.sh wnn-gru-2000              # обе модели на полном valid
    scripts/04_candidate.sh wnn-gru-2000 best        # проверки + архив

Каждый печатает следующую команду. Отправка архива — руками через сайт,
после скоринга число идёт в свою тему [results/](results/README.md), гипотезы — в [plan.md](plan.md).
Ниже — что именно они делают и как то же самое запустить по шагам.

---

Всё запускается из корня репозитория через `.venv/bin/python`, не системный
питон. `<N>` — число последовательностей, `<slug>` — имя прогона.

## 1. Подвыборка (локально, ~1 мин на 2000)

    .venv/bin/python tools/make_subset.py --sequences 2000 --seed 2

Кладёт `data/subset_2000/{features.npy,targets.npy,manifest.json}` и сам
сверяет 5 случайных срезов с parquet. Размер: 4.48 МБ на последовательность.

## 2. Заливка на Kaggle (приватно, ~11 МБ/с)

    .venv/bin/python tools/kaggle_upload.py --dir data/subset_2000

Датасет получит имя `badzhik/wnn-subset-2000`. Скрипт сам проверяет
`isPrivate=true` и отсутствие в публичном поиске; 403 сразу после заливки — это
«ещё создаётся», он повторит. Обновить существующий датасет: `--new-version`.

## 3. Обучение (Kaggle T4, ~1.1 мин на эпоху на 1900 посл.)

Эксперимент — это YAML в `configs/` (формат — `src/config.py`,
раскладка — `configs/README.md`). Новый скрин на подвыборке — копия
`configs/2000b/ctl.yaml` с одним отличием:

    .venv/bin/python tools/kaggle_train.py --config configs/2000b/ple8.yaml --dry-run
    .venv/bin/python tools/kaggle_train.py --config configs/2000b/ple8.yaml

`--dry-run` печатает слаг, датасеты и ключи ядра, ничего не заливая. Перед
заливкой всегда идёт `pytest` по `tests/` (~1 с): красные тесты — ядро не
запускается (`--skip-tests` — только осознанно). Разрешённый конфиг ложится
в `runs/<slug>/config.yaml`.

Сам соберёт ядро, отправит, дождётся и скачает результат в
`runs/<slug>/model/`. Смотреть вживую — https://www.kaggle.com/badzhik/code
(вкладка Logs). Если связь оборвалась, забрать готовое: `--fetch-only`.

**Одновременно Kaggle держит только два батчевых GPU-ядра.** Третий push
отвечает `Maximum batch GPU session count of 2 reached`, после чего
`kaggle kernels status` отдаёт 404 — выглядит как падение ядра, хотя ядро
просто не создалось. Два параллельных прогона идут с полной скоростью
(10.1 и 10.6 мин против 13.5 у одиночного), так что два — рабочий режим.

Старый путь без конфига ещё работает — ключи тренера как есть через `--extra`:

    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-2000-h144 \
        --data-slug wnn-subset-2000 --epochs 12 --holdout 100 \
        --extra '--hidden 144 --chrono-init 1000'

На выходе `model.onnx` (лучшая эпоха по отложке) и `model_last.onnx`
(последняя). Считать надо обе: отложка шумит.

## 4. Оценка на полном valid (~4 мин на модель)

    .venv/bin/python tools/score_batch.py --onnx runs/<slug>/model/model.onnx --quiet

Быстрая прикидка на подвыборке: `--sequences 300` (~35 с), но сравнивать
кандидатов только на одном и том же наборе — подвыборка смещает метрику.

## 5. Кандидат на сабмит

    mkdir -p runs/candidates/<N>
    cp runs/<slug>/model/model.onnx runs/candidates/<N>/model.onnx
    cp submission/solution.py       runs/candidates/<N>/solution.py

Три проверки, все обязательны:

    # батчевый скорер совпадает с построчным (после каждого экспорта ONNX)
    .venv/bin/python tools/check_batch_equiv.py \
        --onnx runs/candidates/<N>/model.onnx \
        --solution runs/candidates/<N>/solution.py --sequences 5

    # латентность — только от сети, под taskset (скрипт сам откажется на батарее)
    taskset -c 0 .venv/bin/python tools/bench_latency.py \
        --solution runs/candidates/<N>/solution.py --sequences 3

    # построчный контракт — финальная проверка перед сабмитом
    .venv/bin/python tools/score_subset.py \
        --solution runs/candidates/<N>/solution.py --sequences 3

Бюджет: **≤32.6 мкс/строку**, не медленнее baseline в том же сеансе замера.

## 6. Сборка архива

    .venv/bin/python tools/make_submission.py \
        --model runs/candidates/<N> --out runs/submissions/<N>.zip --sequences 2

Проверяет контракт, детерминизм и автономность **из распакованной копии**,
а не из репозитория. Дальше архив отправляется руками через сайт соревнования.

## 7. Запись результата

    .venv/bin/python tools/collect_result.py --run runs/<slug> \
        --valid runs/<slug>/valid_best.log --sequences '1900 / 100' \
        --us-per-row 32.23 --write

Вписывает строку в таблицу [results/training.md](results/training.md). Скор с лидерборда и время сервера
добавляются в таблицу сабмитов руками — их неоткуда взять скриптом.
Отдельного скрипта-обёртки тут нет: шаг разовый и всё равно требует
подставить числа глазами.

---

## Что где лежит

| | |
|---|---|
| эксперименты | `configs/<группа>/<имя>.yaml` |
| тесты контракта | `tests/` (`.venv/bin/python -m pytest`) |
| подвыборки | `data/subset_<N>/` (в git не попадают) |
| прогоны обучения | `runs/<slug>/` (модель, конфиг, логи — см. `runs/README.md`) |
| логи valid | `runs/<slug>/valid_*.log` |
| кандидаты | `runs/candidates/<имя>/` |
| архивы сабмитов | `runs/submissions/*.zip` |
| числа по темам | `docs/results/` |
| доки организаторов | `docs/vendor/` |

## Типовые длительности

| шаг | 200 посл. | 2000 посл. | весь train (10 607) |
|---|---:|---:|---:|
| сборка подвыборки | 5 с | 58 с | ~5 мин |
| размер | 885 МБ | 8.9 ГБ | 47.5 ГБ |
| заливка | 1.5 мин | 13.4 мин | ~72 мин |
| обучение, 12 эпох | ~1.5 мин | 13.5 мин | ~75 мин |
| полный valid | 4 мин | 4 мин | 4 мин |
