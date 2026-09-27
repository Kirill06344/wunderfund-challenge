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

Эксперимент — это YAML в `configs/` (формат — `training/config.py`,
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

    mkdir -p runs/candidate_<N>
    cp runs/<slug>/model/model.onnx runs/candidate_<N>/model.onnx
    cp submission/solution.py       runs/candidate_<N>/solution.py

Три проверки, все обязательны:

    # батчевый скорер совпадает с построчным (после каждого экспорта ONNX)
    .venv/bin/python tools/check_batch_equiv.py \
        --onnx runs/candidate_<N>/model.onnx \
        --solution runs/candidate_<N>/solution.py --sequences 5

    # латентность — только от сети, под taskset (скрипт сам откажется на батарее)
    taskset -c 0 .venv/bin/python tools/bench_latency.py \
        --solution runs/candidate_<N>/solution.py --sequences 3

    # построчный контракт — финальная проверка перед сабмитом
    .venv/bin/python tools/score_subset.py \
        --solution runs/candidate_<N>/solution.py --sequences 3

Бюджет: **≤32.6 мкс/строку**, не медленнее baseline в том же сеансе замера.

## 6. Сборка архива

    .venv/bin/python tools/make_submission.py \
        --model runs/candidate_<N> --out runs/submission_<N>.zip --sequences 2

Проверяет контракт, детерминизм и автономность **из распакованной копии**,
а не из репозитория. Дальше архив отправляется руками через сайт соревнования.

## 7. Запись результата

    .venv/bin/python tools/collect_result.py --run runs/<slug> \
        --valid runs/valid_<slug>.log --sequences '1900 / 100' \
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
| прогоны обучения | `runs/<slug>/model/` |
| логи valid | `runs/valid_*.log` |
| архивы сабмитов | `runs/submission_*.zip` |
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


## 8. Colab как вторая GPU-машина (для подвыборки)

Готовый ноутбук — [`colab_screens.ipynb`](../colab_screens.ipynb) в корне:
загрузить в Colab, включить GPU и прогнать ячейки сверху вниз. Ниже — то же
самое словами, на случай если ноутбук устареет.

Квота Kaggle — 30 GPU-ч в неделю со сбросом в субботу, и она единственная,
где лежат данные полного train (49 ГБ). Colab берёт на себя подвыборку,
чтобы квота Kaggle уходила только на полные прогоны.

**Почему полный train на Colab не идёт.** `kaggle datasets download` сначала
кладёт zip, потом распаковывает: пик 49 + 49 = 98 ГБ при 78 ГБ диска
бесплатного Colab. Подвыборка 2000 — это 9.3 + 9.3 = 18.6 ГБ, влезает
свободно. Заливать с домашней машины ничего не нужно: датасеты уже лежат
приватными на Kaggle, Colab тянет их по API, и трафик квоту не расходует.

⚠️ **Главное правило: контроль и проверяемая рука гоняются на одной
платформе.** Версия torch и модель GPU различаются (на Kaggle 2.10.0+cu128),
а значит веса при том же сиде получаются другие. Числа с Colab **нельзя**
сравнивать с контролями, посчитанными на Kaggle, — контроль надо повторить
там же. Это две дешёвые ячейки, и без них сравнение не читается.

Ячейки (по одной на шаг):

    # 1. железо и версии — пишем в отчёт вместе с результатом
    !nvidia-smi -L
    import torch; print(torch.__version__, torch.cuda.get_device_name(0))

    # 2. доступ к Kaggle: залить свой ~/.kaggle/access_token (или kaggle.json)
    from google.colab import files; files.upload()
    !mkdir -p ~/.kaggle && mv -f access_token kaggle.json ~/.kaggle/ 2>/dev/null; \
     chmod 600 ~/.kaggle/* ; pip -q install kaggle onnx ; kaggle datasets list --mine | head -3
    # onnx обязателен: torch.onnx.export падает без него на последнем шаге прогона

    # 3. данные и код (≈10 ГБ, несколько минут)
    !kaggle datasets download -d badzhik/wnn-subset-2000b -p /content/dl --unzip -q
    !kaggle datasets download -d badzhik/wnn-code -p /content/code --unzip -q
    import zipfile, pathlib
    z = pathlib.Path('/content/code/training.zip')
    if z.exists(): zipfile.ZipFile(z).extractall('/content/code')
    !ls /content/dl /content/code

    # 4. сверка версии кода — должна совпасть с локальной
    import sys; sys.path.insert(0, '/content/code')
    from pathlib import Path
    from training.codehash import package_hash
    print(package_hash(Path('/content/code/training')))

    # 5. прогон (12–15 мин на подвыборке 2000)
    !cd /content/code && python -m training.train --data /content/dl \
        --out /content/out/SLUG --epochs 12 --batch 32 --holdout 100 --lr 0.002 \
        --seed 1 --seq-weight --require-gpu --expect-code-hash ХЭШ

    # 6. забрать результат (модель ~750 КБ)
    !cd /content/out && zip -qr SLUG.zip SLUG
    from google.colab import files; files.download('/content/out/SLUG.zip')

Распаковывать скачанное в `runs/<slug>/model/`, дальше как обычно —
`scripts/03_validate.sh <slug>`.
