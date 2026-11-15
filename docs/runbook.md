# Runbook: от конфига до проверенного архива

Запускать из корня репозитория через `.venv/bin/python`. Ниже шаблоны:
`<run>`, `<candidate>`, `<control>` заменить своими именами, checkpoint указывать явно.
Обучение/загрузка на Kaggle и отправка на платформу — отдельные действия, не проверки документации.

## 1. Зафиксировать опыт

Заполнить карточку [протокола](experiment_protocol.md), проверить [реестр](../hypothesis.md)
и [очередь](plan.md), затем создать YAML в `configs/`. Секция `extends` относительна файлу;
`train` содержит аргументы `src.train`. [Конфиги](../configs/README.md).

```bash
.venv/bin/python tools/kaggle_train.py --config configs/2000b/ctl.yaml --dry-run
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest
```

`--dry-run` не отправляет ядро. Сверить dataset, архитектуру, seed, checkpoint policy и кавычки
в строковых YAML-значениях вроде `"off"`. Старые успешные проверки не покрывают новое изменение.

## 2. Подготовить данные, если нужного набора ещё нет

```bash
.venv/bin/python tools/make_subset.py --sequences 2000 --seed 2
.venv/bin/python tools/kaggle_upload.py --dir data/subset_2000
```

Загрузка создаёт **приватный** датасет. Не пересобирать существующий 2000b другим seed под тем же именем.
Для mixed-исследования — [разбиение valid](training.md#какие-наборы-используются):

```bash
.venv/bin/python tools/make_valid_folds.py
```

Фолды влияют на provenance кода и eval; все участники смеси должны исключать оценочную половину.

## 3. Обучить или забрать готовый run

```bash
.venv/bin/python tools/kaggle_train.py --config configs/2000b/ctl.yaml
.venv/bin/python tools/kaggle_train.py --config configs/2000b/ctl.yaml --fetch-only
```

Для другого исполнителя добавить `--runner-user <user> --runner-token <path>`.
Владелец данных/кода — `badzhik`; известные исполнители `ripkob`, `uliabzh`, `freedjsuxgdhdhskal`.
Файл токена передавать аргументом, содержимое не печатать и глобальный token environment не менять.
Перед запуском проверить квоту/активные ядра. `--fetch-only` не является командой переобучения.

На выходе проверить `runs/<run>/config.yaml` и `model/training_log.json`: фактические данные,
аргументы, code hash, число эпох/последовательностей, завершение и наличие нужного `.pt`.
`model` выбран по отложке, `model_last` — последняя эпоха, `model_swa` — усреднение весов.
Они не взаимозаменяемы. [Ловушки Kaggle](pitfalls.md#kaggle-запуск-код-и-аккаунты).

## 4. Выгрузить и сравнить прогнозы

Для train-only моделей, не видевших valid:

```bash
.venv/bin/python tools/dump_preds.py <control>:model_swa <variant>:model_swa
.venv/bin/python tools/half_eval.py <control>__model_swa <variant>__model_swa --boot 4000
```

`--others <run> ...` у `half_eval` добавляет фиксированных напарников с равными весами.
`--odd` относится к старой проверке mask-учителя, а **не** к новым стратифицированным valid-фолдам.
Для новых фолдов отбирать сохранённые sequence IDs явно; не подменять их чётностью.
Большие дампы запускать под лимитом памяти; B3 в ONNX обычно требует `DUMP_BATCH=16`.

## 5. Экспортировать конечный C-кандидат

```bash
.venv/bin/python tools/export_c.py --int8 --out runs/candidates/<candidate> \
    <run-a>:model_swa <run-b>:model_swa
.venv/bin/python tools/dump_preds_c.py runs/candidates/<candidate> --workers 2
```

По умолчанию равные веса; при других указать `--weights` с суммой 1. `--int8-act` вместо `--int8` — целочисленное
умножение (режим 2, [inference](inference.md)), в 1.6–1.8 раза быстрее.
Точные run ID текущей пятёрки — [models.md](models.md).
`dump_preds_c.py` использует `runs/preds/meta.npz`, который создаёт `dump_preds.py`.
Для mixed-финалиста score прежнего valid — только техническая диагностика, не обобщающая способность.
Исследовательские модели без C-поддержки сначала оценивать ONNX, не объявлять готовыми к сабмиту.

## 6. Проверить скорость, контракт и ZIP

```bash
taskset -c 3 .venv/bin/python tools/bench_latency.py \
    --solution runs/candidates/<candidate>/solution.py --sequences 3
.venv/bin/python tools/score_subset.py \
    --solution runs/candidates/<candidate>/solution.py --sequences 3
.venv/bin/python tools/make_submission.py \
    --model runs/candidates/<candidate> --out runs/submissions/<candidate>.zip --sequences 2
```

Скорость — от сети с одним потоком BLAS/OMP. Ориентир C ~83 мкс, серверный запас ≤58 минут;
старый ONNX-порог 32.6 мкс к C не относится. `make_submission` проверяет распакованный архив.
Сабмит отправляется через сайт отдельным действием. Правила — [inference](inference.md).

## 7. Записать результат

Таблицу обучения дополняет `tools/collect_result.py --write` (параметры через `--help`).
Public, время сервера и архив записать в [submissions](results/submissions.md),
эффект — в журнал темы, статус — в [гипотезы](../hypothesis.md).
Если изменился лучший состав — обновить [models.md](models.md), выполненное убрать из [плана](plan.md).

Старые `scripts/01…04*.sh` сохраняются для воспроизведения ONNX-пути; текущий основной путь выше — C/int8.
