# Устройство кода и сопровождение

## Путь от данных до прогноза

```text
parquet → tools/make_subset.py → mmap-массивы + manifest
configs/*.yaml → src/config.py → tools/kaggle_train.py → src/train.py
src/data.py + src/losses.py + src/loops.py + src/models/*
    → training_log.json + model{,_last,_swa}.pt
src/checkpoints.py → tools/export_c.py → src/cexport.py
    → cstep.npz + submission/cstep.c + solution_c.py
    → tools/make_submission.py → ZIP → сервер
```

| часть | ответственность |
|---|---|
| `src/train.py` | CLI, подготовка train/holdout, цикл обучения и сохранение артефактов |
| `src/data.py` | mmap, последовательности, объединение наборов, статистики train |
| `src/models/` | реестр и архитектуры, состояния, головы; контракт в `base.py` |
| `src/losses.py`, `src/loops.py` | обучающая цель, TBPTT, вычисление отложки |
| `src/checkpoints.py` | единое восстановление модели по логу и state dict |
| `src/export.py`, `src/cexport.py` | ONNX и поддержанные операции C |
| `src/config.py`, `src/codehash.py` | наследование YAML и идентичность отправляемого пакета |
| `tools/` | CLI подготовки, обучения, оценки, сборки и исследования; [каталог](../tools/README.md) |
| `submission/` | автономные предикторы для сервера |
| `tests/` | причинность, состояния, loss, экспорт, C, данные, конфиги и Kaggle-status |

Модель может быть зарегистрирована для обучения, но ещё не поддерживаться C-экспортом.
При новой архитектуре проверить train kwargs, восстановление checkpoint, экспорт и stream-state.
Закрытый эксперимент остаётся кодом, если нужен для чтения старых весов или воспроизведения результата.

## Что хранить в git

Код, тесты, YAML, документацию и агрегированные результаты. Не хранить рыночные данные,
checkpoint, прогнозы, маски, списки приватных последовательностей, ZIP и токены.
См. [.gitignore](../.gitignore), [data/](../data/README.md), [runs/](../runs/README.md).

Первичные файлы организаторов (`README.md`, `METRIC.md`, `utils.py`, `baseline/`, `docs/vendor/`)
сохраняются отдельно от наших выводов. Вход в нашу документацию — [docs/README.md](README.md).

## Правила изменений

- Использовать `.venv/bin/python` (3.11), сохранять runtime-пины `requirements.txt`.
- Перед изменением посмотреть `git status`: новые модели и конфиги могут быть незакоммичены.
- Изменение `src` меняет package hash. Уже работающие Kaggle-ядра не переводить молча на новый пакет.
- Не удалять конфиг из-за отрицательного результата: он может быть родителем `extends` или описывать checkpoint.
- Не переименовывать run ID/архивы: они связывают журналы, модели и результаты public.
- Большие задачи (>5 ГБ) запускать с `MemoryMax=7G`, `MemorySwapMax=0`; не загружать весь train в RAM.

## Проверка изменений

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest
.venv/bin/python tools/check_docs.py
git diff --check
```

Тесты не запускают обучение на Kaggle. Для изменения тренера, влияющего на контрольный рецепт,
дополнительно нужен `tools/trainer_equiv.py`; при одном рефакторинге загрузки — round-trip checkpoint
и совпадение экспорта существующего кандидата. Команды реальных прогонов — [runbook](runbook.md).

## Ограничения старых диагностик

`review_audit.py`, `review_followup_audit.py`, `hypothesis_audit.py` воспроизводят фиксированные
исторические составы. Их mapping не равен текущему финалисту. Они сохранены как воспроизводимый
код измерений; старые повествовательные ревью объединены с тематическими страницами.

`readout_fit.py` использовал смесь всех scored и каждой десятой unscored без поправки отбора:
это другая мера, чем все required. Frozen-опыт не закрывает end-to-end readout.
`head_probe.py`/`readout_fit.py` рассчитаны на обычную π-голову: tilted требует отдельной проверки
декодирования. Кэш такого зонда не гарантирует совпадения checkpoint, если файл весов заменён.
`seed_compare.py` показывает и среднее single-score, и score смеси первых двух дампов;
его bootstrap относится к смеси. [Проверенные числа и артефакты](results/validation.md).
