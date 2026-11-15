# Каталог инструментов

Все команды запускать из корня через `.venv/bin/python tools/<name>.py`.
Основной цикл — [runbook](../docs/runbook.md), контракт — [inference](../docs/inference.md).
CLI-инструменты не импортируются из тренировочного кода: общая загрузка моделей находится
в [src/checkpoints.py](../src/checkpoints.py).

## Рабочий цикл

| задача | инструменты |
|---|---|
| подготовить данные / фолды | `make_subset.py`, `make_valid_folds.py` |
| приватная загрузка и обучение | `kaggle_upload.py`, `kaggle_train.py`, `kaggle_live_log.py` (живой лог ядра) |
| восстановить и экспортировать веса | `reexport.py` (ONNX), `export_c.py` (C) |
| собрать прогнозы | `dump_preds.py` (ONNX), `dump_preds_c.py` (C) |
| оценить модель | `score_batch.py`, `score_rowwise.py`, `score_subset.py` |
| сравнить и собрать ансамбль | `half_eval.py`, `ensemble_combos.py`, `blend_weights.py` |
| смесь с ансамблем напарника | `team_corr.py` (оба движка на общих посл.), `team_far_blend.py` (их 4c на дальней половине) |
| проверить / упаковать | `bench_latency.py`, `make_submission.py`, `check_batch_equiv.py`, `check_ensemble_equiv.py` |
| сохранить измерение | `collect_result.py` |
| проверить документацию | `check_docs.py` |

`model`, `model_last`, `model_swa` различаются. `export_c.py` без stem берёт `model_last`:
для финалиста указывать `:model_swa` явно. Некоторые скореры при импорте читают аргументы/данные;
использовать их как CLI, не как библиотеку.

## Исследовательские инструменты

| механизм | инструменты |
|---|---|
| лосс / состояния / случайность обучения | `trainer_equiv.py`, `tbptt_bias.py`, `grad_diag.py`, `seed_compare.py` |
| веса и teacher | `class_weights.py`, `domain_weights.py`, `mask_model.py`, `make_teacher.py` |
| головы / остаток / представление | `head_probe.py`, `readout_fit.py`, `h19_probe.py`, `gbdt_member.py` |
| обработка checkpoint / ONNX | `avg_checkpoints.py`, `fuse_ensemble.py`, `quantize_graph.py` |

Зонд не доказывает отсутствие сигнала у всего семейства. Перед применением проверить обучающую
меру, split и ограничения головы. [Известные ограничения диагностик](../docs/engineering.md#ограничения-старых-диагностик).

## Воспроизведение исторических измерений

`review_audit.py`, `review_followup_audit.py`, `hypothesis_audit.py` используют фиксированные старые
mapping checkpoint/прогнозов. Они нужны для проверки уже записанных чисел, не для автоматической
оценки текущего ансамбля. [Каталог артефактов](../docs/results/validation.md#воспроизведение).

Имена скриптов сохранены для существующих команд/очередей. Удаление повествовательных ревью
не означает удаления кода, который воспроизводит измерения.
