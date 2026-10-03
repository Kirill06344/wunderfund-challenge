# Alfa Connectome — документация команды

Стриминговый прогноз `t0`, `t1` по L11-стакану под Global Weighted Pearson, 1 vCPU и
60 минут на весь тест. Постановка и правила — [CLAUDE.md](../CLAUDE.md), документы
организаторов — [vendor/](vendor/) (корневые `README.md` и `METRIC.md` тоже вендорские).

## Статус

Вехи и лучший сабмит — [CLAUDE.md](../CLAUDE.md), раздел «Статус»; что сейчас и сколько до топ-8 — [plan.md](plan.md),
«Сейчас»; все сабмиты — [results/submissions.md](results/submissions.md). Дедлайн сабмитов 15.11.2026, 5 в день;
финал — только private LB.

## Куда смотреть

| вопрос | документ |
|---|---|
| что делаем сейчас и дальше | [plan.md](plan.md) |
| оценка архитектуры, гипотезы и выбор 2000b/full/LB | [hypothesis.md](../hypothesis.md) |
| пересмотр очереди после H07: H19, H09, H14 | [research-2026-10-04.md](research-2026-10-04.md) |
| статистический протокол эксперимента | [experiment_protocol.md](experiment_protocol.md) |
| как запустить эксперимент, провалидировать, собрать сабмит | [runbook.md](runbook.md) |
| что уже измерено (по темам) | [results/](results/README.md) |
| почему что-то закрыто | [results/closed.md](results/closed.md) |
| грабли платформы, Kaggle, сервера | [pitfalls.md](pitfalls.md) |
| как менялось направление | [archive/plan-2026-09.md](archive/plan-2026-09.md) |

## Код

| где | что |
|---|---|
| [`configs/`](../configs/README.md) | один YAML — один прогон; `base/`, скрины `2000b/`, полный train `full/` |
| `src/` | пакет обучения: `train.py` (CLI, эпоха), `data`, `losses`, `loops`, `export`, `config`, `online`, `models/` |
| `tests/` | pytest-контракт: причинность, перенос состояния, ONNX, метрика, конфиги — гейт перед каждым ядром |
| `tools/` | Kaggle (`kaggle_train`, `kaggle_upload`), экспорт в C (`export_c`), выгрузки прогнозов и сравнения (`dump_preds_c`, `half_eval`), скореры, такт, ZIP |
| `scripts/01…04` | шаги цикла ONNX-пути: подвыборка → обучение → valid → кандидат |
| `submission/` | `solution_c.py` + `cstep.c` — сабмит на C; `solution.py`, `solution_ens.py` — ONNX-путь |

## Правила ведения

- Число — сразу в свою тему `results/`, компактной таблицей, с условиями замера.
- Гипотеза в работе — в [plan.md](plan.md); закрытая — в [results/closed.md](results/closed.md).
- В документах не пишем, откуда взята гипотеза, — только что проверяли и что вышло.
- Данные соревнования, веса и `runs/` в git не попадают никогда.
