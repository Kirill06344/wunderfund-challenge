Результаты прогонов. Не версионируется (`.gitignore`), числа из них — в `docs/results/`.

| где | что |
|---|---|
| `<slug>/` | прогон: `model/` (веса, ONNX, `training_log.json`), `config.yaml`, `train.log` (запуск), `<slug>.log` (лог ядра Kaggle), `valid_best.log` / `valid_last.log` / `validate.out` (полный valid) |
| `candidates/<имя>/` | собранный кандидат: `solution.py` + `model.onnx` (`scripts/04_candidate*.sh`) |
| `submissions/<имя>.zip` | архивы сабмитов; что отправлено и с каким LB — `docs/results/submissions.md` |
| `misc/` | разовое: скореры, логи заливок, логи valid без своей папки |
| `.kaggle/` | служебное: стабы ядер и заливка кода (`tools/kaggle_train.py`) |
