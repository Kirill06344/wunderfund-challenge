#!/usr/bin/env bash
# Собрать кандидата, прогнать все обязательные проверки и упаковать архив.
#
#   scripts/04_candidate.sh wnn-gru-2000 best
#                           ^slug        ^best (по умолчанию), last или ema
#
# Латентность меряется вместе с baseline в одном сеансе: абсолютные мкс/строку
# зависят от такта процессора, сравнивать можно только отношение (docs/results/latency.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

SLUG="${1:?scripts/04_candidate.sh <slug> [best|last|ema]}"
WHICH="${2:-best}"
case "$WHICH" in
    best) SRC="model.onnx" ;;
    last) SRC="model_last.onnx" ;;
    ema)  SRC="model_ema.onnx" ;;
    *) echo "второй аргумент: best, last или ema" >&2; exit 1 ;;
esac

MODEL="$ROOT/runs/$SLUG/model/$SRC"
[ -f "$MODEL" ] || { echo "нет $MODEL" >&2; exit 1; }
# Сверять построчный путь есть с чем только через батчевый граф той же модели:
# у модели с отклонениями от EMA это отдельный файл рядом (см. 03_validate.sh).
BATCH="${MODEL%.onnx}_batch.onnx"
[ -f "$BATCH" ] || BATCH="$MODEL"

# Объём весов печатаем, но по нему больше НЕ отказываем. Прежнее правило
# «≥1 МБ → вдвое дольше» выведено из сравнения 26:37 у графа 770 КБ с 48:16
# у графа 1038 КБ — но первый шёл через `session.run`, а второй через
# IOBinding, и 23.09 выяснилось, что дело было в вызове: тот же граф
# `full-seqw` прошёл 40:37 через IOBinding и 25:51 через `session.run`.
# В кластере IOBinding самый тяжёлый граф как раз самый дешёвый на мкс
# (1.65 против 1.95), то есть стены по весу в данных нет (docs/results/latency.md).
SIZE=$(stat -c%s "$MODEL")
echo "вес графа: $SIZE байт ($((SIZE / 1024)) КБ)"

# Сито теперь по такту, а не по весу: сервер стоит 0.83…0.94 минуты на каждую
# локальную мкс/строку (пять сабмитов через `session.run`). По худшему из пяти
# 60 минут лимита — это 64 мкс/строку впритык. Отказ ставим на 57 (запас 11%,
# ~54 мин), предупреждение на 48 (~45 мин): цена ошибки в одну сторону — слот
# сабмита из пяти дневных, в другую — потерянный кандидат, и пара `h96`
# (53.1 мкс, ~50 мин) обязана проходить с предупреждением, а не отказом.
LIMIT_US=57
WARN_US=48

CAND="$ROOT/runs/candidates/$SLUG"
ZIP="$ROOT/runs/submissions/$SLUG.zip"
rm -rf "$CAND" "$ZIP"
mkdir -p "$CAND" "$(dirname "$ZIP")"
cp "$MODEL" "$CAND/model.onnx"
cp "$ROOT/submission/solution.py" "$CAND/solution.py"
echo "кандидат: $CAND (из $SRC)"

echo
echo "=== 1/4 батчевый скорер против построчного ==="
"$PY" "$ROOT/tools/check_batch_equiv.py" --onnx "$BATCH" \
    --solution "$CAND/solution.py" --sequences 5 | tail -6

echo
echo "=== 2/4 латентность: baseline и кандидат в одном сеансе ==="
taskset -c 3 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$ROOT/baseline/solution.py" --sequences 3 | grep -E 'CPU:|baseline'
# Строка замера подписана именем папки кандидата (bench_latency: parent.name) — ищем
# по первому полю целиком: после переезда в runs/candidates/<slug> подстрока
# `candidate_<slug>` не находилась, и под pipefail скрипт молча падал здесь.
BENCH=$(taskset -c 3 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$CAND/solution.py" --sequences 3 | awk -v n="$(basename "$CAND")" '$1 == n')
[ -n "$BENCH" ] || { echo "не нашёл строку замера кандидата" >&2; exit 1; }
echo "$BENCH"
US=$(echo "$BENCH" | LC_ALL=C awk '{for (i = 1; i <= NF; i++) if ($i ~ /^[0-9.]+$/) { print $i; exit }}')
VERDICT=$(LC_ALL=C awk -v us="$US" -v lim="$LIMIT_US" -v warn="$WARN_US" \
    'BEGIN { printf "%s %.1f…%.1f", (us + 0 > lim ? "ОТКАЗ" : (us + 0 > warn ? "ПРЕДУПРЕЖДЕНИЕ" : "OK")), us * 0.77, us * 0.94 }')
echo "проекция на сервер: ${VERDICT#* } мин из 60 (0.77…0.94 мин на мкс/строку) — ${VERDICT%% *}"
case "$VERDICT" in
    ОТКАЗ*) echo "ОТКАЗ: $US мкс/строку выше $LIMIT_US — пара h96 через IOBinding так и ушла в TIMEOUT 69:57." >&2; exit 1 ;;
    ПРЕДУПРЕЖ*) echo "! запас до лимита меньше 20%" >&2 ;;
esac

echo
echo "=== 3/4 построчный контракт ==="
"$PY" "$ROOT/tools/score_subset.py" --solution "$CAND/solution.py" --sequences 3 \
    | grep -E 'sequences|predictions_required'

echo
echo "=== 4/4 сборка и самопроверка архива ==="
"$PY" "$ROOT/tools/make_submission.py" --model "$CAND" --out "$ZIP" --sequences 2

echo
echo "архив: $ZIP — отправлять руками через сайт соревнования"
echo "дальше: записать результат — tools/collect_result.py (см. docs/runbook.md §7)"
