#!/usr/bin/env bash
# Собрать кандидата, прогнать все обязательные проверки и упаковать архив.
#
#   scripts/04_candidate.sh wnn-gru-2000 best
#                           ^slug        ^best (по умолчанию), last или ema
#
# Латентность меряется вместе с baseline в одном сеансе: абсолютные мкс/строку
# зависят от такта процессора, сравнивать можно только отношение (RESULTS.md §3).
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

CAND="$ROOT/runs/candidate_$SLUG"
ZIP="$ROOT/runs/submission_$SLUG.zip"
rm -rf "$CAND" "$ZIP"
mkdir -p "$CAND"
cp "$MODEL" "$CAND/model.onnx"
cp "$ROOT/submission/solution.py" "$CAND/solution.py"
echo "кандидат: $CAND (из $SRC)"

echo
echo "=== 1/4 батчевый скорер против построчного ==="
"$PY" "$ROOT/tools/check_batch_equiv.py" --onnx "$BATCH" \
    --solution "$CAND/solution.py" --sequences 5 | tail -6

echo
echo "=== 2/4 латентность: baseline и кандидат в одном сеансе ==="
taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$ROOT/baseline/solution.py" --sequences 3 | grep -E 'CPU:|baseline'
taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$CAND/solution.py" --sequences 3 | grep -E "candidate_$SLUG"

echo
echo "=== 3/4 построчный контракт ==="
"$PY" "$ROOT/tools/score_subset.py" --solution "$CAND/solution.py" --sequences 3 \
    | grep -E 'sequences|predictions_required'

echo
echo "=== 4/4 сборка и самопроверка архива ==="
"$PY" "$ROOT/tools/make_submission.py" --model "$CAND" --out "$ZIP" --sequences 2

echo
echo "архив: $ZIP — отправлять руками через сайт соревнования"
echo "дальше: записать результат — tools/collect_result.py (см. docs/RUNBOOK.md §7)"
