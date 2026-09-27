#!/usr/bin/env bash
# Собрать ансамблевого кандидата из нескольких обученных прогонов.
#
#   scripts/04_candidate_ens.sh wnn-gru-2000-h96-seqw wnn-gru-2000-h96-seqw-s2
#                               ^slug'и участников, веса берутся как model.onnx
#
# Имя архива — по первому слагу с суффиксом `-ens`. Внутри архива графы лежат
# как model_0.onnx, model_1.onnx…: решение подхватывает их по маске model*.onnx
# в лексикографическом порядке, поэтому порядок усреднения фиксирован.
#
# Отличия от 04_candidate.sh только в трёх местах: сито по размеру считает
# СУММУ графов (в L2 они лежат вместе), сверка идёт через
# check_ensemble_equiv.py, и solution.py берётся из submission/solution_ens.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

[ "$#" -ge 2 ] || { echo "нужно минимум два слага: scripts/04_candidate_ens.sh <slug> <slug> [...]" >&2; exit 1; }

NAME="$1-ens"
CAND="$ROOT/runs/candidates/$NAME"
ZIP="$ROOT/runs/submissions/$NAME.zip"
rm -rf "$CAND" "$ZIP"
mkdir -p "$CAND" "$(dirname "$ZIP")"

TOTAL=0
ONNX_ARGS=()
IX=0
for SLUG in "$@"; do
    MODEL="$ROOT/runs/$SLUG/model/model.onnx"
    [ -f "$MODEL" ] || { echo "нет $MODEL" >&2; exit 1; }
    SIZE=$(stat -c%s "$MODEL")
    TOTAL=$((TOTAL + SIZE))
    echo "участник $IX: $SLUG — $SIZE байт ($((SIZE / 1024)) КБ)"
    cp "$MODEL" "$CAND/model_$IX.onnx"
    ONNX_ARGS+=(--onnx "$MODEL")
    IX=$((IX + 1))
done

# Потолок объёма весов — тот же 1 МБ L2 (docs/pitfalls.md §8), но считать надо сумму:
# на сервере оба графа живут в одном процессе и делят один кэш. Гипотеза о
# том, КАК делят, этим сабмитом и проверяется — сито оставляем консервативным.
LIMIT_BYTES=$((1024 * 1024))
echo "сумма графов: $TOTAL байт ($((TOTAL / 1024)) КБ)"
if [ "$TOTAL" -ge "$LIMIT_BYTES" ]; then
    echo "ОТКАЗ: $TOTAL байт ≥ 1 МБ — на сервере это удвоение времени (docs/pitfalls.md §8)." >&2
    exit 1
fi

cp "$ROOT/submission/solution_ens.py" "$CAND/solution.py"
echo "кандидат: $CAND ($IX графа)"

echo
echo "=== 1/4 ансамбль построчно против усреднения батчевых прогонов ==="
"$PY" "$ROOT/tools/check_ensemble_equiv.py" --solution "$CAND/solution.py" \
    "${ONNX_ARGS[@]}" --sequences 5 | tail -7

echo
echo "=== 2/4 латентность: baseline и кандидат в одном сеансе ==="
taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$ROOT/baseline/solution.py" --sequences 3 | grep -E 'CPU:|baseline'
taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$CAND/solution.py" --sequences 3 | grep -E "candidate_$NAME"

echo
echo "=== 3/4 построчный контракт ==="
"$PY" "$ROOT/tools/score_subset.py" --solution "$CAND/solution.py" --sequences 3 \
    | grep -E 'sequences|predictions_required'

echo
echo "=== 4/4 сборка и самопроверка архива ==="
"$PY" "$ROOT/tools/make_submission.py" --model "$CAND" --out "$ZIP" --sequences 2

echo
echo "архив: $ZIP — отправлять руками через сайт соревнования"
