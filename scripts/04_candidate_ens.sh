#!/usr/bin/env bash
# Ансамблевый кандидат: участники склеиваются в ОДИН ONNX-граф с усреднением внутри
# (tools/fuse_ensemble.py), в архиве — одномодельный submission/solution.py.
#
#   scripts/04_candidate_ens.sh <имя> <slug>[:stem] <slug>[:stem] [...]
#       stem — model_last (по умолчанию), model или model_ema
#   FORCE=1 scripts/04_candidate_ens.sh …   — по такту только предупредить
#
# Один граф вместо нескольких `session.run` на строку: пара через два вызова
# (solution_ens.py) стоила 61.83 мкс, склеенная — 55 (docs/results/ensembles.md).
# Усреднение сырых выходов 1/N: масштабы наших моделей совпадают (наклон y~p
# 0.95…1.0), откалиброванное среднее отличается ≤ 0.00003 (28.09).
#
# Сверка: построчный путь склеенного графа через solution.py против среднего
# батчевых прогонов участников (для моделей с EMA-входом — их *_batch.onnx).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

NAME="${1:?scripts/04_candidate_ens.sh <имя> <slug>[:stem] <slug>[:stem] ...}"
shift
[ "$#" -ge 2 ] || { echo "нужно минимум два участника" >&2; exit 1; }

CAND="$ROOT/runs/candidates/$NAME"
ZIP="$ROOT/runs/submissions/$NAME.zip"
rm -rf "$CAND" "$ZIP"
mkdir -p "$CAND" "$(dirname "$ZIP")"

STEP=()
BATCH=()
TOTAL=0
for SPEC in "$@"; do
    SLUG="${SPEC%%:*}"
    STEM="model_last"
    [[ "$SPEC" == *:* ]] && STEM="${SPEC#*:}"
    MODEL="$ROOT/runs/$SLUG/model/$STEM.onnx"
    [ -f "$MODEL" ] || { echo "нет $MODEL" >&2; exit 1; }
    GRAPH="$ROOT/runs/$SLUG/model/${STEM}_batch.onnx"
    [ -f "$GRAPH" ] || GRAPH="$MODEL"
    STEP+=("$MODEL")
    BATCH+=(--onnx "$GRAPH")
    SIZE=$(stat -c%s "$MODEL")
    TOTAL=$((TOTAL + SIZE))
    echo "участник: $SLUG ($STEM) — $((SIZE / 1024)) КБ"
done

"$PY" "$ROOT/tools/fuse_ensemble.py" --out "$CAND/model.onnx" "${STEP[@]}"
cp "$ROOT/submission/solution.py" "$CAND/solution.py"
# По весу не отказываем: стены на 1 МБ в данных нет (обоснование — 04_candidate.sh).
echo "сумма участников $((TOTAL / 1024)) КБ, склеенный граф $(( $(stat -c%s "$CAND/model.onnx") / 1024 )) КБ"

# Пороги те же, что в 04_candidate.sh. Калибровка склеенных графов: пара 55.3 мкс
# прошла за 42:27 (0.77 мин/мкс), тройка RNN ~×1.2 к паре — за 56:32.
LIMIT_US=57
WARN_US=48

echo
echo "=== 1/4 склеенный граф построчно против среднего батчевых прогонов ==="
"$PY" "$ROOT/tools/check_ensemble_equiv.py" --solution "$CAND/solution.py" \
    "${BATCH[@]}" --sequences 5 | tail -7

echo
echo "=== 2/4 латентность: baseline и кандидат в одном сеансе ==="
taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$ROOT/baseline/solution.py" --sequences 3 | grep -E 'CPU:|baseline'
BENCH=$(taskset -c 0 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$CAND/solution.py" --sequences 3 | awk -v n="$NAME" '$1 == n')
[ -n "$BENCH" ] || { echo "не нашёл строку замера кандидата" >&2; exit 1; }
echo "$BENCH"
US=$(echo "$BENCH" | LC_ALL=C awk '{for (i = 1; i <= NF; i++) if ($i ~ /^[0-9.]+$/) { print $i; exit }}')
VERDICT=$(LC_ALL=C awk -v us="$US" -v lim="$LIMIT_US" -v warn="$WARN_US" \
    'BEGIN { printf "%s %.1f…%.1f", (us + 0 > lim ? "ОТКАЗ" : (us + 0 > warn ? "ПРЕДУПРЕЖДЕНИЕ" : "OK")), us * 0.77, us * 0.94 }')
echo "проекция на сервер: ${VERDICT#* } мин из 60 (0.77…0.94 мин на мкс/строку) — ${VERDICT%% *}"
case "$VERDICT" in
    ОТКАЗ*)
        if [ "${FORCE:-0}" = 1 ]; then
            echo "! $US мкс/строку выше $LIMIT_US — FORCE=1, продолжаю" >&2
        else
            echo "ОТКАЗ: $US мкс/строку выше $LIMIT_US (FORCE=1 — продолжить)" >&2; exit 1
        fi ;;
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
