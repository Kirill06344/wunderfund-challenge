#!/usr/bin/env bash
# Посчитать полный valid для всех моделей прогона: лучшей по отложке, последней
# и, если она есть, усреднённой по EMA.
#
#   scripts/03_validate.sh wnn-gru-2000
#
# Обе обязательны: отложка — индикатор, а не критерий, и выбирать между
# чекпойнтами можно только по полному valid.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

SLUG="${1:?scripts/03_validate.sh <slug>}"
MODEL="$ROOT/runs/$SLUG/model"
BEST_LOG="$ROOT/runs/valid_$SLUG.log"
LAST_LOG="$ROOT/runs/valid_${SLUG}_last.log"
EMA_LOG="$ROOT/runs/valid_${SLUG}_ema.log"
[ -f "$MODEL/model.onnx" ] || { echo "нет $MODEL/model.onnx" >&2; exit 1; }

echo "считаю model.onnx (лучшая по отложке) → $(basename "$BEST_LOG")"
"$PY" "$ROOT/tools/score_batch.py" --onnx "$MODEL/model.onnx" --quiet > "$BEST_LOG"

if [ -f "$MODEL/model_last.onnx" ]; then
    echo "считаю model_last.onnx (последняя эпоха) → $(basename "$LAST_LOG")"
    "$PY" "$ROOT/tools/score_batch.py" --onnx "$MODEL/model_last.onnx" --quiet > "$LAST_LOG"
fi

if [ -f "$MODEL/model_ema.onnx" ]; then
    echo "считаю model_ema.onnx (EMA весов) → $(basename "$EMA_LOG")"
    "$PY" "$ROOT/tools/score_batch.py" --onnx "$MODEL/model_ema.onnx" --quiet > "$EMA_LOG"
fi

show() {  # $1 — подпись, $2 — лог скорера
    [ -f "$2" ] || return 0
    # LC_ALL=C обязателен: под русской локалью awk читает «0.667» как 0
    LC_ALL=C awk -v name="$1" '
        /^t0:/ {t0=$2} /^t1:/ {t1=$2} /^weighted_pearson:/ {gwp=$2}
        END {printf "%-11s %9.5f %9.4f %9.4f\n", name, gwp, t0, t1}' "$2"
}

echo
printf '%-11s %9s %9s %9s\n' 'model' 'GWP' 't0' 't1'
show 'best'  "$BEST_LOG"      # лучшая по отложке
show 'last'  "$LAST_LOG"      # последняя эпоха
show 'ema'   "$EMA_LOG"       # экспоненциальное среднее весов
echo
echo "дальше: scripts/04_candidate.sh $SLUG [best|last|ema]"
