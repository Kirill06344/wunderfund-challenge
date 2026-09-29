#!/usr/bin/env bash
# Посчитать полный valid для всех моделей прогона: лучшей по отложке, последней
# и, если она есть, усреднённой по EMA.
#
#   scripts/03_validate.sh wnn-gru-2000
#   SCORE_BATCH=1 scripts/03_validate.sh …   — посл. за вызов (окно внимания 128 при 8 не влезает в 6 ГБ)
#
# Обе обязательны: отложка — индикатор, а не критерий, и выбирать между
# чекпойнтами можно только по полному valid.
#
# Кроме метрики соревнования (GWP по скоримым строкам) печатаются GWP по всем
# required-строкам и по required вне маски: маска теста скрыта, и рост первого
# при падении последнего означает специализацию под видимую маску valid.
# Ориентир у `wnn-gru-full` — 0.671 против 0.469 (docs/results/data.md).
#
# Если рядом лежит `<stem>_batch.onnx` (модель с отклонениями от EMA на входе),
# скорер берёт его: батчевый прогон не умеет пошаговых состояний сверх GRU,
# и расширенный вход ему считают заранее. Веса там те же самые.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

SLUG="${1:?scripts/03_validate.sh <slug>}"
MODEL="$ROOT/runs/$SLUG/model"
BEST_LOG="$ROOT/runs/$SLUG/valid_best.log"
LAST_LOG="$ROOT/runs/$SLUG/valid_last.log"
EMA_LOG="$ROOT/runs/$SLUG/valid_ema.log"
[ -f "$MODEL/model.onnx" ] || { echo "нет $MODEL/model.onnx" >&2; exit 1; }

graph() {  # $1 — stem: печатает граф для батчевого скорера
    [ -f "$MODEL/$1_batch.onnx" ] && echo "$MODEL/$1_batch.onnx" || echo "$MODEL/$1.onnx"
}

score() {  # $1 — stem, $2 — подпись, $3 — лог
    [ -f "$MODEL/$1.onnx" ] || return 0
    echo "считаю $(basename "$(graph "$1")") ($2) → $(basename "$3")"
    "$PY" "$ROOT/tools/score_batch.py" --onnx "$(graph "$1")" --batch "${SCORE_BATCH:-8}" --quiet > "$3"
}

score model      'лучшая по отложке' "$BEST_LOG"
score model_last 'последняя эпоха'   "$LAST_LOG"
score model_ema  'EMA весов'         "$EMA_LOG"

show() {  # $1 — подпись, $2 — лог скорера
    [ -f "$2" ] || return 0
    # LC_ALL=C обязателен: под русской локалью awk читает «0.667» как 0
    LC_ALL=C awk -v name="$1" '
        /^t0:/ {t0=$2} /^t1:/ {t1=$2} /^weighted_pearson:/ {gwp=$2}
        /^required_weighted_pearson:/ {req=$2} /^unscored_weighted_pearson:/ {unsc=$2}
        END {printf "%-11s %9.5f %9.4f %9.4f %9.4f %9.4f\n", name, gwp, t0, t1, req, unsc}' "$2"
}

echo
printf '%-11s %9s %9s %9s %9s %9s\n' 'model' 'GWP' 't0' 't1' 'required' 'unscored'
show 'best'  "$BEST_LOG"      # лучшая по отложке
show 'last'  "$LAST_LOG"      # последняя эпоха
show 'ema'   "$EMA_LOG"       # экспоненциальное среднее весов
echo
echo "дальше: scripts/04_candidate.sh $SLUG [best|last|ema]"
