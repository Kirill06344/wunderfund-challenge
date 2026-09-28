#!/usr/bin/env bash
# Ансамблевый кандидат: участники склеиваются в ОДИН ONNX-граф с усреднением внутри
# (tools/fuse_ensemble.py), в архиве — одномодельный submission/solution.py.
#
#   scripts/04_candidate_ens.sh <имя> <slug>[:stem] <slug>[:stem] [...]
#       stem — model_last (по умолчанию), model или model_ema
#   FORCE=1 scripts/04_candidate_ens.sh …   — по такту только предупредить
#   QUANT=int8 scripts/04_candidate_ens.sh … — квантовать склеенный граф (quantize_dynamic)
#   WEIGHTS=0.5,0.33,0.17 scripts/04_candidate_ens.sh … — веса участников вместо 1/N (сумма 1)
#
# Один граф вместо нескольких `session.run` на строку: пара через два вызова
# (solution_ens.py) стоила 61.83 мкс, склеенная — 55 (docs/results/ensembles.md).
# Усреднение сырых выходов 1/N: масштабы наших моделей совпадают (наклон y~p
# 0.95…1.0), откалиброванное среднее отличается ≤ 0.00003 (28.09).
#
# Сверка: построчный путь склеенного графа через solution.py против среднего
# батчевых прогонов участников (для моделей с EMA-входом — их *_batch.onnx).
# С QUANT=int8 сверка проводки идёт по fp32-графу, затем граф квантуется, и
# расхождение int8 с fp32 печатается отдельно: побитового совпадения у int8 нет,
# а его качество честно меряется только построчно (масштаб активаций динамический).
# Штраф склейки — кэш: веса >1 МБ не лезут в L2, int8 это снимает (results/ensembles.md).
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

WEIGHT_ARGS=()
[ -n "${WEIGHTS:-}" ] && WEIGHT_ARGS=(--weights "$WEIGHTS")
"$PY" "$ROOT/tools/fuse_ensemble.py" --out "$CAND/model.onnx" "${WEIGHT_ARGS[@]}" "${STEP[@]}"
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
    "${BATCH[@]}" "${WEIGHT_ARGS[@]}" --sequences 5 | tail -7

if [ "${QUANT:-}" = int8 ]; then
    echo
    echo "=== int8: квантование склеенного графа ==="
    mv "$CAND/model.onnx" "$CAND/model_fp32.onnx"
    "$PY" - "$CAND" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
cand = Path(sys.argv[1])
quantize_dynamic(str(cand / 'model_fp32.onnx'), str(cand / 'model.onnx'), weight_type=QuantType.QInt8)
# Расхождение на 2000 случайных шагах одной последовательности: оценка, а не сверка.
sess = [ort.InferenceSession(str(cand / f), providers=['CPUExecutionProvider'])
        for f in ('model_fp32.onnx', 'model.onnx')]
names = [i.name for i in sess[0].get_inputs() if i.name != 'features']
outs = ['prediction'] + ['next_' + n for n in names]
states = [[np.zeros(tuple(i.shape), np.float32) for i in s.get_inputs() if i.name != 'features'] for s in sess]
rng = np.random.default_rng(0); gap = 0.0; preds = [[], []]
for t in range(2000):
    x = rng.normal(size=(1, 1, 112)).astype(np.float32)
    for k in range(2):
        o = sess[k].run(outs, {'features': x, **dict(zip(names, states[k]))})
        states[k] = o[1:]; preds[k].append(o[0][0, 0])
a, b = np.array(preds[0]), np.array(preds[1])
print(f'int8 против fp32 на 2000 шагах шума: max|Δ| {np.abs(a - b).max():.4f}, '
      f'corr {np.corrcoef(a[:, 0], b[:, 0])[0, 1]:.5f}; вес {(cand / "model.onnx").stat().st_size // 1024} КБ')
PYEOF
    rm "$CAND/model_fp32.onnx"
fi

echo
echo "=== 2/4 латентность: baseline и кандидат в одном сеансе ==="
taskset -c 3 "$PY" "$ROOT/tools/bench_latency.py" \
    --solution "$ROOT/baseline/solution.py" --sequences 3 | grep -E 'CPU:|baseline'
BENCH=$(taskset -c 3 "$PY" "$ROOT/tools/bench_latency.py" \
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
