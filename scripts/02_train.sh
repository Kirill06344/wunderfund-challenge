#!/usr/bin/env bash
# Обучить модель на Kaggle: собрать ядро, отправить, дождаться, скачать.
#
#   scripts/02_train.sh wnn-gru-2000 wnn-subset-2000 12 100
#                       ^slug        ^датасет        ^эпох ^отложка
#
# Пятым аргументом — ключи тренера как есть:
#   scripts/02_train.sh wnn-gru-norm wnn-subset-2000 12 100 "--standardize --ema 0.999"
#
# Передаётся как `--extra=...`, а не `--extra ...`: argparse принимает значение,
# начинающееся с `--`, только через знак равенства, иначе ловит его как ключ
# и падает с «expected one argument» (на `--seq-weight` так и вышло 22.09).
#
# Отложку меньше 100 не ставить: на 20 последовательностях она соврала —
# ставила худшую модель выше лучшей (docs/results/training.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

SLUG="${1:?scripts/02_train.sh <slug> <data-slug> [эпох] [отложка] [ключи] [сид]}"
DATA="${2:?нужен slug датасета, напр. wnn-subset-2000}"
EPOCHS="${3:-12}"
HOLDOUT="${4:-100}"
EXTRA="${5:-}"
# Шестым аргументом — сид. Отдельно от EXTRA: через него сид попадал в ядро
# вторым `--seed`, и в сгенерированном коде читалось `--seed 1 … --seed 2`.
# argparse берёт последний, то есть работало, но на верификации топ-8 такую
# строку пришлось бы объяснять. Теперь сид один.
SEED="${6:-1}"

# Ядро на аккаунте второго участника команды (его квота GPU):
#   RUNNER=uliabzh RUNNER_TOKEN=~/.kaggle/ul_access_token scripts/02_train.sh …
# Код заливает badzhik, данные и код ядро читает из датасетов badzhik,
# расшаренных этому аккаунту.
RUNNER_ARGS=()
# Дополнительный датасет в ядро (учитель для `--teacher`): EXTRA_DATA=wnn-teacher-3
[[ -n "${EXTRA_DATA:-}" ]] && RUNNER_ARGS+=(--extra-data "$EXTRA_DATA")
if [[ -n "${RUNNER:-}" ]]; then
    RUNNER_ARGS+=(--runner-user "$RUNNER" --runner-token "${RUNNER_TOKEN:?нужен RUNNER_TOKEN}")
fi

"$PY" "$ROOT/tools/kaggle_train.py" "${RUNNER_ARGS[@]}" --slug "$SLUG" --data-slug "$DATA" \
    --epochs "$EPOCHS" --batch 32 --holdout "$HOLDOUT" --seed "$SEED" --extra="$EXTRA" \
    --timeout-minutes 720 2>&1 | { mkdir -p "$ROOT/runs/$SLUG"; tee "$ROOT/runs/$SLUG/train.log"; }

echo
echo "смотреть логи вживую: https://www.kaggle.com/${RUNNER:-badzhik}/code"
echo "дальше: scripts/03_validate.sh $SLUG"
