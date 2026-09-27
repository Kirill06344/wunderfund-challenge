#!/usr/bin/env bash
# Собрать подвыборку из train и залить её на Kaggle приватным датасетом.
#
#   scripts/01_subset.sh 2000 2      # 2000 последовательностей, сид 2
#
# Сид попадает в manifest.json вместе со списком row group'ов — без этого
# обучение невоспроизводимо, а верификация топ-8 требует воспроизводимости.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

N="${1:?укажи число последовательностей: scripts/01_subset.sh <N> [сид]}"
SEED="${2:-1}"
DIR="$ROOT/data/subset_$N"

if [ -d "$DIR" ]; then
    echo "$DIR уже существует — удали или возьми другое имя" >&2
    exit 1
fi

"$PY" "$ROOT/tools/make_subset.py" --sequences "$N" --seed "$SEED" --out "$DIR"
"$PY" "$ROOT/tools/kaggle_upload.py" --dir "$DIR" | { mkdir -p "$ROOT/runs/misc"; tee "$ROOT/runs/misc/upload_subset_$N.log"; }

echo
echo "готово. датасет: badzhik/wnn-subset-$N"
echo "дальше: scripts/02_train.sh <slug> wnn-subset-$N <эпох>"
