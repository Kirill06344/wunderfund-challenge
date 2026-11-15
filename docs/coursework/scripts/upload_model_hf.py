"""Загружает архивы моделей в ЗАКРЫТЫЙ репозиторий Hugging Face (выполняет автор один раз).

Нужен токен HF с правом записи (`hf auth login`) и пакет huggingface_hub:

    python docs/coursework/scripts/upload_model_hf.py \
        --model five=runs/submissions/d128bwmw2-trval-c8.zip \
        --model gru=путь/к/sub_d3_G3W3XFA_....zip

Скрипт отказывается работать с открытым репозиторием и после загрузки проверяет, что без токена
файлы недоступны. Данные соревнования сюда не загружаются.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_model import HF_REPO, MODELS  # noqa: E402

CARD = """---
license: other
---

# Alfa Connectome: модели курсовой работы (закрытый репозиторий)

Курсовая работа «Прогнозирование краткосрочного движения цены по данным биржевого стакана в потоковом режиме
при ограничениях на время вычислений», Баженов К. М.

| Файл | Модель | Public LB |
| --- | --- | --- |
| five.zip | основная модель: ансамбль из пяти моделей (residual LSTM и MLP), C-движок, int8 | 0.6614 |
| g3w3xfa.zip | ансамбль из шести GRU, полученный вместе с напарником по команде | 0.6639 |

Не публиковать до окончания соревнования. Данных соревнования в репозитории нет.
"""


def anonymous_status(repo: str, filename: str) -> int:
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=HF_REPO)
    ap.add_argument("--model", action="append", required=True, help="имя=путь к архиву, например five=...zip")
    args = ap.parse_args()

    uploads = []
    for item in args.model:
        name, path = item.split("=", 1)
        spec = MODELS[name]
        blob = Path(path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != spec["sha256"]:
            sys.exit(f"{name}: SHA-256 архива не совпадает с записанным в fetch_model.py")
        uploads.append((spec["file"], blob))

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(args.repo).private:
        sys.exit(f"{args.repo} открытый, загрузка отменена. Сделайте его закрытым в настройках.")
    for filename, blob in uploads:
        api.upload_file(path_or_fileobj=blob, path_in_repo=filename, repo_id=args.repo,
                        commit_message=f"Upload {filename}")
    with tempfile.TemporaryDirectory() as d:
        card = Path(d) / "README.md"
        card.write_text(CARD, encoding="utf-8")
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=args.repo,
                        commit_message="Model card")

    for filename, _ in uploads:
        code = anonymous_status(args.repo, filename)
        if code == 200:
            sys.exit(f"ВНИМАНИЕ: {filename} доступен без токена, сделайте {args.repo} закрытым!")
        print(f"OK: {args.repo}/{filename} загружен, без токена HTTP {code}")


if __name__ == "__main__":
    main()
