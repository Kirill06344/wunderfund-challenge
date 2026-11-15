"""Скачивает модель из закрытого репозитория Hugging Face, проверяет SHA-256 и распаковывает.

Две модели:
    five — основная модель курсовой, ансамбль из пяти моделей (residual LSTM и MLP);
    gru  — ансамбль GRU, полученный позже вместе с напарником по команде (вне рамок курсовой).

    export HF_TOKEN=hf_...         # токен для чтения, не записывать в файлы проекта
    .venv/bin/python docs/coursework/scripts/fetch_model.py five
    .venv/bin/python docs/coursework/scripts/fetch_model.py gru

Модель распаковывается в models/<имя>. Если HF_TOKEN не задан, используется токен из `hf auth login`.
Локальный архив вместо загрузки: --zip путь/к/архиву.zip.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HF_REPO = "stewie67/alfa-connectome-coursework"
MODELS = {
    "five": {"file": "five.zip",
             "sha256": "d07b863316d42c5bafcdb3cbedbedca51d82fecf85c67ca7a42cf5cf4aeb8cc9",
             "files": {"solution.py", "cstep.c", "cstep.npz", "members.json"}},
    "gru": {"file": "g3w3xfa.zip",
            "sha256": "f6d63d1f5d2765029e646a81f8da42ab4be9971642cb6f43fd395acd8db44d8d",
            "files": {"solution.py", "engine.c", "model.bin", "model.json", "selftest.npz", "wnnref.py"}},
}
HINTS = {401: "токен недействителен или не задан", 403: "у токена нет доступа к репозиторию",
         404: "нет доступа к закрытому репозиторию или неверное имя файла"}


def hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    path = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    return path.read_text().strip() if path.is_file() else None


def download(repo: str, filename: str) -> bytes:
    token = hf_token()
    if not token:
        sys.exit("Не задан HF_TOKEN: выполните export HF_TOKEN=<токен, полученный от автора>")
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{filename}",
                                 headers={"Authorization": f"Bearer {token}", "User-Agent": "coursework-fetch-model"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"Ошибка загрузки: HTTP {e.code}, {HINTS.get(e.code, e.reason)}")
    except urllib.error.URLError as e:
        sys.exit(f"Нет соединения с huggingface.co: {e.reason}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="five", choices=sorted(MODELS))
    ap.add_argument("--out", type=Path, help="папка для распаковки (по умолчанию models/<имя>)")
    ap.add_argument("--repo", default=HF_REPO)
    ap.add_argument("--zip", type=Path, help="локальный архив вместо загрузки")
    args = ap.parse_args()
    spec = MODELS[args.model]
    out = args.out or Path("models") / args.model

    blob = args.zip.read_bytes() if args.zip else download(args.repo, spec["file"])
    digest = hashlib.sha256(blob).hexdigest()
    if digest != spec["sha256"]:
        sys.exit(f"SHA-256 не совпадает: {digest} (ожидался {spec['sha256']})")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        missing = spec["files"] - set(z.namelist())
        if missing:
            sys.exit(f"В архиве нет файлов: {sorted(missing)}")
        out.mkdir(parents=True, exist_ok=True)
        z.extractall(out)
    print(f"OK: {args.model}, {len(blob) / 1e6:.2f} МБ, sha256 {digest[:12]}..., распаковано в {out}")


if __name__ == "__main__":
    main()
