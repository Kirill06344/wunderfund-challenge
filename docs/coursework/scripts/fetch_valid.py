"""Скачивает с официального сайта соревнования только valid.parquet и valid_mask.parquet.

Полный архив стартового набора занимает 33,7 ГБ, а для проверки модели нужен только valid (5,3 ГБ).
Скрипт читает zip-архив организаторов HTTP-запросами с заголовком Range: сначала оглавление
в конце архива, затем последовательно нужные файлы, распаковывая их на лету.
Данные берутся только из первоисточника; в репозиторий работы они не входят.

    .venv/bin/python docs/coursework/scripts/fetch_valid.py --out .     # -> ./datasets/valid*.parquet
"""
from __future__ import annotations

import argparse
import io
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

URLS = ([os.environ["WNN_DATA_URL"]] if os.environ.get("WNN_DATA_URL") else []) + [
    "https://files.wundernn.io/wnn_connectome_starterpack.zip",
    "https://files-alternative.wundernn.io/wnn_connectome_starterpack.zip",
    "https://storage.yandexcloud.net/files-alternative.wundernn.io/wnn_connectome_starterpack.zip"]
MEMBERS = ("datasets/valid_mask.parquet", "datasets/valid.parquet")
TAIL = 1 << 20
UA = {"User-Agent": "coursework-fetch-valid"}


def ranged(url: str, start: int, end: int, tries: int = 40):
    """Открытый поток байтов [start, end]; повтор, если сервер проигнорировал Range (ответ не 206)."""
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"}),
                                       timeout=120)
            if r.status == 206:
                return r
            last = f"HTTP {r.status}"
            r.close()
        except (urllib.error.URLError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(30.0, 0.5 * (k + 1)))
    raise RuntimeError(f"запрос диапазона {start}-{end} не удался ({last})")


def get_bytes(url: str, start: int, n: int) -> bytes:
    for _ in range(10):
        with ranged(url, start, start + n - 1) as r:
            data = r.read()
        if len(data) == n:
            return data
    raise RuntimeError(f"не удалось прочитать {n} байт со смещения {start}")


class Tail(io.RawIOBase):
    """Файл известного размера, у которого загружен только хвост (оглавление zip)."""

    def __init__(self, data: bytes, size: int):
        self.d, self.off, self.size, self.pos = data, size - len(data), size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, o, whence=0):
        self.pos = o if whence == 0 else (self.pos + o if whence == 1 else self.size + o)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        a = self.pos - self.off
        if a < 0:
            raise OSError("чтение вне загруженного хвоста")
        chunk = self.d[a:a + len(b)]
        b[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def open_archive():
    for url in URLS:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=30) as h:
                url, size = h.url, int(h.headers["Content-Length"])
            zf = zipfile.ZipFile(io.BufferedReader(Tail(get_bytes(url, size - TAIL, TAIL), size)))
            members = {i.filename.split("/", 1)[-1]: i for i in zf.infolist() if not i.is_dir()}
            print(f"архив {url}: {size / 1e9:.1f} ГБ", flush=True)
            return url, members
        except Exception as e:  # noqa: BLE001 - пробуем следующее зеркало
            print(f"{url}: {type(e).__name__}: {e}", flush=True)
    sys.exit("ни одно зеркало недоступно")


def fetch(url: str, info: zipfile.ZipInfo, dst: Path, request_bytes: int = 1 << 30) -> None:
    if dst.exists() and dst.stat().st_size == info.file_size:
        print(f"  {dst} уже есть", flush=True)
        return
    h = get_bytes(url, info.header_offset, 30)
    assert struct.unpack("<I", h[:4])[0] == 0x04034B50, "неверный локальный заголовок zip"
    n_name, n_extra = struct.unpack("<HH", h[26:30])
    pos = start = info.header_offset + 30 + n_name + n_extra
    end = start + info.compress_size
    dec = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    crc, written, t0 = 0, 0, time.time()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(tmp, "wb") as f:
        while pos < end:
            r = ranged(url, pos, min(end, pos + request_bytes) - 1)
            try:
                while chunk := r.read(8 << 20):
                    pos += len(chunk)
                    data = dec.decompress(chunk) if dec else chunk
                    f.write(data)
                    crc = zlib.crc32(data, crc)
                    written += len(data)
                    print(f"  {dst.name}: {written / 1e9:.2f} / {info.file_size / 1e9:.2f} ГБ, "
                          f"{(pos - start) / 1e6 / max(time.time() - t0, 1e-6):.0f} МБ/с", end="\r", flush=True)
            except OSError as e:  # обрыв: продолжаем с последнего полученного байта
                print(f"\n  обрыв соединения ({type(e).__name__}), продолжаем", flush=True)
            finally:
                r.close()
        if dec:
            rest = dec.flush()
            f.write(rest)
            crc = zlib.crc32(rest, crc)
            written += len(rest)
    if written != info.file_size or crc != info.CRC:
        tmp.unlink()
        raise RuntimeError(f"{dst.name}: размер или CRC не совпали с оглавлением архива")
    tmp.replace(dst)
    print(f"\n  {dst} готов (CRC совпадает)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("."), help="корень проекта; файлы лягут в <out>/datasets/")
    ap.add_argument("--only", choices=MEMBERS, help="скачать один файл")
    args = ap.parse_args()
    url, members = open_archive()
    for name in ([args.only] if args.only else MEMBERS):
        fetch(url, members[name], args.out / name)


if __name__ == "__main__":
    main()
