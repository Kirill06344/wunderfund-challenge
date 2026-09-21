"""Запуск обучения на Kaggle: собрать ядро, отправить, дождаться, забрать ONNX.

Kaggle-ядро типа `script` — это один самодостаточный файл, поэтому сюда
копируется `training/train_gru.py` целиком, а хвост `if __name__ == ...`
заменяется явным вызовом `main([...])` с нужными аргументами. Так на Kaggle
исполняется ровно тот же код, что и локально, без второй копии логики.

    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --epochs 6
    .venv/bin/python tools/kaggle_train.py --slug wnn-gru-trial --fetch-only

Ядро приватное и без интернета: данные соревнования распространять нельзя.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / '.venv' / 'bin' / 'kaggle')
TRAINER = ROOT / 'training' / 'train_gru.py'
ENTRY_POINT = "if __name__ == '__main__':\n    main()\n"


def run(*args: str, check: bool = True) -> str:
    result = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    output = (result.stdout or '') + (result.stderr or '')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(args)} упал:\n{output}')
    return output


def build_kernel(folder: Path, user: str, slug: str, data_slug: str, train_args: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    source = TRAINER.read_text()
    if ENTRY_POINT not in source:
        raise SystemExit(f'не нашёл точку входа в {TRAINER} — ядро собрать нельзя')
    generated = source.replace(ENTRY_POINT, '')
    generated += ('\n# === сгенерировано tools/kaggle_train.py ===\n'
                  f'main({train_args!r})\n')
    (folder / 'train_gru.py').write_text(generated)
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{user}/{slug}',
        'title': slug.replace('-', ' '),
        'code_file': 'train_gru.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [f'{user}/{data_slug}'],
        'competition_sources': [],
        'kernel_sources': [],
    }, indent=2))


def wait(kernel: str, poll: int, timeout_minutes: int) -> str:
    deadline = time.time() + timeout_minutes * 60
    last = ''
    while time.time() < deadline:
        status = run('kernels', 'status', kernel, check=False).strip()
        if status != last:
            print(f'[{time.strftime("%H:%M:%S")}] {status}', flush=True)
            last = status
        lowered = status.lower()
        if 'complete' in lowered or 'error' in lowered or 'cancel' in lowered:
            return status
        time.sleep(poll)
    raise SystemExit(f'ядро не завершилось за {timeout_minutes} мин: {last}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slug', default='wnn-gru-trial')
    parser.add_argument('--user', default='badzhik')
    parser.add_argument('--data-slug', default='wnn-subset-200')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--extra', default='',
                        help='ключи train_gru.py как есть, напр. "--standardize --ema 0.999"')
    parser.add_argument('--poll', type=int, default=30)
    parser.add_argument('--timeout-minutes', type=int, default=90)
    parser.add_argument('--fetch-only', action='store_true', help='только забрать результат')
    args = parser.parse_args()

    kernel = f'{args.user}/{args.slug}'
    out = ROOT / 'runs' / args.slug
    folder = ROOT / 'runs' / 'kernels' / args.slug

    if not args.fetch_only:
        train_args = [
            '--data', f'/kaggle/input/{args.data_slug}',
            '--out', '/kaggle/working/model',
            '--epochs', str(args.epochs), '--batch', str(args.batch),
            '--chunk', str(args.chunk), '--lr', str(args.lr),
            '--holdout', str(args.holdout), '--seed', str(args.seed),
            '--require-gpu',
        ] + shlex.split(args.extra)
        build_kernel(folder, args.user, args.slug, args.data_slug, train_args)
        print(run('kernels', 'push', '-p', str(folder)))
        time.sleep(10)  # статус появляется не мгновенно
        status = wait(kernel, args.poll, args.timeout_minutes)
        if 'error' in status.lower():
            print(run('kernels', 'output', kernel, '-p', str(out), check=False))
            raise SystemExit(f'ядро упало: {status}')

    out.mkdir(parents=True, exist_ok=True)
    print(run('kernels', 'output', kernel, '-p', str(out)))
    log = out / f'{args.slug}.log'
    if log.exists():
        print('--- лог ядра ---')
        print('\n'.join(json.loads(log.read_text())[-40:][i].get('data', '')
                        for i in range(min(40, len(json.loads(log.read_text()))))))
    for item in sorted(out.iterdir()):
        print(f'  {item.name}: {item.stat().st_size} байт')


if __name__ == '__main__':
    main()
