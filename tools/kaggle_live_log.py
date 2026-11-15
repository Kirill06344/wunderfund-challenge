"""Живой лог работающего ядра Kaggle с целыми строками.

`kaggle kernels logs -f` декодирует поток как latin-1: кириллица портится, а байт 0x85 (вторая половина «х»)
становится переводом строки NEL, и хвост строки теряется — от «эпоха 3/12: …» остаётся «эпо». Здесь поток
SSE читается байтами и декодируется как UTF-8. Токен — только у процесса, глобально не экспортировать:

    KAGGLE_API_TOKEN=$(cat ~/.kaggle/mx_access_token) .venv/bin/python tools/kaggle_live_log.py ripkob/wnn-4c-w1-ctl

Слева — минуты от старта сессии. Балансировщик рвёт соединение через ~30–60 с: «обрыв» в конце — норма.
"""
from __future__ import annotations

import json
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi, KaggleEnv


def events(kernel: str, limit: float):
    owner, slug = kernel.split('/')
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kaggle:
        http = kaggle._http_client
        http._init_session()
        base = http._endpoint if http._env == KaggleEnv.PROD else f'{http._endpoint}/api'
        headers = dict(http._session.headers)
        headers['Accept'] = 'text/event-stream, */*'
        headers.pop('Content-Type', None)
        response = http._session.get(f'{base}/v1/kernels/logs/stream/{owner}/{slug}', stream=True,
                                     headers=headers, auth=http._session.auth, timeout=limit)
        response.raise_for_status()
        start = time.time()
        try:
            for raw in response.iter_lines():          # байты: делятся только по \n, не по 0x85
                if time.time() - start > limit:
                    return
                line = raw.decode('utf-8', 'replace')
                if line.startswith('data:'):
                    yield line[5:].strip()
        finally:
            response.close()


def show(payload: str) -> str:
    """Событие живой сессии — JSON {stream_name, time, data}; иное (завершённая сессия, обрывок) — как есть."""
    try:
        event = json.loads(payload)
        return f"{float(event['time']) / 60:7.1f}м  {str(event['data']).rstrip()}"
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return payload.rstrip()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 40
    try:
        for payload in events(sys.argv[1], limit):
            print(show(payload), flush=True)
    except Exception as e:  # noqa: BLE001 — обрыв SSE после выдачи накопленного лога ожидаем
        print('обрыв:', type(e).__name__)


if __name__ == '__main__':
    main()
