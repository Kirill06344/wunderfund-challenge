"""Проверить локальные Markdown-ссылки нашей документации без сети.

    .venv/bin/python tools/check_docs.py

Вендорская документация не редактируется и не проверяется. Ссылки на неё
проверяются на существование файла; ссылки на приватные runs/data артефакты
не требуют их наличия в чистом checkout. Проверяются также якоря наших страниц.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r'\[[^\]\n]*\]\(([^)\n]+)\)')


def markdown_lines(path: Path):
    """Нумерованные строки вне fenced code blocks."""
    fence = None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        marker = re.match(r'^\s*(`{3,}|~{3,})', line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence is None:
            yield number, line


def anchors(path: Path) -> set[str]:
    found = set()
    counts = {}
    for _, line in markdown_lines(path):
        match = re.match(r'^#{1,6}\s+(.+?)(?:\s+#+)?$', line)
        if not match:
            continue
        heading = re.sub(r'<[^>]+>', '', match.group(1))
        heading = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', heading)
        slug = re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        count = counts.get(slug, 0)
        found.add(f'{slug}-{count}' if count else slug)
        counts[slug] = count + 1
    return found


def check(paths: list[Path]) -> list[str]:
    errors = []
    cache = {}
    for path in paths:
        for number, line in markdown_lines(path):
            for match in LINK.finditer(line):
                raw = match.group(1).strip().strip('<>')
                url = urlsplit(raw)
                if url.scheme or url.netloc:
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path.resolve()
                relative = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
                if relative.parts and relative.parts[0] in {'runs', 'data', 'datasets'}:
                    if target.suffix != '.md':
                        continue
                problem = None
                if not target.exists():
                    problem = 'нет файла'
                elif url.fragment and target.suffix == '.md' and 'vendor' not in relative.parts:
                    if target not in cache:
                        cache[target] = anchors(target)
                    if unquote(url.fragment) not in cache[target]:
                        problem = 'нет заголовка'
                if problem:
                    errors.append(f'{path.relative_to(ROOT)}:{number}: {problem}: {raw}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path)
    args = parser.parse_args()
    paths = args.files or [
        ROOT / 'CLAUDE.md', ROOT / 'hypothesis.md',
        *(p for p in (ROOT / 'docs').rglob('*.md') if 'vendor' not in p.parts),
        *((ROOT / name / 'README.md') for name in ('tools', 'configs', 'data', 'runs')),
        *(ROOT / '.claude/skills').rglob('SKILL.md'),
    ]
    paths = [p.resolve() for p in paths]
    errors = check(paths)
    for error in errors:
        print(error)
    print(f'Markdown: {len(paths)} файлов, {len(errors)} ошибок локальных ссылок')
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
