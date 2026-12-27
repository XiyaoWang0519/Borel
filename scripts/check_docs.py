#!/usr/bin/env python3
"""Guard document names, links, heading anchors, report indexing and data layout."""

import argparse
import collections
from datetime import date
import gzip
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INDEX = 'docs/reports/README.md'
LINK = re.compile(
    r'!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*'
    r'(?:<([^>]+)>|([^\s)]+))(?:\s+"[^"]*")?\s*\)'
)
HTML = re.compile(r"""(?:src|href|srcset)=(?:"([^"]+)"|'([^']+)')""")
REFERENCE = re.compile(r'^\s*\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))')
# A shared literal slash lets re skip long stretches of numbers. The last
# alternative matches the second slash only if the first follows "file:".
ABSOLUTE = re.compile(r'/(?:Users/|home/[^/\s]+/|(?<=file:/)/)', re.IGNORECASE)
LIST_ENTRY = re.compile(r'^\s*(?:[-+*]|\d+[.)])\s+')
FENCE = re.compile(r'^\s*(`{3,}|~{3,})')
SLUG = r'[a-z0-9]+(?:-[a-z0-9]+)*'
DAY = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
DATED = re.compile(rf'({SLUG})-({DAY})(?:-(?:0[2-9]|[1-9][0-9]+))?')


def _report_date(stem: str) -> str | None:
    """Return the date in a valid report or evidence name, including repeat runs."""
    match = DATED.fullmatch(stem)
    if not match or {'new', 'latest', 'final'}.intersection(match[1].split('-')):
        return None
    try:
        return date.fromisoformat(match[2]).isoformat()
    except ValueError:
        return None


def files():
    """Include pending new files so the checker works before staging moves."""
    try:
        # Trust git only when ROOT is the top of its own checkout: an exported
        # copy inside another checkout's ignored directory lists nothing.
        top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'],
                                      cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        if Path(top).resolve() != ROOT.resolve():
            raise OSError('not the top of a git checkout')
        names = subprocess.check_output(
            ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
            cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode().split('\0')
        return sorted({p for p in names if p and (ROOT / p).is_file()})
    except (OSError, subprocess.CalledProcessError):
        ignored = {'.git', '.work', '.venv', 'build', 'build-ubsan',
                   'node_modules', '__pycache__'}
        names = []
        for base, dirs, filenames in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in ignored and not d.startswith('.')]
            names.extend(str((Path(base) / name).relative_to(ROOT))
                         for name in filenames)
        return sorted(names)


def prose_lines(path):
    """Yield numbered Markdown lines outside fenced code blocks."""
    fence = None
    for i, line in enumerate((ROOT / path).read_text(encoding='utf-8').splitlines(), 1):
        mark = FENCE.match(line)
        if mark:
            token = mark.group(1)
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if not fence:
            yield i, line


def slug(heading):
    # Based on the audit's GitHub-style slug calculation.
    heading = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', heading)
    heading = re.sub(r'[`*]', '', heading.strip().lower())
    heading = re.sub(r'[^\w\- ]', '', heading)
    return heading.replace(' ', '-')


def headings(path):
    seen = collections.Counter()
    ids = set()
    previous = ''
    for _, line in prose_lines(path):
        match = re.match(r'^\s{0,3}#{1,6}\s+(.*?)\s*#*$', line)
        if match:
            name = slug(match.group(1))
        elif previous.strip() and re.fullmatch(r'\s{0,3}(?:=+|-+)\s*', line):
            name = slug(previous)
        else:
            previous = line
            continue
        candidate = name
        while candidate in ids:
            seen[name] += 1
            candidate = f'{name}-{seen[name]}'
        ids.add(candidate)
        previous = ''
    return ids


def targets(line):
    # Keep labels (including inline-code labels) intact; ignore link-like
    # strings inside inline code by masking isolated code spans.
    for m in LINK.finditer(line):
        before = line[:m.start()]
        if before.count('`') % 2 == 0:
            yield m.group(1) or m.group(2)
    masked = re.sub(r'`+[^`]+`+', '', line)
    for m in HTML.finditer(masked):
        yield m.group(1) or m.group(2)
    ref = REFERENCE.match(masked)
    if ref:
        yield ref.group(1) or ref.group(2)


def _data_path_line(data, chunk_size: int = 512 * 1024) -> int | None:
    """Scan complete lines in batches, keeping the first offending line number."""
    lines = 0
    while chunk := data.read(chunk_size):
        if not chunk.endswith('\n'):
            chunk += data.readline()
        if match := ABSOLUTE.search(chunk):
            return lines + chunk.count('\n', 0, match.start()) + 1
        lines += chunk.count('\n')
    return None


def main(*, check_work: bool = False) -> int:
    paths = files()
    available = set(paths)
    markdown = [p for p in paths if p.endswith('.md')]
    reports = {p for p in markdown if re.fullmatch(r'docs/reports/[^/]+\.md', p)
               and p != INDEX}
    if INDEX not in markdown or not reports:
        print(f'{INDEX}:1: no report index or no reports found; nothing was checked')
        return 1
    anchors = {}
    listed = collections.Counter()
    work_links = 0
    findings = 0

    def report(path, line, message):
        nonlocal findings
        findings += 1
        print(f'{path}:{line}: {message}')

    for p in markdown:
        path = Path(p)
        if path.parent.as_posix() in {'docs', 'docs/archive'} and not (ROOT / p).is_symlink():
            if not re.fullmatch(r'[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*', path.stem):
                report(p, 1, 'use UPPER_SNAKE_CASE.md for guides and archives')
        if path.parent.as_posix() == 'docs/topics':
            if not re.fullmatch(SLUG, path.stem) or re.search(DAY, path.stem):
                report(p, 1, 'use a lowercase hyphenated topic without a date')
        if p in reports and not _report_date(path.stem):
            report(p, 1, 'use subject-YYYY-MM-DD.md with an optional repeat number from -02')
        # Absolute local paths in plain Markdown or code are not portable.
        for i, line in enumerate((ROOT / p).read_text(encoding='utf-8').splitlines(), 1):
            if ABSOLUTE.search(line):
                report(p, i, 'absolute local path (/Users/, /home/<name>/ or file://)')
        for i, line in prose_lines(p):
            entry_counted = False  # An index entry is its line's first report link.
            for target in targets(line):
                if ABSOLUTE.search(target):
                    continue  # Already reported above.
                url = urlsplit(target)
                if url.scheme or url.netloc:
                    continue
                dest = unquote(url.path)
                if dest.startswith('/'):
                    report(p, i, f'absolute link target: {target}')
                    continue
                resolved = os.path.normpath(os.path.join(os.path.dirname(p), dest)) if dest else p
                if resolved == '.work' or resolved.startswith('.work/'):
                    work_links += 1
                    if check_work and not (ROOT / resolved).exists():
                        report(p, i, f'missing local evidence: {resolved}')
                    continue
                if (p == INDEX and not entry_counted and LIST_ENTRY.match(line)
                        and resolved in reports):
                    listed[resolved] += 1
                    entry_counted = True
                    day = re.match(rf'^\s*[-+*]\s+({DAY})\b', line)
                    expected = _report_date(Path(resolved).stem)
                    if expected and (not day or day[1] != expected):
                        report(p, i, f'index date differs from report name: {resolved}')
                    with (ROOT / resolved).open(encoding='utf-8') as source:
                        heading = source.readline().strip()
                    if not heading.startswith('# ') or f'[{heading[2:]}]({target})' not in line:
                        report(p, i, f'index title differs from report heading: {resolved}')
                actual = ROOT / resolved
                if not actual.exists():
                    report(p, i, f'missing link target: {target}')
                elif resolved.startswith('docs/reports/data/') and actual.is_file():
                    if resolved not in available:
                        report(p, i, f'linked report data excluded from checkout: {target}')
                    elif actual.stat().st_size == 0:
                        report(p, i, f'empty linked report data: {target}')
                if url.fragment and actual.is_file() and actual.suffix == '.md':
                    if resolved not in anchors:
                        anchors[resolved] = headings(resolved)
                    if unquote(url.fragment) not in anchors[resolved]:
                        report(p, i, f'missing heading anchor: {target}')

    for p in sorted(reports):
        if listed[p] != 1:
            report(INDEX, 1, f'{p} occurs in {listed[p]} list entries (expected 1)')
    evidence = set()
    for p in paths:
        if re.fullmatch(r'docs/reports/[^/]+', p) and not p.endswith('.md'):
            report(p, 1, 'report data belongs under docs/reports/data/')
        if p.startswith(('docs/reports/data/', 'docs/reports/assets/')):
            # Only the bundle directory or standalone file carries the date.
            root = '/'.join(p.split('/')[:4])
            if root not in evidence:
                evidence.add(root)
                name = Path(root).name
                if not _report_date(name.split('.')[0] if root == p else name):
                    report(root, 1, 'use a subject-YYYY-MM-DD evidence filename or directory')
        if p.startswith('docs/reports/data/') and p.endswith(('.json', '.csv', '.txt', '.gz')):
            opener = gzip.open if p.endswith('.gz') else open
            with opener(ROOT / p, 'rt', encoding='utf-8') as data:
                line_number = _data_path_line(data)
                if line_number is not None:
                    report(p, line_number, 'absolute local path in report data')
    scope = 'checked' if check_work else 'not validated'
    print(f'Checked {len(markdown)} Markdown files, {len(reports)} reports; '
          f'{work_links} local .work/ links ({scope}); {findings} findings.')
    return int(bool(findings))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-work", action="store_true", help="also check local .work targets")
    raise SystemExit(main(check_work=parser.parse_args().check_work))
