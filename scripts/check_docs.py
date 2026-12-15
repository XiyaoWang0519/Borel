#!/usr/bin/env python3
"""Guard documentation links, heading anchors, report indexing and data layout."""

import collections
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
ABSOLUTE = re.compile(r'/Users/|/home/[^/\s]+/|file://', re.IGNORECASE)
LIST_ENTRY = re.compile(r'^\s*(?:[-+*]|\d+[.)])\s+')
FENCE = re.compile(r'^\s*(`{3,}|~{3,})')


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


HAN = re.compile(r'[一-鿿]')
WORD = re.compile(r'[A-Za-z]{3,}')


def mostly_chinese(text):
    """At least 50 Han characters and more of them than English words."""
    han = len(HAN.findall(text))
    if han < 50:
        return False
    prose = re.sub(r'\([^)]*\)|`[^`]*`', '', text)  # Skip link targets and code.
    return han > len(WORD.findall(prose))


def main():
    paths = files()
    markdown = [p for p in paths if p.endswith('.md')]
    # English twins (NAME.en.md) share their Chinese original's index entry.
    reports = {p for p in markdown if re.fullmatch(r'docs/reports/[^/]+\.md', p)
               and p != INDEX and not p.endswith('.en.md')}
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
                    continue
                if (p == INDEX and not entry_counted and LIST_ENTRY.match(line)
                        and resolved in reports):
                    listed[resolved] += 1
                    entry_counted = True
                actual = ROOT / resolved
                if not actual.exists():
                    report(p, i, f'missing link target: {target}')
                elif url.fragment and actual.is_file() and actual.suffix == '.md':
                    if resolved not in anchors:
                        anchors[resolved] = headings(resolved)
                    if unquote(url.fragment) not in anchors[resolved]:
                        report(p, i, f'missing heading anchor: {target}')

    # Bilingual rule: a mostly Chinese document needs an English twin, and a
    # twin needs its original.
    present = set(markdown)
    for p in markdown:
        if p.endswith('.en.md'):
            if p[:-len('.en.md')] + '.md' not in present:
                report(p, 1, 'English twin without its Chinese original')
            continue
        if p == 'README.zh-CN.md':
            continue  # The README pairs as README.md / README.zh-CN.md.
        if mostly_chinese((ROOT / p).read_text(encoding='utf-8')):
            twin = p[:-len('.md')] + '.en.md'
            if twin not in present:
                report(p, 1, f'mostly Chinese document without English twin {twin}')
    for p in sorted(reports):
        if listed[p] != 1:
            report(INDEX, 1, f'{p} occurs in {listed[p]} list entries (expected 1)')
    for p in paths:
        if re.fullmatch(r'docs/reports/[^/]+', p) and not p.endswith('.md'):
            report(p, 1, 'report data belongs under docs/reports/data/')
        if p.startswith('docs/reports/data/') and p.endswith(('.json', '.csv', '.txt', '.gz')):
            opener = gzip.open if p.endswith('.gz') else open
            with opener(ROOT / p, 'rt', encoding='utf-8') as data:
                for i, line in enumerate(data, 1):
                    if ABSOLUTE.search(line):
                        report(p, i, 'absolute local path in report data')
                        break
    print(f'Checked {len(markdown)} Markdown files, {len(reports)} reports; '
          f'{work_links} local .work/ links (not validated); {findings} findings.')
    return int(bool(findings))


if __name__ == '__main__':
    raise SystemExit(main())
