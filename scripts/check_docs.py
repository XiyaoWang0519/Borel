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
import sys
from urllib.parse import unquote, urlsplit
import zlib


ROOT = Path(__file__).resolve().parents[1]
INDEX = 'docs/reports/README.md'
EVIDENCE = ('docs/reports/data/', 'docs/reports/assets/')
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


def _bundle(path: str) -> str:
    """A single dated file or the dated directory containing a group of files."""
    return '/'.join(path.split('/', 4)[:4])


def _check_entry(line, target, resolved, previous, error):
    day = re.match(rf'^- ({DAY}) · ', line)
    expected = _report_date(Path(resolved).stem)
    if expected and (not day or day[1] != expected):
        error(f'index date differs from report name: {resolved}')
    if expected and previous and expected > previous:
        error(f'list reports newest first within each section: {resolved}')
    with (ROOT / resolved).open(encoding='utf-8') as source:
        heading = source.readline().strip()
    label = f'[{heading[2:]}]({target})'
    if not heading.startswith('# ') or not line.startswith(label, day.end() if day else 0):
        error(f'index title differs from report heading: {resolved}')
    elif not re.search(r'[\u3400-\u9fff]', heading):
        error(f'use a Chinese report title: {resolved}')
    elif not re.fullmatch(r' · 〔[^\s〕][^〕]*〕 — \S.*', line.partition(label)[2]):
        error(f'add a status tag and a short finding after the title: {resolved}')
    return expected


def main(*, check_work: bool = False, list_evidence: bool = False) -> int:
    diagnostics = sys.stderr if list_evidence else sys.stdout
    paths = files()
    available = set(paths)
    markdown = [p for p in paths if p.endswith('.md')]
    reports = {p for p in markdown if re.fullmatch(r'docs/reports/[^/]+\.md', p)
               and p != INDEX}
    if INDEX not in markdown or not reports:
        print(f'{INDEX}:1: no report index or no reports found; nothing was checked',
              file=diagnostics)
        return 1
    anchors = {}
    listed = collections.Counter()
    bundles = collections.Counter(_bundle(p) for p in paths if p.startswith(EVIDENCE))
    references = collections.defaultdict(set)
    work_links = 0
    findings = 0

    def report(path, line, message):
        nonlocal findings
        findings += 1
        print(f'{path}:{line}: {message}', file=diagnostics)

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
        previous = None
        for i, line in prose_lines(p):
            if p == INDEX and line.startswith('#'):
                previous = None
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
                    previous = _check_entry(line, target, resolved, previous,
                                            lambda msg: report(p, i, msg))
                actual = ROOT / resolved
                if not actual.exists():
                    report(p, i, f'missing link target: {target}')
                elif resolved.startswith(EVIDENCE):
                    if actual.is_dir():
                        if not any(f.startswith(resolved + '/') for f in available):
                            report(p, i, f'empty or excluded evidence directory: {target}')
                    elif resolved not in available:
                        report(p, i, f'linked evidence excluded from checkout: {target}')
                    # An internal link cannot make a bundle discoverable on its own.
                    if p != INDEX and not p.startswith(EVIDENCE):
                        references[_bundle(resolved)].add(p)
                if url.fragment and actual.is_file() and actual.suffix == '.md':
                    if resolved not in anchors:
                        anchors[resolved] = headings(resolved)
                    if unquote(url.fragment) not in anchors[resolved]:
                        report(p, i, f'missing heading anchor: {target}')

    for p in sorted(reports):
        if listed[p] != 1:
            report(INDEX, 1, f'{p} occurs in {listed[p]} list entries (expected 1)')
    rows = []
    seen = set()
    for root, count in sorted(bundles.items()):
        name = Path(root).name
        stem = name.split('.')[0] if root in available else name
        day = _report_date(stem)
        if not day:
            report(root, 1, 'use a subject-YYYY-MM-DD evidence filename or directory')
        key = Path(root).parent / stem
        if key in seen:
            report(root, 1, f'group files with the same base name under {key}/')
        seen.add(key)
        owner = f'docs/reports/{stem}.md'
        sources = references[root]
        if owner in reports and owner not in sources:
            report(root, 1, f'link this evidence from its report: {owner}')
        elif not sources:
            report(root, 1, 'link this evidence from a report, topic, guide or archive')
        if list_evidence:
            rows.append((day or '', root, count, ', '.join(sorted(sources))))

    for p in paths:
        if p.startswith(EVIDENCE):
            if (ROOT / p).stat().st_size == 0:
                report(p, 1, 'empty evidence file')
        elif p.startswith('docs/reports/') and p != INDEX and p not in reports:
            report(p, 1, 'keep attachments under docs/reports/data/ or docs/reports/assets/')
        if p.startswith('docs/reports/data/') and p.endswith(('.json', '.jsonl', '.csv', '.txt', '.gz')):
            opener = gzip.open if p.endswith('.gz') else open
            try:
                with opener(ROOT / p, 'rt', encoding='utf-8') as data:
                    line_number = _data_path_line(data)
                    if line_number is not None:
                        report(p, line_number, 'absolute local path in report data')
            except (OSError, EOFError, UnicodeError, zlib.error) as exc:
                report(p, 1, f'cannot read report data: {exc}')
    if list_evidence:
        print('date\tpath\tfiles\tlinked_from')
        for row in sorted(rows, key=lambda row: row[0], reverse=True):
            print(*row, sep='\t')
    scope = 'checked' if check_work else 'not validated'
    print(f'Checked {len(markdown)} Markdown files, {len(reports)} reports, '
          f'{sum(bundles.values())} attachments in {len(bundles)} groups; '
          f'{work_links} local .work/ links ({scope}); {findings} findings.', file=diagnostics)
    return int(bool(findings))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-work", action="store_true", help="also check local .work targets")
    parser.add_argument("--list-evidence", action="store_true",
                        help="print a tab-separated inventory with links back to the documents")
    raise SystemExit(main(**vars(parser.parse_args())))
