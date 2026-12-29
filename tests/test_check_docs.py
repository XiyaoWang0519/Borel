"""Check document names, linked evidence and the UTF-8 and gzip data scans."""
import gzip

import pytest

from scripts import check_docs


@pytest.mark.parametrize("suffix", [".csv", ".json.gz"])
def test_report_paths_across_chunks(tmp_path, suffix):
    path = tmp_path / ("result" + suffix)
    opener = gzip.open if suffix.endswith(".gz") else open
    size = 32
    # A slash-free chunk, a clean relative path and a match split across reads.
    data = "值\r\n" * (size // 2) + "assets/a\r\n" + "x" * (size - 12)
    for end, expected in [("https://example.org/", None), ("/UsErS/player", size // 2 + 2),
                          ("FiLe://private", size // 2 + 2),
                          ("\n/home/person/test\nfile://later", size // 2 + 3)]:
        with opener(path, "wt", encoding="utf-8", newline="") as stream:
            stream.write(data + end)
        with opener(path, "rt", encoding="utf-8") as stream:
            assert check_docs._data_path_line(stream, size) == expected


def test_linked_evidence(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)
    reports = tmp_path / "docs/reports"
    (reports / "data").mkdir(parents=True)
    name = "trial-2026-12-27"
    (reports / "README.md").write_text(f"- 2026-12-27 · [试验]({name}.md) · 〔历史〕 — 结果。")
    (reports / f"{name}.md").write_text(f"# 试验\n\n[results](data/{name}.csv)")
    data = reports / "data" / f"{name}.csv"
    data.write_text("score\n1\n")
    files = [check_docs.INDEX, f"docs/reports/{name}.md"]
    monkeypatch.setattr(check_docs, "files", lambda: files)
    assert check_docs.main() == 1
    assert "excluded from checkout" in capsys.readouterr().out
    files.append(f"docs/reports/data/{name}.csv")
    assert check_docs.main() == 0
    data.write_text("")
    assert check_docs.main() == 1
    assert "empty evidence file" in capsys.readouterr().out


@pytest.mark.parametrize("stem", [
    "No-Date", "Mixed-2026-01-01", "under_score-2026-01-01", "x--y-2026-01-01",
    "x-2026-02-29", "x-2026-1-1", "x-2026-01-01-01", "x-2026-01-01-2",
    "x-latest-2026-01-01", "x-v2-final-2026-01-01", "new-2026-01-01",
])
def test_invalid_report_names(stem):
    assert check_docs._report_date(stem) is None


def test_document_names_and_index_dates(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)

    def write(path, text=""):
        file = tmp_path / "docs" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    name = "borel2-speed-2024-02-29-02"
    entry = f"- 2024-02-29 · [计时]({name}.md) · 〔历史〕 — 已计时。"
    write("reports/README.md", entry)
    write(f"reports/{name}.md", f"# 计时\n\n[数据](data/{name}/) ![图](assets/{name}.svg)")
    write(f"reports/assets/{name}.svg", "<svg/>")
    write(f"reports/data/{name}/raw/Rows_01.csv", "score\n1\n")
    (tmp_path / "docs/reports/data/standalone-2026-01-01.json.gz").write_bytes(gzip.compress(b"{}"))
    write("archive/M2_HISTORY.md")
    write("topics/training-speed.md", "[data](../reports/data/standalone-2026-01-01.json.gz)")
    assert check_docs.main() == 0

    write("reports/README.md", entry.replace("02-29 ·", "02-28 ·"))
    write(f"reports/{name}.md", "# changed title\n")
    write("reports/trial.md")
    write("reports/assets/old.png")
    write("reports/data/old/rows.csv")
    write("bad-guide.md")
    write("topics/speed-2026-01-01.md")
    assert check_docs.main() == 1
    messages = capsys.readouterr().out
    for expected in ("index date differs", "index title differs", "trial.md:1: use subject",
                     "assets/old.png",
                     "data/old:1:", "bad-guide.md", "topics/speed-2026-01-01.md"):
        assert expected in messages


@pytest.fixture
def report_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)
    directory = tmp_path / "docs/reports"
    directory.mkdir(parents=True)
    (directory / "README.md").write_text(
        "- 2026-12-28 · [比较](run-2026-12-28.md) · 〔负结果〕 — 未确认。\n")
    (directory / "run-2026-12-28.md").write_text("# 比较\n")
    return directory


def test_inventory_groups_files_and_tracks_sources(report_tree, capsys):
    folder = report_tree / "data/run-2026-12-28"
    folder.mkdir(parents=True)
    (folder / "rows.csv").write_text("x\n1\n")
    (folder / "README.md").write_text("[internal](rows.csv)")
    (report_tree / "run-2026-12-28.md").write_text(
        "# 比较\n[rows](data/run-2026-12-28/rows.csv) [all](data/run-2026-12-28/)")
    (report_tree / "data/shared-2026-12-29.json").write_text("{}")
    (report_tree.parent / "STATUS.md").write_text(
        "[shared](reports/data/shared-2026-12-29.json)")
    assert check_docs.main(list_evidence=True) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "date\tpath\tfiles\tlinked_from",
        "2026-12-29\tdocs/reports/data/shared-2026-12-29.json\t1\tdocs/STATUS.md",
        "2026-12-28\tdocs/reports/data/run-2026-12-28\t2\tdocs/reports/run-2026-12-28.md",
    ]
    assert "3 attachments in 2 groups" in captured.err


def test_orphans_and_misplaced_evidence(report_tree, capsys):
    (report_tree / "assets").mkdir()
    (report_tree / "assets/run-2026-12-28.svg").write_text("<svg/>")
    # A topic alone is insufficient when a matching report exists.
    (report_tree.parent / "STATUS.md").write_text("[figure](reports/assets/run-2026-12-28.svg)")
    bundle = report_tree / "data/shared-2026-12-28"
    bundle.mkdir(parents=True)
    (bundle / "README.md").write_text("[internal](rows.jsonl)")
    (bundle / "rows.jsonl").write_text('{"path":"/home/worker/run"}\n')
    (bundle.parent / "shared-2026-12-28.json.gz").write_bytes(b"not a gzip")
    (report_tree / "stray").mkdir()
    (report_tree / "stray/rows.json").write_text("{}")
    assert check_docs.main() == 1
    messages = capsys.readouterr().out
    for expected in ("link this evidence from its report", "link this evidence from a report",
                     "keep attachments under", "group files with the same base name",
                     "absolute local path in report data", "cannot read report data"):
        assert expected in messages


def test_empty_or_ignored_evidence_directory(report_tree, capsys):
    (report_tree / "data/run-2026-12-28").mkdir(parents=True)
    (report_tree / "run-2026-12-28.md").write_text("# 比较\n[rows](data/run-2026-12-28/)")
    assert check_docs.main() == 1
    assert "empty or excluded evidence directory" in capsys.readouterr().out


def test_inventory_diagnostics_do_not_mix_with_data(report_tree, capsys):
    (report_tree / "data").mkdir()
    path = report_tree / "data/run-2026-12-28.json.gz"
    payload = bytearray(gzip.compress(b"{}"))
    payload[10] = 0xff  # Invalid deflate block after a valid gzip header.
    path.write_bytes(payload)
    (report_tree / "run-2026-12-28.md").write_text(
        f"# 比较\n[结果](data/{path.name}) [本机](../../.work/run/log)")
    assert check_docs.main(list_evidence=True, check_work=True) == 1
    captured = capsys.readouterr()
    assert "cannot read report data" in captured.err
    assert "missing local evidence" in captured.err
    assert len(captured.out.splitlines()) == 2
    assert all(len(row.split("\t")) == 4 for row in captured.out.splitlines())


def test_index_checks_order_within_section_and_requires_summary(report_tree, capsys):
    index = report_tree / "README.md"
    first = index.read_text()
    second = "- 2026-12-29 · [复验](run-2026-12-29.md)"
    (report_tree / "run-2026-12-29.md").write_text("# 复验\n")
    index.write_text(first + second)
    assert check_docs.main() == 1
    messages = capsys.readouterr().out
    assert "newest first" in messages and "status tag" in messages
    index.write_text(first + "\n## 其他\n\n" + second + " · 〔现行〕 — 已完成。")
    assert check_docs.main() == 0
    index.write_text(index.read_text().replace("复验", "Trial"))
    (report_tree / "run-2026-12-29.md").write_text("# Trial\n")
    assert check_docs.main() == 1
    assert "Chinese report title" in capsys.readouterr().out
