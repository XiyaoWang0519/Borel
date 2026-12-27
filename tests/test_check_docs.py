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
    (reports / "README.md").write_text(f"- 2026-12-27 · [试验]({name}.md)")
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
    assert "empty linked report data" in capsys.readouterr().out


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
    entry = f"- 2024-02-29 · [timing]({name}.md)"
    write("reports/README.md", entry)
    write(f"reports/{name}.md", "# timing\n")
    write(f"reports/assets/{name}.svg")
    write(f"reports/data/{name}/raw/Rows_01.csv", "score\n1\n")
    (tmp_path / "docs/reports/data/standalone-2026-01-01.json.gz").write_bytes(gzip.compress(b"{}"))
    write("archive/M2_HISTORY.md")
    write("topics/training-speed.md")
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
