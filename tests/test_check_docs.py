"""Exercise the report data scan with real UTF-8 and gzip streams."""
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
    (reports / "README.md").write_text("- [trial](trial.md)")
    (reports / "trial.md").write_text("[results](data/trial.csv)")
    data = reports / "data/trial.csv"
    data.write_text("score\n1\n")
    files = [check_docs.INDEX, "docs/reports/trial.md"]
    monkeypatch.setattr(check_docs, "files", lambda: files)
    assert check_docs.main() == 1
    assert "excluded from checkout" in capsys.readouterr().out
    files.append("docs/reports/data/trial.csv")
    assert check_docs.main() == 0
    data.write_text("")
    assert check_docs.main() == 1
    assert "empty linked report data" in capsys.readouterr().out
