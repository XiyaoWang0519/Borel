import xml.etree.ElementTree as ET

import pytest

from scripts.borel2_live import STEP, SEED, WEIGHTS, point, publish_files, select


def test_milestones():
    assert select([124, 1364], 0, 1400) is None
    assert select([1488, 1612], 0, 1500) == 1488
    assert select([1488, 1612, 1636], 1488, 1700) is None
    assert select([1637, 1736], 1488, 1750) == 1736


def test_verified_point():
    receipt = dict(updates=1488, decisions=1488 * STEP, slim_sha256="file")
    report = dict(deals=4000, scored_deals=4000, seed=SEED, tribute_fraction=.5,
                  engine_digest="engine", checkpoint_sha256="file", danlm_weights_sha256=WEIGHTS,
                  referee="gd (house rules)", levels_per_round=.05, levels_per_round_ci95=[-.01, .1])
    assert point(report, receipt, "engine") == [1488, .05, -.01, .1]
    for k, v in dict(scored_deals=3999, seed=3, checkpoint_sha256="other", deal_offset=1,
                     levels_per_round=float("nan"), danlm_weights_sha256="other").items():
        with pytest.raises(ValueError):
            point({**report, k:v}, receipt, "engine")


@pytest.mark.parametrize("points", [[], [[1488, -1.3, -1.5, -1.1]], [[1488, .1, .05, .2], [1736, .2, .1, .3]]])
def test_svg(tmp_path, points):
    data = dict(time=1797900000, samples=65000000, update=1800, saved=1736, evals=points, evaluating=1736)
    publish_files(data, tmp_path)
    files = list(tmp_path.glob("*.svg"))
    assert len(files) == 4
    for p in files:
        root = ET.parse(p).getroot()
        assert len(root.findall(".//{*}circle")) == 79 + 4 + len(points) + bool(points)
        lemma = root.find(".//{*}g[@id='Lemma']")
        theorem = root.find(".//{*}g[@id='Theorem']")
        assert lemma.find("{*}path").get("stroke-dasharray")
        assert not theorem.find("{*}path").get("stroke-dasharray")
        assert lemma.find("{*}circle").get("fill") == root.find("{*}rect").get("fill")
        dots = root.find(".//{*}g[@id='Theorem-points']")
        assert dots.find("{*}circle").get("fill") == theorem.find("{*}path").get("stroke")
        for caption in ("Sketch +0.20", "Lemma +0.74", "Theorem +0.78"):
            assert caption in root.findtext("{*}desc")
        assert ("Borel 2 " in root.findtext("{*}desc")) == bool(points)
        assert root.get("viewBox") == "0 0 880 625"
        assert not root.findall(".//{*}text")
        assert root.findall(".//{*}path[@transform]")
        assert "117,964,800" in root.findtext("{*}desc")
        assert ("1,400" in root.findtext("{*}desc")) == (not points)
    with pytest.raises(ValueError):
        publish_files(dict(data, evals=[[1488, 0, -.1, .1]] * 2), tmp_path)
