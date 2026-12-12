"""Recompute the selection on the RTX PRO 6000. Units are microseconds or ratios."""
import json
from pathlib import Path
from statistics import median
import numpy as np

ROOT = Path(__file__).resolve().parent


def tile_choice(records):
    times = {}
    train = [row for row in records if row["train"]]
    assert len(train) == 2 and len(records) == 3
    for row in records:
        assert row["depth"] == 64
        for samples in row["us"].values():
            assert len(samples) == 9 and min(samples) > 0 and np.isfinite(samples).all()
    for k in sorted(set.intersection(*(set(row["us"]) for row in records))):
        if any(not np.isfinite(r["err"][k]).all() or max(r["err"][k]) > 1e-4 for r in records):
            continue
        normalized = [median(r["us"][k]) / median(r["us"]["64x4"]) for r in train]
        times[k] = float(np.exp(np.mean(np.log(normalized))))
    assert times["64x4"] == 1
    return dict(challenger=min((k for k in times if k != "64x4"), key=times.get),
                best=min(times, key=times.get), times_vs_standard=times)


def projection_choice(records):
    selected, ratios = {}, {}
    for kind in ("cand", "board"):
        rows = [r for r in records if r["kind"] == kind]
        valid = set.intersection(*(set(r["us"]) for r in rows))
        assert len(rows) == (8 if kind == "cand" else 10)
        for row in rows:
            assert len(row["rows"]) == len(row["slots"]) and min(row["rows"]) > 0
            for k, samples in row["us"].items():
                assert row["exact"][k] and len(samples) == 7 and min(samples) > 0

        def elapsed(k, case):
            return sum(r["weight"] * median(r["us"][k]) for r in rows if r["case"] == case)

        base = rows[0]["base"]
        ratios[kind] = {k: [elapsed(k, case) / elapsed(base, case) for case in ("median", "high")]
                        for k in sorted(valid)}
        best = min(valid, key=lambda k: (max(ratios[kind][k]), k))
        if max(ratios[kind][best]) < .98:
            selected[kind] = list(map(int, best.split("x")))
    return dict(settings=selected, times_vs_standard=ratios)


def verify(record):
    device = record["device"]
    assert device["cc"] == [12, 0] and device["tf32"] and device["matmul"] == "high"
    assert "RTX PRO 6000" in device["name"]
    tile = tile_choice(record["attention"])
    for k in ("best", "challenger"):
        assert tile[k] == record["choice"][k]
    for k, value in tile["times_vs_standard"].items():
        assert abs(record["choice"]["times_vs_standard"][k] - value) < 1e-10
    if "projections" in record:
        assert projection_choice(record["projections"]) == record["projection_choice"]
    if "dense" in record:
        assert len(record["dense"]) == 8
        for row in record["dense"]:
            assert len(row["relative_errors"]["lt"]) == 4
            assert np.isfinite(row["relative_errors"]["lt"]).all()
            for samples in row["us"].values():
                assert len(samples) == 9 and min(samples) > 0
    for key, pair in record.get("rollout", {}).items():
        with (ROOT / "collection-c.json").open() as src:
            data = json.load(src)
        a, b = [np.asarray(data[k]["0"]["elapsed_s"]) for k in ("cp1", key)]
        assert len(a) == len(b) == 22
        starts = np.random.default_rng(120026).integers(22, size=(10000, 8))
        i = ((starts[..., None] + np.arange(3)) % 22).reshape(10000, -1)[:, :22]
        delta = (a[i].sum(1) / b[i].sum(1) - 1) * 100
        expected = [a.mean(), b.mean(), (a.sum()/b.sum() - 1)*100, *np.quantile(delta, [.025, .975])]
        np.testing.assert_allclose(pair, expected, atol=5.1e-5, rtol=0)
    print("SM120 hardware and kernel comparisons verified")


if __name__ == "__main__":
    verify(json.loads((ROOT / "blackwell.json").read_text()))
