"""Recompute the selected ablation, agreement, CPU intervals and regret in the original logits."""

import argparse
from hashlib import sha256
import gzip
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import NormalDist
import zipfile

import numpy as np

from play import BOT, MODES, expected, old_rows, order

SEED = 2026122989


def wilson(s, n):
    z = NormalDist().inv_cdf(0.975)
    p = s / n
    center = (s + z * z / 2) / (n + z * z)
    half = z * math.sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
    return [p, max(0, center - half), min(1, center + half)]


def summary(rows):
    assert rows
    full, test, loss, gaps, distances = np.array([r[:5] for r in rows]).T
    same = [r[5] for r in rows]
    seq = np.random.default_rng(SEED).integers(len(rows), size=(10000, len(rows)))

    def savings(a, b):
        return 1 - b.sum(axis=-1) / a.sum(axis=-1)

    def interval(a, b):
        return [float(a), *np.quantile(b, [0.025, 0.975]).tolist()]

    return dict(
        n=len(rows),
        saved=interval(savings(full, test), savings(full[seq], test[seq])),
        old_seconds=float(full.mean()),
        new_seconds=float(test.mean()),
        over=[int((x > 6).sum()) for x in [full, test]],
        switched=wilson(same.count(False), len(rows)),
        changed=same.count(False),
        original_regret=interval(loss.mean(), loss[seq].mean(1)),
        worst_regret=float(loss.max()),
        gap_median=float(np.median(gaps)),
        mean_tv=interval(distances.mean(), distances[seq].mean(1)),
        changed_ids=[r[6] for r in rows if not r[5]],
        max_mib=np.max([r[7:] for r in rows], axis=0).tolist(),
    )


def diff(a, b, i):
    (ref, x), (alt, y) = a, b
    assert ref["matrix"] == alt["matrix"] and ref["n"] == alt["n"]
    u, v = ref["best"], alt["best"]
    p, q = [np.exp(z - z.max()) for z in (x, y)]
    distance = np.abs(p / p.sum() - q / q.sum()).sum() / 2
    gap = x.max() - np.partition(x, -2)[-2]
    if u == v:
        assert ref["response"] == alt["response"]
    return (ref["cpu"], alt["cpu"], x[u] - x[v], gap, distance, u == v, i, ref["peak"], alt["peak"])


def audit(path, draw, prior, pilot, engine, pack, short=None):
    assert __debug__
    with gzip.open(prior) as f:
        previous = json.load(f)["pairs"]["confirm"]
    assert previous["inputs"]["theorem"][1]["bot.py"][1] == BOT
    control = {
        r["index"]: r["new"]
        for r in previous["runs"]
        if r["trace"] and r["kind"] in ("tail", "synthetic")
    }
    assert len(control) == 23
    if pack:
        obj = {p.name: p.read_bytes() for p in path.iterdir() if p.suffix in (".npy", ".json")}
    else:
        with zipfile.ZipFile(path) as z:
            obj = {k: z.read(k) for k in z.namelist()}
            assert len(obj) == len(z.namelist())
    seen = set()
    scripts = {}

    def read(code, tag, item, actions, level):
        name = code + "-" + tag
        seen.update([name + ".json", name + ".npy"])
        row = json.loads(obj[name + ".json"])
        values = np.load(BytesIO(obj[name + ".npy"]), allow_pickle=False)
        assert row["tag"] == tag and row["n"] == item["choices"] and row["calls"] == expected(tag)
        assert row["python"] == "3.6.5" and row["numpy"] == "1.19.5" and row["core"] == "Haswell"
        assert row["checkpoint"] == "e7514b1a9ade" and re.fullmatch("[0-9a-f]{64}", row["matrix"])
        assert (
            row["cpu"] > 0
            and row["wall"] > 0
            and row["peak"] > 0
            and np.isfinite([row["cpu"], row["wall"]]).all()
        )
        assert row["script"] == scripts.setdefault(tag, row["script"]) and re.fullmatch(
            "[0-9a-f]{64}", row["script"]
        )
        assert (
            values.dtype == np.float32
            and values.shape == (item["choices"],)
            and np.isfinite(values).all()
        )
        assert (
            sha256(values.tobytes()).hexdigest() == row["digest"] and int(values.argmax()) == row["best"]
        )
        if "matrix" in item:
            assert row["matrix"] == item["matrix"]
        if actions is not None:
            from eval.botzone.platform_state import response_for

            assert row["response"] == response_for(actions[row["best"]], level)
        return row, values.astype(np.float64)

    def check(items, stage, alt=None):
        results = {k: [] for k in ([alt] if alt else MODES[1:])}
        for i, seq in enumerate(order(stage, alt, len(items))):
            item = items[i]
            actions = level = None
            if engine:
                from eval.botzone import pyengine
                from eval.botzone.protocol import RoundLog
                from eval.botzone.mirror import rebuild

                state = rebuild(RoundLog.from_turns(item["requests"], [[]])).state
                level = state.level
                actions = state.legal_actions()
                encoded = pyengine.encode_actions(actions, state, state.to_move)
                assert len(actions) == item["choices"]
            game = {k: read(f"{i:03d}-{j}", k, item, actions, level) for j, k in enumerate(seq)}
            ref = game["full"][0]
            if engine:
                assert sha256(encoded.tobytes()).hexdigest() == ref["matrix"]
            if stage == "old":
                assert (
                    ref["digest"] == control[i]["sha256"] and ref["response"] == control[i]["response"]
                )
            for key, rows in results.items():
                rows.append(diff(game["full"], game[key], i))
        return results

    old = old_rows()
    choice = None
    if pilot:
        assert not short
        selection, _ = audit(pilot, None, prior, None, False, False)
        choice = selection["selection"]
        assert choice
        items = json.loads(draw.read_bytes())
        assert items["first"] == 3696000000 and items["stop"] <= 3696300000
        fresh = items["rows"]
        assert 0 < len(fresh) <= 96 and (len(fresh) == 96 or items["stop"] == 3696300000)
        assert len(set(r["matrix"] for r in fresh)) == len(fresh)
        assert all(r["choices"] >= 4000 for r in fresh)
        assert [r["seed"] for r in fresh] == sorted({r["seed"] for r in fresh})
        for mode in ("full", choice):
            row, _ = read("warm", mode, old[0], None, None)
            if mode == "full":
                assert row["digest"] == control[0]["sha256"]
        rows = check(fresh, "new", choice)[choice]
        assert all(v == selection["scripts"][k] for k, v in scripts.items())
        summary_data = dict(
            selection=choice,
            scripts=scripts,
            results=summary(rows),
            choices=sum(t["choices"] for t in fresh),
            candidates=[min(t["choices"] for t in fresh), max(t["choices"] for t in fresh)],
        )
    else:
        rows = check(old[:short], "old")
        by_tag = {key: summary(data[:20]) for key, data in rows.items()}
        if not short:
            choices = [
                (v["original_regret"][0], v["changed"], v["new_seconds"], k)
                for k, v in by_tag.items()
                if v["saved"][0] >= 0.10 and v["changed"] <= 10
            ]
            choice = min(choices)[-1] if choices else None
        summary_data = dict(
            selection=choice,
            scripts=scripts,
            results=by_tag,
            synthetic={} if short else {k: summary(v[20:]) for k, v in rows.items()},
        )
    if short is None:
        assert seen == set(obj)
    return summary_data, obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--engine", action="store_true")
    p.add_argument("--check", type=int)
    p.add_argument(
        "--prior",
        type=Path,
        default=Path("docs/reports/data/borel2-botzone-runtime-2026-12-29/runs.json.gz"),
    )
    p.add_argument("--draw", type=Path, default=Path(__file__).with_name("draw.json"))
    a = p.parse_args()
    assert a.check is None or (a.pack and not a.pilot and 1 <= a.check <= 20)
    # A path to the old archive requests the fresh comparison. Otherwise verify the pilot.
    result, items = audit(a.pack or a.archive, a.draw, a.prior, a.pilot, a.engine, bool(a.pack), a.check)
    if a.pack and not a.check:
        with zipfile.ZipFile(a.archive, "x") as z:
            for name, blob in sorted(items.items()):
                z.writestr(zipfile.ZipInfo(name), blob, compress_type=zipfile.ZIP_DEFLATED)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
