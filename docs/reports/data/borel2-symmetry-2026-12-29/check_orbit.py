"""Score equivalent public views against the prior held-out labels, using only NumPy.

The small archive holds each choice and log score, the full first block and all
disputed continuations. --pack reads the complete local raw files instead.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from check_belief import N, PARTS, load, paired_sums, verify
from probability import adjust, joint, shuffle

SEED = 2026122924
GROUPS = [[0], list(range(6)), [0, 6, 12, 18], list(range(24))]
ARMS = ("original", "suits", "seats", "combined")
SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def structure(action):
    return (*action[:5], tuple(sorted(c // 4 if c < 52 else c - 39 for c in action[5])))


def save_block(ref, raw, results, part):
    data, info = load(ref, part)
    baseline = verify(data, info, part, N)["u16824"]
    use = data["rows"][:, 0] % 4 == 1
    ids = data["rows"][use, 0]
    labels = data["labels"][use]
    unseen = data["unseen"][use]
    sizes = data["sizes"][use]
    random_labels = shuffle(unseen, sizes, ids)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        prior = f["belief"]
        actions = f["actions"]
    for k in ("source", "engine", "part", "torch", "numpy"):
        assert meta[k] == info[k]
    assert meta["draw"] == info["sha256"] and meta["groups"] == GROUPS
    assert len(set(meta["names"])) == 24
    assert meta["model"]["policy"] == info["actors"]["u16824"]["policy"]
    assert meta["model"]["file"] == info["actors"]["u16824"]["sha256"]
    assert meta["excluded"] == [e for e in info["excluded"] if e[0] % 4 == 1]
    assert prior.shape == (len(ids), 24, 54, 3) and actions.shape == (24, data["rows"][use, 4].sum())
    assert (
        prior.dtype == actions.dtype == np.float32
        and np.isfinite(prior).all()
        and np.isfinite(actions).all()
    )
    gap = float(np.abs(prior[:, 0] - baseline[use])[unseen > 0].max())
    assert gap < 5e-4
    measures = []
    for group in GROUPS:
        logits = prior[:, group].mean(axis=1, dtype=np.float64)
        probs = adjust(logits, unseen, sizes)
        measures.append(
            np.column_stack(
                (joint(probs, unseen, sizes, labels), joint(probs, unseen, sizes, random_labels))
            )
        )
    gains = np.stack(measures, axis=1)
    offset = 0
    rows = []
    for j, (row, view, digest) in enumerate(
        zip(meta["rows"], data["rows"][use], data["inputs"][use], strict=True)
    ):
        identity, t, seat, _, n = view
        assert (row["i"], row["t"], row["seat"], len(row["legal"])) == (identity, t, seat, n)
        assert row["identity"] == digest.tobytes().hex() and len(row["views"]) == 64
        block = actions[:, offset : offset + n]
        offset += n
        combined = np.stack([block[ids].mean(axis=0, dtype=np.float64) for ids in GROUPS])
        assert combined.argmax(1).tolist() == row["picks"]
        assert row["checked"] == (j % 17 == 0 or row["gap"] < 0.001)
        assert row["width"] == max(1, min(24, 8192 // n))
        if not row["checked"]:
            assert row["batch"] == row["picks"]
        else:
            assert row["score_error"] < 0.001 and row["prior_error"] < 0.001
        tops = block.argmax(1).tolist()
        chosen = set(row["picks"] + tops)
        legal = row.pop("legal")
        moves = {str(k): legal[k] for k in sorted(chosen)}
        rows.append(dict(row, options=len(legal), top=tops, moves=moves, gains=gains[j].tolist()))
    meta.update(rows=rows, raw_sha256=sha(raw), baseline_error=gap)
    lines = json.loads(gzip.decompress(results))
    assert lines["source"] == meta["source"] and lines["engine"] == meta["engine"]
    assert lines["score"] == sha(raw) and lines["part"] == part and lines["model"] == SKETCH
    return dict(details=meta, replay=sha(results))


def pack(path, ref, src, parts):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for i in range(parts):
            raw = (src / f"score/part-{i:02}.npz").read_bytes()
            results = (src / f"roll/part-{i:02}.json.gz").read_bytes()
            if i == 0:
                archive.writestr("first.npz", raw)
            archive.writestr(f"roll/part-{i:02}.json.gz", results)
            record = save_block(ref, raw, results, i)
            archive.writestr(
                f"rows-{i:02}.json", json.dumps(record, allow_nan=False, separators=(",", ":"))
            )


def describe(r, it):
    stats = {}
    base = r["picks"][0]
    top = r["top"]
    moves = r["moves"]
    assert len(r["picks"]) == len(r["gains"]) == 4 and len(top) == 24 and top[0] == base
    assert all(0 <= k < r["options"] and str(k) in moves for k in top + r["picks"])
    assert r["checked"] or r["picks"] == r["batch"]
    stats["views_changed"] = np.mean([k != base for k in top[1:]])
    for name, indices in zip(ARMS[1:3], GROUPS[1:3], strict=True):
        stats[name + "_individual_change"] = np.mean([top[i] != base for i in indices[1:]])
    stats["different_view_pairs"] = np.mean([a != b for i, a in enumerate(top) for b in top[:i]])
    stats["view_structure"] = np.mean(
        [structure(moves[str(k)]) != structure(moves[str(base)]) for k in top[1:]]
    )
    scores = {}
    if len(set(r["picks"])) > 1:
        for k in sorted(set(r["picks"])):
            line = next(it)
            assert line["i"] == r["i"] and line["picks"][0] == k
            assert all(type(x) is int and x >= 0 for x in line["picks"])
            order = line["order"]
            assert sorted(order) == [0, 1, 2, 3]
            gain = 4 - order.index((order[0] + 2) % 4)
            net = gain if order[0] % 2 == r["seat"] % 2 else -gain
            assert line["net"] == net
            scores[k] = net
    for j, name in enumerate(ARMS):
        pick = r["picks"][j]
        stats[name + "_joint"] = r["gains"][j][0]
        if j == 0:
            continue
        stats[name + "_gain"] = r["gains"][j][0] - r["gains"][0][0]
        stats[name + "_control"] = r["gains"][j][1] - r["gains"][0][1]
        changed = pick != base
        different = structure(moves[str(pick)]) != structure(moves[str(base)])
        a, b = scores.get(pick, 0), scores.get(base, 0)
        stats[name + "_changed"] = changed
        stats[name + "_structure"] = different
        stats[name + "_net"] = a - b
        stats[name + "_structure_net"] = (a - b) if different else 0
        stats[name + "_suit_net"] = 0 if different else (a - b)
        for label, event in (
            ("first", lambda v: v > 0),
            ("up", lambda v: v == 3),
            ("down", lambda v: v == -3),
        ):
            stats[name + "_" + label] = int(event(a)) - int(event(b))
    return stats


def compare_prior(archive, receipt, part, info):
    """Match each visible input and the baseline log scores to the earlier independent forward."""
    meta = receipt["capture"]
    assert all(meta[k] == info[k] for k in ("part", "source", "engine", "torch", "numpy"))
    assert info["draw"] == meta["sha256"]
    assert info["model"] == dict(
        policy=meta["actors"]["u16824"]["policy"], file=meta["actors"]["u16824"]["sha256"]
    )
    assert info["excluded"] == [t for t in meta["excluded"] if t[0] % 4 == 1]
    assert info["names"] == [
        f"shift{i}-suits{p}" for i in range(4) for p in ("0123", "0132", "2103", "2130", "3102", "3120")
    ]
    buf = archive.read(f"scores-{part:02}.npz")
    assert sha(buf) == receipt["scores"]
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        rows = data["rows"]
        use = rows[:, 0] % 4 == 1
        kept = rows[rows[:, 0] % 4 != 0, 0] % 4 == 1
        old = np.column_stack((data["belief_u16824_joint"][kept], data["belief_control_joint"][kept]))
        for row, actual, feat in zip(info["rows"], rows[use], data["observations"][use], strict=True):
            i, t, seat, _, n = actual
            assert (row["i"], row["t"], row["seat"], row["options"]) == (i, t, seat, n)
            assert row["identity"] == feat.tobytes().hex()
    new = np.array([row["gains"][0] for row in info["rows"]])
    assert np.isfinite(new).all() and old.shape == new.shape
    return np.abs(new - old).max(axis=0)


def inspect(path, ref, parts, verify_only):
    stats, ids = [], []
    scalar = retakes = games = steps = repeat = excluded = 0
    mismatched = []
    gap = second = 0.0
    prior_errors = []
    counts = [0, 0, 0]
    candidates = 0
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(ref) as archive:
        receipts = json.loads(archive.read("manifest.json"))["records"]
        assert len(receipts) == PARTS and 0 < parts <= PARTS
        assert sorted(z.namelist()) == sorted(
            ["first.npz"]
            + [name for i in range(parts) for name in (f"rows-{i:02}.json", f"roll/part-{i:02}.json.gz")]
        )
        for part in range(parts):
            record = json.loads(z.read(f"rows-{part:02}.json"))
            info = record["details"]
            raw = z.read(f"roll/part-{part:02}.json.gz")
            assert sha(raw) == record["replay"]
            lines = json.loads(gzip.decompress(raw))
            assert (
                lines["score"] == info["raw_sha256"]
                and lines["part"] == part
                and lines["model"] == SKETCH
            )
            assert info["part"] == part and info["groups"] == GROUPS
            assert sorted([r["i"] for r in info["rows"]] + [i for i, _ in info["excluded"]]) == list(
                range(N * part + 1, N * (part + 1), 4)
            )
            if part == 0:
                rebuilt = save_block(ref, z.read("first.npz"), raw, part)
                for r, s in zip(rebuilt["details"]["rows"], info["rows"], strict=True):
                    np.testing.assert_allclose(r["gains"], s["gains"], rtol=1e-11, atol=1e-11)
                    r["gains"] = s["gains"]
                assert rebuilt == record
            prior_errors.append(compare_prior(archive, receipts[part], part, info))
            assert lines["source"] == info["source"] and lines["engine"] == info["engine"]
            assert len(set(lines["different"])) <= lines["repeats"] <= len(lines["results"])
            excluded += len(info["excluded"])
            it = iter(lines["results"])
            games += len(lines["results"])
            steps += sum(len(r["picks"]) for r in lines["results"])
            repeat += lines["repeats"]
            mismatched += lines["different"]
            gap = max(gap, info["baseline_error"])
            for r in info["rows"]:
                ids.append(r["i"])
                counts[r["i"] % 3] += 1
                candidates += r["options"]
                scalar += int(r["checked"])
                retakes += int(r["picks"] != r["batch"])
                second = max(second, r.get("score_error", 0.0))
                stats.append(describe(r, it))
            assert next(it, None) is None
    errors = np.max(prior_errors, axis=0)
    assert max(errors) < 0.01
    out = dict(
        deals=len(ids),
        stages=counts,
        candidates=candidates,
        prior_joint_errors=errors.tolist(),
        excluded=excluded,
        views=24 * len(ids),
        baseline_error=gap,
        scalar=scalar,
        retakes=retakes,
        score_error=second,
        continuations=games,
        actions=steps,
        repeats=repeat,
        different=mismatched,
    )
    if verify_only:
        return out
    x = np.array([list(row.values()) for row in stats], dtype=np.float64)
    assert np.isfinite(x).all() and all(list(row) == list(stats[0]) for row in stats)
    means = paired_sums(np.array(ids), x, SEED) / len(x)

    def stat(k):
        return [float(means[0, k]), *np.quantile(means[1:, k], [0.025, 0.975]).tolist()]

    out["scores"] = {key: stat(k) for k, key in enumerate(stats[0])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("belief", type=Path, help="prior scorecards ZIP with the original first block")
    p.add_argument("--parts", type=int, default=PARTS)
    p.add_argument("--pack", type=Path, nargs=2, metavar=("RUN", "RAW_BELIEFS"))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("use Python without -O")
    if args.pack:
        pack(args.archive, args.pack[1], args.pack[0], args.parts)
    print(
        json.dumps(
            inspect(args.archive, args.belief, args.parts, args.verify_only), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
