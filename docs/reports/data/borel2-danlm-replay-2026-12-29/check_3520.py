"""Check the single Theorem length mismatch against archived summaries and local action traces."""

import argparse
import gzip
import json
from pathlib import Path

from check_trace import actions, replay
from finals import ACTOR, COMMON, EARLY_ENGINE, EARLY_SOURCE, FAST_SOURCE, IDS


SOURCES = {
    "19": EARLY_SOURCE,
    "past": "9ed1702d3c231c860f3c4b7ac370af6b52bdb099db9505ec56220aef8f0c1271",
    "new": FAST_SOURCE,
}
RECORDED = "7b0e9a05082d014158877ba69442b086062d1b78608e06944049b80cd310b40b"
VERSIONS = [
    f"{src}-{v}-{mode}"
    for v in ("214", "216")
    for src in SOURCES
    for mode in (("default", "flip") if src == "19" else ("default", "compatible"))
] + ["new-216-flip"]
VERSIONS += [f"19-214-{mode}" for mode in ("scalar", "avx", "sse", "avx2")]
BATCHES = ["8567b77-cached", "8567b77-batch8", "8567b77-scalar", "current"]


def pack(raw):
    def read(name):
        item = json.loads((raw / (name + ".json")).read_text())
        if name in BATCHES:
            item.pop("checkpoint")
        return item

    return {k: read(k) for k in VERSIONS + BATCHES}


def check(rows, engine):
    assert set(rows) == set(VERSIONS + BATCHES)
    batch = rows[BATCHES[0]]
    for k in BATCHES:
        report = rows[k]
        count = 1 if k.endswith("scalar") else 8
        assert report["source_sha256"] == (RECORDED if k == "current" else FAST_SOURCE)
        assert report["engine_digest"] == COMMON["engine_digest"]
        assert report["checkpoint_sha256"] == ACTOR["Theorem"] and report["policy_id"] == IDS["Theorem"]
        assert report["danlm_weights_sha256"] == COMMON["danlm_weights_sha256"]
        assert report["deal_offset"] == 3520 and report["deals"] == report["scored_deals"] == count
        assert report["seed"] == 2026111001 and report["tribute_fraction"] == 0.5
        settings = report["evaluator"]
        assert settings["device"] == "cpu" and settings["torch_threads"] == settings["workers"] == 1
        assert settings.get("batch_size", 1) == count
        assert settings.get("danlm_cache", False) == (k in (BATCHES[0], "current"))
        if count == 8:
            assert report["deal_set_sha256"] == batch["deal_set_sha256"]
        for a, b in zip(report["per_deal"], batch["per_deal"][:count], strict=True):
            assert a["deal"] == b["deal"] and a["score"] == b["score"]
            for x, y in zip(a["legs"], b["legs"], strict=True):
                assert {key: v for key, v in x.items() if key != "action_indices"} == y
    leg = rows["current"]["per_deal"][0]["legs"][1]
    assert leg["reward"] == 1 and leg["decisions"] == len(leg["action_indices"]) == 76
    if engine:
        from eval.danlm.pure_arena import generate_deals, replay as replay_batch

        deal = generate_deals(3521, 2026111001, 0.5)[-1]
        assert replay_batch(rows["current"])["legs"] == 16
    natural = actions(rows["new-216-default"])
    alternative = actions(rows["new-216-flip"])
    assert natural[:55] == alternative[:55] and natural[55] != alternative[55]
    gaps = []
    for k in VERSIONS:
        source, version, mode = k.split("-")
        t = rows[k]
        assert t["source"] == SOURCES[source]
        assert t["capability"] == ("DEFAULT" if mode == "scalar" else "AVX2")
        assert t["engine"] == (EARLY_ENGINE if source == "19" else COMMON["engine_digest"])
        assert t["checkpoint"] == batch["checkpoint_id"] and t["policy"] == IDS["Theorem"]
        assert t["torch"] == {"214": "2.14.0+cpu", "216": "2.16.0+cpu"}[version]
        assert (t["deal"], t["leg"], t["seed"]) == (3520, 1, 2026111001)
        flip = mode == "flip"
        assert t["flip"] == (55 if flip else None) and actions(t) == (alternative if flip else natural)
        r = t["result"]
        assert r["decisions"] == len(t["decisions"]) == (81 if flip else 76)
        assert r["order"] == ([3, 0, 2, 1] if flip else [3, 2, 0, 1]) and r["returns"] == [-1, 1, -1, 1]
        p = t["decisions"][55]
        assert (p["seat"], p["side"], p["choice"], p["other"], p["n"]) == (2, "danlm", 0, 26, 58)
        assert p["play"][0] == "Single" and p["play"][-1] == ([39] if flip else [4])
        assert min(row["gap"] for row in t["decisions"] if "gap" in row) == p["gap"] > 0
        gaps.append(p["gap"])
        if engine:
            indices = replay(t, deal)
            if not flip:
                assert indices == leg["action_indices"]
    print(
        json.dumps(
            dict(
                traces=len(gaps),
                gap=[min(gaps), max(gaps)],
                steps=[len(natural), len(alternative)],
                recorded=rows["current"]["decisions"],
                engine=engine,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--engine", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    values = pack(args.pack) if args.pack else json.loads(gzip.decompress(args.traces.read_bytes()))
    check(values, args.engine)
    if args.pack:
        data = json.dumps(values, allow_nan=False, separators=(",", ":")).encode()
        with args.traces.open("xb") as out:
            out.write(gzip.compress(data, mtime=0))
