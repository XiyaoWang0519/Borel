"""Pack the local duplicate reports or recheck a standalone compact archive with NumPy."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

SEED = 2026122901
N = 4000
OLD = "9ed1702d3c231c860f3c4b7ac370af6b52bdb099db9505ec56220aef8f0c1271"
NEW = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
COMMON = dict(
    mode="duplicate",
    seed=2026111001,
    deals=N,
    tribute_fraction=0.5,
    deal_offset=0,
    scored_deals=N,
    round_legs=N * 2,
    excluded_deals_mirror_failed=0,
    excluded_deal_ids=[],
    failed_legs_by_kind={},
    referee="gd (house rules)",
    danlm="DanLM v1 weights run by eval.danlm.pure",
    evaluator=dict(backend="eval.danlm.pure_arena", device="cpu", workers=4, torch_threads=1),
    engine_digest="2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6",
    deal_set_sha256="c6ae10a04ae231ba51aaf181c453ebcd768cfe1b5644e99bdc544294bf30941e",
    danlm_weights_sha256="5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244",
)
POLICY = {
    "u12028": "ffe9ef5246ded22ade3b08d178db308ec5013c4046f404783c6d0b235d84d28f",
    "u13268": "90bcd98684d988311e6bc7bca8a2c43649f7b7421eef60cf6187a271b9376af0",
    "u14632": "70743253525eff22ff9dde87e7f04e8e37c0be5a7bca4112c90edcef7bd80b97",
    "u16120": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "u16824": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "average": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
}
POLICY["replay"] = POLICY["u16120"]
FILES = {
    "u12028": "34185de2ad70970b62e56de766f806cd6724a0bf68b92a0128f1baf184b1d3cf",
    "u13268": "ac7c13268f7ad1536419ca4aa53f6c7e676913ca7a94606a48e0fa531b73fd25",
    "u14632": "a1844c3e5f605527bac4af0d7c59e98125d31c6f7564017b5fc77e12e8693e20",
    "u16120": "2b3e2d2914307efe383a0dcb8cacf394d941f0562c6406396140a293e34622d2",
    "average": "17824ad09f6b3cde743ea1d4d25e01c780c4858d41751336ddffb2923d393633",
    "u16824": "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631",
    "replay": "af70d7e0ec43bb11e9c4ea36f79a34b3b02a57b248d96687a671e157693c80a6",
}
ARCHIVED = ("u12028", "u13268", "u14632", "u16120")
KINDS = ("none", "single", "double", "anti")


def deal_check() -> list[bool]:
    """Reconstruct the ordered hands and the initial tribute draw, without a built engine."""
    rng = random.Random(COMMON["seed"])
    specs = []
    for _ in range(N):
        deck = [card for card in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        level = rng.randrange(13)
        if rng.random() < 0.5:
            order = list(range(4))
            rng.shuffle(order)
            leader = -1
        else:
            order, leader = [-1] * 4, rng.randrange(4)
        specs.append([hands, level, [level, level], -1, leader, order])
    digest = hashlib.sha256(json.dumps(specs, separators=(",", ":")).encode()).hexdigest()
    assert digest == COMMON["deal_set_sha256"]
    return [s[4] == -1 for s in specs]


def check(name: str, r: dict) -> np.ndarray:
    assert r["checkpoint_sha256"] == FILES[name]
    assert r["policy_id"] == POLICY[name] and r["source_sha256"] == (OLD if name in ARCHIVED else NEW)
    assert r.get("wild_usage", "all") == "all" and len(r["shards"]) == 20
    for i, s in enumerate(r["shards"]):
        assert s["deal_offset"] == i * 200 and s["deals"] == 200 and s["elapsed_seconds"] > 0
    assert np.isclose(sum(s["elapsed_seconds"] for s in r["shards"]), r["elapsed_seconds"])
    rows = np.array(r["legs"])
    assert rows.shape == (N, 2, 2) and rows.dtype.kind == "i"
    reward, actions = rows[:, :, 0], rows[:, :, 1]
    assert np.all((1 <= abs(reward)) & (abs(reward) <= 3))
    assert np.all((actions > 0) & (actions <= 2000)) and actions.sum() == r["decisions"]
    if name in ARCHIVED:
        assert "declared_wild" not in r
    else:
        declared = np.array(r["declared_wild"])
        assert declared.shape == (N, 2) and declared.dtype.kind == "i"
        assert np.all((declared >= 0) & (declared <= actions))
        assert declared.sum() == r["danlm_declared_wild_choices"]
    assert reward.mean() == r["levels_per_round"] and (reward > 0).mean() == r["round_win_rate"]
    return reward


def pack(root: Path, names: list[str]) -> dict:
    import gd
    from eval.danlm.results import checked_rows
    from eval.danlm.rounds import generate_deals, tribute_kind
    from eval.duplicate import deal_set_sha256

    work = root / ".work"
    out = work / "borel2-avg2-danlm-20261229/results"
    paths = {k: work / "borel2-formal-20261221/live" / k / "merged.json" for k in ARCHIVED}
    paths.update(
        u16824=work / "borel2-u16824-20261229/results/merged.json",
        average=out / "average/merged.json",
        replay=out / "late/merged.json",
    )
    specs = generate_deals(N, COMMON["seed"], COMMON["tribute_fraction"])
    assert deal_set_sha256(specs) == COMMON["deal_set_sha256"]
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    state = gd.MatchState()
    categories = []
    for deal in specs:
        engine.set_deal(state, deal)
        categories.append(tribute_kind(deal, state))
    records = {}
    for name in names:
        data = paths[name].read_bytes()
        report = json.loads(data)
        for key, value in COMMON.items():
            assert report[key] == value, (name, key)
        rows = checked_rows(report)
        assert [r["tribute"] for r in rows] == categories and all(r["scored"] for r in rows)
        assert all(not leg["failure"] and not leg["divergences"] for r in rows for leg in r["legs"])
        if name not in ARCHIVED:
            assert (
                sum(g["danlm_declared_wild"] for r in rows for g in r["legs"])
                == report["danlm_declared_wild_choices"]
            )
        selected = (
            "policy_id",
            "source_sha256",
            "checkpoint_sha256",
            "checkpoint_id",
            "shards",
            "elapsed_seconds",
            "decisions",
            "levels_per_round",
            "round_win_rate",
            "by_tribute",
        )
        item = {k: report[k] for k in selected}
        item["file_sha256"] = hashlib.sha256(data).hexdigest()
        item["wild_usage"] = report.get("wild_usage", "all")
        item["legs"] = [[[g["reward"], g["decisions"]] for g in r["legs"]] for r in rows]
        if name not in ARCHIVED:
            item["declared_wild"] = [[g["danlm_declared_wild"] for g in r["legs"]] for r in rows]
            item["danlm_declared_wild_choices"] = report["danlm_declared_wild_choices"]
        check(name, item)
        records[name] = item
    return dict(common=COMMON, tribute=categories, records=records)


def columns(x: np.ndarray) -> np.ndarray:
    values = [x, x > 0, x >= 2, x == 3, x <= -2, x == -3]
    values = np.stack(values, axis=-1).mean(axis=1)
    net, first, win2, up, lose2, down = values.T
    # One level for winning the lead, plus one for each threshold reached.
    np.testing.assert_array_equal(net, 2 * first - 1 + win2 + up - lose2 - down)
    return np.column_stack((values, (x == 1).mean(1), (x == -1).mean(1)))


KEYS = ("net", "first", "win_2plus", "double_up", "lose_2plus", "double_down", "win_one", "lose_one")


def bootstrap(values: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    n, width = values.shape
    draws = np.empty((10_000, width))
    for block in np.split(draws, 100):
        ix = rng.integers(n, size=(len(block), n))
        # All columns in one draw use exactly the same deals.
        counts = np.bincount(
            (ix + n * np.arange(len(block))[:, None]).ravel(), minlength=n * len(block)
        ).reshape(len(block), n)
        block[:] = counts @ values / n
    return draws


def interval(values: np.ndarray) -> dict:
    lo, hi = np.quantile(bootstrap(values), [0.025, 0.975], axis=0)
    return {
        key: [float(a), float(b), float(c)]
        for key, a, b, c in zip(KEYS, values.mean(0), lo, hi, strict=True)
    }


def joint_band(matrices: dict, reference: str) -> dict:
    """Post hoc family of net comparisons with u16824, one shared error radius."""
    names = (*ARCHIVED[:-1], reference, "average")
    delta = np.column_stack([matrices["u16824"][:, 0] - matrices[k][:, 0] for k in names])
    means = delta.mean(0)
    radius = float(np.quantile(np.abs(bootstrap(delta) - means).max(1), 0.95))
    return {
        key: [float(v), float(v - radius), float(v + radius)]
        for key, v in zip(names, means, strict=True)
    }


def analyze(data: dict, *, partial: bool = False) -> dict:
    assert data["common"] == COMMON
    records = data["records"]
    assert set(records) <= POLICY.keys() and set(ARCHIVED) <= set(records)
    if not partial:
        assert records.keys() == POLICY.keys()
    kinds = np.asarray(data["tribute"])
    assert set(kinds) == set(KINDS)
    np.testing.assert_array_equal(kinds != "none", deal_check())
    summaries, raw, matrices = {}, {}, {}
    for name, r in records.items():
        raw[name] = check(name, r)
        for k in KINDS:
            subset = raw[name][kinds == k]
            assert r["by_tribute"][k] == {"deals": len(subset), "levels_per_round": subset.mean()}
        matrices[name] = columns(raw[name])
        summaries[name] = interval(matrices[name])
    reference = "replay" if "replay" in records else "u16120"
    diff, tribute = {}, {}
    for name in ("u12028", "u13268", "u14632", "u16824", "average"):
        if name not in records:
            continue
        delta = matrices[name] - matrices[reference]
        diff[name] = interval(delta)
        if name not in ARCHIVED:
            assert (
                abs(
                    2 * delta[:, 1].mean()
                    + delta[:, 2:4].mean(0).sum()
                    - delta[:, 4:6].mean(0).sum()
                    - delta[:, 0].mean()
                )
                < 1e-12
            )
            tribute[name] = {k: interval(delta[kinds == k])["net"] for k in KINDS}
    result = dict(
        reference=reference,
        units={k: int(sum(kinds == k)) for k in KINDS},
        levels=summaries,
        minus_reference=diff,
        net_by_tribute=tribute,
    )
    if "u16824" in records and "average" in records:
        result["u16824_joint_band"] = joint_band(matrices, reference)
        result["average_minus_u16824"] = interval(matrices["average"] - matrices["u16824"])
    result["u16824_vs_earlier"] = {
        name: interval(matrices["u16824"] - matrices[name])
        for name in ARCHIVED[:-1]
        if "u16824" in matrices
    }
    if "replay" in records:
        mismatch = np.array(records["replay"]["legs"]) != np.array(records["u16120"]["legs"])
        result["replay_mismatch"] = dict(
            rewards=int(mismatch[..., 0].sum()), decisions=int(mismatch[..., 1].sum())
        )
        result["all_replay_differences"] = np.argwhere(mismatch.any(axis=2)).tolist()
        if mismatch.any():
            result["minus_old"] = {
                k: interval(matrices[k] - matrices["u16120"])
                for k in ("replay", "average", "u16824")
                if k in records
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pack", type=Path, help="local checkout root with finished merged reports")
    parser.add_argument(
        "--only", nargs="+", choices=tuple(POLICY), help="subset for validation during collection"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("checks require ordinary Python without -O")
    if args.pack:
        data = pack(args.pack, args.only or list(POLICY))
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    result = analyze(data, partial=bool(args.only))
    if args.pack:
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        with args.archive.open("xb") as out:
            out.write(gzip.compress(raw, mtime=0))
    print(json.dumps(result, indent=2, allow_nan=False))
