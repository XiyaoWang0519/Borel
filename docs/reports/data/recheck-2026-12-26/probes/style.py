"""Recount report 109 from the two original duplicate-deal logs, without inference.

python style.py --root .work > style.json
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BOMBS = {"Bomb", "StraightFlush", "JokerBomb"}
STYLE = {
    "bombs": ("bomb", "rounds"), "bomb_early": ("early", "bomb"),
    "lead_single": ("Single", "lead"), "lead_pair": ("Pair", "lead"),
    "lead_straight": ("Straight", "lead"), "lead_fh": ("FullHouse", "lead"),
    "lead_cards": ("cards", "lead"), "pass_opp": ("passed", "opp"),
    "bomb_opp": ("bombed", "opp"), "over_partner": ("over", "partner"),
    "bj_early": ("early_joker", "joker"),
}


def counts(row: dict) -> Counter:
    seat = int(row["seats"][0] != "ours")
    assert row["status"] == "ok" and row["seating"] == "ab"[seat]
    # Recorder increments this only for the mover's non-forced choices with a
    # view, comparing the *index* selected on the very same usable action list.
    c = Counter(rounds=1, net=row["rewards"][seat], changed=row["argmax_mismatch"])
    remaining = list(map(len, row["hands"]))
    top = None
    wild = 4 * row["level"] + 1

    def ranks(cards):
        return sorted(100 if x == wild else x if x >= 52 else x // 4 for x in cards)

    for s in row["steps"]:
        kind, cards = s["a"]
        who = s["s"]
        if s.get("lead"):
            top = None
        assert (who % 2 == seat) == (s["w"] == "o")
        if who % 2 == seat:
            early = remaining[who] >= 20
            if s.get("m"):
                m = s["m"]
                assert not s.get("f") and m["k"] > 1 and 0 <= m["argmax"] < m["k"]
                c["choices"] += 1
                old_kind, old_cards, _ = m["top"][0]
                c["old_kind"] += old_kind != kind
                c["old"] += old_kind != kind or ranks(cards) != ranks(old_cards)
            if kind in BOMBS:
                c["bomb"] += 1
                c["early"] += early
            if top is None:
                c["lead"] += 1
                c[kind] += 1
                c["cards"] += len(cards)
            elif not s.get("f"):
                if top % 2 != seat:
                    c["opp"] += 1
                    c["passed"] += kind == "Pass"
                    c["bombed"] += kind in BOMBS
                else:
                    c["partner"] += 1
                    c["over"] += kind != "Pass"
            if kind == "Single" and cards[0] == 53:
                c["joker"] += 1
                c["early_joker"] += early
        remaining[who] -= len(cards)
        if kind != "Pass":
            top = who
    assert 0 <= c["changed"] <= c["choices"]
    return c


def interval(point: float, samples: np.ndarray) -> list:
    return [round(float(i), 7) for i in (point, *np.quantile(samples, [.025, .975]))]


def recount(path: Path, deals: int, reference: dict | None = None) -> dict:
    data = defaultdict(dict)
    sha = hashlib.sha256()
    with path.open("rb") as rows:
        for line in rows:
            sha.update(line)
            r = json.loads(line)
            rec = data[r["arm"]]
            key = (r["deal"], r["seating"])
            assert key not in rec
            rec[key] = counts(r)
    arms = list(data)
    if reference:
        assert set(arms) == set(reference)
    expected = {(i, s) for i in range(deals) for s in "ab"}
    assert all(set(rec) == expected for rec in data.values())
    # Pool the two seatings before sampling. Share the 5,000 draws across
    # all arms. For fractions use the ratio of pooled counts in each draw.
    rng = np.random.default_rng(20261226)
    weights = rng.multinomial(deals, np.full(deals, 1 / deals), size=5000).astype(float)
    halves = np.stack([np.arange(deals) % 2 == i for i in range(2)]).astype(float)
    by_deal = {}
    keys = {k for rec in data.values() for x in rec.values() for k in x}
    for key in keys:
        by_deal[key] = np.array([[rec[i, "a"][key] + rec[i, "b"][key] for rec in data.values()]
                                 for i in range(deals)], dtype=float)
    result = {"sha256": sha.hexdigest(), "deals": deals, "arms": {}}
    totals = {k: v.sum(0) for k, v in by_deal.items()}
    assert totals["changed"][arms.index("base")] == 0
    net = by_deal["net"] / 2
    delta = net - net[:, [arms.index("base")]]
    paired = weights @ delta / deals
    flips = 100 * weights @ by_deal["changed"] / (weights @ by_deal["choices"])
    rates = 100 * totals["changed"] / totals["choices"]
    for j, arm in enumerate(arms):
        x = {k: int(totals[k][j]) for k in ("choices", "changed", "old", "old_kind")}
        x["change_pct"] = interval(rates[j], flips[:, j])
        x["net"] = float(net[:, j].mean())
        x["net_vs_base"] = interval(delta[:, j].mean(), paired[:, j])
        result["arms"][arm] = x
        if reference:
            assert abs(reference[arm]["net"] - x["net"]) < 1e-8
            assert abs(reference[arm]["differ"] - 100 * x["old"] / x["choices"]) <= .000051
    if not reference:
        return result

    # Preserve the original eleven features. Neither the old nor the new
    # disagreement measure enters the style PCA.
    full, split = [], []
    for k, (num, denom) in STYLE.items():
        scale = 1 if k in ("lead_cards", "bombs") else 100
        v = scale * totals[num] / totals[denom]
        assert np.allclose(v, [reference[a][k] for a in arms], atol=.000051, rtol=0)
        full.append(v)
        split.append(scale * (halves @ by_deal[num]) / (halves @ by_deal[denom]))
    split.append(100 * (halves @ by_deal["changed"]) / (halves @ by_deal["choices"]))
    for alpha in ("0.5", "1.0"):
        take = [i for i, a in enumerate(arms) if a.endswith("-a" + alpha)]
        assert len(take) == 12
        corr = np.corrcoef(np.array(full)[:, take])
        eig = np.linalg.eigvalsh(corr)[::-1]
        records = [result["arms"][arms[i]] for i in take]
        result[alpha] = {
            "pca_share": (eig[:3] / eig.sum()).round(7).tolist(),
            "corr_pass_opp": dict(zip(STYLE, corr[list(STYLE).index("pass_opp")].round(6).tolist())),
            "even_odd_r": {k: round(float(np.corrcoef(v[:, take])[0, 1]), 6)
                           for k, v in zip([*STYLE, "change_pct"], split, strict=True)},
            "net_ci_includes_zero": sum(x["net_vs_base"][1] <= 0 <= x["net_vs_base"][2] for x in records),
            "abs_net_delta_at_most_0.05": sum(abs(x["net_vs_base"][0]) <= .05 for x in records),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    folder = "latent-style-2026-12-03"
    root = parser.parse_args().root / folder
    ref = json.loads((Path(__file__).resolve().parents[2] / folder / "summary.json").read_text())["results"]
    out = {
        "method": "Triples are estimate and pointwise 95% paired deal bootstrap limits (5000 draws, seed 20261226).",
        "changed": "Recorded individual base argmax index differs from played index on the arm's own trajectory.",
        "old": "Legacy suit-group mass winner vs played rank signature. old_kind counts type differences within old.",
        "pilot": recount(root / "calib.jsonl", 40),
        "main": recount(root / "main.jsonl", 200, ref),
    }
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
