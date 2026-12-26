"""Steered copies of one checkpoint against DanLM, with a log of every move.

The batched DanLM evaluator (``eval.danlm.batched_arena``: same deals, seats,
referee and scoring as the standard evaluation) with two additions per arm:
our seats play the checkpoint steered along one direction (``eval.steering``),
and every round's moves are written out so play style can be counted.

    python -m eval.danlm.style_arena run --checkpoint CKPT.slim.pt \\
        --directions DIRECTIONS.npz --arms base s03:0.5 s04:0.5 \\
        --deals 200 --output-dir OUT [--device cpu]
    python -m eval.danlm.style_arena stats OUT [OUT2 ...] --output summary.json

An arm is ``base`` (the unchanged checkpoint) or ``NAME:ALPHA``. ``run`` writes
``OUT/<arm>.json`` (the standard duplicate report, usable with ``eval.paired``)
and ``OUT/<arm>.moves.jsonl.gz`` (one round per line: seats, rewards, starting
hands, and every play with who led; at our decisions with a choice, ``b`` is
what the unsteered model would have played when that differs). ``stats`` reads
one or more such directories (shards of the same arms may be split by
``--deal-offset``) and prints per-arm strength, the paired difference from
``base`` on the same deals, and style statistics with a split-half check.

Needs DanLM (macOS ARM64). Evaluation only; nothing in training reads this.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import gd
from eval.danlm.arena import LockstepRound
from eval.duplicate import bootstrap_blocks

BOMBS = ("Bomb", "StraightFlush", "JokerBomb")
BIG_JOKER = 53
STYLE_KEYS = ("differ", "bombs", "bomb_early", "lead_single", "lead_pair", "lead_straight",
              "lead_fh", "lead_cards", "pass_opp", "bomb_opp", "over_partner", "bj_early")


def _move(action) -> list:
    kind = "Pass" if action.is_pass else getattr(action.type, "name", str(action.type)).split(".")[-1]
    return [kind, [int(c) for c in action.cards]]


class MoveLogRound(LockstepRound):
    """``LockstepRound`` that also keeps every play applied to the mirror."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.steps: list[dict] = []
        self.start_hands: list[list[int]] | None = None

    def apply_ours(self, action) -> None:
        state = self.state
        if state.phase == gd.Phase.Play:
            seat = int(state.to_move)
            if self.start_hands is None:
                self.start_hands = [[int(c) for c in state.hand(s)] for s in range(4)]
            step = {"s": seat, "a": _move(action), "lead": bool(state.top_is_open)}
            if self.seat_kind[seat] == "ours":
                policy = self.our_policy
                actions = getattr(policy, "last_actions", None)
                if actions is None or len(actions) < 2:
                    step["f"] = 1                      # no choice
                else:
                    base = getattr(policy, "last_base", None)
                    if base is not None and actions[base] is not action:
                        step["b"] = _move(actions[base])
                policy.last_actions = None
            self.steps.append(step)
        super().apply_ours(action)

    def extra_record(self) -> dict:
        return {"level": self.level, "hands": self.start_hands, "steps": self.steps}


# -- run ----------------------------------------------------------------------------


def parse_arm(text: str) -> tuple[str, str | None, float]:
    """``base`` or ``NAME:ALPHA`` -> (file stem, direction name, alpha)."""
    if text == "base":
        return "base", None, 0.0
    name, _, alpha = text.partition(":")
    if not name or not alpha:
        raise ValueError(f"arm {text!r}: expected 'base' or NAME:ALPHA")
    return f"{name}-a{float(alpha):g}", name, float(alpha)


def run(args) -> None:
    from eval.danlm import batched_arena

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = [parse_arm(a) for a in args.arms]
    if any(name for _, name, _ in arms) and not args.directions:
        raise SystemExit("steered arms need --directions")
    for stem, _, _ in arms:
        for path in (out / f"{stem}.json", out / f"{stem}.moves.jsonl.gz"):
            if path.exists():
                raise SystemExit(f"Refusing to replace {path}")
    for stem, name, alpha in arms:
        records: list[dict] = []
        steer = None if name is None else (args.directions, name, alpha)
        report = batched_arena.run_duplicate(
            args.checkpoint, args.deals, args.seed, args.danlm, args.workers,
            args.tribute_fraction, device=args.device, slots=args.slots,
            deal_offset=args.deal_offset, steer=steer, round_cls=MoveLogRound,
            records_out=records)
        report["arm"] = stem
        (out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
        with gzip.open(out / f"{stem}.moves.jsonl.gz", "wt") as sink:
            for r in sorted(records, key=lambda r: (int(r["id"].split("/")[0][5:]), r["id"])):
                deal, seating = r["id"].split("/")
                row = {"arm": stem, "deal": args.deal_offset + int(deal[5:]), "seating": seating,
                       "status": r["status"], "seats": r["seats"], "rewards": r["rewards"],
                       "level": r["level"], "hands": r["hands"], "steps": r["steps"]}
                sink.write(json.dumps(row, separators=(",", ":")) + "\n")
        lo, hi = report["levels_per_round_ci95"]
        print(f"{stem:16s} {report['levels_per_round']:+.4f} [{lo:+.3f}, {hi:+.3f}] over "
              f"{report['scored_deals']} deals, {report['elapsed_seconds']:.0f} s", flush=True)


# -- stats --------------------------------------------------------------------------


def _rank_key(move: list, level: int) -> tuple:
    """A play up to suits: type plus rank multiset, the wild card kept apart."""
    wild = level * 4 + 1
    kind, cards = move
    return kind, tuple(sorted(100 if c == wild else (c if c >= 52 else c // 4) for c in cards))


def count_round(record: dict, c: Counter) -> None:
    """Add one round's style counts for our seats to ``c``."""
    level = record["level"]
    ours = [kind == "ours" for kind in record["seats"]]
    team = 0 if ours[0] else 1
    c["rounds"] += 1
    c["net"] += record["rewards"][team]
    hands = [list(h) for h in record["hands"] or [[], [], [], []]]
    top = None                                   # seat holding the trick
    for step in record["steps"]:
        seat, (kind, cards) = step["s"], step["a"]
        if step["lead"]:
            top = None
        if ours[seat]:
            held = len(hands[seat])
            forced = bool(step.get("f"))
            if not forced:
                c["decisions"] += 1
                if "b" in step and _rank_key(step["b"], level) != _rank_key(step["a"], level):
                    c["differ"] += 1
            if kind in BOMBS:
                c["bombs"] += 1
                c["bombs_early"] += held >= 20
            if top is None:
                c["leads"] += 1
                c["lead_" + ("Bomb" if kind in BOMBS else kind)] += 1
                c["lead_cards"] += len(cards)
            elif not forced:
                if top % 2 != seat % 2:
                    c["facing_opp"] += 1
                    c["pass_opp"] += kind == "Pass"
                    c["bomb_opp"] += kind in BOMBS
                else:
                    c["facing_partner"] += 1
                    c["over_partner"] += kind != "Pass"
            if kind == "Single" and cards[0] == BIG_JOKER:
                c["big_joker"] += 1
                c["big_joker_early"] += held >= 20
        if kind != "Pass":
            top = seat
            for card in cards:
                hands[seat].remove(card)


def style(c: Counter) -> dict:
    """Rates from ``count_round`` counts (percent, except bombs and lead_cards per round/lead)."""
    def pct(a: str, b: str) -> float:
        return 100.0 * c[a] / max(c[b], 1)

    return {"differ": pct("differ", "decisions"), "bombs": c["bombs"] / max(c["rounds"], 1),
            "bomb_early": pct("bombs_early", "bombs"), "lead_single": pct("lead_Single", "leads"),
            "lead_pair": pct("lead_Pair", "leads"), "lead_straight": pct("lead_Straight", "leads"),
            "lead_fh": pct("lead_FullHouse", "leads"),
            "lead_cards": c["lead_cards"] / max(c["leads"], 1),
            "pass_opp": pct("pass_opp", "facing_opp"), "bomb_opp": pct("bomb_opp", "facing_opp"),
            "over_partner": pct("over_partner", "facing_partner"),
            "bj_early": pct("big_joker_early", "big_joker")}


def load_moves(directories: list[str]) -> dict[str, list[dict]]:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for directory in directories:
        for path in sorted(Path(directory).glob("*.moves.jsonl.gz")):
            with gzip.open(path, "rt") as source:
                for line in source:
                    record = json.loads(line)
                    if record["status"] == "ok":
                        by_arm[record["arm"]].append(record)
    return by_arm


def summarize(by_arm: dict[str, list[dict]], base: str = "base", samples: int = 5000) -> dict:
    """Per arm: rounds, net, style, paired difference from ``base`` by deal, split-half style."""
    rng = np.random.default_rng(0)

    def team_reward(r: dict) -> int:
        return r["rewards"][0 if r["seats"][0] == "ours" else 1]

    base_reward = {(r["deal"], r["seating"]): team_reward(r) for r in by_arm.get(base, [])}
    out = {}
    for arm, records in by_arm.items():
        counts, halves = Counter(), (Counter(), Counter())
        for r in records:
            count_round(r, counts)
            count_round(r, halves[r["deal"] % 2])
        row = {"rounds": counts["rounds"], "net": counts["net"] / max(counts["rounds"], 1),
               "style": style(counts), "style_halves": [style(h) for h in halves]}
        out[arm] = row
        if base_reward and arm != base:
            by_deal: dict[int, float] = defaultdict(float)
            legs = 0
            for r in records:
                key = (r["deal"], r["seating"])
                if key in base_reward:
                    by_deal[r["deal"]] += team_reward(r) - base_reward[key]
                    legs += 1
            if not legs:
                continue
            x = np.asarray(list(by_deal.values()), np.float64)
            boots = np.empty(samples)
            for block in bootstrap_blocks(samples, len(x)):
                picks = rng.integers(0, len(x), size=(len(boots[block]), len(x)))
                boots[block] = x[picks].sum(1) / legs
            row["paired_vs_base"] = {"mean": float(x.sum() / legs), "legs": legs,
                                     "ci95": [float(np.percentile(boots, 2.5)),
                                              float(np.percentile(boots, 97.5))]}
    # Do two halves of the deals agree on how each arm departs from base?
    arms = [a for a in out if a != base]
    if base in out and len(arms) >= 3:
        consistency = {}
        for key in STYLE_KEYS:
            a, b = ([out[arm]["style_halves"][h][key] - out[base]["style_halves"][h][key]
                     for arm in arms] for h in (0, 1))
            if np.std(a) > 0 and np.std(b) > 0:
                consistency[key] = float(np.corrcoef(a, b)[0, 1])
        out["_split_half_correlation"] = consistency
    return out


def stats(args) -> None:
    summary = summarize(load_moves(args.directories), args.base)
    print(f"{'arm':16s} {'rounds':>6s} {'net':>7s} {'vs base [95%]':>24s} "
          + " ".join(f"{k[:9]:>9s}" for k in STYLE_KEYS))
    for arm, row in summary.items():
        if arm.startswith("_"):
            continue
        paired = row.get("paired_vs_base")
        diff = (f"{paired['mean']:+.3f} [{paired['ci95'][0]:+.2f},{paired['ci95'][1]:+.2f}]"
                if paired else "")
        print(f"{arm:16s} {row['rounds']:6d} {row['net']:+7.3f} {diff:>24s} "
              + " ".join(f"{row['style'][k]:9.2f}" for k in STYLE_KEYS))
    if "_split_half_correlation" in summary:
        print("split-half correlation across arms: "
              + ", ".join(f"{k} {v:+.2f}" for k, v in summary["_split_half_correlation"].items()))
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
        print("written", args.output)


def main(argv: list[str] | None = None) -> None:
    from eval.danlm import arena

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--checkpoint", required=True, help="a greedy history_ppo checkpoint")
    p.add_argument("--directions", help="eval.steering .npz with the named unit vectors")
    p.add_argument("--arms", nargs="+", required=True, help="'base' or NAME:ALPHA")
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--deal-offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026111001)
    p.add_argument("--tribute-fraction", type=float, default=0.5)
    p.add_argument("--danlm", default=arena.DEFAULT_DANLM_CHECKPOINT)
    p.add_argument("--device", default="mps")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=run)
    p = sub.add_parser("stats")
    p.add_argument("directories", nargs="+")
    p.add_argument("--base", default="base")
    p.add_argument("--output")
    p.set_defaults(func=stats)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
