"""Head-to-head duplicate: a today's-rules checkpoint (team A) against the old main line (team B).

    python h2h.py A.pt B.pt OUT.json [--deals N] [--seed S] [--workers W] [--b-old 1|0]

Referee: our engine, house rules of today. Every deal is played twice with the
teams swapping seats (eval.duplicate.play_duplicate_teams), both sides greedy,
no tribute (owner -1, eval.duplicate.generate_deals).

With --b-old 1 (default) team B chooses among the plays it was trained with:
the Nov 29 candidate set (pure_wild_declarations off, suit_dedup on,
prune_dominated_readings on, wild usage minimal), built by a second engine on
the same state. Its pick is mapped back to the identical play in today's legal
list; a pick with no identical play there is an error. Team A always uses
today's set. Score: team A's net levels per round.
"""
from __future__ import annotations

import argparse, json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "python", ROOT / "oracle", ROOT):
    sys.path.insert(0, str(p))

_W: dict = {}


def sig(action) -> tuple:
    return (bool(action.is_pass), str(action.type), int(action.key), tuple(sorted(int(c) for c in action.cards)))


class OldCandidates:
    """Wrap a history policy so it picks from the Nov 29 candidate set."""

    needs_history = True

    def __init__(self, primary) -> None:
        import gd
        self.primary = primary
        rules = gd.RuleConfig.house()
        rules.pure_wild_declarations = False
        cfg = gd.ActionConfig()
        cfg.suit_dedup = True
        cfg.prune_dominated_readings = True
        cfg.wild_usage = gd.WildUsage.Minimal
        self.old_engine = gd.Engine(rules, cfg)
        self.old_engine.auto_pass = False
        self.decisions = self.narrowed = 0

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def start_match(self, match_id: int = -1) -> None:
        self.primary.start_match(match_id)

    def observe(self, event) -> None:
        self.primary.observe(event)

    def select(self, engine, state, actions, rng) -> int:
        old = self.old_engine.legal_actions(state)
        pick = old[int(self.primary.select(self.old_engine, state, old, rng))]
        index = {sig(a): i for i, a in enumerate(actions)}
        self.decisions += 1
        self.narrowed += len(old) != len(actions)
        key = sig(pick)
        if key not in index:
            raise RuntimeError(f"old-set pick {key} is not legal under today's rules")
        return index[key]


def _init(a_path: str, b_path: str, b_old: bool, seed: int, deals: int) -> None:
    import torch
    torch.set_num_threads(1)
    from eval.duplicate import generate_deals
    from eval.policies import load_policy
    _W["a"] = load_policy(a_path)
    b = load_policy(b_path)
    _W["b"] = OldCandidates(b) if b_old else b
    _W["deals"] = generate_deals(deals, seed)
    _W["seed"] = seed


def _run(indices: list[int]) -> list[tuple[int, dict, int, int]]:
    from dataclasses import asdict
    from eval.duplicate import play_duplicate_teams
    out = []
    for i in indices:
        b = _W["b"]
        d0, n0 = getattr(b, "decisions", 0), getattr(b, "narrowed", 0)
        score = play_duplicate_teams(_W["deals"][i], (_W["a"], _W["a"]), (b, b), _W["seed"] + i)
        out.append((i, asdict(score), getattr(b, "decisions", 0) - d0, getattr(b, "narrowed", 0) - n0))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("output")
    ap.add_argument("--deals", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2026120301)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--b-old", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to replace {out}")
    import gd
    from eval.duplicate import (DuplicateScore, RoundScore, deal_set_sha256, generate_deals,
                                summarize_duplicates)
    from infra.history_artifacts import sha256, source_identity
    chunks = [list(range(k, min(k + 10, args.deals))) for k in range(0, args.deals, 10)]
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=_init, initargs=(args.a, args.b, bool(args.b_old), args.seed, args.deals)) as pool:
        for n, part in enumerate(pool.map(_run, chunks)):
            rows.extend(part)
            if (n + 1) % 40 == 0:
                print(f"{len(rows)}/{args.deals} deals, {time.monotonic() - start:.0f}s", flush=True)
    rows.sort(key=lambda r: r[0])
    scores = [DuplicateScore(RoundScore(**{k: tuple(v) if isinstance(v, list) else v for k, v in r[1]["first"].items()}),
                             RoundScore(**{k: tuple(v) if isinstance(v, list) else v for k, v in r[1]["swapped"].items()}))
              for r in rows]
    summary = summarize_duplicates(scores, 0, 5000)
    report = dict(a=args.a, a_sha256=sha256(Path(args.a)), b=args.b, b_sha256=sha256(Path(args.b)),
                  b_candidate_set="nov29" if args.b_old else "today", deals=args.deals, seed=args.seed,
                  deal_set_sha256=deal_set_sha256(generate_deals(args.deals, args.seed)),
                  b_decisions=sum(r[2] for r in rows), b_decisions_narrowed=sum(r[3] for r in rows),
                  seconds=time.monotonic() - start, source_sha256=source_identity()["source_sha256"],
                  script_sha256=sha256(Path(__file__)), duplicates=summary,
                  mean_net_levels_per_round=summary["mean_net_levels_per_round"],
                  bootstrap_95_ci=summary["bootstrap_95_ci"])
    out.write_text(json.dumps(report, indent=1) + "\n")
    ci = report["bootstrap_95_ci"]
    print(f"A minus B: {report['mean_net_levels_per_round']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] over {args.deals} deals, "
          f"{report['seconds']:.0f}s; B decisions {report['b_decisions']}, narrowed {report['b_decisions_narrowed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
