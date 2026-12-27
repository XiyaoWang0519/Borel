"""Recompute probe.json with NumPy: python replay.py

Optional replay with trusted checkpoints. From the repository root set WORK to
the absolute .work directory, PY to the absolute interpreter, then run:

    script=$PWD/docs/reports/data/recheck-2026-12-26/league/replay.py
    tmp=$(mktemp -d)
    git archive 33c51c8aef0355451db36087dadc04cdca93536f | tar -x -C "$tmp"
    cd "$tmp"
    export PYTHONPATH=.:python:oracle OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cmake -S . -B build -G Ninja -DPython_EXECUTABLE="$PY" -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
    cmake --build build --target _gd_core -j1
    "$PY" "$script" --root "$WORK" > rounds.jsonl
    "$PY" "$script" --rounds rounds.jsonl
    "$PY" "$script" --seen --root "$WORK" > seen.jsonl
    "$PY" "$script" --seen --rounds seen.jsonl

Each line stores [opponent, start_index, deals]. A deal stores [league, frozen]
(or [league] for the direct match), each with the candidate's two signed gains.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STYLE_SEED, DEAL_SEED = 2026122601, 2026122602
STYLES = [f"style{i}" for i in range(1, 6)]
OPPONENTS = STYLES + ["ppo_b", "b9_m1", "direct"]
SOURCE = "33c51c8aef0355451db36087dadc04cdca93536f"
G3 = json.loads((HERE.parents[1] / "stage-b-league-2026-09-23/stage-b-g3-suite.json").read_text())


def summarize(path: Path, seen: bool) -> dict:
    rows = {name: [] for name in (G3["suite"] if seen else OPPONENTS)}
    for line in path.read_text().splitlines():
        name, start, block = json.loads(line)
        assert len(rows[name]) == start
        rows[name].extend(block)
    n = len(next(iter(rows.values())))
    assert n > 0
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    diffs, results = {}, {}
    for name, records in rows.items():
        gains = np.array(records)
        assert gains.shape == (n, 1 if name == "direct" else 2, 2)
        assert np.isin(np.abs(gains), [1, 2, 3]).all()
        score = gains.mean(axis=2)
        results[name] = {"league": float(score[:, 0].mean())}
        if name == "direct":
            diffs[name] = score[:, 0]
        else:
            results[name]["frozen"] = float(score[:, 1].mean())
            diffs[name] = score[:, 0] - score[:, 1]
    # The same deals were used for every opponent. Collapse within a deal first.
    diffs["five_bots_mean"] = np.mean([diffs[k] for k in (G3["suite"] if seen else STYLES)], axis=0)
    for name, values in diffs.items():
        interval = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        results.setdefault(name, {}).update(
            mean=float(values.mean()), ci95=interval.round(7).tolist(),
            nonzero_deals=int(np.count_nonzero(values)))
    report = dict(source=SOURCE, deal_seed=G3["seed"] if seen else DEAL_SEED, unique_deals=n,
                  rounds=n * (4 * len(rows) - 2 * ("direct" in rows)),
                  protocol="house, paired seed+i, league minus frozen in levels per round",
                  intervals="pointwise 95% percentile, 10000 shared whole-deal draws, seed 0",
                  opponents_with_negative_upper_bound=[k for k in rows
                                                       if k != "direct" and results[k]["ci95"][1] < 0],
                  results=results)
    if seen:
        report.update(scope="Historical G3 prefix. No original individual scores for comparison.")
    else:
        report.update(style_seed=STYLE_SEED, styles="first five fixed StyleSpace.default() heldout draws",
                      other_opponents="B6 ppo-b and B9 m1, both trained against frozen M1",
                      scope="Exploratory. Fixed opponents and checkpoints, no training-seed variation.",
                      fresh_direct_lower_above_zero=results["direct"]["ci95"][0] > 0)
    return report


def replay(root: Path, n: int, seen: bool) -> None:
    import torch
    from eval.duplicate import generate_deals, play_duplicate
    from eval.policies import StyledPolicy, load_policy
    from train.ckpt import load_checkpoint
    from train.styles import FIXED_STYLES, StyleSpace, fixed_style, neutral

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    history = json.loads((HERE / "history.json").read_text())["b8"]
    cross = json.loads((HERE.parents[1] / "stage-b-league-2026-09-23/stage-b-crossplay-b8-league.json").read_text())
    frozen_id = cross["partners"][".work/runpod-b8/results/runs/frozen/run/latest.pt"]["partner"]
    identities = {"league": cross["model"]["model_digest"], "frozen": frozen_id["model_digest"],
                  "ppo_b": "92fbf21a8131ff00cacf0c0208bab579cc527718fdf6ee260fd9669946c62491",
                  "b9_m1": "932743d17b2f45077c679ce46bd2a921239cb2f042686f46d5067585df4d26dd"}

    def model(key, stage, arm):
        path = root / f"runpod-{stage}/results/runs/{arm}/run/latest.pt"
        checkpoint = load_checkpoint(path)
        assert checkpoint["reference_checkpoint_id"] == cross["reference_team"]["model_digest"]
        if key == "league":
            entries = checkpoint["league_state"]["entries"]
            assert {e["name"]: e["games"] for e in entries if not e["snapshot"]} == history["fixed_entries"]
        else:
            assert checkpoint["config"]["opponent"] == "frozen"
        policy = load_policy(str(path))
        assert policy.checkpoint_id == identities[key]
        return policy

    class Fast:
        """Only one move, or all moves kept by top-k. Otherwise use the original selector."""
        def __init__(self, policy):
            self.policy = policy
            self.name = policy.name

        def select(self, engine, state, actions, rng):
            net = self.policy.stage_b
            if len(actions) == 1:
                return 0
            if len(actions) > net.config.top_k:
                return self.policy.select(engine, state, actions, rng)
            seat = state.to_move
            obs = torch.as_tensor(np.asarray(state.observation(seat), dtype=np.float32)[None, :])
            cand = torch.as_tensor(np.stack([engine.encode_action(a, state, seat) for a in actions]))
            offsets = torch.tensor([0, len(actions)])
            phase = torch.tensor([int(state.phase)])
            logits = net.logits(obs, cand, offsets, phase, phase_code=int(state.phase))
            assert torch.isfinite(logits).all()
            return int(logits.argmax())

    space = StyleSpace.default()
    fixed = [neutral(), *(fixed_style(k) for k in FIXED_STYLES)]
    rng = np.random.default_rng(STYLE_SEED)
    opponents = {}
    for name in STYLES:
        v = space.sample(rng, "heldout")
        assert space.in_heldout(v) and not any(np.array_equal(v, x) for x in fixed)
        opponents[name] = StyledPolicy(v)
    arms = [model("league", "b8", "league"), model("frozen", "b8", "frozen")]
    if seen:
        opponents = {name: load_policy(name) for name in G3["suite"]}
    else:
        opponents.update(ppo_b=model("ppo_b", "b6", "ppo-b"), b9_m1=model("b9_m1", "b9", "m1"),
                         direct=arms[1])
    seed = G3["seed"] if seen else DEAL_SEED
    deals = generate_deals(n, seed)
    with torch.inference_mode():
        for start in range(0, n, 32):
            for name, opponent in opponents.items():
                bot = Fast(opponent) if hasattr(opponent, "stage_b") else opponent
                rows = []
                for i in range(start, min(start + 32, n)):
                    scores = []
                    for arm in (arms[:1] if name == "direct" else arms):
                        result = play_duplicate(deals[i], Fast(arm), bot, seed + i)
                        if i == 0:
                            assert result == play_duplicate(deals[i], arm, opponent, seed + i)
                        scores.append([result.first.net_gain(0), result.swapped.net_gain(1)])
                    rows.append(scores)
                print(json.dumps([name, start, rows]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="replay using the archived engine and trusted .work")
    parser.add_argument("--seen", action="store_true", help="use the original G3 suite and deal prefix")
    parser.add_argument("--rounds", type=Path)
    parser.add_argument("--deals", type=int, help="override number of deals during replay")
    args = parser.parse_args()
    path = args.rounds or HERE / ("seen.jsonl" if args.seen else "rounds.jsonl")
    if args.root:
        replay(args.root, args.deals or summarize(path, args.seen)["unique_deals"], args.seen)
    else:
        print(json.dumps(summarize(path, args.seen), indent=2, allow_nan=False))
