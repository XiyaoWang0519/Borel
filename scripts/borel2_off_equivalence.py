"""Check that a tree with every Borel 2 switch off trains bit for bit like another tree.

Borel 2 components (docs/reports/borel2-components-brief-2026-12-16.md): with
all new switches off, initial weights, rollouts, RNG use, losses and updated
weights must equal the code before the change. ``dump`` trains small runs
single-threaded with deterministic algorithms on whatever tree ``PYTHONPATH``
names and writes everything comparable; ``compare`` reports every difference
between two dumps except wall-clock fields. Run this file from the branch, with
``PYTHONPATH`` pointing at the tree under test (Python puts this script's own
folder first on the path, not its repository):

    PYTHONPATH=OLD/python:OLD/oracle:OLD python scripts/borel2_off_equivalence.py dump OLD.pkl --run-dir RUNS_OLD
    PYTHONPATH=python:oracle:. python scripts/borel2_off_equivalence.py dump NEW.pkl --run-dir RUNS_NEW
    python scripts/borel2_off_equivalence.py compare OLD.pkl NEW.pkl

``--device cuda`` runs the same configurations on a GPU (deterministic cuBLAS
workspace set before torch loads); ``--set KEY=JSON`` overrides a config field
in every configuration, e.g. ``--set rollout_paged_cache=true``. Exit status 1
when ``compare`` finds a difference; it also prints the largest absolute gap in
weights and in stored rows, for GPU paths that are not bit-reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

CONFIGS = {
    "tiny": dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90, seed=3,
                 updates=3, epochs=1, minibatch_matches=2, snapshot_updates=1),
    # The live recipe's features in miniature.
    "live_like": dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90, seed=5,
                      updates=3, epochs=2, minibatch_matches=2, microbatch_matches=1,
                      snapshot_updates=1, aux_heads="next,belief,outcome,lead",
                      response_mode="auxiliary", response_coef=0.1, private_decoder_layers=1,
                      rollout_kv_cache=True, candidate_router_rounds=1,
                      candidate_router_width=32, candidate_router_heads=4,
                      candidate_router_slots=4, candidate_context=False,
                      critic_seat_identity=True),
}
# Adds the rest of the live recipe's model: round summaries, the private trunk,
# the 15-rank frontend and rank readout, afterstate scoring, greedy snapshot seats.
CONFIGS["live_full"] = dict(
    CONFIGS["live_like"], seed=7, round_summary_tokens=4, round_summary_layers=1,
    private_hidden=64, private_layers=1, trunk_hidden=64, private_rank_layers=1,
    private_rank_width=32, private_rank_heads=4, candidate_rank_readout=True,
    private_obs_mode="full", candidate_afterstate=True, hidden_norm=True, negative_slope=0.01,
    snapshot_greedy=True, learner_chosen_response=True)
# Metrics that measure time or name the source tree, not training.
CLOCK = ("seconds", "per_sec", "elapsed", "cuda_", "phase", "source", "float32_precision")


def dump(args: argparse.Namespace) -> int:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from train.history_config import HistoryPPOConfig
    from train.history_ppo import HistoryTrainer

    overrides = {}
    for item in args.set or []:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value)
    names = args.configs.split(",")
    out = {}
    for name in names:
        kwargs = {**CONFIGS[name], **overrides}
        trainer = HistoryTrainer(HistoryPPOConfig(**kwargs), Path(args.run_dir) / name,
                                 device=args.device)
        rows: list[dict] = []
        original = trainer.learn

        def learn(trainer=trainer, original=original, rows=rows):
            data = trainer.buffer.compact()
            rows.append({k: np.array(data[k]) for k in
                         ("obs", "cand", "chosen", "logp", "hidden", "seat", "env", "match")})
            result = original()
            rows[-1].update(advantage=trainer.buffer.advantage.copy(),
                            returns=trainer.buffer.returns.copy())
            return result
        trainer.learn = learn
        lines = []
        for _ in range(int(kwargs["updates"])):
            line = trainer.update()
            lines.append({k: v for k, v in line.items() if not any(c in k for c in CLOCK)})
        payload = trainer.payload()
        progress = {k: v for k, v in payload["progress"].items() if "seconds" not in k}
        out[name] = dict(
            actor={k: v.detach().cpu().numpy().copy() for k, v in trainer.actor.state_dict().items()},
            critic={k: v.detach().cpu().numpy().copy() for k, v in trainer.critic.state_dict().items()},
            rows=rows, lines=json.loads(json.dumps(lines, default=str)),
            config=payload["config"], model_config=payload["model_config"], progress=progress,
            population_keys=sorted(payload["population"]), payload_keys=sorted(payload),
            sampler=trainer.generator.get_state().cpu().numpy().copy(),
            rng=trainer.rng.bit_generator.state)
    with open(args.output, "wb") as handle:
        pickle.dump({"configs": names, "device": args.device, "runs": out}, handle)
    print(f"wrote {args.output}: {', '.join(names)} on {args.device}")
    return 0


def differences(a: dict, b: dict) -> list:
    """Every difference between two dumps' runs (empty: bit for bit the same)."""
    def identical(x, y):
        return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()

    problems: list = []
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            problems.append((name, "missing"))
            continue
        x, y = a[name], b[name]
        for part in ("actor", "critic"):
            if x[part].keys() != y[part].keys():
                problems.append((name, part, "parameter names"))
            for key in x[part].keys() & y[part].keys():
                if not identical(x[part][key], y[part][key]):
                    problems.append((name, part, key))
        if len(x["rows"]) != len(y["rows"]):
            problems.append((name, "updates"))
        for i, (r, s) in enumerate(zip(x["rows"], y["rows"])):
            for key in r.keys() | s.keys():
                if key not in r or key not in s or not identical(r[key], s[key]):
                    problems.append((name, "rows", i, key))
        if len(x["lines"]) != len(y["lines"]):
            problems.append((name, "metric count"))
        for i, (l, m) in enumerate(zip(x["lines"], y["lines"])):
            if l != m:
                problems.append((name, "metrics", i,
                                 sorted(k for k in set(l) | set(m) if l.get(k) != m.get(k))))
        for key in ("config", "model_config", "progress", "population_keys", "payload_keys", "rng"):
            if x[key] != y[key]:
                problems.append((name, key))
        if not identical(x["sampler"], y["sampler"]):
            problems.append((name, "sampler"))
    return problems


def largest_gaps(a: dict, b: dict) -> dict:
    """Largest absolute difference of weights and of stored rows, per configuration.

    Bitwise equality is the test on the CPU; on a GPU path that is not
    deterministic this says how far apart two dumps are.
    """
    import numpy as np

    def gap(u, v) -> float:
        u, v = np.asarray(u), np.asarray(v)
        if u.shape != v.shape:
            return float("inf")
        if u.size == 0 or u.dtype.kind not in "biuf" or v.dtype.kind not in "biuf":
            return 0.0 if u.tobytes() == v.tobytes() else float("inf")
        return float(np.max(np.abs(u.astype(np.float64) - v.astype(np.float64))))

    out = {}
    for name in sorted(set(a) & set(b)):
        x, y = a[name], b[name]
        weights = [gap(x[part][k], y[part][k]) for part in ("actor", "critic")
                   for k in x[part].keys() & y[part].keys()]
        rows = [gap(r[k], s[k]) for r, s in zip(x["rows"], y["rows"]) for k in r.keys() & s.keys()]
        out[name] = {"weights": max(weights, default=0.0), "rows": max(rows, default=0.0)}
    return out


def compare(args: argparse.Namespace) -> int:
    with open(args.first, "rb") as handle:
        a = pickle.load(handle)
    with open(args.second, "rb") as handle:
        b = pickle.load(handle)
    problems = differences(a["runs"], b["runs"])
    rows = {name: sum(len(r["logp"]) for r in run["rows"]) for name, run in a["runs"].items()}
    print(json.dumps({"configs": a["configs"], "devices": [a["device"], b["device"]],
                      "stored_rows": rows, "largest_gaps": largest_gaps(a["runs"], b["runs"]),
                      "differences": [str(p) for p in problems]}, indent=1))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("output")
    d.add_argument("--run-dir", required=True, help="training output folder (created)")
    d.add_argument("--configs", default="tiny,live_like,live_full")
    d.add_argument("--device", default="cpu")
    d.add_argument("--set", action="append", metavar="KEY=JSON")
    c = sub.add_parser("compare")
    c.add_argument("first")
    c.add_argument("second")
    args = parser.parse_args(argv)
    return dump(args) if args.command == "dump" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
