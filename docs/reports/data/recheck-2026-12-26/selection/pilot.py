"""Small CPU check of the two PG settings on Sketch. Uses the archived stage-0 code."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import runpy

import numpy as np
import torch

from eval.batched import EvalConfig, play_duplicate_batch
from eval.duplicate import deal_set_sha256, generate_deals
from eval.history_policy import HistoryPolicy
from train.history_model import HistoryActor, load_history_checkpoint
from train.rerun import RerunBranch, SeatRerunner, SeatSpec, stream_from_record
from select_candidates import STAGE


SKETCH = "789419b6b6eacc10aae1282e32dbe6a54ef872c3f262897a0e50b6376c7d8d84"
SEED = 2026122601
CPU = torch.device("cpu")


def rollout(actor: HistoryActor, states: list, streams: list, choices: list, seats: list,
            device: torch.device, wave_size: int, engine_threads: int) -> tuple:
    """Use the current round rerunner in place of the retired VecEnv.load API."""
    assert device == CPU and engine_threads == 1
    runner = SeatRerunner({"base": actor})
    specs = (SeatSpec("base", True),) * 4
    branches = []
    for state, (tokens, rounds, phases), choice in zip(states, streams, choices, strict=True):
        stream = stream_from_record(dict(tokens=tokens, rounds=rounds, phases=phases))
        branch = RerunBranch(state, stream, specs)
        runner.force(branch, choice)
        branches.append(branch)
    for i in range(0, len(branches), wave_size):
        runner.run(branches[i:i + wave_size])
    returns = [b.result[seat] for b, seat in zip(branches, seats, strict=True)]
    steps = np.array([b.steps - 1 for b in branches], dtype=np.int32)
    return np.array(returns, dtype=np.float32), steps, int(steps.sum())


def fixed_epoch(stage: dict, base: HistoryActor, items: list, beta: float) -> HistoryActor:
    """Match the optimizer and batch order across arms, always keep epoch 4."""
    actor = copy.deepcopy(base).train()
    opt = torch.optim.Adam(actor.parameters(), lr=2e-4)
    rng = random.Random(SEED + 103)
    for _ in range(4):
        order = list(range(len(items)))
        rng.shuffle(order)
        for start in range(0, len(items), 128):
            batch = stage["build_batch"]([items[i] for i in order[start:start + 128]], CPU)
            opt.zero_grad(set_to_none=True)
            loss, _ = stage["compute_cf_loss"](actor, batch, "pg", beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    script = args.work / "cf-stage0-2026-12-06/stage0_cf.py"
    checkpoint = args.work / "velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt"
    for file, digest in [(script, STAGE), (checkpoint, SKETCH)]:
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong input: {file.name}")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    stage = runpy.run_path(str(script))
    base, _, payload = load_history_checkpoint(checkpoint)
    assert payload["progress"]["updates"] == 36000
    collect = stage["collect_full_round_dataset"]
    collect.__globals__["rollout_branches_to_end"] = rollout
    data, stats = collect(
        base.eval(), CPU, 20, 3, SEED, deal_wave=20, branch_wave=64, engine_threads=1)
    train = [x for x in data if x["deal_id"] < 16]
    val = [x for x in data if 16 <= x["deal_id"] < 18]
    test = [x for x in data if x["deal_id"] >= 18]
    assert stats["parity_rate"] == 1.0
    entropy = stage["evaluate_split"](base, val, CPU)["entropy"]
    deals = generate_deals(32, seed=SEED + 10)
    opponent = HistoryPolicy(base, name="Sketch", device="cpu", sample=False)
    result = {
        "pilot_only": "Sketch u36000, fixed epoch 4, common shuffle, no selection",
        "stage0_cf_sha256": STAGE, "checkpoint_sha256": SKETCH,
        "torch": str(torch.__version__), "seed": SEED, "train_val_test": list(map(len, [train, val, test])),
        "branches": stats["total_branches"], "decisions": stats["total_branch_decisions"],
        "top1_return_agreement": stats["parity_rate"], "base_val_entropy": entropy,
        "duplicate_seed": SEED + 10, "duplicate_sha256": deal_set_sha256(deals),
        "deals": len(deals), "pg_lr": 2e-4, "by_beta": {},
    }
    per_deal = []
    for beta in (0.05, 0.2):
        actor = fixed_epoch(stage, base, train, beta)
        v = stage["evaluate_split"](actor, val, CPU)
        t = stage["evaluate_split"](actor, test, CPU)
        agent = HistoryPolicy(actor, name=f"PG_{beta}", device="cpu", sample=False)
        scores = play_duplicate_batch(deals, (agent, agent), (opponent, opponent), seed=SEED + 10,
                                      config=EvalConfig(batch_size=64, engine_threads=1, kv_cache=True))
        levels = np.array([s.levels_per_round for s in scores])
        per_deal.append(levels)
        result["by_beta"][str(beta)] = {
            "val_kl": v["kl"], "val_entropy": v["entropy"],
            "would_pass_strict": v["kl"] < 0.15 and v["entropy"] > 0.3 * entropy,
            "test_old_subset_dv_cf": t["dv_cf"], "test_old_subset_dv_greedy": t["dv_greedy"],
            "levels_vs_base": stage["deal_ci"](np.arange(len(scores)), levels),
            "level_difference_per_pair": (2 * levels).astype(int).tolist(),
        }
        print(f"finished beta {beta}", flush=True)
    result["paired_levels_beta_0.2_minus_0.05"] = stage["deal_ci"](
        np.arange(len(deals)), per_deal[1] - per_deal[0])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
