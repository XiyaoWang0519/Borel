"""Scorer-only FP32 timing on real greedy history-policy decisions.

Capture once with --save-batches and reuse with --batches-file on each device.
This measures head gradients (including their upstream input gradients), not
whole PPO updates, optimizer steps, trunk encoding, or inter-process reduction.
Snapshot padding is a controlled workload simulation, not a fused identity GEMM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import gd
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from eval.batched import gather
from train.history_candidate_router import (
    CandidateBoardRouter, router_parameter_dict, router_triton_available,
    run_candidate_board_router_params,
)
from train.history_snapshot_batch import MergedLayout, SnapshotHeads, _merged_candidate_router
from train.history_candidates import candidate_context, seat_features
from train.history_inference import BatchedHistoryCache
from train.history_model import (
    DecisionInputs, HistoryCritic, HistoryPolicyConfig, PLAY_PHASE, StreamBatch,
    load_history_checkpoint,
)
from train.history_rollout import MatchEventStore
from train.model import mlp, select_actions

DEFAULT_CHECKPOINT = ".work/velocity-greedy-fresh-2026-11-30/eval/u25792.slim.pt"
SLOPE = 0.01
Batch = dict[str, Tensor]
DECISION_FIELDS = ("state", "obs", "hidden", "seats", "seat", "counts")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def distribution(counts: Tensor) -> dict:
    c = counts.cpu().numpy()
    return {"decisions": len(c), "sum_c": int(c.sum()), "mean_c": float(c.mean()),
            **{f"p{q}": float(np.percentile(c, q)) for q in (50, 95, 99)},
            "max_c": int(c.max()), "pct_gt_100": float(100 * (c > 100).mean()),
            "pct_gt_256": float(100 * (c > 256).mean())}


def with_layout(batch: Batch) -> Batch:
    counts = batch["counts"]
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    rows = torch.repeat_interleave(torch.arange(len(counts)), counts,
                                   output_size=len(batch["actions"]))
    return {**batch, "offsets": offsets, "rows": rows}


def subset(data: Batch, index: np.ndarray) -> Batch:
    start = data["offsets"][index].numpy()
    counts = data["counts"][index].numpy()
    ends = np.cumsum(counts)
    flat = np.repeat(start - (ends - counts), counts) + np.arange(ends[-1])
    return with_layout({**{k: data[k][index] for k in DECISION_FIELDS},
                        "actions": data["actions"][flat], "cand": data["cand"][flat]})


@torch.no_grad()
def capture(args: argparse.Namespace, device: torch.device) -> dict:
    checkpoint = Path(args.checkpoint)
    actor, critic, payload = load_history_checkpoint(checkpoint, device)
    actor.eval()
    del critic, payload
    if actor.config.round_summary_tokens > 0:
        raise ValueError("the candidate-router benchmark does not support round summaries")
    env = gd.VecEnv(args.num_envs, 1, args.seed, log_public_actions=True,
                    actions=gd.ActionConfig.full())
    env.reset()
    store = MatchEventStore()
    cache = None if actor.config.window else BatchedHistoryCache(actor)
    parts: list[Batch] = []
    for _ in range(args.capture_steps):
        pending = env.pending()
        store.ingest_batch(env.drain_public_batch())
        env.drain_finished_rounds()
        index = np.flatnonzero(np.asarray(pending.phase) == PLAY_PHASE)
        choices = np.asarray(pending.greedy_choice).copy()
        if len(index):
            obs, cand, offsets = gather(np.asarray(pending.obs), np.asarray(pending.cand),
                                        np.asarray(pending.offsets), index)
            env_ids = np.asarray(pending.env_id)[index]
            matches = np.asarray(pending.match_id)[index]
            seat = np.asarray(pending.seat)[index].astype(np.int64)
            keys = [(int(e), int(m)) for e, m in zip(env_ids, matches)]
            streams = [store.stream(*key) for key in keys]
            active = set(store.current.items())
            store.prune(active)
            if cache is not None:
                cache.prune(active)
                stream_batch, encoded = cache.encode(keys, streams)
            else:
                stream_batch = StreamBatch.from_streams(streams, device)
                encoded = None
            inputs = DecisionInputs(
                streams=stream_batch, match_index=torch.arange(len(index), device=device),
                prefix=torch.tensor([s.prefix for s in streams], device=device),
                obs=torch.from_numpy(obs).to(device), seat=torch.from_numpy(seat).to(device),
                cand=torch.from_numpy(cand).to(device),
                offsets=torch.from_numpy(offsets).to(device),
                round_index=torch.as_tensor(np.asarray(pending.round_index)[index],
                                            dtype=torch.long, device=device),
                one_decision_per_stream=True)
            if cache is None and not actor.config.window:
                encoded = actor.encode_batch(stream_batch)
            rows = inputs.rows
            rank_out = actor.rank_out()
            state = actor.decision_states(encoded, inputs, rank_out=rank_out)
            actions = actor.action_tower(actor.candidate_features(inputs.cand, rows, inputs.obs))
            logits = actor.candidate_logits(state, inputs.cand, inputs.offsets,
                                            rows=rows, obs=inputs.obs,
                                            rank_tokens=actor.rank_tokens(rank_out))
            choices[index] = select_actions(logits, inputs.offsets).cpu().numpy()
            # All four seats play the same current actor, so the critic's
            # relative snapshot identity/age features are exactly zero.
            seats = seat_features(seat, np.zeros(len(index), np.int64),
                                  np.full((len(index), 4), -1, np.int64))
            parts.append({"state": state.cpu(), "actions": actions.cpu(),
                          "obs": torch.from_numpy(obs), "cand": torch.from_numpy(cand),
                          "hidden": torch.from_numpy(np.asarray(pending.hidden_counts)[index].copy()),
                          "seats": torch.from_numpy(seats), "seat": torch.from_numpy(seat),
                          "counts": torch.from_numpy(np.diff(offsets))})
        env.step(choices)
    if not parts:
        raise RuntimeError("capture returned no play decisions")
    data = with_layout({k: torch.cat([p[k] for p in parts]) for k in parts[0]})
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"schema": 1, "data": data, "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest, "capture_device": str(device),
            "seed": args.seed, "num_envs": args.num_envs, "capture_steps": args.capture_steps,
            "step_decisions": [len(p["counts"]) for p in parts]}


class LegacyScorer(nn.Module):
    def __init__(self, state_width: int, action_width: int):
        super().__init__()
        self.sw, self.aw = state_width, action_width
        self.fusion = nn.Sequential(mlp(state_width + 2 * action_width, 1024, 2,
                                        SLOPE, norm=True), nn.Linear(1024, 1))

    def forward(self, state: Tensor, actions: Tensor, rows: Tensor,
                factored: bool = False) -> Tensor:
        context = candidate_context(actions, rows, len(state))
        if not factored:
            return self.fusion(torch.cat((state[rows], actions, context[rows]), -1)).squeeze(-1)
        stack = self.fusion[0]
        first = stack[0]
        per_decision = F.linear(state, first.weight[:, :self.sw], first.bias)
        per_decision = per_decision + F.linear(context, first.weight[:, self.sw + self.aw:])
        hidden = per_decision[rows] + F.linear(actions, first.weight[:, self.sw:self.sw + self.aw])
        for layer in stack[1:]:
            hidden = layer(hidden)
        return self.fusion[1](hidden).squeeze(-1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def measure(call: Callable[[], Tensor | None], clear: Callable[[], None],
            device: torch.device, backward: bool) -> tuple[float, int, int]:
    clear()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
    else:
        before = 0
    start = time.perf_counter()
    with torch.set_grad_enabled(backward):
        output = call()
        if backward:
            # Unit-scale upstream gradient exercises every output, without
            # conflating the scorer cost with a policy objective implementation.
            assert output is not None
            output.sum().backward()
    synchronize(device)
    ms = 1000 * (time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return ms, peak, peak - before


def summarize(samples: list[tuple[float, int, int]]) -> dict:
    return {"median_ms": statistics.median(s[0] for s in samples),
            "samples_ms": [s[0] for s in samples],
            "peak_memory_bytes": max(s[1] for s in samples),
            "peak_extra_bytes": max(s[2] for s in samples)}


def benchmark(module: nn.Module, batches: list[Batch],
              forward: Callable[[Batch], Tensor], args: argparse.Namespace,
              device: torch.device, *, critic: bool = False) -> dict:
    result = {"numel": count_parameters(module)}
    for backward, key in ((False, "forward"), (True, "forward_backward")):
        for b in batches:
            for field in ("state", "actions"):
                b[field].requires_grad_(backward and not critic)
        def clear() -> None:
            module.zero_grad(set_to_none=True)
            for b in batches:
                b["state"].grad = b["actions"].grad = None
        # Warm the kernels on a real batch, then sweep all batches per repeat.
        for _ in range(args.warmup):
            measure(lambda: forward(batches[0]), clear, device, backward)
        samples = []
        for _ in range(args.repeats):
            for b in batches:
                samples.append(measure(lambda: forward(b), clear, device, backward))
        result[key] = summarize(samples)
        result[key]["median_ms_by_batch"] = [
            statistics.median(samples[i][0] for i in range(j, len(samples), len(batches)))
            for j in range(len(batches))]
        clear()
    return result


def snapshot_groups(data: Batch, seed: int) -> list[Batch]:
    # Eight identities can never exceed 8x padding. Use up to 16 and search
    # a fixed set of synthetic assignments for a ratio near the observed 11.5x.
    n = len(data["counts"])
    if n < 2:
        raise ValueError("snapshot benchmark needs at least two play decisions")
    identities = min(16, n)
    sizes = np.ones(identities, dtype=np.int64)
    sizes[:min(identities // 2, n - identities)] += 1
    counts = data["counts"].numpy()
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(512):
        groups = np.split(rng.choice(n, int(sizes.sum()), replace=False),
                          np.cumsum(sizes)[:-1])
        totals = [int(counts[g].sum()) for g in groups]
        ratio = identities * max(totals) / sum(totals)
        score = (abs(ratio - 11.5), max(totals))
        if best is None or score < best[0]:
            best = (score, groups)
    assert best is not None
    return [subset(data, g) for g in best[1]]


def snapshot_benchmark(data: Batch, args: argparse.Namespace, device: torch.device) -> dict:
    groups = snapshot_groups(data, args.seed)
    real = [len(b["actions"]) for b in groups]
    cm = max(real)
    sw, aw = data["state"].shape[1], data["actions"].shape[1]
    modules = [CandidateBoardRouter(sw, aw, width=256, rounds=4,
                                    negative_slope=SLOPE).to(device).eval()
               for _ in groups]
    params = [router_parameter_dict(m) for m in modules]
    unpadded, padded = [], []
    for b, c in zip(groups, real):
        state, act, rows = (b[k].to(device) for k in ("state", "actions", "rows"))
        unpadded.append((state, act, rows))
        # Give dummy candidates their own segment, so they compute all
        # candidate work without contaminating the actual decisions' board.
        pad = cm - c
        padded.append((torch.cat((state, state.new_zeros(1, sw))),
                       torch.cat((act, act.new_zeros(pad, aw))),
                       torch.cat((rows, rows.new_full((pad,), len(state)))))
                      if pad else (state, act, rows))
    def run(layout: list[tuple[Tensor, Tensor, Tensor]]) -> None:
        for p, (state, act, rows) in zip(params, layout):
            run_candidate_board_router_params(p, state, act, rows, width=256,
                                              heads=8, slots=8, rounds=4,
                                              share_rounds=False, negative_slope=SLOPE)

    # Also benchmark the real batched unpadded snapshot path (_merged_candidate_router).
    S = len(groups)
    M_rows = max(len(b["counts"]) for b in groups)
    cfg = HistoryPolicyConfig(
        private_hidden=sw, trunk_hidden=max(sw, 1024), private_decoder_layers=3,
        action_width=aw, candidate_router_rounds=4,
        candidate_router_width=256, candidate_router_heads=8, candidate_router_slots=8,
        negative_slope=SLOPE,
    )
    heads = SnapshotHeads(capacity=S)
    heads.config, heads.eps = cfg, 1e-5
    heads.tensors = {f"cr.{k}": torch.stack([p[k] for p in params], dim=0) for k in params[0]}
    # Identity action_tower stubs so _merged_candidate_router reads the captured action embeddings.
    eye_w = torch.eye(aw, device=device).unsqueeze(0).expand(S, aw, aw).contiguous()
    zero_b = torch.zeros((S, 1, aw), device=device)
    heads.tensors.update(a0_w=eye_w, a0_b=zero_b, a1_w=eye_w, a1_b=zero_b)
    row_pad_list, cand_row_list, state_pad = [], [], torch.zeros((S, M_rows, sw), device=device)
    group_rows, group_cands, row_base, cand_base = [], [], 0, 0
    for slot, b in enumerate(groups):
        n_g = len(b["counts"])
        c_g = len(b["actions"])
        state_pad[slot, :n_g].copy_(b["state"].to(device))
        row_pad_list.append(torch.arange(n_g, dtype=torch.long, device=device) + slot * M_rows)
        cand_row_list.append(b["rows"].to(device) + row_base)
        group_rows.append((row_base, row_base + n_g))
        group_cands.append((cand_base, cand_base + c_g))
        row_base += n_g
        cand_base += c_g
    batched_actions = torch.cat([b["actions"].to(device) for b in groups], dim=0)
    batched_fields = {"row_pad": torch.cat(row_pad_list), "cand_row": torch.cat(cand_row_list)}
    batched_layout = MergedLayout(
        rows=np.arange(row_base, dtype=np.int64), group_rows=group_rows, group_streams=[],
        arrays=(), draws=[], slots=S, rows_per_slot=M_rows, cands_per_slot=cm,
        table_width=1, length=1, streams=1, identity_streams=True, group_cands=group_cands,
    )
    use_triton = router_triton_available(device, torch.float32, 8, 32)
    out = {"identities": len(groups), "decisions_by_identity": [len(b["counts"]) for b in groups],
           "candidates_by_identity": real, "real_cands": sum(real),
           "padded_cands": len(groups) * cm, "padding_ratio": len(groups) * cm / sum(real),
           "numel_per_identity": count_parameters(modules[0]),
           "method": "per-identity stateless loop (padded vs unpadded) plus real batched "
                     "_merged_candidate_router"}
    for key, fn in (
        ("snapshot_padded", lambda: run(padded)),
        ("snapshot_unpadded", lambda: run(unpadded)),
        ("snapshot_batched_eager", lambda: _merged_candidate_router(
            heads, batched_layout, batched_fields, state_pad, batched_actions,
            list(range(S)), use_triton=False)),
        *(
            (("snapshot_batched_triton", lambda: _merged_candidate_router(
                heads, batched_layout, batched_fields, state_pad, batched_actions,
                list(range(S)), use_triton=True)),)
            if use_triton else ()
        ),
    ):
        for _ in range(args.warmup):
            measure(fn, lambda: None, device, False)
        out[key] = summarize([measure(fn, lambda: None, device, False)
                              for _ in range(args.repeats)])
    out["unpadded_speedup"] = (out["snapshot_padded"]["median_ms"] /
                               out["snapshot_unpadded"]["median_ms"])
    best_key = "snapshot_batched_triton" if use_triton else "snapshot_batched_eager"
    out["batched_speedup_vs_loop"] = (out["snapshot_unpadded"]["median_ms"] /
                                      out[best_key]["median_ms"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batches-file", type=Path)
    parser.add_argument("--save-batches", type=Path)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--capture-steps", type=int, default=160)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch intra-op CPU threads")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.num_envs, args.capture_steps, args.minibatches, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("counts and threads must be positive; warmup must be nonnegative")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if args.batches_file is not None and args.batches_file.exists():
        captured = torch.load(args.batches_file, map_location="cpu", weights_only=True)
        if captured["schema"] != 1:
            raise ValueError("unsupported captured batch format")
    else:
        captured = capture(args, device)
    data = captured["data"]
    if data["state"].dtype != torch.float32 or data["actions"].dtype != torch.float32:
        raise ValueError("capture must contain FP32 actor state and action embeddings")
    # Cache the exact partition and snapshot seed along with the real tensors.
    if "partition" not in captured:
        rng = np.random.default_rng(captured["seed"])
        captured["partition"] = [torch.from_numpy(i) for i in np.array_split(
            rng.permutation(len(data["counts"])), min(args.minibatches, len(data["counts"])))]
    if args.save_batches is not None:
        args.save_batches.parent.mkdir(parents=True, exist_ok=True)
        torch.save(captured, args.save_batches)
    batches_cpu = [subset(data, i.numpy()) for i in captured["partition"]]
    batches = [{k: v.to(device) for k, v in b.items() if k != "cand"} for b in batches_cpu]
    stats = distribution(data["counts"])
    print("Capture:", json.dumps(stats), flush=True)
    meta = {k: v for k, v in captured.items() if k not in ("data", "partition")}
    results = {"device": str(device), "torch_version": str(torch.__version__),
               "threads": args.threads, "warmup": args.warmup, "repeats": args.repeats,
               "dtype": "float32", "tf32": False, "capture": meta, "distribution": stats,
               "arm_weights": "deterministic random initialization (matched legacy weights)",
               "minibatches": [distribution(b["counts"]) for b in batches_cpu], "arms": {}}
    sw, aw = data["state"].shape[1], data["actions"].shape[1]
    arms = results["arms"]
    def record(name: str, module: nn.Module, fn: Callable[[Batch], Tensor],
               *, critic: bool = False) -> None:
        arms[name] = benchmark(module, batches, fn, args, device, critic=critic)
        print(name, "numel", arms[name]["numel"],
              {k: round(v["median_ms"], 3) for k, v in arms[name].items() if isinstance(v, dict)},
              flush=True)
    torch.manual_seed(captured["seed"])
    legacy = LegacyScorer(sw, aw).to(device)
    with torch.no_grad():
        b = batches[0]
        inputs = (b["state"], b["actions"], b["rows"])
        torch.testing.assert_close(legacy(*inputs), legacy(*inputs, factored=True),
                                   atol=3e-5, rtol=3e-5)
    for factored, name in ((False, "baseline_fusion"), (True, "baseline_fusion_factored")):
        record(name, legacy, lambda b: legacy(b["state"], b["actions"], b["rows"], factored))
    del legacy
    for width, rounds, shared in ((256, 3, False), (256, 4, False), (384, 3, False),
                                   (384, 4, False), (256, 4, True)):
        router = CandidateBoardRouter(sw, aw, width=width, rounds=rounds,
                                      share_rounds=shared, negative_slope=SLOPE).to(device)
        name = f"router_{'loop' if shared else 'optA'}_D{width}_R{rounds}"
        record(name, router, lambda b: router(b["state"], b["actions"], b["rows"],
                                              offsets=b["offsets"], use_triton=False))
        if router_triton_available(device, torch.float32, 8, width // 8):
            with torch.no_grad():
                b0 = batches[0]
                ref0 = router(b0["state"], b0["actions"], b0["rows"],
                              offsets=b0["offsets"], use_triton=False)
                tri0 = router(b0["state"], b0["actions"], b0["rows"],
                              offsets=b0["offsets"], use_triton=True)
                torch.testing.assert_close(tri0, ref0, atol=3e-5, rtol=3e-5)
            record(f"{name}_triton", router,
                   lambda b: router(b["state"], b["actions"], b["rows"],
                                    offsets=b["offsets"], use_triton=True))
        del router
    for width in (512, 1024):
        critic = HistoryCritic(HistoryPolicyConfig(critic_width=width, critic_layers=3,
                               hidden_norm=True, negative_slope=SLOPE,
                               critic_seat_identity=True)).to(device)
        record(f"critic_{width}x3", critic, lambda b: critic(b["obs"], b["hidden"], b["seats"]),
               critic=True)
        del critic
    # These are isolated scorer and critic timings, not full actor/PPO timing.
    print("\n{:<28} {:>12} {:>12} {:>12} {:>11} {:>11}".format(
        "arm", "parameters", "fwd ms", "fwd+bwd ms", "vs fact f/b", "vs base f/b"))
    for name, arm in arms.items():
        ratios = {}
        for mode in ("forward", "forward_backward"):
            if mode in arm and not name.startswith("critic"):
                for base in ("baseline_fusion", "baseline_fusion_factored"):
                    ratios.setdefault(base, {})[mode] = arm[mode]["median_ms"] / arms[base][mode]["median_ms"]
        arm["ratios"] = ratios
        def pair(base: str) -> str:
            return "/".join(f"{r:.2f}" for r in ratios.get(base, {}).values()) or "-"
        print(f"{name:<28} {arm['numel']:>12,} "
              f"{arm.get('forward', {}).get('median_ms', float('nan')):>12.3f} "
              f"{arm['forward_backward']['median_ms']:>12.3f} "
              f"{pair('baseline_fusion_factored'):>11} {pair('baseline_fusion'):>11}")
    c512, c1024 = (arms[f"critic_{w}x3"]["forward_backward"]["median_ms"] for w in (512, 1024))
    results["critic_delta"] = {"ms": c1024 - c512, "ratio": c1024 / c512}
    if device.type == "cuda":
        print("\nPeak allocated CUDA MiB (forward / forward+backward):")
        for name, arm in arms.items():
            print(f"{name:<28} " + " / ".join(
                f"{arm[mode]['peak_memory_bytes'] / 2**20:.1f}"
                for mode in ("forward", "forward_backward")))
    print(f"Critic widening: {c1024 - c512:+.3f} ms ({c1024 / c512:.2f}x)", flush=True)
    # Cached capture determines the synthetic identity layout as well.
    args.seed = captured["seed"]
    snapshot = results["snapshot"] = snapshot_benchmark(data, args, device)
    print(f"Snapshot: {snapshot['real_cands']:,} real / {snapshot['padded_cands']:,} padded "
          f"({snapshot['padding_ratio']:.2f}x); "
          f"loop {snapshot['snapshot_padded']['median_ms']:.3f} -> "
          f"{snapshot['snapshot_unpadded']['median_ms']:.3f} ms, "
          f"batched {snapshot['snapshot_batched_eager']['median_ms']:.3f} ms"
          + (f", triton {snapshot['snapshot_batched_triton']['median_ms']:.3f} ms"
             if "snapshot_batched_triton" in snapshot else "")
          + f" ({snapshot['batched_speedup_vs_loop']:.2f}x vs loop)", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
