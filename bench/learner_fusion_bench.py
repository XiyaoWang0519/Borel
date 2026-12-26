"""Compare actor + critic forward/backward on identical complete legal lists."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.velocity.borel2_run import recipe
from train.actor.checkpoint import load_history_checkpoint
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, decision_inputs, make_engine
from train.common.critic import HistoryCritic
from train.common.learner_fusion import accelerated
from train.history_model import HistoryActor
from train.history_policy_config import HistoryPolicyConfig
from train.history_transfers import configure_float32_precision
from train.rollout_targets import hidden_counts


def models(version: int, tiny: bool, checkpoint: Path | None = None) -> nn.ModuleList:
    if checkpoint:
        actor, critic, _ = load_history_checkpoint(checkpoint)
    elif version == 2:
        cfg = recipe(1, 1, 1).policy_config()
        if tiny:
            cfg = replace(cfg, width=32, layers=1, private_hidden=64, trunk_hidden=128,
                          private_rank_layers=1, private_rank_width=32, grid_width=32,
                          candidate_router_width=32, action_width=32, critic_rank_layers=1,
                          critic_rank_width=32)
        actor, critic = HistoryActor(cfg), HistoryCritic(cfg)
    else:
        actor = Borel3Actor(Borel3Config(width=32, head_dim=16, move_width=16)
                            if tiny else Borel3Config())
        critic = HistoryCritic(HistoryPolicyConfig(critic_rank_layers=1 if tiny else 4,
                                                   critic_rank_width=32 if tiny else 256,
                                                   critic_seat_identity=True))
    return nn.ModuleList([actor, critic]).train()


def batch(rows: int, history: int, device: str) -> tuple:
    engine = make_engine()
    tables = [Table.new(engine, 123 + i) for i in range(rows)]
    actions = []
    for table in tables:
        for _ in range(history):
            table.play(engine, table.pending(engine)[0])
        actions.append(table.pending(engine))
    inputs = decision_inputs(engine, tables, actions, device)
    hidden = np.stack([hidden_counts(t.state, int(t.state.to_move)) for t in tables])
    return inputs, torch.as_tensor(hidden, device=device)


def step(pair: nn.ModuleList, data: tuple) -> torch.Tensor:
    pair.zero_grad(set_to_none=True)
    inputs, hidden = data
    scores = pair[0](inputs)
    if isinstance(pair[0], Borel3Actor):
        scores = scores.log_probs
    values = pair[1](inputs.obs, hidden)
    (values.square().mean() - scores[inputs.offsets[:-1]].mean()).backward()
    return torch.cat((scores.detach(), values.detach()))


def gradients(pair: nn.ModuleList) -> torch.Tensor:
    return torch.cat([p.grad.detach().flatten() for p in pair.parameters() if p.grad is not None])


def measure(pair: nn.ModuleList, data: tuple, repeats: int) -> dict:
    cuda = data[0].obs.is_cuda
    step(pair, data)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    begin = time.perf_counter()
    cpu = time.process_time()
    for _ in range(repeats):
        step(pair, data)
    if cuda:
        end.record()
        end.synchronize()
    result = dict(wall_ms=(time.perf_counter() - begin) * 1000 / repeats,
                  process_cpu_ms=(time.process_time() - cpu) * 1000 / repeats,
                  stream_ms=start.elapsed_time(end) / repeats if cuda else None,
                  peak_bytes=torch.cuda.max_memory_allocated() if cuda else None)
    with torch.profiler.profile() as profile:
        step(pair, data)
    # Raw device events count each kernel once, regardless of which runtime
    # and driver APIs issued it.
    events = profile.profiler.kineto_results.events()
    kernels = [e for e in events if e.device_type() == torch.autograd.DeviceType.CUDA
               and not e.name().startswith(("Memcpy", "Memset", "Optimizer."))]
    result["cuda_kernel_ms"] = sum(e.duration_ns() for e in kernels) / 1e6
    result["total_gpu_kernels"] = len(kernels)
    names = Counter(e.name() for e in events)
    result["self_cpu_ms"] = sum(e.self_cpu_time_total for e in profile.key_averages()) / 1000
    for name in ("cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC"):
        result[name] = names[name]
    return result


def parity(ref: torch.Tensor, out: torch.Tensor, offsets: torch.Tensor,
           grad: torch.Tensor, trial: torch.Tensor) -> dict:
    """step returns flat log probabilities followed by one value per row."""
    ref, out = ref.cpu(), out.cpu()
    diff = (ref - out).abs()
    counts = offsets.cpu().diff().tolist()
    n = sum(counts)
    a, b = ref[:n], out[:n]
    flips = sum(int(x.argmax() != y.argmax()) for x, y in zip(a.split(counts), b.split(counts),
                                                              strict=True))
    cosine = float(nn.functional.cosine_similarity(grad.double(), trial.double(), dim=0))
    return dict(max_abs_diff=float(diff.max()), p999_abs_diff=float(diff.quantile(.999)),
                policy_max_abs_diff=float(diff[:n].max()), value_max_abs_diff=float(diff[n:].max()),
                argmax_flips=flips, tv_mean=float((a.double().exp() - b.double().exp()).abs().sum()
                                                 / (2 * len(counts))),
                grad_cosine=cosine, gradient_max=float((grad - trial).abs().max()),
                forward_max=float(diff.max()), gradient_cosine=cosine)


def dynamo_counts() -> tuple[int, int, int]:
    utils = torch._dynamo.utils
    return (utils.counters["stats"]["unique_graphs"], sum(utils.counters["graph_break"].values()),
            sum(bool(m.recompile_reason) for m in utils.get_compilation_metrics()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--version", choices=(2, 3), type=int, default=2)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fused-layer-norm", action="store_true")
    parser.add_argument("--compile-learner", action="store_true")
    parser.add_argument("--max-diff-tol", type=float, default=5e-5)
    args = parser.parse_args()
    if not np.isfinite(args.max_diff_tol) or args.max_diff_tol <= 0:
        parser.error("--max-diff-tol must be finite and positive")
    if args.checkpoint and (args.version != 2 or args.tiny):
        parser.error("use a Borel 2 checkpoint without --tiny")
    if args.rows < 1 or args.repeats < 1 or args.history < 0:
        parser.error("need positive rows and repeats, nonnegative history")
    if args.device == "cpu" and args.tf32:
        parser.error("--tf32 requires CUDA")
    precision = configure_float32_precision(args.tf32) if args.device == "cuda" else {"effective": "ieee"}
    torch.manual_seed(1)
    torch.set_num_threads(1)
    pair = models(args.version, args.tiny, args.checkpoint).to(args.device)
    if args.device == "cuda" and args.version == 2:
        pair[0].candidate_router_triton = True
    data = batch(2 if args.tiny else args.rows, args.history, args.device)
    repeats = 1 if args.tiny else args.repeats
    result = dict(version=args.version, device=args.device, candidates=len(data[0].cand),
                  precision=precision, torch_version=torch.__version__,
                  rows=len(data[0].obs), fused_layer_norm=args.fused_layer_norm,
                  compile_learner=args.compile_learner)
    result["baseline"] = measure(pair, data, repeats)
    ref = step(pair, data)
    grad = gradients(pair).cpu()
    before, breaks, initial_recompiles = dynamo_counts()
    with accelerated(pair, fused_layer_norm=args.fused_layer_norm,
                     compile_learner=args.compile_learner):
        result["trial"] = measure(pair, data, repeats)
        out = step(pair, data)
        trial = gradients(pair).cpu()
        graphs, _, warm_recompiles = dynamo_counts()
        result["graphs_by_shape"] = [graphs - before]
        n, t = result["rows"], args.history
        result["shapes"] = [(n, t, result["candidates"])]
        if args.compile_learner:
            # Outside the profiler, peak measurement and parity comparison.
            for rows, history in ((n - 1 if n > 2 else n + 2, t - 1 if t > 2 else t + 2),
                                  (n + 1, t + 1)):
                varied = batch(rows, history, args.device)
                step(pair, varied)
                result["shapes"].append((rows, history, len(varied[0].cand)))
                result["graphs_by_shape"].append(dynamo_counts()[0] - before)
        graphs, end_breaks, recompiles = dynamo_counts()
    result.update(parity(ref, out, data[0].offsets, grad, trial))
    base, test = (result[key]["total_gpu_kernels"] for key in ("baseline", "trial"))
    result.update(max_diff_tol=args.max_diff_tol, total_gpu_kernels=test,
                  gpu_kernels_saved=base - test, gpu_kernel_reduction=(base - test) / base if base else None,
                  unique_graphs=graphs - before, graph_breaks=end_breaks - breaks,
                  warmup_recompiles=warm_recompiles - initial_recompiles,
                  recompiles=recompiles - warm_recompiles)
    print(json.dumps(result))
    if not (result["max_abs_diff"] <= args.max_diff_tol and result["grad_cosine"] > .9999
            and result["argmax_flips"] == 0):
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
