"""Launch a finite training segment with explicit precision on a checked allocation.

Use --check-only for a CPU preflight. The trainer remains responsible for
all state transitions and checkpoints. No optimization is enabled implicitly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import fields, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from infra.history_artifacts import engine_digest, sha256, source_identity
from train.ckpt import load_checkpoint
from train.history_config import (
    DIRECT_RESUME_FLAGS, RUNTIME_FLAGS, HistoryPPOConfig, build_parser, config_from_args,
    parse_resume_overrides,
)

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
# The verified December 20 Borel 2 workload, per process. The two PPO passes
# train on the same decision rows. Input and output files are never reused.
RECIPE = """
--width 128 --layers 4 --heads 8 --max-rounds 16 --private-decoder-layers 3
--private-query-slots 4 --round-summary-tokens 4 --round-summary-layers 2 --private-hidden 1024
--private-layers 3 --trunk-hidden 2048 --private-obs-mode full --private-rank-layers 4
--private-rank-width 192 --private-rank-heads 8 --candidate-rank-readout --action-width 256
--fusion-width 1024 --negative-slope 0.01 --hidden-norm --candidate-afterstate
--candidate-router-rounds 4 --candidate-router-width 384 --candidate-router-heads 8
--candidate-router-slots 8 --grid-layers 2 --grid-width 128 --grid-reviews 1,3
--critic-rank-layers 4 --critic-rank-width 256 --critic-rank-heads 8 --critic-seat-identity
--aux-heads next,belief,outcome,lead --aux-coef 0.1 --aux-warmup-updates 0
--response-mode auxiliary --response-coef 0.1 --learner-chosen-response --critic-teaching
--teaching-warmup-updates 100 --lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2
--value-coef 1.0 --epochs 2 --gamma 1.0 --gae-lambda 0.95 --grad-clip 10 --snapshot-updates 2
--population-recent 4 --snapshot-probability 0.5 --snapshot-greedy --population-archive-every 32
--population-archive-size 16 --population-archive-share 0.5
--population-archive-filter nearest_pair --population-archive-min-tv 0.05 --rollout-kv-cache
--rollout-paged-cache --rollout-decoder-kv-cache --num-envs 128 --steps-per-update 64
--num-threads 2 --torch-threads 1 --minibatch-matches 8 --microbatch-matches 8
--microbatch-candidates 22000 --balance-candidates --population-archive-max-age-updates 4000
--population-behavior-probe-rows 128 --population-behavior-probe-seed 20261120 --causal-sdpa
--learner-batched-attention --learner-length-groups 2 --fused-adam --candidate-router-triton
--rollout-triton-paged-attention --rollout-page-span --rollout-batched-attention
--rollout-wide-projection --rollout-prefill-learner-cache --batch-snapshot-policies
--batch-snapshot-encoder --rollout-snapshot-decoder-kv-cache --rollout-compact-snapshot-kv
--rollout-joint-learner --rollout-grouped-router --checkpoint-updates 124
""".split()


def recipe(seed: int, updates: int, world: int) -> HistoryPPOConfig:
    """Build the complete launch config, including the global-minibatch convention."""
    if world not in (1, 2, 4, 8) or seed < 0 or updates < 1:
        raise ValueError("invalid rank count, seed or update limit")
    cfg = config_from_args(build_parser().parse_args([
        "--output", "preview", "--device", "cuda", "--updates", str(updates),
        "--seed", str(seed), *RECIPE]))
    return replace(cfg, ddp_global_minibatch=world > 1)


def switches(items: list[str]) -> dict[str, bool]:
    """Only implementation switches may differ between segments."""
    values = parse_resume_overrides(items)
    if (len(items) != len(values) or not values.keys() <= RUNTIME_FLAGS
            or any(type(v) is not bool for v in values.values())):
        raise ValueError("use unique Boolean Borel 2 implementation settings")
    return values


def l40s_switches(config: HistoryPPOConfig, gpus: int, ranks: int) -> dict[str, bool]:
    """Expand the selected implementation without inheriting unrelated experiments."""
    if (gpus, ranks) not in {(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (2, 8)}:
        raise ValueError("no l40s preset for this card and process count")
    selected = {
        "candidate_tiled_feedback", "learner_candidate_partials",
        "rollout_grouped_graph", "rollout_rank_graph", "rollout_append_graph",
        "learner_review_partials", "learner_grid_init_partials", "grid_review_shared",
        "rollout_decoder_graph", "rollout_router_columns", "rollout_summary_graph",
        "rollout_host_bytes", "rollout_adaptive_trim", "rollout_compact_context",
        "learner_prefetch", "learner_adam_graph", "learner_clip_graph",
        "checkpoint_copy", "learner_reuse_labels", "checkpoint_overlap",
        "rollout_short_graph", "rollout_fused_readout",
        "learner_small_attention", "learner_candidate_gate", "learner_hidden_grad",
        "candidate_split_report", "learner_hidden_forward", "rollout_summary_pages",
        "rollout_reserve_slots",
    }
    if ranks > 1:
        selected.add("ddp_overlap_router")
    if ranks > gpus:
        selected.update(("ddp_fused_local_sum", "ddp_shared_adam", "ddp_shared_router"))
    # A saved configuration can carry opt-ins from a different experiment.
    # Keep the normal resume behavior when the operator did not request a preset.
    extra = sorted(f.name for f in fields(config) if f.name in RUNTIME_FLAGS - selected - {"fused_layer_norm", "compile_learner"}
                   and getattr(config, f.name) != f.default)
    if extra:
        raise ValueError(f"l40s conflicts with saved runtime settings: {extra}")
    return switches([f"{key}=true" for key in sorted(selected)])


def fast_tf32_switches(config: HistoryPPOConfig, gpus: int, ranks: int, *,
                       compile_learner: bool | None = None) -> dict[str, bool]:
    """Keep compatible L40S kernels. Transition saved IEEE settings in one override."""
    base = replace(config, ddp_shared_snapshots=False, microbatch_adaptive=False,
                   amp_bf16=False, fast_masked_attention=False, fp8_ffn=False)
    controls = l40s_switches(base, gpus, ranks)
    controls.update(learner_small_attention=False, microbatch_adaptive=True, ddp_shared_adam=False)
    if compile_learner is None:
        compile_learner = config.compile_learner
    if compile_learner:
        # router_core exposes these operations to Inductor. Keep the registered
        # attention operators and the independent rollout/optimizer graphs.
        controls.update(learner_candidate_gate=False, learner_hidden_grad=False,
                        learner_hidden_forward=False)
    if ranks > gpus:
        controls.update(ddp_shared_router=False, ddp_shared_snapshots=True)
    return {"tf32": True, **controls}


def tf32_switches(config: HistoryPPOConfig, gpus: int, ranks: int) -> dict[str, bool]:
    """Transition from the IEEE preset atomically, including on a full resume."""
    available = l40s_switches(config, gpus, ranks)
    compatible = {
        "checkpoint_copy", "checkpoint_overlap", "ddp_fused_local_sum",
        "grid_review_shared", "learner_grid_init_partials", "learner_prefetch",
        "learner_reuse_labels", "learner_review_partials", "rollout_adaptive_trim",
        "rollout_compact_context", "rollout_host_bytes",
    }
    controls = {key: key in compatible for key in available}
    # The ordinary --set list must still reject precision changes.
    return {"tf32": True, **switches([f"{k}={str(v).lower()}" for k, v in controls.items()])}


def validate_resume(state: dict, manifest: dict, expected: HistoryPPOConfig,
                    identity: dict, ranks: int, allow_source_change: bool) -> HistoryPPOConfig:
    """Validate both the training state and the writer's original process layout."""
    run = state["run_identity"]
    if run["engine_digest"] != ENGINE or manifest["engine_digest"] != ENGINE:
        raise ValueError("unexpected engine digest")
    if run["source"] != identity and not allow_source_change:
        raise ValueError("a source change needs --allow-source-change")
    if manifest["source"] != run["source"] or manifest["lineage"] != state["lineage"]:
        raise ValueError("checkpoint does not match neighboring manifest")
    layout = manifest.get("distributed", {})
    if (layout.get("world_size", 1) != ranks or layout.get("rank", 0) != 0
            or (ranks > 1 and layout.get("ddp_backend") != "ipc")):
        raise ValueError("resume requires the same process layout and IPC backend")
    saved = HistoryPPOConfig.from_payload(state["config"], updates=expected.updates)
    changes = {k for k, value in vars(expected).items() if getattr(saved, k) != value}
    if changes - RUNTIME_FLAGS - DIRECT_RESUME_FLAGS:
        raise ValueError(f"recipe mismatch: {sorted(changes - RUNTIME_FLAGS - DIRECT_RESUME_FLAGS)}")
    progress = state["progress"]
    if not 0 < progress["updates"] < expected.updates:
        raise ValueError("use a checkpoint before the absolute update limit")
    if (not state.get("population") or not state.get("rng")
            or set(state.get("optimizer", {})) != {"actor", "critic"}
            or progress["teaching_updates"] != progress["updates"] or state.get("averaged_from")):
        raise ValueError("need a complete Borel 2 training checkpoint")
    return saved


def command(args: argparse.Namespace, controls: dict[str, bool | int | float]) -> list[str]:
    """Use the ordinary trainer for all ranks. Resume inherits all unmentioned options."""
    cmd = [sys.executable, "-u", "-m"]
    if args.ranks == 1:
        cmd += ["train.history_ppo"]
    else:
        cmd += ["train.history_ddp", "--world-size", str(args.ranks), "--spread-gpus",
                "--ddp-backend", "ipc", "--ddp-global-minibatch"]
    cmd += ["--device", "cuda", "--updates", str(args.updates), "--output", str(args.output)]
    if args.resume:
        cmd += ["--resume", str(args.resume)]
        if args.allow_source_change:
            cmd.append("--allow-source-change")
        for key, value in controls.items():
            cmd += ["--resume-set", f"{key}={str(value).lower()}"]
    else:
        cmd += ["--seed", str(args.seed), *RECIPE]
        for key, value in controls.items():
            if key == "rollout_trim_cuda_cache":
                cmd += ["--rollout-trim-cuda-cache", str(value).lower()]
            elif value:
                cmd.append("--" + key.replace("_", "-"))
    return cmd


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")


def _allocation(gpus: int) -> dict:
    """Do not open a CUDA context in the monitor. The batch script probes each card."""
    ids = os.environ["GZ_ALLOWED_GPU_UUIDS"]
    if (int(os.environ["GZ_ALLOWED_GPU_COUNT"]) != gpus
            or len(set(ids.split(","))) != gpus or os.environ["CUDA_VISIBLE_DEVICES"] != ids):
        raise ValueError("GPU count or visibility differs from guarded allocation")
    fields = subprocess.check_output([
        "nvidia-smi", "-i", ids, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True).splitlines()
    cards = [row.rsplit(", ", 1) for row in fields]
    if len(cards) != gpus or not all("L40S" in card[0] for card in cards):
        raise ValueError("expected one or two L40S devices")
    return dict(gpu_names=[c[0] for c in cards], driver=[c[1] for c in cards],
                cpus=int(os.environ["SLURM_CPUS_PER_TASK"]),
                mps=bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")),
                pinned=os.environ.get("GUANZERO_PINNED_UPLOAD"),
                alloc=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                nccl_copy=os.environ.get("NCCL_SHM_USE_CUDA_MEMCPY"))


def _run(cmd: list[str], root: Path, receipt: dict, period: int) -> int:
    marks: list[tuple[int, float]] = []
    saves = {}
    interrupted = pending = False

    def stop(signum, frame):
        nonlocal interrupted, pending
        interrupted = pending = True

    def read_output(proc: subprocess.Popen[str]) -> int:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith('{"update":'):
                tick = time.monotonic() - start
                emitted = time.time_ns()
                update = json.loads(line)["update"]
                marks.append((update, tick))
                if update % period == 0:
                    saves[update] = emitted
            print(line, end="", flush=True)
        return proc.wait()

    receipt["start_utc"] = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            # Python handles signals on the main thread. A signal delivered to
            # another thread cannot wake a blocking read on a silent pipe.
            with ThreadPoolExecutor(max_workers=1) as reader:
                child = reader.submit(read_output, proc)
                while not child.done():
                    if pending:
                        pending = False
                        proc.terminate()
                    wait((child,), timeout=0.25)
                code = child.result()
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
    wall = time.monotonic() - start
    files = []
    for update, stamp in saves.items():
        path = root / f"update-{update:06d}.pt"
        if path.is_file():
            stat = path.stat()
            files.append(dict(update=update, emission_ns=stamp, ctime_ns=stat.st_ctime_ns,
                              bytes=stat.st_size, visibility_s=(stat.st_ctime_ns - stamp) * 1.e-9))
    complete = (len(marks) == receipt["stop"] - receipt["started_update"]
                and all(u == receipt["started_update"] + i for i, (u, _) in enumerate(marks, 1))
                and len(files) == len(saves) and (root / "latest.pt").is_file())
    receipt.update(wall_s=wall, returncode=code, interrupted=interrupted,
                   complete=complete, marks=marks, periodic=files)
    _write(root / "segment.json", receipt)
    if code:
        return code
    return 0 if complete else (3 if interrupted else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", required=True, type=int, help="absolute completed update limit")
    parser.add_argument("--ranks", type=int, choices=[1, 2, 4, 8], required=True)
    parser.add_argument("--gpus", type=int, choices=[1, 2], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-four-matches", action="store_true",
                        help="split eight-match optimizer batches into passes of at most four "
                             "matches and disable cross-batch balancing on resume")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--allow-source-change", action="store_true")
    for name in ("--fused-layer-norm", "--compile-learner"):
        parser.add_argument(name, action=argparse.BooleanOptionalAction)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--ddp-shared-adam", action="store_true")
    for key in sorted(DIRECT_RESUME_FLAGS):
        parser.add_argument("--" + key.replace("_", "-"), type=type(getattr(HistoryPPOConfig, key)))
    parser.add_argument("--preset", choices=["l40s", "l40s-tf32", "l40s-tf32-fast"],
                        help="select the Borel 2 L40S runtime switches for this process layout")
    precision_flags = ("amp_bf16", "fast_masked_attention", "fp8_ffn")
    for key in precision_flags:
        parser.add_argument("--" + key.replace("_", "-"), action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if (args.gpus > args.ranks or args.ranks > 4 * args.gpus
            or bool(args.resume) != bool(args.checkpoint_sha256)
            or ((args.allow_source_change or args.resume_four_matches) and not args.resume)):
        parser.error("check the card layout and the resume path, digest and source flags")
    t0 = time.monotonic()
    identity = source_identity()
    if engine_digest() != ENGINE:
        raise ValueError("this recipe was verified on a different rules engine")
    config = recipe(args.seed, args.updates, args.ranks)
    if args.preset in ("l40s-tf32", "l40s-tf32-fast") and not args.resume:
        config = replace(config, tf32=True)
    recipe_changes = {key: getattr(args, key) for key in sorted(DIRECT_RESUME_FLAGS)
                      if getattr(args, key) is not None}
    runtime = []
    for item in args.set:
        key = item.partition("=")[0].strip().replace("-", "_")
        if key in DIRECT_RESUME_FLAGS:
            if key in recipe_changes:
                parser.error(f"duplicate {key}")
            recipe_changes.update(parse_resume_overrides([item]))
        else:
            runtime.append(item)
    if args.preset and runtime:
        parser.error("runtime --set conflicts with --preset")
    if recipe_changes and not args.resume:
        parser.error("recipe changes require --resume")
    controls = switches(runtime)
    first, prior = 0, 0.
    if args.resume:
        if sha256(args.resume) != args.checkpoint_sha256:
            raise ValueError("checkpoint digest mismatch")
        state = load_checkpoint(args.resume, "cpu")
        manifest = json.loads((args.resume.parent / "manifest.json").read_text(encoding="utf-8"))
        if args.preset in ("l40s-tf32", "l40s-tf32-fast") and state["config"].get("tf32") is True:
            config = replace(config, tf32=True)
        # Accept exactly the original layout or a previous four-match handoff.
        # Never accept a different candidate budget or a different optimizer batch.
        if ((args.resume_four_matches or args.preset == "l40s-tf32-fast")
                and state["config"].get("microbatch_matches") == 4):
            config = replace(config, microbatch_matches=4, balance_candidates=False)
        config = validate_resume(state, manifest, config, identity, args.ranks, args.allow_source_change)
        first = state["progress"]["updates"]
        prior = state["progress"]["elapsed_seconds"]
        del state
    if args.preset == "l40s":
        controls = l40s_switches(config, args.gpus, args.ranks)
    elif args.preset == "l40s-tf32-fast":
        controls = fast_tf32_switches(config, args.gpus, args.ranks,
                                      compile_learner=args.compile_learner)
    elif args.preset == "l40s-tf32":
        controls = tf32_switches(config, args.gpus, args.ranks)
    for key in ("fused_layer_norm", "compile_learner"):
        if getattr(args, key) is not None:
            controls[key] = getattr(args, key)
    controls.update(recipe_changes)
    if args.ddp_shared_adam:
        if args.preset != "l40s-tf32-fast" or args.ranks <= args.gpus:
            parser.error("--ddp-shared-adam requires the fast preset and multiple ranks per GPU")
        controls["ddp_shared_adam"] = True
    for key in precision_flags:
        if getattr(args, key):
            if args.preset != "l40s-tf32-fast":
                parser.error("standalone precision flags require --preset l40s-tf32-fast, otherwise use --set")
            controls[key] = True
    if args.resume_four_matches:
        controls = {**controls, "microbatch_matches": 4, "balance_candidates": False}
    elif args.preset == "l40s-tf32-fast" and args.resume:
        controls.update(microbatch_matches=8, balance_candidates=True)
    config = replace(config, **controls)
    active = {k: getattr(config, k) for k in sorted(RUNTIME_FLAGS)}
    print(json.dumps(dict(source=identity["source_sha256"], engine=ENGINE, seed=config.seed,
                          start=first, stop=args.updates, ranks=args.ranks, gpus=args.gpus,
                          preset=args.preset, runtime=active, tf32=config.tf32,
                          **{key: getattr(config, key) for key in sorted(DIRECT_RESUME_FLAGS)},
                          microbatch_matches=config.microbatch_matches,
                          balance_candidates=config.balance_candidates)), flush=True)
    if args.check_only:
        return 0
    if config.tf32:
        if "NVIDIA_TF32_OVERRIDE" in os.environ:
            raise ValueError("unset NVIDIA_TF32_OVERRIDE for l40s-tf32")
    elif os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise ValueError("require NVIDIA_TF32_OVERRIDE=0 for every process")
    allocation = _allocation(args.gpus)
    if args.ranks > args.gpus and not allocation["mps"]:
        raise ValueError("shared GPUs require the allocation's private MPS daemon")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.resume:
        _write(args.output / "start.json", dict(checkpoint_sha256=args.checkpoint_sha256,
               update=first, seed=config.seed, world_size=args.ranks, **allocation))
    else:
        _write(args.output / "fresh.json", dict(seed=config.seed, world_size=args.ranks, **allocation))
    applied = [f"{key}={str(value).lower()}" for key, value in controls.items()]
    receipt = dict(source=identity["source_sha256"], started_update=first, stop=args.updates,
                   saved_elapsed=prior, args=applied, preset=args.preset, runtime=active,
                   check_s=time.monotonic() - t0)
    return _run(command(args, controls), args.output, receipt, config.checkpoint_updates)


if __name__ == "__main__":
    raise SystemExit(main())
