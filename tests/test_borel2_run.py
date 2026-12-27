"""Finite Borel 2 launcher, including standalone staging and process receipts."""
import argparse
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.velocity import borel2_run as run, borel2_stage as stage
from train.history_config import RUNTIME_FLAGS, RESUME_OVERRIDES, HistoryPPOConfig, config_dict
from train.history_rollout import HistoryCollector


def test_performance_switches_preserve_positional_apis():
    from bench.borel2_wall import RUNTIME_FLAGS as wall_flags

    assert run.RUNTIME_FLAGS is wall_flags is RUNTIME_FLAGS
    assert RUNTIME_FLAGS < RESUME_OVERRIDES
    assert {"tf32", "microbatch_matches", "balance_candidates"}.isdisjoint(RUNTIME_FLAGS)
    new_flags = RUNTIME_FLAGS - {"learner_cuda_graphs", "rollout_trim_cuda_cache"}
    params = inspect.signature(HistoryPPOConfig).parameters
    assert {k for k, p in params.items() if p.kind == p.KEYWORD_ONLY} == new_flags | {
        "rollout_async_env", "rollout_lanes", "optimizer", "muon_lr", "muon_momentum",
        "muon_ns_steps", "muon_weight_decay", "actor_epochs", "critic_epochs",
        "critic_replay_updates", "paired_branch_points", "q_cv", "q_cv_frozen_lag",
        "q_cv_alpha_future", "q_cv_alpha_current", "q_cv_auto_alpha", "snapshot_static_aux",
        "snapshot_static_aux_weight"}
    assert all(params[k].default is False for k in new_flags)
    assert params["rollout_async_env"].default is False and params["rollout_lanes"].default == 1
    assert new_flags.isdisjoint(config_dict(HistoryPPOConfig()))
    before = (
        "env actor store buffer generator device seat_policy record_choices resolve_policy "
        "assignment_log identity_update kv_cache profile reuse_cache_lengths "
        "batch_snapshot_policies paged_cache batch_snapshot_encoder joint_learner "
        "grouped_router page_span prefill_learner_cache triton_paged_attention "
        "decoder_kv_cache compact_snapshot_kv snapshot_decoder_kv_cache factor_scorer_input "
        "candidate_router_triton snapshot_greedy tribute_policy"
    ).split()
    params = inspect.signature(HistoryCollector).parameters
    assert [k for k, p in params.items() if p.kind != p.KEYWORD_ONLY] == before
    assert all(p.default is False for p in params.values() if p.kind == p.KEYWORD_ONLY)


def test_frozen_recipe_and_fresh_flags(tmp_path):
    digest = hashlib.sha256(("\n".join(run.RECIPE) + "\n").encode()).hexdigest()
    assert digest == "3e243bce2952ec09e29a0362017fbe810013a18469bbd262fdd822eacf1d6422"
    one = run.recipe(629, 38, 1)
    assert one.epochs == 2 and one.candidate_router_width == 384
    assert one.candidate_router_slots == one.candidate_router_heads == 8
    assert one.grid_reviews == "1,3" and one.critic_teaching
    assert one.teaching_warmup_updates == 100 and one.grid_layers == 2
    assert not one.tf32 and not one.ddp_global_minibatch
    assert run.recipe(629, 38, 8) == replace(one, ddp_global_minibatch=True)
    args = argparse.Namespace(resume=None, output=tmp_path, updates=38, seed=629, ranks=1)
    controls = run.switches(["learner_head_grad=true", "rollout_trim_cuda_cache=false"])
    cmd = run.command(args, controls)
    assert cmd[3] == "train.history_ppo"
    actual = run.config_from_args(run.build_parser().parse_args(cmd[4:]))
    assert actual == replace(one, **controls)
    args.ranks = 4
    args.resume = Path("train/latest.pt")
    args.allow_source_change = True
    cmd = run.command(args, controls)
    assert cmd[3] == "train.history_ddp" and "--ddp-global-minibatch" in cmd
    assert "--allow-source-change" in cmd and "--allow-engine-change" not in cmd
    assert cmd.count("--resume-set") == 2 and "--epochs" not in cmd


@pytest.mark.parametrize("items", [
    ["epochs=1"], ["tf32=true"], ["learner_head_stats=true", "learner-head-stats=false"],
    ["rollout_trim_cuda_cache=auto"], ["profile_collection=true"], ["num_envs=64"],
])
def test_reject_recipe_drift(items):
    with pytest.raises(ValueError):
        run.switches(items)


@pytest.mark.parametrize("gpus,ranks", [(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (2, 8)])
def test_l40s_expands_to_reversible_implementation_flags(gpus, ranks, tmp_path):
    config = run.recipe(4567, 124, ranks)
    flags = run.l40s_switches(config, gpus, ranks)
    distributed = {"ddp_overlap_router"} if ranks > 1 else set()
    if ranks > gpus:
        distributed.update({"ddp_fused_local_sum", "ddp_shared_adam", "ddp_shared_router"})
    assert len(flags) == 29 + len(distributed)
    assert all(flags.values())
    assert {"checkpoint_overlap", "rollout_fused_readout", "learner_review_partials"} <= flags.keys()
    assert {"learner_small_attention", "learner_candidate_gate", "learner_hidden_grad",
            "candidate_split_report", "learner_hidden_forward", "rollout_summary_pages"} <= flags.keys()
    assert "rollout_reserve_slots" in flags
    assert {k for k in flags if k.startswith("ddp_")} == distributed
    target = replace(config, **flags)
    assert run.l40s_switches(target, gpus, ranks) == flags
    assert replace(target, **{k: False for k in flags}) == config
    args = argparse.Namespace(resume=None, output=tmp_path, updates=124, seed=4567, ranks=ranks)
    cmd = run.command(args, flags)
    cli = cmd[cmd.index("--device"):]
    parsed = run.config_from_args(run.build_parser().parse_args(cli))
    assert replace(parsed, ddp_global_minibatch=ranks > 1) == target
    args.resume = tmp_path / "latest.pt"
    args.allow_source_change = False
    cmd = run.command(args, flags)
    assert run.switches([cmd[i+1] for i, k in enumerate(cmd) if k == "--resume-set"]) == flags


def test_l40s_rejects_other_experiments_and_unsupported_layouts(tmp_path, capsys):
    config = run.recipe(4567, 124, 1)
    with pytest.raises(ValueError, match="saved runtime settings"):
        run.l40s_switches(replace(config, learner_head_grad=True), 1, 1)
    with pytest.raises(ValueError, match="saved runtime settings"):
        run.l40s_switches(replace(config, rollout_trim_cuda_cache=False), 1, 1)
    for cards, ranks in ((1, 8), (2, 1), (3, 4)):
        with pytest.raises(ValueError, match="no l40s preset"):
            run.l40s_switches(run.recipe(4567, 124, ranks), cards, ranks)
    two = run.recipe(4567, 124, 2)
    shared = replace(two, **run.l40s_switches(two, 1, 2))
    with pytest.raises(ValueError, match="saved runtime settings"):
        run.l40s_switches(shared, 2, 2)
    args = ["--output", str(tmp_path / "out"), "--seed", "4567", "--updates", "124",
            "--gpus", "1", "--ranks", "1", "--check-only", "--preset", "l40s"]
    assert run.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["preset"] == "l40s" and out["tf32"] is False
    assert out["runtime"]["rollout_short_graph"] and not out["runtime"]["ddp_shared_router"]
    with pytest.raises(SystemExit):
        run.main([*args, "--set", "learner_head_grad=true"])


@pytest.mark.parametrize("cards,ranks", [(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (2, 8)])
def test_tf32_preset_switches_precision_as_one_resume_change(cards, ranks, tmp_path):
    original = run.recipe(881, 800, ranks)
    ieee = replace(original, **run.l40s_switches(original, cards, ranks))
    changes = run.tf32_switches(ieee, cards, ranks)
    target = replace(ieee, **changes)
    assert target.tf32 and target.fused_adam and target.rollout_grouped_router
    assert not target.learner_adam_graph and not target.ddp_shared_router
    assert sum(getattr(target, k) is True for k in run.RUNTIME_FLAGS) == 10 + (ranks > cards)
    assert run.tf32_switches(target, cards, ranks) == changes
    args = argparse.Namespace(resume=None, output=tmp_path, updates=800, seed=881, ranks=ranks)
    cmd = run.command(args, changes)
    parsed = run.config_from_args(run.build_parser().parse_args(cmd[cmd.index("--device"):]))
    assert replace(parsed, ddp_global_minibatch=ranks > 1) == target
    args.resume = tmp_path / "latest.pt"
    args.allow_source_change = True
    cmd = run.command(args, changes)
    overrides = run.parse_resume_overrides([cmd[i+1] for i,k in enumerate(cmd) if k == "--resume-set"])
    assert HistoryPPOConfig.from_payload(config_dict(ieee), **overrides) == target
    assert HistoryPPOConfig.from_payload(config_dict(target), **overrides) == target


def _saved():
    c = run.recipe(627, 42, 4)
    info = dict(engine_digest=run.ENGINE, source={"source_sha256": "base"})
    manifest = dict(**info, lineage="test", distributed=dict(rank=0, ddp_backend="ipc", world_size=4))
    state = dict(run_identity=info, lineage="test", optimizer=dict(actor={}, critic={}),
                 progress=dict(updates=42, teaching_updates=42, elapsed_seconds=20.),
                 population={"next_id": 10}, rng={"sampler": [1]}, config=config_dict(c))
    return state, manifest


def test_layout_and_source_controls():
    state, manifest = _saved()
    target = run.recipe(627, 128, 4)
    with pytest.raises(ValueError, match="source change"):
        run.validate_resume(state, manifest, target, {}, 4, False)
    assert run.validate_resume(state, manifest, target, {}, 4, True) == target
    with pytest.raises(ValueError, match="process layout"):
        run.validate_resume(state, manifest, target, {}, 8, True)
    with pytest.raises(ValueError, match="recipe mismatch"):
        run.validate_resume(state, manifest, replace(target, seed=18), {}, 4, True)
    with pytest.raises(ValueError, match="absolute update limit"):
        run.validate_resume(state, manifest, replace(target, updates=42), {}, 4, True)
    for key in ("rng", "population", "optimizer"):
        with pytest.raises(ValueError, match="complete"):
            run.validate_resume({**state, key: {}}, manifest, target, {}, 4, True)
    for key in ("lineage", "source", "engine_digest"):
        with pytest.raises(ValueError):
            run.validate_resume(state, {**manifest, key: "wrong"}, target, {}, 4, True)


def test_check_only_does_not_create_output_or_load_unverified_input(tmp_path, monkeypatch):
    root = tmp_path / "output"
    args = ["--output", str(root), "--seed", "627", "--updates", "82", "--ranks", "4",
            "--gpus", "1", "--check-only"]
    assert run.main(args) == 0
    state, manifest = _saved()
    resume = tmp_path / "latest.pt"
    resume.write_bytes(b"ignored payload")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    calls = []
    monkeypatch.setattr(run, "load_checkpoint", lambda path, device: calls.append(path) or state)
    control = ["--resume", str(resume), "--allow-source-change", "--checkpoint-sha256"]
    with pytest.raises(ValueError, match="digest mismatch"):
        run.main([*args, *control, "a" * 64])
    assert not calls
    assert run.main([*args, *control, run.sha256(resume), "--set", "learner_head_grad=true"]) == 0
    assert calls == [resume] and not root.exists()
    with pytest.raises(SystemExit):
        run.main([*args, "--ranks", "8"])


def test_check_card_visibility_before_launch(monkeypatch):
    monkeypatch.setenv("GZ_ALLOWED_GPU_COUNT", "2")
    monkeypatch.setenv("GZ_ALLOWED_GPU_UUIDS", "a,b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "a,b")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "L40S, 1\nL40S, 1\n")
    assert run._allocation(2)["gpu_names"] == ["L40S", "L40S"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "b,a")
    with pytest.raises(ValueError, match="visibility"):
        run._allocation(2)


@pytest.mark.parametrize("preset,sms,expected", [
    ("l40s-tf32-fast", 70, "142 SMs"), ("l40s-tf32-fast", 142, "product"),
    ("l40s-tf32", 70, "142 SMs"), ("l40s-tf32", 142, "product"),
    ("l40s", 70, "142 SMs"), ("l40s", 106, "142 SMs"),
    ("l40s", 142, "product"), ("", 70, "product"),
])
def test_probe_checks_the_mps_clients_visible_processors(monkeypatch, preset, sms, expected):
    wrapper = (stage.ROOT / "scripts/velocity/borel2.sh").read_text()
    probe = wrapper.split("probe_device() {", 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    device = SimpleNamespace(name="NVIDIA L40S", total_memory=46068 * 2**20, multi_processor_count=sms)

    def product(*args, **kwargs):
        raise RuntimeError("reached the FP32 product")

    torch = SimpleNamespace(
        __version__="2.11.0+cu128", set_float32_matmul_precision=lambda precision: None,
        backends=SimpleNamespace(cudnn=SimpleNamespace()), ones=product,
        cuda=SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda i: device))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setattr(sys, "argv", ["-", "1", preset])
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "test")
    with pytest.raises(RuntimeError, match=expected):
        exec(compile(probe, "borel2.sh:probe_device", "exec"), {})


@pytest.mark.skipif(sys.platform != "linux", reason="Velocity wrapper requires GNU userland")
@pytest.mark.parametrize("mode", [
    "fresh", "resume", "ecc", "invalid", "parallel", "bad_copy", "bad_serial", "interrupt", "thread_interrupt",
    "one_retry", "failed_sync", "sync_marker", "tf32", "tf32-fast",
])
def test_slurm_script_stages_and_forwards_preset(tmp_path, monkeypatch, capsys, mode):
    """Exercise the actual wrapper, substituting only host and GPU dependencies."""
    stub = {
        "gz_job_lib.sh": """
gz_secure_dir() { GZ_SHM_ROOT="$GZ/shm"; mkdir "$GZ_SHM_ROOT"; }
gz_die() { echo "$*" >&2; exit 9; }
gz_stop_sync() { echo stopped >"$GZ/calls"; }
gz_sync_back() {
    echo copy >>"$GZ/calls"
    case $TEST_MODE in
        failed_sync) return 23 ;;
        one_retry) [[ $(wc -l <"$GZ/calls") == 3 ]] || return 23 ;;
        sync_marker) touch "$R/.gz-sync-failed" ;;
    esac
    cp -R "$R/." "$R_HOME/"
    if [[ "$TEST_MODE" == bad_copy || "$TEST_MODE" == bad_serial ]]; then
        echo stale >"$R_HOME/train/latest.pt"
    fi
}
""",
        "gz_job_env.sh": """
R="$GZ_SHM_ROOT/runs/$RUN"
mkdir -p "$R"
PY="$GZ/monitor"
GZ_ALLOWED_GPU_COUNT=1
GZ_ALLOWED_GPU_UUIDS=GPU-test
""",
        "requirements-velocity.txt": "",
        "build_shm_env.sh": 'echo "$SLURM_SUBMIT_DIR"\n',
        "nvidia-smi": '#!/bin/sh\necho "$TEST_ERRORS"\n',
        "nvidia-cuda-mps-control": '#!/bin/sh\nif [ "$1" != -d ]; then cat >/dev/null; echo 123; fi\n',
        "rsync": '#!/bin/sh\ncp "$3" "$4"\n',
        "monitor": """#!/bin/sh
if [ "$1" = - ]; then
    if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && [ "$3" != "l40s" ]; then exit 8; fi
    cat >/dev/null
    exit 0
fi
if [ "$1" = -I ]; then exec "$REAL_PY" "$@"; fi
if [ "$TEST_MODE" = tf32 ] || [ "$TEST_MODE" = tf32-fast ]; then
    [ -z "${NVIDIA_TF32_OVERRIDE+x}" ] || exit 7
else
    [ "$NVIDIA_TF32_OVERRIDE" = 0 ] || exit 7
fi
printf '%s\\n' "$@" >"$GZ/argv"
mkdir "$R/train"
echo saved >"$R/train/latest.pt"
""",
    }
    interrupted = mode in ("interrupt", "thread_interrupt")
    if interrupted:
        # Keep signals inside the mock job's isolated session.
        stub["monitor"] = stub["monitor"].replace(
            'echo saved >"$R/train/latest.pt"',
            'exec "$REAL_PY" "$GZ/interrupt.py" "$R/train"',
        )
        stub["interrupt.py"] = """
import os
from pathlib import Path
import sys
sys.path[:0] = os.environ["TEST_IMPORTS"].split(os.pathsep)
from scripts.velocity.borel2_run import _run

root = Path(sys.argv[1])
if os.environ["TEST_MODE"] == "thread_interrupt":
    import signal, threading, time
    def notify():
        # A signal delivered to a different thread cannot interrupt the
        # monitor's blocking read. The trainer stays silent until stopped.
        while not (root / "ready").exists():
            time.sleep(0.01)
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
    threading.Thread(target=notify, daemon=True).start()
cmd = [sys.executable, "-u", str(Path(__file__).with_name("trainer.py")), str(root), str(os.getppid())]
raise SystemExit(_run(cmd, root, dict(started_update=122, stop=130), 124))
"""
        stub["trainer.py"] = """
import json, os, signal, sys, time
from pathlib import Path
root = Path(sys.argv[1])
def stop(sig, frame):
    (root / 'latest.pt').write_bytes(b'complete boundary')
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
print(json.dumps({'update': 123}), flush=True)
assert os.getpid() != os.getpgrp() == int(sys.argv[2])
if os.environ["TEST_MODE"] == "thread_interrupt":
    (root / "ready").touch()
else:
    os.kill(int(sys.argv[2]), signal.SIGUSR1)
time.sleep(6)
raise SystemExit(8)
"""
    path = tmp_path / "scripts/velocity/borel2_verify.py"
    path.parent.mkdir(parents=True)
    path.write_bytes((stage.ROOT / "scripts/velocity/borel2_verify.py").read_bytes())
    for name, body in stub.items():
        (tmp_path / name).write_text(body)
        (tmp_path / name).chmod(0o700)
    (tmp_path / "SHA256SUMS").write_text("".join(
        f"{run.sha256(tmp_path / name)}  {name}\n" for name in stub))
    preset = f"l40s-{mode}" if mode.startswith("tf32") else "l40s"
    argv = ["bash", str(stage.ROOT / "scripts/velocity/borel2.sh"),
            "4" if mode == "resume" else "1", "124", "627", "--preset", preset]
    if mode == "resume":
        state, manifest = _saved()
        previous = tmp_path / "latest.pt"
        previous.write_bytes(b"prior")
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        argv.extend(["--resume", str(previous), "--checkpoint-sha256", run.sha256(previous),
                     "--allow-source-change", "--resume-four-matches",
                     "--snapshot-probability", "0.25", "--gae-lambda", "0.9"])
        monkeypatch.setattr(run, "load_checkpoint", lambda path, device: state)
    if mode == "tf32-fast":
        argv.append("--compile-learner")
    if mode == "invalid":
        argv += ["--epochs", "1"]
    if mode in ("parallel", "bad_copy") or interrupted:
        argv += ["--parallel-verify"]
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="2048", USER="test", REAL_PY=sys.executable,
               PATH=f"{tmp_path}:{os.environ['PATH']}", TEST_ERRORS="2" if mode == "ecc" else "0",
               TEST_MODE=mode, SLURM_CPUS_PER_TASK="4")
    if interrupted:
        env["TEST_IMPORTS"] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path)
    proc = subprocess.run(
        argv, env=env, capture_output=True, text=True, start_new_session=interrupted,
        timeout=45 if interrupted else 15,
    )
    copies = 2 if mode in ("failed_sync", "one_retry") else 1
    assert (tmp_path / "calls").read_text().split() == ["stopped"] + ["copy"] * copies
    if mode in ("failed_sync", "sync_marker"):
        assert proc.returncode == 4
        assert not (tmp_path / "runs/borel2-2048/verified.sha256").exists()
        return
    if interrupted:
        assert proc.returncode == 3, (proc.stdout, proc.stderr)
        saved = tmp_path / "runs/borel2-2048"
        report = json.loads((saved / "train/segment.json").read_text())
        assert report["interrupted"] and not report["complete"]
        assert report["returncode"] == 0 and [u for u, _ in report["marks"]] == [123]
        assert (saved / "train/latest.pt").read_bytes() == b"complete boundary"
        assert (saved / "verified.sha256").read_text().split() == [
            run.sha256(saved / "train/latest.pt"), "train/latest.pt"]
        return
    if mode in ("bad_copy", "bad_serial"):
        assert proc.returncode == 4 and "digest mismatch" in proc.stderr
        assert not (tmp_path / "runs/borel2-2048/verified.sha256").exists()
        return
    if mode in ("ecc", "invalid"):
        assert proc.returncode == (6 if mode == "ecc" else 9), proc.stderr
        assert not (tmp_path / "argv").exists()
        return
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    readers = min(4, len(os.sched_getaffinity(0))) if mode == "parallel" else 1
    assert f"verified 1 checkpoint pairs with {readers} readers" in proc.stdout
    args = (tmp_path / "argv").read_text().splitlines()
    assert "--parallel-verify" not in args
    assert args[:5] == ["-u", "-m", "scripts.velocity.borel2_run", "--preset", preset]
    assert args.count("--preset") == 1
    if mode == "resume":
        staged = Path(args[args.index("--resume") + 1])
        assert staged != previous and staged.read_bytes() == previous.read_bytes() == b"prior"
    assert run.main([*args[3:], "--check-only"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    if mode == "resume":
        assert receipt["microbatch_matches"] == 4 and not receipt["balance_candidates"]
        assert (receipt["snapshot_probability"], receipt["gae_lambda"]) == (.25, .9)
    assert receipt["tf32"] is mode.startswith("tf32")
    assert receipt["runtime"]["compile_learner"] is (mode == "tf32-fast")
    assert receipt["preset"] == preset and receipt["start"] == (42 if mode == "resume" else 0)
    saved = tmp_path / "runs/borel2-2048"
    assert (saved / "verified.sha256").read_text().split() == [
        run.sha256(saved / "train/latest.pt"), "train/latest.pt"]


@pytest.mark.parametrize("complete", [True, False])
def test_launch_receipts_count_only_finished_updates_and_saves(tmp_path, complete):
    commands = [
        "from pathlib import Path",
        "import json",
        "print(json.dumps(dict(update=124)), flush=True)",
        f"Path({str(tmp_path / 'update-000124.pt')!r}).write_text('first')",
        f"Path({str(tmp_path / 'latest.pt')!r}).write_text('last')",
    ]
    if complete:
        commands.append("print(json.dumps(dict(update=125)), flush=True)")
    rc = run._run([sys.executable, "-c", "\n".join(commands)], tmp_path,
                  dict(started_update=123, stop=125), 124)
    receipt = json.loads((tmp_path / "segment.json").read_text())
    assert (rc == 0) == complete == receipt["complete"]
    assert receipt["periodic"][0]["bytes"] == 5
    assert len(receipt["marks"]) == 1 + int(complete)


def test_stage_refuses_dirty_and_existing_directories(tmp_path, monkeypatch):
    def package(path):
        path.write_bytes(b"fake")
        return dict(dirty=dirty, files={f"scripts/velocity/{name}":
                    run.sha256(stage.ROOT / "scripts/velocity" / name) for name in stage.FILES},
                    source_sha256="fixed", archive_sha256=run.sha256(path), revision="frozen")

    monkeypatch.setattr(stage, "pack_source", package)
    dirty = True
    with pytest.raises(ValueError, match="committed"):
        stage.stage(tmp_path / "dirty")
    assert not (tmp_path / "dirty/SHA256SUMS").exists()
    dirty = False
    target = tmp_path / "new"
    assert stage.stage(target)["source_sha256"] == "fixed"
    with pytest.raises(FileExistsError):
        stage.stage(target)
    receipt = (target / "SHA256SUMS").read_text().splitlines()
    assert len(receipt) == len(stage.FILES) + 1
    for line in receipt:
        key, name = line.split()
        assert key == run.sha256(target / name)
    subprocess.run(["bash", "-n", str(target / "borel2.sh")], check=True)


def test_four_match_resume_transition_and_next_handoff(tmp_path, monkeypatch):
    state, manifest = _saved()
    path = tmp_path / "latest.pt"
    path.write_bytes(b"resume")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(run, "load_checkpoint", lambda *args: state)
    monkeypatch.setattr(run, "_allocation", lambda *args: {"mps": True})
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    seen = []

    def capture(cmd, root, receipt, period):
        overrides = run.parse_resume_overrides(
            [cmd[i + 1] for i, item in enumerate(cmd) if item == "--resume-set"])
        assert "microbatch_matches=4" in receipt["args"]
        assert "balance_candidates=false" in receipt["args"]
        seen.append(HistoryPPOConfig.from_payload(state["config"], **overrides))
        return 0

    monkeypatch.setattr(run, "_run", capture)
    flags = ["--seed", "627", "--updates", "82", "--gpus", "2", "--ranks", "4",
             "--preset", "l40s-tf32", "--output"]
    with pytest.raises(SystemExit):
        run.main([*flags, str(tmp_path / "fresh"), "--resume-four-matches"])
    source = ["--resume", str(path), "--checkpoint-sha256", run.sha256(path),
              "--allow-source-change"]
    for i in range(2):
        assert run.main([*flags, str(tmp_path / str(i)), *source, "--resume-four-matches"]) == 0
        cfg = seen[-1]
        assert (cfg.minibatch_matches, cfg.microbatch_matches, cfg.balance_candidates,
                cfg.microbatch_candidates, cfg.epochs, cfg.tf32) == (8, 4, False, 22000, 2, True)
        state["config"] = config_dict(cfg)
    assert seen[0] == seen[1]
    with pytest.raises(ValueError, match="recipe mismatch"):
        run.main([*flags, str(tmp_path / "default"), *source, "--check-only"])
    state["config"]["microbatch_candidates"] = 18000
    with pytest.raises(ValueError, match="recipe mismatch"):
        run.main([*flags, str(tmp_path / "bad"), *source, "--resume-four-matches", "--check-only"])


@pytest.mark.parametrize("gpus,ranks", [(1, 1), (1, 4), (2, 2), (2, 8)])
def test_fast_tf32_preset_preserves_recipe(gpus, ranks):
    base = run.recipe(42, 12, ranks)
    ieee = replace(base, **run.l40s_switches(base, gpus, ranks))
    flags = run.fast_tf32_switches(ieee, gpus, ranks)
    fast = replace(ieee, **flags)
    assert fast.policy_config() == base.policy_config()
    assert fast.tf32 and fast.microbatch_adaptive and not fast.learner_small_attention
    assert fast.ddp_shared_snapshots == (ranks > gpus)
    assert not fast.ddp_shared_adam and fast.microbatch_matches == 8 and fast.balance_candidates
    assert fast.ddp_overlap_router == (ranks > 1)
    assert fast.learner_hidden_forward and fast.learner_hidden_grad and fast.rollout_summary_pages
    assert run.fast_tf32_switches(fast, gpus, ranks) == flags
    assert replace(fast, rollout_grouped_tiles=True).rollout_grouped_tiles
    assert replace(ieee, learner_small_attention=False, tf32=True).tf32


def test_fast_resume_epochs_and_shared_adam(tmp_path, monkeypatch, capsys):
    state, manifest = _saved()
    state["config"].update(microbatch_matches=4, balance_candidates=False)
    path = tmp_path / "latest.pt"
    path.write_bytes(b"resume")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(run, "load_checkpoint", lambda *args: state)
    flags = ["--seed", "627", "--updates", "82", "--gpus", "2", "--ranks", "4",
             "--preset", "l40s-tf32-fast", "--output", str(tmp_path / "out"),
             "--resume", str(path), "--checkpoint-sha256", run.sha256(path),
             "--allow-source-change", "--check-only"]
    for extra in (["--set", "snapshot_probability=0.25", "--set", "gae_lambda=0.90"],
                  ["--snapshot-probability", "0.25", "--gae-lambda", "0.90"], []):
        assert run.main(flags + extra) == 0
        record = json.loads(capsys.readouterr().out)
        assert (record["snapshot_probability"], record["gae_lambda"]) == (.25, .9)
        state["config"].update(snapshot_probability=.25, gae_lambda=.9)
    for extra in (["--set", "actor_epochs=1", "--set", "critic_epochs=2"],
                  ["--actor-epochs", "1", "--critic-epochs", "2"], []):
        assert run.main(flags + extra) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["microbatch_matches"] == 8 and record["balance_candidates"]
        assert not record["runtime"]["ddp_shared_adam"]
        assert (record["actor_epochs"], record["critic_epochs"]) == (1, 2)
        state["config"].update(actor_epochs=1, critic_epochs=2)
    assert run.main(flags + ["--ddp-shared-adam", "--actor-epochs", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["runtime"]["ddp_shared_adam"]


@pytest.mark.parametrize("gpus,ranks", [(1, 1), (2, 8)])
def test_fast_compile_four_match_preflight(tmp_path, capsys, gpus, ranks):
    from train.ckpt import save_checkpoint

    state, manifest = _saved()
    if ranks == 1:
        manifest.pop("distributed")
    else:
        manifest["distributed"]["world_size"] = ranks
    base = run.recipe(627, 42, ranks)
    live = replace(base, **run.tf32_switches(base, gpus, ranks),
                   microbatch_matches=4, balance_candidates=False)
    state.update(config=config_dict(live), model={}, model_config=vars(live.policy_config()))
    path = tmp_path / "latest.pt"
    save_checkpoint(path, state)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    flags = ["--seed", "627", "--updates", "82", "--gpus", str(gpus), "--ranks", str(ranks),
             "--preset", "l40s-tf32-fast", "--output", str(tmp_path / "out"),
             "--resume", str(path), "--checkpoint-sha256", run.sha256(path),
             "--allow-source-change", "--check-only", "--resume-four-matches",
             "--compile-learner", "--actor-epochs", "1", "--critic-epochs", "2",
             "--snapshot-probability", "0.25"]
    assert run.main(flags) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["start"] == 42 and report["tf32"]
    assert (report["snapshot_probability"], report["gae_lambda"]) == (.25, .95)
    assert (report["actor_epochs"], report["critic_epochs"]) == (1, 2)
    assert report["microbatch_matches"] == 4 and not report["balance_candidates"]
    active = report["runtime"]
    assert active["ddp_shared_snapshots"] == (ranks > gpus)
    assert active["ddp_overlap_router"] == (ranks > 1)
    assert not active["ddp_shared_adam"] and not active["learner_cuda_graphs"]
    for name in ("grouped", "rank", "append", "decoder", "summary", "short"):
        assert active[f"rollout_{name}_graph"]
    for name in ("compile_learner", "learner_adam_graph", "learner_clip_graph",
                 "microbatch_adaptive", "candidate_tiled_feedback", "candidate_split_report",
                 "learner_candidate_partials", "learner_grid_init_partials",
                 "learner_review_partials", "grid_review_shared", "rollout_summary_pages"):
        assert active[name]
    compiled = replace(live, **active, actor_epochs=1, critic_epochs=2)
    assert compiled.policy_config() == live.policy_config() and compiled.candidate_router_triton
    inherited = run.fast_tf32_switches(compiled, gpus, ranks)
    eager = run.fast_tf32_switches(compiled, gpus, ranks, compile_learner=False)
    for key in ("learner_candidate_gate", "learner_hidden_grad", "learner_hidden_forward"):
        assert not active[key] and not inherited[key] and eager[key]
    assert not (tmp_path / "out").exists()
