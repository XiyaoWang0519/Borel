"""Shell-level tests for scripts/velocity (Velocity node-local staging).

The scripts run inside SLURM batch shells that use ``set -euo pipefail``, so
every case runs the real bash under that mode with stubbed scontrol/nvidia-smi.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VELOCITY = ROOT / "scripts" / "velocity"
LIB = VELOCITY / "gz_job_lib.sh"
BUILD = VELOCITY / "build_shm_env.sh"
JOB_ENV_SCRIPT = VELOCITY / "gz_job_env.sh"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("rsync") is None or shutil.which("flock") is None,
    reason="Velocity scripts need Linux with rsync and flock",
)

NVIDIA_SMI_Q = "".join(
    f"GPU 0000:{i:02d}:00.0\n    GPU UUID : GPU-{'abcd'[i]}\n    Minor Number : {i}\n" for i in range(4)
)


def _write_exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


def _stub_bin(tmp_path: Path, scontrol: str | None, tres: str | None) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, out in (("scontrol", scontrol), ("squeue", tres)):
        if out is None:
            _write_exe(bin_dir / name, "#!/bin/sh\nexit 1\n")
        else:
            (tmp_path / f"{name}.out").write_text(out)
            _write_exe(bin_dir / name, f"#!/bin/sh\ncat '{tmp_path / name}.out'\n")
    (tmp_path / "nvidia-smi.out").write_text(NVIDIA_SMI_Q)
    _write_exe(bin_dir / "nvidia-smi", f"#!/bin/sh\ncat '{tmp_path / 'nvidia-smi.out'}'\n")
    return bin_dir


def _run_lib(body: str, env: dict[str, str] | None = None, path: Path | None = None,
             timeout: float = 30) -> subprocess.CompletedProcess[str]:
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "GZ_", "CUDA_"))}
    if path is not None:
        full_env["PATH"] = f"{path}:{full_env['PATH']}"
    full_env.update(env or {})
    script = f"set -euo pipefail\nsource '{LIB}'\n{body}\n"
    return subprocess.run(["bash", "-c", script], env=full_env, capture_output=True, text=True, timeout=timeout)


NODE = "max-compute-11"
JOB_ENV = {"SLURM_JOB_ID": "7", "SLURMD_NODENAME": NODE, "GZ_SLURM_RETRY_SECS": "0"}


def _tres(gpus: int | None) -> str:
    # squeue pads the field with spaces.
    return "cpu=4,mem=8G,node=1,billing=4" + (f",gres/gpu={gpus}" if gpus is not None else "") + " " * 40 + "\n"


def _job(gres: str | None, tres_gpu: int | None, name: str = "t", comment: str = "") -> str:
    tres = "cpu=4,mem=8G,node=1,billing=4" + (f",gres/gpu={tres_gpu}" if tres_gpu is not None else "")
    nodes = f"     Nodes={NODE} CPU_IDs=0-3 Mem=8192 GRES={gres}\n" if gres is not None else ""
    return (f"JobId=7 JobName={name}\n   AllocTRES={tres}\n{nodes}"
            f"   Command=/home/u/job.sbatch\n   Comment={comment}\n")


SHOW_GPUS = 'gz_restrict_gpus\necho "CVD=[${CUDA_VISIBLE_DEVICES-unset}] N=$GZ_ALLOWED_GPU_COUNT"'

# A job comment may contain newlines, so it can forge complete scontrol lines.
FORGED_COMMENT = f"x\n     Nodes={NODE} CPU_IDs=0-3 Mem=8192 GRES=gpu:l40s:1(IDX:3)\n   AllocTRES=gres/gpu=1"


@pytest.mark.parametrize(
    ("gres", "gpus", "extra", "expected"),
    [
        ("", None, {}, "CVD=[] N=0"),
        ("gpu:l40s:1(IDX:2)", 1, {}, "CVD=[GPU-c] N=1"),
        ("gpu:l40s:1(IDX:2)", 1, {"SLURM_JOB_GPUS": "2"}, "CVD=[GPU-c] N=1"),
        ("gpu:l40s:2(IDX:0-1)", 2, {"SLURM_JOB_GPUS": "0,1"}, "CVD=[GPU-a,GPU-b] N=2"),
        ("gpu:l40s:2(IDX:1,3)", 2, {}, "CVD=[GPU-b,GPU-d] N=2"),
    ],
)
def test_gpu_allocation_parsed(tmp_path: Path, gres: str, gpus: int | None, extra: dict[str, str],
                               expected: str) -> None:
    bin_dir = _stub_bin(tmp_path, _job(gres, gpus), _tres(gpus))
    proc = _run_lib(SHOW_GPUS, {**JOB_ENV, **extra}, bin_dir)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == expected


def test_cpu_only_job_ignores_forged_idx_text(tmp_path: Path) -> None:
    job = _job(None, None, name="gpu:l40s:1(IDX:3)", comment=FORGED_COMMENT)
    bin_dir = _stub_bin(tmp_path, job, _tres(None))
    proc = _run_lib(SHOW_GPUS, JOB_ENV, bin_dir)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "CVD=[] N=0"


def test_gpu_job_ignores_idx_in_job_name(tmp_path: Path) -> None:
    job = _job("gpu:l40s:1(IDX:2)", 1, name="gpu:l40s:1(IDX:3)")
    bin_dir = _stub_bin(tmp_path, job, _tres(1))
    proc = _run_lib(SHOW_GPUS, JOB_ENV, bin_dir)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "CVD=[GPU-c] N=1"


def test_gpu_job_with_forged_gres_line_is_rejected(tmp_path: Path) -> None:
    job = _job("gpu:l40s:1(IDX:2)", 1, comment=FORGED_COMMENT)
    bin_dir = _stub_bin(tmp_path, job, _tres(1))
    proc = _run_lib(SHOW_GPUS, JOB_ENV, bin_dir)
    assert proc.returncode == 2
    assert "ambiguous" in proc.stderr
    assert "CVD=" not in proc.stdout


def test_cpu_only_job_hides_gpus_without_nvidia_smi(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "squeue.out").write_text(_tres(None))
    _write_exe(bin_dir / "squeue", f"#!/bin/sh\ncat '{tmp_path / 'squeue.out'}'\n")
    proc = _run_lib(SHOW_GPUS, {**JOB_ENV, "PATH": f"{bin_dir}:/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "CVD=[] N=0"


@pytest.mark.parametrize(
    ("gres", "gpus", "extra", "message"),
    [
        ("gpu:l40s:1(IDX:x)", 1, {}, "malformed"),
        ("gpu:l40s:1(IDX:3-1)", 1, {}, "malformed"),
        (None, 1, {}, "no IDX"),
        ("gpu:l40s:1(IDX:0)", 2, {}, "contradicts"),
        ("gpu:l40s:1(IDX:0)", 1, {"SLURM_JOB_GPUS": "1"}, "contradicts"),
    ],
)
def test_bad_gpu_allocation_rejected(tmp_path: Path, gres: str | None, gpus: int | None,
                                     extra: dict[str, str], message: str) -> None:
    bin_dir = _stub_bin(tmp_path, _job(gres, gpus), _tres(gpus))
    proc = _run_lib(SHOW_GPUS, {**JOB_ENV, **extra}, bin_dir)
    assert proc.returncode == 2
    assert message in proc.stderr
    assert "CVD=" not in proc.stdout


def test_scontrol_failure_falls_back_to_slurm_env(tmp_path: Path) -> None:
    bin_dir = _stub_bin(tmp_path, None, _tres(1))
    proc = _run_lib(SHOW_GPUS, {**JOB_ENV, "SLURM_JOB_GPUS": "1"}, bin_dir)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "CVD=[GPU-b] N=1"
    proc = _run_lib(SHOW_GPUS, JOB_ENV, bin_dir)
    assert proc.returncode == 2
    assert "no IDX" in proc.stderr


def test_squeue_failure_is_fatal(tmp_path: Path) -> None:
    bin_dir = _stub_bin(tmp_path, _job("gpu:l40s:1(IDX:2)", 1), None)
    trace = tmp_path / "retry.log"
    _write_exe(bin_dir / "squeue", f"#!/bin/sh\necho query >> '{trace}'\nexit 1\n")
    _write_exe(bin_dir / "sleep", f"#!/bin/sh\necho sleep >> '{trace}'\n")
    proc = _run_lib(SHOW_GPUS, JOB_ENV, bin_dir)
    assert proc.returncode == 2
    assert "cannot tell the GPU allocation" in proc.stderr
    assert trace.read_text().split() == ["query", "sleep", "query", "sleep", "query"]


def _run_dirs(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    r, r_home = tmp_path / "shm-run", tmp_path / "home-run"
    (r / "segments" / "s1").mkdir(parents=True)
    r_home.mkdir()
    return r, r_home, {"GZ_SYNC_ENABLED": "1", "R": str(r), "R_HOME": str(r_home)}


def test_sync_without_periodic_checkpoints(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / "segments" / "s1" / "latest.pt").write_bytes(b"ckpt")
    (r / "orchestrator.log").write_text("line\n")
    proc = _run_lib('gz_sync_back\necho "rc=$?"', env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "rc=0"
    assert (r_home / "segments" / "s1" / "latest.pt").read_bytes() == b"ckpt"
    assert (r_home / "orchestrator.log").read_text() == "line\n"


def test_sync_prunes_all_but_newest_update(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    for n in (9, 10, 11):
        (r / "segments" / "s1" / f"update-{n}.pt").write_bytes(b"x" * n)
    proc = _run_lib("gz_sync_back", env)
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in (r / "segments" / "s1").iterdir()) == ["update-11.pt"]
    assert len(list((r_home / "segments" / "s1").glob("update-*.pt"))) == 3


def test_sync_thins_home_to_one_update_per_decision_bucket(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    seg, seg_home = r / "segments" / "s1", r_home / "segments" / "s1"
    seg_home.mkdir(parents=True)
    # 10 decisions per update, buckets of 100 decisions: saves every 4 updates.
    (seg / "metrics.jsonl").write_text('{"update": 40, "decisions": 400}\n')
    for u in range(4, 37, 4):
        (seg_home / f"update-{u:06d}.pt").write_bytes(b"old")
    (seg_home / "latest.pt").write_bytes(b"l")
    (seg / "update-000040.pt").write_bytes(b"new")
    proc = _run_lib("gz_sync_back", dict(env, GZ_HOME_THIN_DECISIONS="100"))
    assert proc.returncode == 0, proc.stderr
    kept = sorted(p.name for p in seg_home.glob("update-*.pt"))
    # oldest of buckets 0..4 (4, 12, 20, 32, 40) plus the two newest (36, 40)
    assert kept == [f"update-{u:06d}.pt" for u in (4, 12, 20, 32, 36, 40)]
    assert (seg_home / "latest.pt").exists()
    # A second pass deletes nothing more; 0 turns thinning off.
    proc = _run_lib("gz_sync_back", dict(env, GZ_HOME_THIN_DECISIONS="100"))
    assert sorted(p.name for p in seg_home.glob("update-*.pt")) == kept
    (seg_home / "update-000024.pt").write_bytes(b"old")
    proc = _run_lib("gz_sync_back", dict(env, GZ_HOME_THIN_DECISIONS="0"))
    assert (seg_home / "update-000024.pt").exists()


def test_light_sync_leaves_per_rank_logs_for_a_full_pass(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    seg, seg_home = r / "segments" / "s1", r_home / "segments" / "s1"
    (seg / "rank-1").mkdir()
    (seg / "metrics.jsonl").write_text("a\n")
    (seg / "rank-1" / "metrics.jsonl").write_text("r\n")
    proc = _run_lib("gz_sync_back light", env)
    assert proc.returncode == 0, proc.stderr
    assert (seg_home / "metrics.jsonl").read_text() == "a\n"
    assert not (seg_home / "rank-1" / "metrics.jsonl").exists()
    proc = _run_lib("gz_sync_back", env)
    assert proc.returncode == 0, proc.stderr
    assert (seg_home / "rank-1" / "metrics.jsonl").read_text() == "r\n"


def test_sync_loop_copies_per_rank_logs_every_nth_pass(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / "segments" / "s1" / "rank-1").mkdir()
    (r / "segments" / "s1" / "rank-1" / "metrics.jsonl").write_text("r\n")
    env["GZ_SHM_SYNC_RANK_LOGS_EVERY"] = "3"
    body = """
GZ_SHM_SYNC_SECS=0
# The file appears during the first rsync. Wait for both copies to finish.
log="$R/../passes.log"
gz_start_sync 2>"$log"
for _ in $(seq 300); do
    grep -q ' sync .* rc=0 .* full$' "$log" && break
    sleep 0.05
done
gz_stop_sync
cat "$log" >&2
"""
    proc = _run_lib(body, env, timeout=60)
    assert proc.returncode == 0, proc.stderr
    passes = re.findall(r" sync .* rc=(\d+) .* (\w+)$", proc.stderr, re.MULTILINE)
    assert passes[:3] == [("0", "light"), ("0", "light"), ("0", "full")], proc.stderr
    assert (r_home / "segments" / "s1" / "rank-1" / "metrics.jsonl").read_text() == "r\n"


@pytest.mark.parametrize(("raw", "expected"), [
    ("6", "6"), ("08", "8"), ("010", "10"), ("0", "1"), ("-2", "1"), ("1.5", "1"), ("abc", "1"), ("", "1"),
])
def test_rank_log_interval_is_read_as_decimal(raw: str, expected: str) -> None:
    # "08" is not valid octal: used raw in $(( )) it would abort the sync loop.
    proc = _run_lib('echo "$GZ_SHM_SYNC_RANK_LOGS_EVERY $((7 % GZ_SHM_SYNC_RANK_LOGS_EVERY))"',
                    {"GZ_SHM_SYNC_RANK_LOGS_EVERY": raw})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == [expected, str(7 % int(expected))]


def test_sync_is_off_unless_the_run_was_staged(tmp_path: Path) -> None:
    r = tmp_path / "kit-owned-run"
    r.mkdir()
    proc = _run_lib('gz_sync_back\ngz_start_sync\necho "pid=[${GZ_SYNC_PID:-}]"\ngz_final_sync\necho done',
                    {"R": str(r)})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["pid=[]", "done"]


def test_final_sync_does_not_wait_out_the_interval(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / "late.json").write_text("{}")
    body = "GZ_SHM_SYNC_SECS=300\ngz_start_sync\nsleep 0.3\ngz_final_sync"
    t0 = time.monotonic()
    proc = _run_lib(body, env)
    assert proc.returncode == 0, proc.stderr
    assert time.monotonic() - t0 < 10
    assert (r_home / "late.json").exists()


def test_stop_sync_joins_without_an_extra_copy(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / "late.json").write_text("{}")
    body = """
GZ_SHM_SYNC_SECS=300
gz_start_sync
saved_pid=$GZ_SYNC_PID
sleep 0.3
gz_stop_sync
gz_stop_sync
[[ -z $GZ_SYNC_PID && ! -e "$R_HOME/late.json" ]]
if kill -0 "$saved_pid" 2>/dev/null; then exit 9; fi
gz_sync_back
"""
    proc = _run_lib(body, env)
    assert proc.returncode == 0, proc.stderr
    assert (r_home / "late.json").read_text() == "{}"


@pytest.mark.parametrize(("failed_pass", "prior", "expected"), [(1, 0, 4), (2, 0, 4), (2, 7, 7)])
def test_exit_reports_a_failed_final_copy(tmp_path: Path, failed_pass: int, prior: int, expected: int) -> None:
    r, _, env = _run_dirs(tmp_path)
    (r / ".gz-sync-status").write_text("ok previous pass\n")
    body = """
calls=0
timeout() {
    calls=$((calls + 1))
    if (( calls == failed_pass )); then return 23; fi
}
trap gz_on_exit EXIT
exit "$prior"
"""
    proc = _run_lib(body, dict(env, prior=str(prior), failed_pass=str(failed_pass)))
    assert proc.returncode == expected, proc.stderr
    assert "final sync" in proc.stderr and "rc=23" in proc.stderr
    assert (r / ".gz-sync-status").read_text().startswith("failing final")


def test_explicit_final_sync_returns_failure_and_exit_retries(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / "late.json").write_text("{}")
    proc = _run_lib("""
trap gz_on_exit EXIT
timeout() { return 23; }
gz_final_sync || echo "failed=$?"
unset -f timeout
""", env)
    assert proc.stdout.strip() == "failed=4"
    assert proc.returncode == 0, proc.stderr
    assert (r_home / "late.json").read_text() == "{}"
    assert (r / ".gz-sync-status").read_text().startswith("ok ")


def test_successful_final_copy_does_not_clear_periodic_failure(tmp_path: Path) -> None:
    r, r_home, env = _run_dirs(tmp_path)
    (r / ".gz-sync-failed").write_text("periodic failure\n")
    (r / "latest.pt").write_bytes(b"ckpt")
    proc = _run_lib("trap gz_on_exit EXIT\nexit 0", env)
    assert proc.returncode == 4, proc.stderr
    assert "periodic failure" in proc.stderr
    assert (r_home / "latest.pt").read_bytes() == b"ckpt"


def test_sync_loop_returns_failure_even_if_term_cannot_be_delivered(tmp_path: Path) -> None:
    r, _, env = _run_dirs(tmp_path)
    proc = _run_lib("""
GZ_SHM_SYNC_SECS=0 GZ_SHM_SYNC_MAX_FAILS=1 GZ_JOB_SHELL_PID=123
timeout() { return 23; }
kill() { return 1; }
gz_sync_loop
""", env)
    assert proc.returncode == 4, proc.stderr
    assert (r / ".gz-sync-failed").is_file()


def test_persistent_sync_failure_stops_the_job(tmp_path: Path) -> None:
    r, _, env = _run_dirs(tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    env["R_HOME"] = str(blocker / "run")
    body = """
GZ_SHM_SYNC_SECS=1 GZ_SHM_SYNC_MAX_FAILS=2
trap 'echo "kit got TERM"; exit 0' TERM
trap gz_on_exit EXIT
gz_start_sync
for _ in $(seq 300); do sleep 0.1; done
echo "kept training"
"""
    proc = _run_lib(body, env, timeout=60)
    assert proc.returncode == 4, proc.stderr
    assert proc.stdout.strip() == "kit got TERM"
    assert "checkpoints are not reaching" in proc.stderr
    assert (r / ".gz-sync-failed").exists()
    assert (r / ".gz-sync-status").read_text().startswith("failing fails=2")


def test_shm_root_must_be_private(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    proc = _run_lib(f"gz_secure_dir '{fresh}'")
    assert proc.returncode == 0, proc.stderr
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o700

    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    loose.chmod(0o755)
    proc = _run_lib(f"gz_secure_dir '{loose}'")
    assert proc.returncode == 2
    assert "mode 755" in proc.stderr

    link = tmp_path / "link"
    link.symlink_to(fresh)
    proc = _run_lib(f"gz_secure_dir '{link}'")
    assert proc.returncode == 2
    assert "symlink" in proc.stderr


def _fake_uv(root: Path) -> None:
    tools = root / "tools"
    tools.mkdir()
    _write_exe(tools / "curl", "#!/bin/sh\nexit 99\n")
    _write_exe(tools / "uv", f"#!{sys.executable}\n" + """\
import os
from pathlib import Path
import subprocess
import sys

args = sys.argv[1:]
if args[:2] == ["python", "find"]:
    if not Path("python-installed").exists():
        sys.exit(1)
    print(os.environ.get("TEST_BASE_PYTHON", sys._base_executable))
elif args[:2] == ["python", "install"]:
    Path("python-installed").touch()
elif args[0] == "venv":
    base = args[args.index("--python") + 1]
    subprocess.run([base, "-m", "venv", "--without-pip", args[-1]], check=True)
elif args[:2] == ["pip", "install"]:
    with open("pip-installs", "a") as log:
        print(args[-1], file=log)
    if os.environ.get("TEST_PIP_FAIL"):
        sys.exit(17)
    python = Path(args[args.index("--python") + 1])
    site = Path(subprocess.check_output([
        python, "-I", "-c", 'import sysconfig; print(sysconfig.get_paths()["purelib"])'
    ], text=True).strip())
    (site / "numpy.py").write_text('__version__ = "test"\\n')
    (site / "torch.py").write_text('from types import SimpleNamespace\\n'
                                  '__version__ = "test"\\n'
                                  'version = SimpleNamespace(cuda=None)\\n')
    patchelf = python.with_name("patchelf")
    patchelf.write_text("#!/bin/sh\\nexit 0\\n")
    patchelf.chmod(0o755)
else:
    sys.exit(f"unexpected uv args: {args}")
""")


def _source_tree(path: Path, version: str) -> Path:
    gd = path / "python" / "gd"
    gd.mkdir(parents=True)
    (gd / "__init__.py").write_text("")
    (gd / "_gd_core.py").write_text(f"VERSION = {version!r}\n")
    (gd / "_gd_core.prebuilt.so").write_bytes(b"\0")
    files = {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in path.rglob("*") if p.is_file()}
    (path / "source-identity.json").write_text(json.dumps({"files": files}))
    return path


def _tar(src: Path, out: Path) -> Path:
    with tarfile.open(out, "w:gz") as tf:
        tf.add(src, arcname=".")
    return out


def _build_env_vars(root: Path, **overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GZ_", "PYTHON", "SLURM_"))}
    env.update(GZ_SHM_ROOT=str(root), GZ_REQUIREMENTS=str(root / "requirements.txt"),
               GZ_FORBID_PREFIX="/nonexistent-nfs", PATH=f"{root / 'tools'}:{env['PATH']}")
    return dict(env, **overrides)


def _build(root: Path, *args: str, **overrides: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(BUILD), *args], env=_build_env_vars(root, **overrides),
                          capture_output=True, text=True, timeout=60)


def _stage(root: Path, source: Path, name: str) -> subprocess.CompletedProcess[str]:
    return _build(root, "src", str(source), name)


def _env_path(root: Path, **overrides: str) -> Path:
    proc = _build(root, "env", "--print-path", **overrides)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("\n") == 1
    return Path(proc.stdout.strip())


@pytest.fixture
def shm_root(tmp_path: Path) -> Path:
    root = tmp_path / "shm"
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    _fake_uv(root)
    (root / "requirements.txt").write_text("numpy==1\ntorch==2\n")
    _env_path(root)
    return root


def test_env_cache_hits_with_identical_requirements_in_another_kit(shm_root: Path) -> None:
    first = _env_path(shm_root)
    other_requirements = shm_root.parent / "other-kit.txt"
    shutil.copy2(shm_root / "requirements.txt", other_requirements)
    again = _env_path(shm_root, GZ_REQUIREMENTS=str(other_requirements))
    assert first == again
    assert len((shm_root / "pip-installs").read_text().splitlines()) == 1
    proc = _build(shm_root, "env")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""


@pytest.mark.parametrize("override", ["GZ_PYTHON_VERSION", "GZ_TORCH_INDEX"])
def test_env_cache_misses_when_requested_inputs_change(shm_root: Path, override: str) -> None:
    first = _env_path(shm_root)
    second = _env_path(shm_root, **{override: "changed"})
    assert first != second
    assert (first / ".staged_ok").is_file() and (second / ".staged_ok").is_file()


def test_env_cache_misses_when_managed_python_changes(shm_root: Path) -> None:
    base = Path(sys._base_executable).resolve()
    managed = shm_root / "alternate-python"
    (managed / "bin").mkdir(parents=True)
    (managed / "lib").symlink_to(base.parent.parent / "lib", target_is_directory=True)
    alternate = managed / "bin" / base.name
    shutil.copy2(base, alternate)
    first = _env_path(shm_root, TEST_BASE_PYTHON=str(alternate))
    with alternate.open("ab") as binary:
        binary.write(b"\0")
    second = _env_path(shm_root, TEST_BASE_PYTHON=str(alternate))
    assert first != second
    assert (first / ".staged_ok").is_file()


def test_job_selects_matching_env_and_source_after_requirements_change(tmp_path: Path, shm_root: Path) -> None:
    legacy = shm_root / "gz-env-local"
    legacy.mkdir()
    (legacy / ".staged_ok").write_text("frozen\n")
    first = _env_path(shm_root)
    src = _source_tree(tmp_path / "source", "A")
    before = _stage(shm_root, src, "campaign")
    assert before.returncode == 0, before.stderr
    (shm_root / "requirements.txt").write_text("numpy==2\ntorch==2\n")
    missing = _stage(shm_root, src, "campaign")
    assert missing.returncode != 0
    assert "matching env missing" in missing.stderr

    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", 'source "$1"; printf "%s\\n" "$PY" "$S"',
                           "job", str(JOB_ENV_SCRIPT)], capture_output=True, text=True, timeout=60,
                          env=_build_env_vars(shm_root, GZ=str(tmp_path), GZ_SRC_ARCHIVE=str(src),
                                              GZ_SRC_NAME="campaign"))
    assert proc.returncode == 0, proc.stderr
    python, staged_source = map(Path, proc.stdout.splitlines())
    second = _env_path(shm_root)
    assert first != second and python == second / "bin" / "python"
    assert staged_source != Path(before.stdout.strip())
    assert (staged_source / ".gd_built").is_file()
    assert (first / ".staged_ok").is_file()
    assert (legacy / ".staged_ok").read_text() == "frozen\n"


def test_explicit_env_path_cannot_replace_a_published_env(shm_root: Path) -> None:
    env = shm_root / "explicit"
    assert _env_path(shm_root, GZ_SHM_ENV=str(env)) == env
    first_key = (env / ".staged_ok").read_text()
    (shm_root / "requirements.txt").write_text("numpy==2\ntorch==2\n")
    mismatch = _build(shm_root, "env", "--print-path", GZ_SHM_ENV=str(env))
    assert mismatch.returncode != 0 and mismatch.stdout == ""
    assert (env / ".staged_ok").read_text() == first_key


def test_interrupted_env_build_can_retry_without_publishing_bad_cache(shm_root: Path) -> None:
    first = _env_path(shm_root)
    (shm_root / "requirements.txt").write_text("numpy==2\ntorch==2\n")
    failed = _build(shm_root, "env", "--print-path", TEST_PIP_FAIL="1")
    assert failed.returncode == 17 and failed.stdout == ""
    assert set((shm_root / "env").glob("*/.staged_ok")) == {first / ".staged_ok"}
    second = _env_path(shm_root)
    assert first != second and (second / ".staged_ok").is_file()


def test_source_stage_is_keyed_by_identity(tmp_path: Path, shm_root: Path) -> None:
    a = _tar(_source_tree(tmp_path / "a", "A"), tmp_path / "a.tar.gz")
    b = _tar(_source_tree(tmp_path / "b", "B"), tmp_path / "b.tar.gz")

    first = _stage(shm_root, a, "campaign")
    assert first.returncode == 0, first.stderr
    path_a = Path(first.stdout.strip())
    assert first.stdout.count("\n") == 1
    assert path_a.name.startswith("campaign-")
    assert "VERSION = 'A'" in (path_a / "python/gd/_gd_core.py").read_text()

    second = _stage(shm_root, b, "campaign")
    assert second.returncode == 0, second.stderr
    path_b = Path(second.stdout.strip())
    assert path_b != path_a
    assert "VERSION = 'B'" in (path_b / "python/gd/_gd_core.py").read_text()
    assert path_a.is_dir()

    again = _stage(shm_root, a, "campaign")
    assert again.returncode == 0, again.stderr
    assert Path(again.stdout.strip()) == path_a
    assert "source ok" in again.stderr

    from_dir = _stage(shm_root, tmp_path / "a", "campaign")
    assert from_dir.returncode == 0, from_dir.stderr
    assert "VERSION = 'A'" in (Path(from_dir.stdout.strip()) / "python/gd/_gd_core.py").read_text()


def test_source_without_identity_is_never_shared(tmp_path: Path, shm_root: Path) -> None:
    src = _source_tree(tmp_path / "plain", "P")
    (src / "source-identity.json").unlink()
    (src / ".git").mkdir()
    first, second = _stage(shm_root, src, "co"), _stage(shm_root, src, "co")
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    assert first.stdout.strip() != second.stdout.strip()


def _hostile_tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w") as tf:
        for info, data in members:
            tf.addfile(info, io.BytesIO(data) if data is not None else None)
    return path


def _file_member(name: str, data: bytes = b"pwned") -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def _link_member(name: str, target: str) -> tuple[tarfile.TarInfo, None]:
    info = tarfile.TarInfo(name)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    return info, None


@pytest.mark.parametrize(
    "kind", ["dotdot", "absolute-symlink", "relative-symlink", "write-through-symlink"])
def test_hostile_archive_cannot_escape(tmp_path: Path, shm_root: Path, kind: str) -> None:
    victim = tmp_path / "victim"
    victim.mkdir()
    members = {
        "dotdot": [_file_member("../../../victim/owned")],
        "absolute-symlink": [_link_member("out", str(victim))],
        "relative-symlink": [_link_member("out", "../../../victim")],
        "write-through-symlink": [_link_member("python", str(victim)), _file_member("python/owned")],
    }[kind]
    archive = _hostile_tar(tmp_path / f"{kind}.tar", members)
    proc = _stage(shm_root, archive, "hostile")
    assert proc.returncode != 0
    assert re.search(r"(AbsoluteLink|LinkOutsideDestination|OutsideDestination)Error", proc.stderr), proc.stderr
    assert proc.stdout == ""
    assert list(victim.iterdir()) == []
    assert not list((shm_root / "src").glob("hostile-*[0-9a-f]"))
