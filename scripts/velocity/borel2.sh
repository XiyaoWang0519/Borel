#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# One bounded segment. Submit from the directory made by scripts.velocity.borel2_stage.
# Arguments: ranks, absolute update limit, seed, optional scripts.velocity.borel2_run options.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?run under Slurm}" "${SLURM_SUBMIT_DIR:?need the staged kit}"
ranks=${1:?ranks}
limit=${2:?absolute update limit}
seed=${3:?seed}
shift 3
[[ "$ranks" =~ ^(1|2|4|8)$ && "$limit" =~ ^[1-9][0-9]*$ && "$seed" =~ ^[0-9]+$ ]]
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
echo "staging segment $(date -Ins)"
grep Cpus_allowed_list /proc/self/status
GZ="$SLURM_SUBMIT_DIR"
RUN="borel2-$SLURM_JOB_ID"
R_HOME="$GZ/runs/$RUN"
cd "$GZ"
[[ ! -e "$GZ/STOP" ]]
sha256sum -c SHA256SUMS
source "$GZ/gz_job_lib.sh"
export GZ_SHM_ROOT="/dev/shm/$USER"
gz_secure_dir "$GZ_SHM_ROOT"
[[ ! -e "$GZ_SHM_ROOT/runs/$RUN" ]]
mkdir -p "$GZ/runs" "$GZ_SHM_ROOT/kits"
mkdir "$R_HOME"
K="$GZ_SHM_ROOT/kits/$RUN"
mkdir "$K"
cp -- gz_job_env.sh gz_job_lib.sh build_shm_env.sh requirements-velocity.txt "$K/"
export GZ_KIT_LIB="$K" GZ_REQUIREMENTS="$K/requirements-velocity.txt"
export GZ_STAGE_RUN=1 GZ_HOME_THIN_DECISIONS=0 GZ_SHM_SYNC_RANK_LOGS_EVERY=3
export GZ_SHM_SYNC_TIMEOUT=120 GZ_SHM_SYNC_MAX_FAILS=3
export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset GZ_SRC_ARCHIVE S PYTHONOPTIMIZE CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
source "$K/gz_job_env.sh"
gpus=${GZ_ALLOWED_GPU_COUNT:?missing GPU allocation}
[[ $gpus =~ ^[12]$ ]] && (( gpus <= ranks && ranks <= 4 * gpus )) || gz_die "invalid L40S layout"
export PY R R_HOME K GZ RUN GZ_SHM_ENV
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GUANZERO_PINNED_UPLOAD=1
task=
telemetry=
mps=
stopping=0
parallel_verify=0
stop_segment() {
    stopping=1
    if [[ -n $task ]]; then kill -TERM "$task" 2>/dev/null || true; fi
}
finish_segment() {
    local rc=$?
    local -a verify_opts=()
    trap - EXIT
    if [[ -n $telemetry ]]; then
        kill "$telemetry" 2>/dev/null || true
        wait "$telemetry" || true
    fi
    if [[ -n $mps ]]; then echo quit | timeout 30 nvidia-cuda-mps-control || rc=5; fi
    echo "final sync starting $(date -Ins)"
    gz_stop_sync
    # Allow the same two attempts on failure, with one full pass on success.
    if ! gz_sync_back; then
        if [[ -e "$R/.gz-sync-failed" ]] || ! gz_sync_back; then rc=4; fi
    fi
    if [[ -e "$R/.gz-sync-failed" ]]; then rc=4; fi
    if [[ -s "$R/train/latest.pt" && $rc != 4 ]]; then
        if (( ! parallel_verify )); then verify_opts+=(--serial); fi
        "$PY" -I "$S/scripts/velocity/borel2_verify.py" "${verify_opts[@]}" "$R" "$R_HOME" || rc=4
    elif (( rc == 0 )); then
        rc=4
    fi
    echo "exit=$rc $(date -Ins)"
    exit "$rc"
}
trap finish_segment EXIT
trap stop_segment USR1 TERM INT

probe_device() {
    timeout 60 "$PY" - "$1" "${2:-}" <<'PY'
import os
import subprocess
import sys
import torch
import triton

torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
if torch.__version__ != "2.11.0+cu128" or triton.__version__ != "3.6.0":
    raise RuntimeError("unvalidated GPU software stack")
if torch.cuda.device_count() != int(sys.argv[1]):
    raise RuntimeError("unexpected visible GPU count")
for i in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(i)
    print(device, flush=True)
    if "L40S" not in device.name or device.total_memory < 44000 * 2**20:
        raise RuntimeError("unexpected hardware")
    # A client limit can change cuBLAS's FP32 reduction order even on
    # the same card. Check the actual visible count after connecting.
    if sys.argv[2] in ("l40s", "l40s-tf32", "l40s-tf32-fast") and device.multi_processor_count != 142:
        raise RuntimeError("the l40s preset expects all 142 SMs visible to each MPS client")
    x = torch.ones(512, 512, device=f"cuda:{i}")
    y = x @ x
    torch.cuda.synchronize(i)
    if not (y == 512.).all().item():
        raise RuntimeError("FP32 device probe failed")
if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
    # Keep this CUDA client alive until the private daemon confirms a server.
    reply = subprocess.run(["nvidia-cuda-mps-control"], input="get_server_list\n",
                           capture_output=True, check=True, timeout=15, text=True)
    if not any(token.isdigit() for token in reply.stdout.split()):
        raise RuntimeError("private MPS server missing during CUDA probe")
PY
}
for id in ${GZ_ALLOWED_GPU_UUIDS//,/ }; do
    errors=$(nvidia-smi -i "$id" --query-gpu=ecc.errors.uncorrected.volatile.total \
        --format=csv,noheader,nounits)
    if [[ "$errors" != 0 ]] || ! CUDA_VISIBLE_DEVICES="$id" probe_device 1; then
        echo "GPU health check failed"
        nvidia-smi -i "$id" -q -d ECC,PAGE_RETIREMENT,ROW_REMAPPER || true
        exit 6
    fi
done
echo "GPU guard passed $(date -Ins)"
(( stopping == 0 )) || exit 3
S=$(bash "$K/build_shm_env.sh" src "$GZ/source.tar.gz" borel2)
echo "source ready $(date -Ins)"
cd "$S"
export PYTHONPATH=python:oracle:.
options=()
preset=
while (( $# )); do
    case $1 in
        --resume)
            # Stage one immutable input. Validate the supplied digest before
            # the monitor opens it. Never point --output at the previous run.
            [[ $2 == /* && -f $2 && ! -L $2 ]] || gz_die "need an absolute checkpoint file"
            mkdir "$K/input"
            rsync -a -- "$2" "$K/input/model.pt"
            rsync -a -- "$(dirname "$2")/manifest.json" "$K/input/manifest.json"
            options+=(--resume "$K/input/model.pt")
            shift 2 ;;
        --preset) preset=$2; options+=("$1" "$2"); shift 2 ;;
        --set|--checkpoint-sha256|--actor-epochs|--critic-epochs|--snapshot-probability|--gae-lambda) options+=("$1" "$2"); shift 2 ;;
        --parallel-verify) parallel_verify=1; shift ;;
        --amp-bf16|--fast-masked-attention|--fp8-ffn|--ddp-shared-adam) options+=("$1"); shift ;;
        --compile-learner|--no-compile-learner) options+=("$1"); shift ;;
        --allow-source-change|--resume-four-matches) options+=("$1"); shift ;;
        *) gz_die "unexpected Borel 2 option $1" ;;
    esac
done
(( stopping == 0 )) || exit 3
if [[ $preset == l40s-tf32 || $preset == l40s-tf32-fast ]]; then
    unset NVIDIA_TF32_OVERRIDE
fi
if (( ranks > gpus )); then
    export CUDA_MPS_PIPE_DIRECTORY="$K/pipe" CUDA_MPS_LOG_DIRECTORY="$K/mps"
    mkdir -m 700 "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    mps=1
    probe_device "$gpus" "$preset"
fi
nvidia-smi -i "$GZ_ALLOWED_GPU_UUIDS" \
    --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw,clocks.sm \
    --format=csv,noheader,nounits --loop-ms=500 > "$R/telemetry.csv" &
telemetry=$!
[[ $stopping == 0 && ! -e "$GZ/STOP" && ! -e "$R_HOME/STOP" ]] || exit 3
echo "trainer monitor starting $(date -Ins)"
"$PY" -u -m scripts.velocity.borel2_run "${options[@]}" --output "$R/train" --ranks "$ranks" --gpus "$gpus" \
    --seed "$seed" --updates "$limit" &
task=$!
rc=0
wait "$task" || rc=$?
if (( stopping )); then wait "$task" || true; rc=3; fi
task=
exit "$rc"
