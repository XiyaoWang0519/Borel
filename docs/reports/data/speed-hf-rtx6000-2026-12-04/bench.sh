#!/usr/bin/env bash
# Speed test of the Nov 30 greedy-fresh training recipe on a Hugging Face Jobs machine.
# Inputs come from the private dataset repo $GZ_REPO (source archive, checkpoint,
# mps-step.sh); results go back to $GZ_REPO under results/$GZ_TAG/.
# Same trainer flags as train-auto.sbatch (FP32, NVIDIA_TF32_OVERRIDE=0), GZ_UPDATES
# updates resumed from a throwaway copy of the checkpoint, no checkpoints written.
set -euo pipefail
T0=$SECONDS
W=/work; mkdir -p $W/in $W/out; cd $W
log() { echo "[bench $((SECONDS - T0))s] $*"; }
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential curl ca-certificates >/dev/null
log "apt done"
curl -fsSL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C /usr/local/bin --strip-components=1
uv python install 3.12.14 -q
uv venv -q --seed --python 3.12.14 $W/env
PY=$W/env/bin/python
uv pip install -q --python $PY huggingface_hub
$W/env/bin/hf download "$GZ_REPO" --repo-type dataset --local-dir $W/in
log "inputs downloaded"; ls -la $W/in
sha256sum $W/in/*.tar.gz $W/in/*.pt $W/in/*.txt | tee $W/out/inputs.sha256
mkdir -p $W/src && tar -xzf $W/in/${GZ_SRC:-gz-full-actions-greedy-6f699aee6a44.tar.gz} -C $W/src
S=$W/src
uv pip install -q --python $PY --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r $W/in/requirements-velocity.txt
log "python env done"
$W/env/bin/cmake -S $S -B $S/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM=$W/env/bin/ninja \
  -DPython_EXECUTABLE=$PY -Dpybind11_DIR="$($PY -m pybind11 --cmakedir)" >/dev/null
$W/env/bin/cmake --build $S/build --target _gd_core -j "$(nproc)" >/dev/null
log "engine built"
nvidia-smi | tee $W/out/nvidia-smi.txt
lscpu | grep -E "Model name|^CPU\(s\)" | tee $W/out/cpu.txt
export PYTHONPATH="$S/python:$S/oracle:$S" NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USER=${USER:-root}
$PY -c "import torch, gd._gd_core; print('torch', torch.__version__, torch.cuda.get_device_name(0), torch.cuda.device_count())"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
MPS_ON=0; TRAIN_ENV=()
if [ "${GZ_MPS:-1}" = 1 ]; then source $W/in/mps-step.sh; gz_mps_start "$(nvidia-smi -L | wc -l)" || true; fi
echo "mps=$MPS_ON" | tee $W/out/mps.txt
if [ -n "${GZ_PRETEST:-}" ]; then
  log "pretest: $GZ_PRETEST"
  (cd $S && env "${TRAIN_ENV[@]}" $PY -m pytest -q -p no:cacheprovider $GZ_PRETEST 2>&1 | tail -n 30 | tee $W/out/pretest.txt) || true
fi
START=$($PY -c "import torch,sys; print(int(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['progress']['updates']))" $W/in/update-020212.pt)
D=$W/arm; mkdir -p $D; cp $W/in/update-020212.pt $D/latest.pt
HEAD_ARGS=(--world-size 8 --spread-gpus --ddp-global-minibatch --device cuda)
TAIL_ARGS=(
  --seed 2026112001
  --width 128 --layers 4 --heads 8 --max-rounds 16
  --response-mode auxiliary --response-coef 0.1
  --aux-heads next,belief,outcome,lead --aux-coef 0.1 --aux-warmup-updates 0
  --private-decoder-layers 3 --private-query-slots 4
  --private-obs-mode card_counter_tribute --obs-mask-warmup-updates 0
  --private-hidden 512 --private-layers 3 --trunk-hidden 1024
  --action-width 128 --fusion-width 1024 --critic-width 512 --critic-layers 3
  --negative-slope 0.01 --hidden-norm
  --candidate-afterstate --candidate-context --critic-seat-identity
  --num-envs 128 --steps-per-update 64 --minibatch-matches 8
  --num-threads 2 --torch-threads 1
  --lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2 --value-coef 1.0 --epochs 2
  --gamma 1.0 --gae-lambda 0.95 --grad-clip 10.0
  --checkpoint-updates 124
  --snapshot-updates 2 --population-recent 4 --snapshot-probability 0.5
  --snapshot-greedy --factor-scorer-input
  --population-archive-every 32 --population-archive-size 16 --population-archive-share 0.5
  --population-archive-filter nearest_pair --population-archive-min-tv 0.05
  --population-archive-max-age-updates 40000
  --population-behavior-probe-rows 128 --population-behavior-probe-seed 20261120
  --causal-sdpa --rollout-kv-cache --rollout-paged-cache --rollout-page-span
  --rollout-batched-attention --rollout-wide-projection
  --rollout-prefill-learner-cache
  --batch-snapshot-policies --batch-snapshot-encoder
  --learner-batched-attention --learner-length-groups 2
  --rollout-triton-paged-attention --rollout-decoder-kv-cache --rollout-compact-snapshot-kv
)
# Arms: NAME=extra --resume-set items separated by commas (empty = the recipe as it is).
ARMS="${GZ_ARMS:-base=}"
for spec in $ARMS; do
  name="${spec%%=*}"; extra="${spec#*=}"
  SETS=()
  for kv in ${extra//,/ }; do
    case "$kv" in --*) SETS+=("$kv") ;; *) SETS+=(--resume-set "$kv") ;; esac
  done
  D=$W/arm-$name; rm -rf $D; mkdir -p $D $W/out/$name; cp $W/in/update-020212.pt $D/latest.pt
  log "arm $name: $GZ_UPDATES updates from u$START, extra: ${SETS[*]:-none}"
  set +e
  if [ -n "${GZ_UTIL:-}" ]; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory --format=csv,noheader -lms 100 > $W/out/$name/util.csv 2>&1 &
    UTIL_PID=$!
  fi
  env "${TRAIN_ENV[@]}" $PY -m train.history_ddp "${HEAD_ARGS[@]}" --output $D --resume $D/latest.pt \
    --allow-source-change --resume-set factor_scorer_input=true --resume-set snapshot_greedy=true \
    --resume-set aux_heads=next,belief,outcome,lead --updates $((START + GZ_UPDATES)) \
    "${TAIL_ARGS[@]}" --resume-set checkpoint_updates=100000000 "${SETS[@]}" > $W/out/$name/train.log 2>&1
  rc=$?
  [ -n "${UTIL_PID:-}" ] && kill $UTIL_PID 2>/dev/null; UTIL_PID=
  set -e
  if [ -f $W/out/$name/util.csv ]; then
    $PY - $W/out/$name/util.csv <<'PYEOF' || true
import sys, collections
rows = [l.split(",") for l in open(sys.argv[1]) if l.count(",") == 3]
vals = [int(r[2].strip().rstrip(" %")) for r in rows if r[2].strip().rstrip(" %").isdigit()]
vals = vals[len(vals) // 3:]   # skip start-up
hist = collections.Counter(min(v // 10, 9) for v in vals)
print("  gpu_busy_percent samples", len(vals), "mean", round(sum(vals) / max(len(vals), 1), 1),
      "share<50%", round(sum(1 for v in vals if v < 50) / max(len(vals), 1), 3),
      "hist(10% bins)", [hist.get(i, 0) for i in range(10)])
PYEOF
  fi
  log "arm $name rc=$rc"
  cp $D/metrics.jsonl $W/out/$name/ 2>/dev/null || true
  tail -n 15 $W/out/$name/train.log | cut -c1-300
  $PY - $W/out/$name/metrics.jsonl $name <<'PYEOF' | tee -a $W/out/summary.txt || true
import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
late = rows[10:] or rows
med = lambda xs: round(st.median(xs), 3) if xs else None
c = med([r["collect_seconds"] for r in late if "collect_seconds" in r])
l = med([r["learn_seconds"] for r in late if "learn_seconds" in r])
print(f"{sys.argv[2]}: updates {len(rows)}; median of last {len(late)}: collect {c} learn {l} total {round((c or 0) + (l or 0), 3)}")
def flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}/"))
        elif isinstance(v, (int, float)):
            out[prefix + k] = v
    return out
for key in ("collection_phase_seconds", "collection_group_phase_seconds", "learn_phase_seconds"):
    vals = [flat(r.get(key)) for r in late]
    keys = sorted({k for v in vals for k in v})
    if keys:
        print(f"  {key}: " + ", ".join(f"{k} {med([v[k] for v in vals if k in v])}" for k in keys))
graphs = (rows[-1].get("private_graphs") or {}).get("learner_decision")
if graphs:
    print("  learner_decision_graphs: " + json.dumps(graphs, sort_keys=True))
print("  cuda_peak_reserved_GB", round(max(r.get("cuda_peak_reserved_bytes", 0) for r in rows) / 2**30, 2))
PYEOF
  echo "$name rc=$rc" >> $W/out/summary.txt
  rm -rf $D
done
[ "$MPS_ON" = 1 ] && gz_mps_stop || true
echo "total_seconds=$((SECONDS - T0))" >> $W/out/summary.txt
$W/env/bin/hf upload "$GZ_REPO" $W/out "results/$GZ_TAG" --repo-type dataset --commit-message "bench $GZ_TAG"
log "uploaded"
