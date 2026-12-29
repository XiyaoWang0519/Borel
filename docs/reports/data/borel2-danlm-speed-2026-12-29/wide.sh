#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=python:oracle:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
actor=$1
opponent=$2
out=$3
case ${4-} in
    scalar) expected=680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e
            options=() ;;
    cached) expected=6f4eaa03376c5ff4f079add7154a7d2de27d85a386a68bcae4fae091b1510c57
            options=(--batch-size 8 --danlm-cache) ;;
    *) echo "usage: bash wide.sh PLAYER OPPONENT OUTPUT scalar|cached" >&2; exit 2 ;;
esac
: "${PY:?set PY to an absolute Python executable path}"
test "$(sha256sum "$actor" |cut -d' ' -f1)" = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"
test "$(sha256sum "$opponent" |cut -d' ' -f1)" = "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"
"$PY" -c 'import sys; from infra.history_artifacts import source_identity,engine_digest; assert source_identity()["source_sha256"]==sys.argv[1]; assert engine_digest()=="2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"' "$expected"
mkdir -p "$out/log"
for i in {0..19}; do
    target=$out/shard-$(printf "%02d" "$i").json
    if [[ -f "$target" ]]; then echo "keeping shard $i"; continue; fi
    date -u
    nice -n 12 "$PY" -m eval.danlm.pure_arena duplicate --checkpoint "$actor" --weights "$opponent" \
        --seed 2026111001 --tribute-fraction .5 --deals 200 --deal-offset "$((200*i))" \
        --workers 4 --threads 1 "${options[@]}" --output "$target.$$.partial" \
        > "$out/log/shard-$i-$$.log" 2>&1
    mv "$target.$$.partial" "$target"
    echo "complete shard $i"
done
if [[ ! -f "$out/merged.json" ]]; then
   nice -n 12 "$PY" -m eval.danlm.pure_arena merge "$out"/shard-??.json --expected-deals 4000 \
        --output "$out/merged.json" >"$out/log/merge-$$.log" 2>&1
fi
date -u
