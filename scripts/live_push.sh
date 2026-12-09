#!/usr/bin/env bash
# Refresh the README's live training figure every few minutes.
#
# Runs on a training machine that has the W&B key. Each round: take the
# current scripts/live_figures.py, scripts/readme_figures.py and
# docs/assets/live-glyphs.json from main (keeping the last copies if GitHub
# is unreachable), read both runs from W&B, draw the SVGs and force-push
# them as one parentless commit to the `live` branch. The branch holds only
# the figures, so it never grows and runs no workflows.
#
# Each round also asks `live_figures.py due` which run has a checkpoint due a
# cloud DanLM evaluation and pushes one commit (main's tree, parent main) per
# run to `eval-request`, naming the run's HF folder; that push starts the
# danlm-eval-bplus-auto workflow. GitHub's hourly schedule for it rarely fires.
# A request is not repeated for the same last evaluation within 90 minutes.
#
#   GZ_LIVE_KEY    deploy key with write access to the repository (required)
#   GZ_LIVE_PY     Python that can import wandb (default python3)
#   GZ_LIVE_DIR    working directory (default ~/gz/live)
#   GZ_LIVE_EVERY  seconds between rounds (default 300)
#   WANDB_API_KEY or GZ_WANDB_KEY_FILE
set -u
REPO="${GZ_LIVE_REPO:-git@github.com:XiyaoWang0519/Borel.git}"
W="${GZ_LIVE_DIR:-$HOME/gz/live}"
PY="${GZ_LIVE_PY:-python3}"
EVERY="${GZ_LIVE_EVERY:-300}"
: "${GZ_LIVE_KEY:?set GZ_LIVE_KEY to the deploy key}"
if [ -z "${WANDB_API_KEY:-}" ] && [ -n "${GZ_WANDB_KEY_FILE:-}" ]; then
  WANDB_API_KEY="$(cat "$GZ_WANDB_KEY_FILE")"
  export WANDB_API_KEY
fi
export GIT_SSH_COMMAND="ssh -i $GZ_LIVE_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
mkdir -p "$W/out" && W="$(cd "$W" && pwd)" && cd "$W" || exit 1
[ -d .git ] || { git init -q && git remote add origin "$REPO"; }
git config user.name "Borel live figure"
git config user.email "live@borel.invalid"

log() { echo "$(date -u +%FT%TZ) live: $*"; }

request_evals() {  # $1 = main's commit
  "$PY" live_figures.py due 2>>"$W/due.err" | while read -r name prefix upd last; do
    st="$W/evalreq-$name"
    if [ -s "$st" ] && [ "$(cut -d' ' -f1 "$st")" = "$last" ] \
       && [ $(( $(date +%s) - $(cut -d' ' -f2 "$st") )) -lt 5400 ]; then
      continue
    fi
    c="$(git commit-tree "$1^{tree}" -p "$1" \
         -m "eval request: $name u$upd prefix=$prefix ($(date -u +%FT%TZ))")" || continue
    if git push -q --force origin "$c:refs/heads/eval-request" 2>/dev/null; then
      echo "$last $(date +%s)" > "$st"
      log "eval request $name u$upd (last evaluated u$last)"
    else
      log "eval request $name failed, retry next round"
    fi
  done
}

while true; do
  main=""
  if git fetch -q --depth 1 origin main 2>/dev/null; then
    main="$(git rev-parse FETCH_HEAD)"
    for f in scripts/live_figures.py scripts/readme_figures.py docs/assets/live-glyphs.json; do
      git show "origin/main:$f" > "$(basename "$f").new" 2>/dev/null && mv "$(basename "$f").new" "$(basename "$f")"
      rm -f "$(basename "$f").new"
    done
  fi
  if [ -s live_figures.py ] && [ -s readme_figures.py ] && [ -s live-glyphs.json ] \
     && nice -n 19 "$PY" live_figures.py fetch data.json \
     && nice -n 19 "$PY" live_figures.py render data.json live-glyphs.json out; then
    old="$(git ls-remote origin refs/heads/live 2>/dev/null | cut -f1)"
    rm -f "$W/idx"
    tree="$(GIT_INDEX_FILE="$W/idx" git --git-dir="$W/.git" --work-tree="$W/out" -C "$W/out" add -A . \
            && GIT_INDEX_FILE="$W/idx" git --git-dir="$W/.git" write-tree)"
    commit="$(git commit-tree "$tree" -m "Live training figure")"
    if git push -q --force-with-lease="live:$old" origin "$commit:refs/heads/live" 2>/dev/null; then
      log "pushed $(cut -c1-8 <<<"$commit")"
    else
      log "push failed, retry next round"
    fi
  else
    log "fetch or render failed, keeping the last figure"
  fi
  [ -n "$main" ] && [ -s live_figures.py ] && request_evals "$main"
  sleep "$EVERY"
done
