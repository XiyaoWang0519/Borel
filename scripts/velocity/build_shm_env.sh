#!/usr/bin/env bash
# Build GuanZero's Python env and source tree in node-local /dev/shm from the
# internet, never by copying the NFS conda env (small-file reads from /home are
# what starves other users on the node). Idempotent; flock serializes builders.
#
#   build_shm_env.sh env [--print-path]   # prepare the node-local Python env
#   build_shm_env.sh src ARCHIVE|DIR NAME # stage source and build gd._gd_core
#
# The default env path is $GZ_SHM_ROOT/env/ENV_KEY. ENV_KEY covers the managed
# interpreter and the dependency inputs. GZ_SHM_ENV can select a dedicated
# directory instead. The legacy gz-env-local directory is reserved for frozen
# kits. A published env is identified by .staged_ok and is never replaced here.
# Source paths include both the source and env keys. `src` and `env --print-path`
# print only the selected path to stdout.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=gz_job_lib.sh
source "$HERE/gz_job_lib.sh"
GZ_SHM_ROOT="${GZ_SHM_ROOT:-/dev/shm/$USER}"
GZ_PYTHON_VERSION="${GZ_PYTHON_VERSION:-3.12.14}"
GZ_REQUIREMENTS="$(realpath -m "${GZ_REQUIREMENTS:-$HERE/requirements-velocity.txt}")"
GZ_TORCH_INDEX="${GZ_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
GZ_FORBID_PREFIX="${GZ_FORBID_PREFIX:-/home}"

log() { echo "build_shm_env: $*" >&2; }

root=$(realpath -m "$GZ_SHM_ROOT")
case "$root/" in
  "$GZ_FORBID_PREFIX"/*) log "refusing $root: under $GZ_FORBID_PREFIX (NFS)"; exit 2 ;;
esac
gz_secure_dir "$GZ_SHM_ROOT"
GZ_SHM_ROOT="$root"
TOOLS="$GZ_SHM_ROOT/tools"

check_env_path() {
  [ ! -L "$GZ_SHM_ENV" ] || { log "refusing symlink $GZ_SHM_ENV"; return 2; }
  GZ_SHM_ENV=$(realpath -m "$GZ_SHM_ENV")
  case "$GZ_SHM_ENV" in
    "$GZ_SHM_ROOT/gz-env-local"|"$GZ_SHM_ROOT/gz-env-local/"*)
      log "refusing to use $GZ_SHM_ENV: reserved for frozen kits"; return 2 ;;
    "$GZ_SHM_ROOT"/*) ;;
    *) log "GZ_SHM_ENV=$GZ_SHM_ENV must live inside GZ_SHM_ROOT=$GZ_SHM_ROOT"; return 2 ;;
  esac
  case "$GZ_SHM_ENV/" in
    "$GZ_FORBID_PREFIX"/*) log "refusing $GZ_SHM_ENV: under $GZ_FORBID_PREFIX (NFS)"; return 2 ;;
  esac
}

if [ -n "${GZ_SHM_ENV:-}" ]; then check_env_path; fi

export UV_CACHE_DIR="$GZ_SHM_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$GZ_SHM_ROOT/uv-python"
export UV_NO_CONFIG=1
export PIP_CACHE_DIR="$GZ_SHM_ROOT/cache/pip"
export XDG_CACHE_HOME="$GZ_SHM_ROOT/cache"
export TMPDIR="$GZ_SHM_ROOT/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$TOOLS" "$UV_CACHE_DIR" "$TMPDIR"
cd "$GZ_SHM_ROOT"

ensure_uv() {
  [ -x "$TOOLS/uv" ] && return 0
  log "fetching uv from github"
  curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C "$TOOLS" --strip-components=1
  "$TOOLS/uv" --version
}

python_identity() {
  "$1" -I -S - <<'PYEOF'
import hashlib
from pathlib import Path
import sys
import sysconfig

base = Path(sys._base_executable).resolve(strict=True)
print(base, sys.version, sysconfig.get_config_var("SOABI"), sep="\n")
with base.open("rb") as binary:
    print(hashlib.file_digest(binary, "sha256").hexdigest())
PYEOF
}

select_env() {
  local mode=$1
  requirements_sha=$(sha256sum < "$GZ_REQUIREMENTS" | cut -d' ' -f1)
  if [ "$mode" = env ]; then ensure_uv; fi
  if ! base_python=$("$TOOLS/uv" python find --managed-python --no-project \
      --no-python-downloads "$GZ_PYTHON_VERSION" 2>/dev/null); then
    [ "$mode" = env ] || { log "managed Python missing; run '$0 env' first"; return 1; }
    "$TOOLS/uv" python install --no-bin "$GZ_PYTHON_VERSION"
    base_python=$("$TOOLS/uv" python find --managed-python --no-project \
      --no-python-downloads "$GZ_PYTHON_VERSION")
  fi
  python_id=$(python_identity "$base_python")
  env_key=$(printf '%s\0' guanzero-node-env-v1 "$GZ_PYTHON_VERSION" "$python_id" \
    "$requirements_sha" "$GZ_TORCH_INDEX" "$GZ_FORBID_PREFIX" | sha256sum | cut -d' ' -f1)
  GZ_SHM_ENV="${GZ_SHM_ENV:-$GZ_SHM_ROOT/env/$env_key}"
  check_env_path
}

env_ok() {
  [ -f "$GZ_SHM_ENV/.staged_ok" ] && [ -x "$GZ_SHM_ENV/bin/python" ] \
    && [ "$(cat "$GZ_SHM_ENV/.staged_ok")" = "$env_key" ] \
    && [ "$(python_identity "$GZ_SHM_ENV/bin/python" 2>/dev/null)" = "$python_id" ] \
    && "$GZ_SHM_ENV/bin/python" -I -c "import numpy, torch" >/dev/null 2>&1
}

write_sitecustomize() {
  # Runs in every interpreter of this env, including spawned DDP/actor workers.
  local site
  site="$("$GZ_SHM_ENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  cat > "$site/sitecustomize.py" <<PYEOF
"""Refuse to run if this interpreter would import from NFS (${GZ_FORBID_PREFIX})."""
import importlib.util
import os
import sys

_forbid = os.environ.get("GZ_FORBID_PREFIX", "${GZ_FORBID_PREFIX}").rstrip("/")


def _under(path):
    if not path:
        return False
    real = os.path.realpath(path)
    return real == _forbid or real.startswith(_forbid + "/")


def _check():
    bad = [f"sys.prefix={sys.prefix}" for p in (sys.prefix,) if _under(p)]
    bad += [f"sys.executable={sys.executable}" for p in (sys.executable,) if _under(p)]
    bad += [f"sys.path entry {p or os.getcwd()!r}" for p in sys.path if _under(p or os.getcwd())]
    for name in ("torch", "numpy"):
        spec = importlib.util.find_spec(name)
        if spec is not None and _under(spec.origin):
            bad.append(f"{name} resolves to {spec.origin}")
    if bad:
        raise SystemExit("GZ node-local guard: refusing to import from " + _forbid
                         + " (NFS); " + "; ".join(bad))


if _forbid and os.environ.get("GZ_ALLOW_NFS_IMPORTS") != "1":
    _check()
PYEOF
}

build_env() {
  select_env env
  if env_ok; then
    log "env ok at $GZ_SHM_ENV"
    printf '%s\n' "$GZ_SHM_ENV" >&3
    return 0
  fi
  if [ -e "$GZ_SHM_ENV/.staged_ok" ]; then
    log "cached env at $GZ_SHM_ENV failed identity or import check; choose a different GZ_SHM_ENV"
    return 1
  fi
  local t0=$SECONDS pending="$GZ_SHM_ENV.building"
  if [ -e "$GZ_SHM_ENV" ]; then
    [ -f "$pending" ] || { log "refusing to replace unrecognized directory $GZ_SHM_ENV"; return 1; }
    rm -rf "$GZ_SHM_ENV"
  fi
  mkdir -p "$(dirname "$GZ_SHM_ENV")"
  touch "$pending"
  "$TOOLS/uv" venv --seed --no-project --no-python-downloads --python "$base_python" "$GZ_SHM_ENV"
  "$TOOLS/uv" pip install --python "$GZ_SHM_ENV/bin/python" \
    --index-url https://pypi.org/simple --extra-index-url "$GZ_TORCH_INDEX" \
    --index-strategy unsafe-best-match -r "$GZ_REQUIREMENTS"
  if [ "$(sha256sum < "$GZ_REQUIREMENTS" | cut -d' ' -f1)" != "$requirements_sha" ]; then
    log "$GZ_REQUIREMENTS changed while installing"
    return 1
  fi
  if [ "$(python_identity "$GZ_SHM_ENV/bin/python")" != "$python_id" ]; then
    log "Python identity changed while building $GZ_SHM_ENV"
    return 1
  fi
  write_sitecustomize
  "$GZ_SHM_ENV/bin/python" -I - <<'PYEOF'
import sys, numpy, torch
print("env check", sys.version.split()[0], sys.prefix, "numpy", numpy.__version__,
      "torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
PYEOF
  printf '%s\n' "$env_key" > "$GZ_SHM_ENV/.staged_ok.tmp"
  mv "$GZ_SHM_ENV/.staged_ok.tmp" "$GZ_SHM_ENV/.staged_ok"
  rm -f "$pending"
  log "env built in $((SECONDS - t0)) s at $GZ_SHM_ENV"
  printf '%s\n' "$GZ_SHM_ENV" >&3
}

src_ok() {
  [ -f "$1/.gd_built" ] && (cd "$1" && PYTHONPATH="$1/python" "$GZ_SHM_ENV/bin/python" -c "import gd._gd_core") >/dev/null 2>&1
}

verify_identity() {
  # source-identity.json (written by the campaign packer) lists per-file sha256.
  local dir=$1
  if [ ! -f "$dir/source-identity.json" ]; then
    # The trainer records git identity instead, so a tree without either fails at startup.
    [ -d "$dir/.git" ] && { log "git checkout; trainer records its revision"; return 0; }
    log "neither source-identity.json nor .git in the staged tree; the trainer cannot identify it"
    return 1
  fi
  "$GZ_SHM_ENV/bin/python" - "$dir" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
files = json.loads((root / "source-identity.json").read_text())["files"]
bad = [p for p, h in files.items()
       if not (root / p).is_file() or hashlib.sha256((root / p).read_bytes()).hexdigest() != h]
print(f"source identity: {len(files) - len(bad)}/{len(files)} files match", flush=True)
sys.exit(1 if bad else 0)
PYEOF
}

localize_rpath() {
  # An extension built inside the NFS conda env carries RPATH=<env>/lib, so the
  # loader would map libstdc++/libgcc_s from NFS. Copy those libs next to it and
  # point RPATH at them; rename into place so running processes keep their inode.
  local so=$1 rpath lib dir
  if [ ! -x "$GZ_SHM_ENV/bin/patchelf" ]; then
    log "patchelf is required for prebuilt extensions; include it in GZ_REQUIREMENTS"
    return 1
  fi
  rpath=$("$GZ_SHM_ENV/bin/patchelf" --print-rpath "$so")
  [ -n "$rpath" ] || return 0
  case ":$rpath:" in *":$GZ_FORBID_PREFIX/"*) ;; *) return 0 ;; esac
  dir="$(dirname "$so")/.libs"
  mkdir -p "$dir"
  for lib in $("$GZ_SHM_ENV/bin/patchelf" --print-needed "$so"); do
    for p in ${rpath//:/ }; do
      [ -e "$p/$lib" ] && { cp -L "$p/$lib" "$dir/$lib"; break; }
    done
  done
  cp "$so" "$so.tmp"
  "$GZ_SHM_ENV/bin/patchelf" --set-rpath '$ORIGIN/.libs' "$so.tmp"
  mv "$so.tmp" "$so"
  log "rpath of $(basename "$so"): $rpath -> \$ORIGIN/.libs ($(ls "$dir" | paste -sd' '))"
}

src_key() {
  # Prints the stage key for a source, or nothing when it has no stable identity.
  local src=$1
  if [ -d "$src" ]; then
    [ -f "$src/source-identity.json" ] || return 0
    sha256sum < "$src/source-identity.json" | cut -c1-16
  else
    sha256sum < "$src" | cut -c1-16
  fi
}

safe_extract() {
  # tarfile's "data" filter rejects absolute paths, "..", links that resolve
  # outside dest (including members written through an extracted symlink),
  # device files, and drops ownership and setuid bits.
  "$GZ_SHM_ENV/bin/python" - "$1" "$2" <<'PYEOF'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tf:
    tf.extractall(sys.argv[2], filter="data")
PYEOF
}

build_src() {
  local archive=$1 name=$2 key dest work tarball
  select_env src
  env_ok || { log "matching env missing or unusable; run '$0 env' first"; return 1; }
  [ -e "$archive" ] || { log "no source at $archive"; return 1; }
  key=$(src_key "$archive")
  if [ -z "$key" ]; then
    # No identity to key on (e.g. a git checkout): stage a fresh, never-shared copy.
    key="unkeyed-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    log "$archive has no source-identity.json; staging an unshared copy"
  fi
  dest="$GZ_SHM_ROOT/src/$name-$key-$env_key"
  if src_ok "$dest" && [ "$(cat "$dest/.src_key" 2>/dev/null)" = "$key" ]; then
    for so in "$dest"/python/gd/_gd_core*.so; do localize_rpath "$so"; done
    log "source ok at $dest"
    echo "$dest" >&3
    return 0
  fi
  if [ -e "$dest" ]; then
    # Never delete a published tree in place: a running job may still use it.
    log "moving unusable $dest aside"
    mv "$dest" "$dest.stale-$(date +%s)"
  fi
  local t0=$SECONDS
  work="$dest.partial"
  tarball="$GZ_SHM_ROOT/tmp/src-$name-$key.tar"
  rm -rf "$work" "$tarball"
  mkdir -p "$work"
  if [ -d "$archive" ]; then
    tar -C "$archive" -cf "$tarball" --exclude=./build --exclude=__pycache__ .
  else
    # One sequential read of a single file: cheap on NFS, unlike a tree walk.
    cp "$archive" "$tarball"
    [ "$(sha256sum < "$tarball" | cut -c1-16)" = "$key" ] || { log "$archive changed while staging"; return 1; }
  fi
  safe_extract "$tarball" "$work"
  rm -f "$tarball"
  verify_identity "$work"
  local py="$GZ_SHM_ENV/bin/python"
  # A staged tree that ships its extension (as the campaign snapshots do) keeps
  # it: rebuilding could change the engine the run was started with.
  if compgen -G "$work/python/gd/_gd_core*.so" >/dev/null \
      && (cd "$work" && PYTHONPATH="$work/python" "$py" -c "import gd._gd_core") >/dev/null 2>&1; then
    log "using the tree's prebuilt $(basename "$work"/python/gd/_gd_core*.so)"
    for so in "$work"/python/gd/_gd_core*.so; do localize_rpath "$so"; done
  else
    "$GZ_SHM_ENV/bin/cmake" -S "$work" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_MAKE_PROGRAM="$GZ_SHM_ENV/bin/ninja" -DPython_EXECUTABLE="$py" \
      -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" >&2
    "$GZ_SHM_ENV/bin/cmake" --build "$work/build" --target _gd_core -j "${SLURM_CPUS_PER_TASK:-8}" >&2
  fi
  echo "$key" > "$work/.src_key"
  printf '%s\n' "$archive" > "$work/.src_origin"
  date -u +%FT%TZ > "$work/.gd_built"
  mv "$work" "$dest"
  src_ok "$dest" || { log "gd._gd_core does not import from $dest"; return 1; }
  log "source $name staged in $((SECONDS - t0)) s at $dest"
  echo "$dest" >&3
}

with_lock() {
  local lock="$GZ_SHM_ROOT/.build.lock"
  exec 9>"$lock"
  flock -w "${GZ_BUILD_LOCK_WAIT:-3600}" 9 || { log "timed out waiting for $lock"; return 1; }
  "$@"
}

[ "${BASH_SOURCE[0]}" = "$0" ] || return 0
case "${1:-}" in
  env) case "${2:-}" in
         '') [ $# -eq 1 ] || exit 2; with_lock build_env 3>/dev/null >&2 ;;
         --print-path) [ $# -eq 2 ] || exit 2; with_lock build_env 3>&1 >&2 ;;
         *) echo "usage: $0 env [--print-path]" >&2; exit 2 ;;
       esac ;;
  src) [ $# -eq 3 ] || { echo "usage: $0 src ARCHIVE|DIR NAME" >&2; exit 2; }
       # fd 3 carries the staged path; everything else goes to stderr.
       with_lock build_src "$2" "$3" 3>&1 >&2 ;;
  *) echo "usage: $0 env [--print-path] | src ARCHIVE|DIR NAME" >&2; exit 2 ;;
esac
