"""065. At repo root run python -B THIS_FILE --root NEW_SCRATCH > cpu.json.

Needs Git history, the training environment, CMake and Ninja. Each exported tree
builds its own extension. Keep the three pickle files in private scratch space.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path.cwd()))
from infra.history_artifacts import SOURCE_DIRS, TOP_FILES, engine_digest, sha256, source_files

TOOL = Path("scripts/borel2_off_equivalence.py")
REVISIONS = ("bcc0c5b", "7b2edff", "f96fea1")


def build(tree: Path) -> dict:
    rev = subprocess.check_output(["git", "rev-parse", tree.name], text=True).strip()
    tree.mkdir()
    archive = subprocess.check_output(["git", "archive", rev, *SOURCE_DIRS, *TOP_FILES])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tree, filter="data")
    files = {str(p.relative_to(tree)): sha256(p) for p in source_files(tree)}
    blobs = {s.split("\t")[1]: s.split()[2] for s in subprocess.check_output(
        ["git", "ls-tree", "-r", rev], text=True).splitlines()}
    hashes = subprocess.check_output(["git", "hash-object", "--stdin-paths"], text=True,
                                     input="".join(f"{tree / f}\n" for f in files)).splitlines()
    if hashes != [blobs[f] for f in files]:
        raise ValueError("historical source differs from Git")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    identity = dict(revision=rev, dirty=False, source_sha256=digest,
                    dirty_source_sha256=None, files=files)
    (tree / "source-identity.json").write_text(json.dumps(identity))
    subprocess.run(["cmake", "-S", tree, "-B", tree / "build", "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}"],
                   check=True, stdout=sys.stderr)
    subprocess.run(["cmake", "--build", tree / "build", "--target", "_gd_core", "-j1"],
                   check=True, stdout=sys.stderr)
    return dict(revision=rev, source_sha256=digest, engine_digest=engine_digest(tree))


def main(root: Path) -> None:
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import numpy as np
    import torch

    root.mkdir(parents=True)
    result = dict(device="cpu", threads=1, python=sys.version.split()[0], torch=str(torch.__version__),
                  numpy=np.__version__, tool_sha256=sha256(TOOL), sources={}, comparisons={})
    for rev in REVISIONS:
        tree = root / rev
        result["sources"][rev] = build(tree)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tree / "python", tree / "oracle", tree))))
        out = root / f"{rev}.pkl"
        subprocess.run([sys.executable, "-B", TOOL, "dump", out, "--run-dir", root / f"runs-{rev}"],
                       check=True, env=env, stdout=sys.stderr)
        result["sources"][rev]["dump_sha256"] = sha256(out)
        if rev == REVISIONS[0]:
            baseline = out
            with out.open("rb") as stream:
                runs = pickle.load(stream)["runs"]
            result["baseline"] = {
                k: dict(seed=v["config"]["seed"], initial_precision=v["initial_precision"],
                        effective_by_update=[line["float32_precision"] for line in v["lines"]],
                        final_precision=v["float32_precision"], snapshots=len(v["population"]["snapshots"]),
                        tensors={p: len(v[p]) for p in ("initial_actor", "initial_critic", "actor", "critic")})
                for k, v in runs.items()}
            del runs
        else:
            proc = subprocess.run([sys.executable, "-B", TOOL, "compare", baseline, out],
                                  stdout=subprocess.PIPE, text=True)
            result["comparisons"][rev] = json.loads(proc.stdout)
    print(json.dumps(result, indent=2))
    if any(r["differences"] for r in result["comparisons"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    main(parser.parse_args().root.absolute())
