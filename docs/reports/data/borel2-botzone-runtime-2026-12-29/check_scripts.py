"""Reconstruct the timed scripts using the Git history and a tiny archive."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

BASE = "b009d6add99ea160c03682c3b15d411f63492922"
FIRST = "714cd8002213e62ca22affca55a9b313afcf0ad9"
FINAL = "a9b30dbb2b88aab112bf99301f5711a71dbf5f11"
PACKED = "7f233eb64af4d3803bb2d005335ecb32fda1595e"
MODELS = {"plain": "u16824", "compact": "u16824-compact", "theorem": "u68722"}


def rebuild(where: Path, name: str, commit: str, inputs: dict, arm: int, models: dict = MODELS) -> None:
    source = where / name / "eval" / "botzone"
    source.mkdir(parents=True)
    listing = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "eval/botzone"])
    for relative in listing.decode().splitlines():
        if relative.endswith(".py"):
            (source / Path(relative).name).write_bytes(
                subprocess.check_output(["git", "show", f"{commit}:{relative}"])
            )
    if name == "combo":
        patch = Path(__file__).resolve().with_name("intermediate.patch")
        subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=where / name, check=True)
    spec = importlib.util.spec_from_file_location(f"packer_{name}", source / "pack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, stem in models.items():
        target = where / name / key / "bot.py"
        module.pack_single(target, stem + ".npz", split_from=where / "sample.npz")
        expected = inputs[key][arm]["bot.py"]
        assert [target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest()] == expected
    print(name, commit, len(inputs), "scripts matched")


def main() -> None:
    with gzip.open(sys.argv[1]) as stream:
        pairs = json.load(stream)["pairs"]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        np.savez(root / "sample.npz", w=np.ones(1, dtype=np.float32))
        rebuild(root, "original", BASE, pairs["cold"]["inputs"], 0)
        for name in ("cold", "combo", "rank"):
            rebuild(root, name, FIRST if name == "cold" else FINAL, pairs[name]["inputs"], 1)
        rebuild(root, "packed", PACKED, pairs["confirm"]["inputs"], 1, {"theorem": "raw"})
        rebuild(root, "reader", PACKED, pairs["confirm"]["inputs"], 0, {"theorem": "u68722"})


if __name__ == "__main__":
    main()
