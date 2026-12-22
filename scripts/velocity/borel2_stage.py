"""Build a self-contained Borel 2 Slurm kit without submitting a job."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from infra.history_artifacts import ROOT, pack_source, sha256

FILES = ("borel2.sh", "gz_job_lib.sh", "gz_job_env.sh", "build_shm_env.sh",
         "requirements-velocity.txt")


def stage(destination: Path) -> dict:
    """Use a new directory and write the outer receipt only for a complete kit."""
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = pack_source(destination / "source.tar.gz")
    if identity["dirty"]:
        raise ValueError("stage a committed source tree")
    for name in FILES:
        src = ROOT / "scripts" / "velocity" / name
        if name.endswith(".sh") and sha256(src) != identity["files"][str(src.relative_to(ROOT))]:
            raise ValueError(f"source changed during staging: {name}")
        shutil.copy2(src, destination / name)
    receipt = "".join(f"{sha256(destination / name)}  {name}\n"
                      for name in (*FILES, "source.tar.gz"))
    (destination / "SHA256SUMS").write_text(receipt, encoding="utf-8")
    return {key: identity[key] for key in ("revision", "source_sha256", "archive_sha256")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(stage(args.directory), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
