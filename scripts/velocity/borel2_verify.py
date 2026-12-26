"""Verify both checkpoint trees in bounded parallel reads after final sync."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import time

Stamp = tuple[int, int, int, int, int]


def _stamp(info: os.stat_result) -> Stamp:
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError("checkpoint must be a nonempty regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _files(root: Path) -> dict[str, Stamp]:
    def walk(folder: Path) -> None:
        if folder.is_symlink():
            raise ValueError(f"unexpected directory link {folder}")
        for entry in folder.iterdir():
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise ValueError(f"unexpected link {entry}")
            if stat.S_ISDIR(info.st_mode):
                walk(entry)
            elif entry.name.endswith(".pt"):
                name = entry.relative_to(root).as_posix()
                if any(c in name for c in "\r\n\\"):
                    raise ValueError(f"invalid checksum path {name!r}")
                files[name] = _stamp(info)

    files: dict[str, Stamp] = {}
    walk(root / "train")
    if "train/latest.pt" not in files:
        raise ValueError("missing train/latest.pt")
    return files


def _read(path: Path, expected: Stamp) -> str:
    with path.open("rb") as stream:
        if _stamp(os.fstat(stream.fileno())) != expected:
            raise ValueError(f"changed before verification: {path}")
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stamp(os.fstat(stream.fileno())) != expected:
            raise ValueError(f"changed during verification: {path}")
    return value


def _workers() -> int:
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
    return max(1, min(4, available, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))


def compare(local: Path, home: Path, *, serial: bool = False) -> dict[str, str]:
    """Require the same complete files and names on both filesystems."""
    trees = (local, home)
    first, second = snapshots = tuple(_files(root) for root in trees)
    if first.keys() != second.keys():
        raise ValueError("checkpoint lists differ after sync")
    for name in first:
        if first[name][:2] == second[name][:2] or first[name][2] != second[name][2]:
            raise ValueError(f"expected two independent copies of equal size: {name}")
    # Interleave source and destination. A lone final checkpoint benefits too.
    results = {}
    with ThreadPoolExecutor(max_workers=1 if serial else _workers()) as pool:
        tasks = {name: [pool.submit(_read, root / name, meta[name])
                        for root, meta in zip(trees, snapshots, strict=True)]
                 for name in sorted(first, key=lambda s: -first[s][2])}
        for name, (a, b) in tasks.items():
            digest = a.result()
            if digest != b.result():
                raise ValueError(f"checkpoint digest mismatch: {name}")
            results[name] = digest
    if tuple(_files(root) for root in trees) != snapshots:
        raise ValueError("checkpoint files changed during verification")
    return results


def verify(local: Path, home: Path, *, serial: bool = False) -> int:
    """Publish a sha256sum-compatible receipt only after both reads agree."""
    start = time.monotonic()
    digests = compare(local, home, serial=serial)
    with tempfile.NamedTemporaryFile(mode="wb", dir=home, prefix=".verify-") as stream:
        for name in sorted(digests, key=os.fsencode):
            stream.write(digests[name].encode("ascii") + b"  " + os.fsencode(name) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
        # Install the receipt without replacing any previous verification.
        os.link(stream.name, home / "verified.sha256")
    print(f"verified {len(digests)} checkpoint pairs with {1 if serial else _workers()} readers "
          f"in {time.monotonic() - start:.3f}s", flush=True)
    return len(digests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", action="store_true", help="read one file at a time")
    p.add_argument("local", type=Path)
    p.add_argument("home", type=Path)
    args = p.parse_args()
    verify(args.local, args.home, serial=args.serial)
