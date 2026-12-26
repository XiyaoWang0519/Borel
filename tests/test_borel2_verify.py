"""A published receipt must describe all and only the full, durable model files."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.velocity import borel2_verify as checks


@pytest.fixture
def trees(tmp_path):
    local = tmp_path / "node"
    home = tmp_path / "synced"
    (local / "train/archive").mkdir(parents=True)
    (local / "train/latest.pt").write_bytes(b"first" * 100000)
    (local / "train/update-000124.pt").write_bytes(b"second")
    (local / "train/archive/extra actor.pt").write_bytes(b"actor")
    (local / "train/metrics.jsonl").write_bytes(b"data")
    shutil.copytree(local, home)
    return local, home


def test_bounded_workers(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {2, 4, 6}, raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert checks._workers() == 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    assert checks._workers() == 2
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    assert checks._workers() == 3
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(12)))
    assert checks._workers() == 4


@pytest.mark.parametrize("cpus", ["1", "3", "8"])
def test_complete_receipt_and_retention(trees, monkeypatch, cpus):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", cpus)
    local, home = trees
    assert checks.verify(local, home) == 3
    receipt = home / "verified.sha256"
    expected = [hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(home).as_posix()
                for p in sorted(home.rglob("*.pt"))]
    assert receipt.read_text().splitlines() == expected
    if shutil.which("sha256sum"):
        subprocess.run(["sha256sum", "-c", receipt.name], cwd=home, check=True)
    first = receipt.stat().st_ino
    with pytest.raises(FileExistsError):
        checks.verify(local, home)
    assert receipt.stat().st_ino == first
    assert sorted(p.name for p in home.iterdir()) == ["train", "verified.sha256"]


@pytest.mark.parametrize("damage", ["corrupt", "empty", "extra", "missing", "no_latest",
                                    "symlink", "alias", "name", "folder_link"])
def test_never_publish_ambiguous_data(trees, damage):
    local, home = trees
    model = home / "train/latest.pt"
    if damage == "corrupt":
        model.write_bytes(b"wrong" * 100000)
    if damage == "empty":
        model.write_bytes(b"")
    if damage == "extra":
        (home / "train/z.pt").write_bytes(b"extra")
    if damage == "missing":
        (home / "train/archive/extra actor.pt").rename(home / "train/partial")
    if damage == "no_latest":
        model.rename(home / "train/pending")
    if damage in ("symlink", "alias"):
        model.rename(home / "train/pending")
        if damage == "symlink":
            model.symlink_to(local / "train/latest.pt")
        else:
            os.link(local / "train/latest.pt", model)
    if damage == "name":
        for p in trees:
            (p / "train/bad\nname.pt").write_bytes(b"invalid")
    if damage == "folder_link":
        (home / "train/extra").symlink_to(local / "train/archive", target_is_directory=True)
    with pytest.raises(ValueError):
        checks.verify(local, home)
    assert not (home / "verified.sha256").exists()


def test_missing_directory_entry_prevents_receipt(trees, monkeypatch):
    local, home = trees
    iterdir = Path.iterdir

    def stale_listing(folder):
        yield from iterdir(folder)
        if folder == home / "train":
            yield folder / "vanished"

    monkeypatch.setattr(Path, "iterdir", stale_listing)
    with pytest.raises(FileNotFoundError):
        checks.verify(local, home)
    assert not (home / "verified.sha256").exists()


def test_detect_source_change_after_read(trees, monkeypatch):
    local, home = trees
    before = checks._read

    def change(path: Path, stamp):
        digest = before(path, stamp)
        if path == local / "train/latest.pt":
            path.write_bytes(b"updated")
        return digest

    monkeypatch.setattr(checks, "_read", change)
    with pytest.raises(ValueError, match="changed during verification"):
        checks.verify(local, home)
    assert not (home / "verified.sha256").exists()
