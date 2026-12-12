"""Bind report hashes to the files used throughout an evaluation."""
from __future__ import annotations

from pathlib import Path

from infra.history_artifacts import sha256


class EvaluationFile:
    """A moving latest.pt may be replaced between worker loads or before reporting."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.version = self._version()

    def _version(self) -> tuple[int, ...]:
        stat = self.path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def digest(self) -> str:
        digest = sha256(self.path)
        if self._version() != self.version:
            raise ValueError(f"file changed during evaluation: {self.path}")
        return digest


def danlm_inputs(checkpoint: str, opponent: Path | None) -> dict[str, EvaluationFile]:
    """Track file-backed inputs while allowing scripted players and DanLM-side bots."""
    from eval.policies import checkpoint_path_from_spec

    spec = checkpoint.partition(":")[2] if checkpoint.startswith(("search:", "search@")) else checkpoint
    path = checkpoint_path_from_spec(spec)
    files = {}
    if path.is_file():
        files["checkpoint_sha256"] = EvaluationFile(path)
    if opponent is not None:
        files["danlm_weights_sha256"] = EvaluationFile(opponent)
    return files
