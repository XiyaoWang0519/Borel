"""Exercise import boundaries in a fresh Python interpreter."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_isolated(script: str, *, blocked_packages: set[str], blocked_modules: set[str]) -> None:
    """Run ``script`` in a fresh isolated interpreter (the repo and ``python/`` on its path)
    that fails on any import of the blocked top-level packages or modules."""
    guard = f"""
        import importlib.abc
        import sys
        from types import SimpleNamespace

        sys.path[:0] = [sys.argv[1], sys.argv[1] + '/python']

        class Blocked(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {blocked_packages!r} or fullname in {blocked_modules!r}:
                    raise RuntimeError(f'imported {{fullname}}')

        sys.meta_path.insert(0, Blocked())
    """
    done = subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(guard) + textwrap.dedent(script),
                           str(ROOT)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
