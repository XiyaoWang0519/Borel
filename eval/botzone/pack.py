"""Pack the Botzone bot into one zip for upload as a Python 3 bot.

The archive holds a ``gzbot`` package (the NumPy-only modules of this
directory), a ``__main__.py`` that runs it, and optionally the actor weights
at the root (``gz_actor.npz``). Without ``--embed`` the bot looks for
``data/gz_actor.npz`` in Botzone's user storage instead. Usage::

    python -m eval.botzone.pack .work/botzone/u15094.npz .work/botzone/dist/gz_bot.zip --embed
"""
from __future__ import annotations

import argparse
import base64
import zlib
import json
from pathlib import Path
import zipfile

MODULES = ("protocol.py", "pyengine.py", "platform_state.py", "numpy_actor.py", "mirror.py", "search.py", "bot.py")
MAIN = '''import sys
from gzbot.bot import main

main(sys.argv[1:])
'''

# This must run before any bundled module imports NumPy. The OpenBLAS wheel
# for Python 3.6 can pick Prescott even on a Xeon with AVX-512.
SINGLE_RUNTIME = '''# GuanZero Botzone bot, Python 3.6 / NumPy.
import os, sys
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
if sys.version_info[:2] == (3, 6) and sys.platform == "linux" and "OPENBLAS_CORETYPE" not in os.environ:
    try:
        with open("/proc/cpuinfo") as info:
            flags = [set(line.split()) for line in info if line.startswith("flags")]
        common = set.intersection(*flags) if flags else set()
        if {"avx2", "fma"} <= common:
            wide = {"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"} <= common
            os.environ["OPENBLAS_CORETYPE"] = "SkylakeX" if wide else "Haswell"
    except OSError:
        pass
'''


def pack(weights: str | Path | None, out: str | Path, embed: bool, search: bool = False, weights_name: str | None = None) -> dict:
    here = Path(__file__).resolve().parent
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        extra = (["--search"] if search else [])
        if weights_name:
            if Path(weights_name).name != weights_name:
                raise ValueError("weights_name must be a filename")
            extra += ["--weights", "data/" + weights_name]
        z.writestr("__main__.py", MAIN.replace("main(sys.argv[1:])",
                      "main(sys.argv[1:] + %r)" % extra))
        z.writestr("gzbot/__init__.py", '"""GuanZero Botzone bot (packed)."""\n')
        for name in MODULES:
            z.write(here / name, f"gzbot/{name}")
        if embed:
            if weights is None:
                raise ValueError("--embed needs weights")
            z.write(weights, "gz_actor.npz")
    return {"out": str(out), "bytes": out.stat().st_size, "embedded": bool(embed),
            "tribute_policy": weights_tribute_policy(weights)}


def weights_tribute_policy(weights: str | Path | None) -> str | None:
    """The exported ``tribute_policy`` of a weights file (``heuristic`` for old exports)."""
    if weights is None or not Path(weights).is_file():
        return None
    import numpy as np

    from .numpy_actor import exported_tribute_policy

    with np.load(weights, allow_pickle=False) as z:
        return exported_tribute_policy(json.loads(str(z["__config__"])))


def pack_single(out: str | Path, weights_name: str, search: bool = False) -> dict:
    """Plain Python alternative for the site's online source editor."""
    if Path(weights_name).name != weights_name:
        raise ValueError("weights_name must be a filename")
    here = Path(__file__).resolve().parent
    lines = [
        SINGLE_RUNTIME,
        'import base64, zlib, types',
        'package = types.ModuleType("gzbot")',
        'package.__path__ = []',
        'sys.modules["gzbot"] = package',
    ]
    for filename in MODULES:
        name = Path(filename).stem
        payload = base64.b64encode(zlib.compress((here / filename).read_bytes(), 9)).decode()
        lines.extend([
            'module = types.ModuleType("gzbot.%s")' % name,
            'module.__file__ = __file__',
            'module.__package__ = "gzbot"',
            'sys.modules[module.__name__] = module',
            'setattr(package, %r, module)' % name,
            'exec(compile(zlib.decompress(base64.b64decode(%r)), module.__name__, "exec"), module.__dict__)' % payload,
        ])
    args = (["--search"] if search else []) + ["--weights", "data/" + weights_name]
    lines.append('package.bot.main(%r)' % args)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"out": str(out), "bytes": out.stat().st_size, "embedded": False}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", nargs="?")
    parser.add_argument("out")
    parser.add_argument("--embed", action="store_true", help="put the weights inside the zip")
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--weights-name", help="versioned model in Botzone user storage")
    parser.add_argument("--single-file", action="store_true")
    args = parser.parse_args(argv)
    if args.single_file:
        if args.embed or not args.weights_name:
            parser.error("--single-file needs --weights-name and cannot embed weights")
        result = pack_single(args.out, args.weights_name, args.search)
    else:
        result = pack(args.weights, args.out, args.embed, args.search, args.weights_name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
