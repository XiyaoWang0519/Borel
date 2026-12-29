"""Measure the Linux process high-water mark in a fresh interpreter per router."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import resource
import subprocess
import sys

SEED = 2026122909


def sample(path: Path, seed: int, trace: bool) -> dict:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    spec = importlib.util.spec_from_file_location("tested_router", path)
    router = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(router)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    n, c, s, h, d = 64, 8192, 8, 8, 48
    rows = torch.randint(0, n, (c,)).sort().values
    qb, kb, vb = torch.randn(n, s, 3, h, d).unbind(2)
    qx, kx, vx = torch.randn(c, 3, h, d).unbind(1)
    qb, kb, qx, kx = (x.contiguous() for x in (qb, kb, qx, kx))
    sizes = {}

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for x in tree_flatten(out)[0]:
                if isinstance(x, torch.Tensor) and x.ndim == 4 and x.shape[1:] == (s, h, d):
                    sizes[str(func)] = max(sizes.get(str(func), 0), x.numel() * x.element_size())
            return out

    def peak() -> int:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    from contextlib import nullcontext
    start = peak()
    with torch.inference_mode(), Trace() if trace else nullcontext():
        report = router.report_attention(qb, kx, vx, rows, n)
        feedback = router.feedback_attention(qx, kb, vb, rows)
    end = peak()
    assert torch.isfinite(report).all() and torch.isfinite(feedback).all()
    return dict(source=hashlib.sha256(path.read_bytes()).hexdigest(), torch=str(torch.__version__),
                seed=seed, shape=[n, c, s, h, d], trace=sizes, start_kib=start, peak_kib=end,
                result=[hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in (report, feedback)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+", help="original and candidate router .py files")
    p.add_argument("--sample", type=int)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if args.sample is not None:
        path, = args.files
        print(json.dumps(sample(path, args.sample, args.trace)))
        return
    assert sys.platform == "linux" and len(args.files) == 2
    order = [0, 1] * 4
    random.Random(SEED).shuffle(order)
    for i, first in enumerate(order + [0]):
        pair = [None, None]
        for j in (first, 1 - first):
            cmd = [sys.executable, __file__, str(args.files[j]), "--sample", str(SEED + i)]
            if i == len(order):
                cmd.append("--trace")
            pair[j] = json.loads(subprocess.check_output(cmd))
        assert pair[0]["result"] == pair[1]["result"]
        print(json.dumps(dict(first=first, pair=pair)), flush=True)


if __name__ == "__main__":
    main()
