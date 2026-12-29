"""Legacy-compatible one-thread timing trial for the router projections."""

from __future__ import print_function
import random
import sys
import time
import json
import os
import hashlib
import numpy as np
from eval.botzone.numpy_actor import _Weights

N = 4096
REPS = 9
SIZES = (64, 128, 256, 512, 1024, 2048)
SEED = 2026122931


def go(x, ops, block):
    result = []
    for start in range(0, len(x), block):
        a = x[start : start + block]
        for w, b in ops:
            value = a.dot(w)
            value += b
            result.append(value)
    return result


def digest(output, count, merged):
    if merged:
        out = np.concatenate(output)
        outputs = np.split(out, 2, axis=1)
    else:
        outputs = [np.concatenate(output[i::count]) for i in range(count)]
    h = hashlib.sha256()
    for result in outputs:
        h.update(result.tobytes())
    return h.hexdigest()


def run(name, ops):
    rng = np.random.RandomState(SEED)
    x = rng.standard_normal((N, ops[0][0].shape[0])).astype(np.float32)
    n = len(ops)
    choices = [(s, False) for s in SIZES]
    options = {False: ops}
    if n == 2:
        options[True] = [
            (np.concatenate([w.T for w, _ in ops], 0).T, np.concatenate([b for _, b in ops]))
        ]
        choices.extend((s, True) for s in SIZES)
    trial = random.Random(SEED)
    target = digest(go(x, ops, 256), n, False)
    for rep in range(-1, REPS):
        trial.shuffle(choices)
        for block, merged in choices:
            t = time.process_time()
            out = go(x, options[merged], block)
            elapsed = time.process_time() - t
            sha = digest(out, n, merged)
            del out
            print(
                json.dumps(
                    dict(
                        rep=rep,
                        block=block,
                        joined=merged,
                        group=name,
                        sha=sha,
                        equal=sha == target,
                        cpu=elapsed,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1" and __debug__
    with np.load(sys.argv[1], allow_pickle=False) as source:
        weights = _Weights(source)

        def layer(k):
            name = "candidate_router.rounds.0." + k
            return weights[name + ".weight"].T, weights[name + ".bias"]

        run("kv", [layer("k_proj_x"), layer("v_proj_x")])
        for i in (0, 2):
            run("ff" + str(i), [layer("cand_ffn." + str(i))])
