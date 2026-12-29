"""Compare the split archives read by the Botzone player. Run on 3.6 or newer."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def inspect(directory, stack):
    from eval.botzone.numpy_actor import SplitWeights, _Weights

    parts = sorted((directory / "data").glob("*.npz"))
    assert len(parts) == 8
    opened = [stack.enter_context(np.load(str(p), allow_pickle=False)) for p in parts]
    source = SplitWeights(opened)
    assert len(source.parts) == sum(len(part.files) for part in opened)
    reader = _Weights(source)
    raw = {}
    decoded = {}
    packed = 0
    for key in sorted(source.parts):
        data = source[key]
        raw[key] = hashlib.sha256(data.tobytes()).hexdigest()
        packed += int(data.dtype.names is not None)
        value = data if key == "__config__" else reader[key]
        decoded[key] = [str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    return raw, decoded, packed


def digest(values):
    data = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("prototype", type=Path, nargs="?")
    args = p.parse_args()
    assert __debug__
    with ExitStack() as stack:
        _, baseline, plain = inspect(args.compact, stack)
        raw, decoded, packed = inspect(args.packed, stack)
        assert plain == 0 and packed > 0 and decoded == baseline
        if args.prototype is not None:
            other, early, initial = inspect(args.prototype, stack)
            assert packed == initial and decoded == early and raw == other
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                numpy=np.__version__,
                arrays=len(decoded),
                packed=packed,
                raw=digest(raw),
                decoded=digest(decoded),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
