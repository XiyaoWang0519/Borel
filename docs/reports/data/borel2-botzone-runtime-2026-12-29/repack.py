"""Rebuild the pilot's export ordering from old split compact files.

The release exporter iterates the state dict directly. The pilot read the
compact arrays in split archive order, which breaks ties differently when
balancing the final eight archives. Use the release codec for both.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from eval.botzone.export import _pack_fp32
from eval.botzone.numpy_actor import _Weights
from eval.botzone.pack import pack_single


def repack(compact: Path, target: Path) -> None:
    paths = sorted((compact / "data").glob("*.npz"))
    assert len(paths) == 8
    target.mkdir(parents=True)
    dest = target / "raw.npz"
    with ZipFile(dest, "x") as z:
        for path in paths:
            with np.load(path, allow_pickle=False) as part:
                reader = _Weights(part)
                for key in part.files:
                    value = part[key] if key == "__config__" else _pack_fp32(reader[key])
                    with z.open(key + ".npy", "w") as stream:
                        np.lib.format.write_array(stream, value, allow_pickle=False)
    pack_single(target / "bot.py", dest.name, split_from=dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    repack(args.compact, args.target)
