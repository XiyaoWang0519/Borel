"""scripts/borel2_off_equivalence.py: two dumps of one tree agree; a change is reported."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

from tests.helpers import torch_mode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import borel2_off_equivalence as off  # noqa: E402


def test_dumps_of_one_tree_agree_and_a_change_is_reported(tmp_path) -> None:
    paths = [tmp_path / "a.pkl", tmp_path / "b.pkl"]
    with torch_mode():
        for i, path in enumerate(paths):
            assert off.main(["dump", str(path), "--run-dir", str(tmp_path / f"runs{i}"),
                             "--configs", "tiny", "--set", "updates=1"]) == 0
    assert off.main(["compare", *map(str, paths)]) == 0
    with open(paths[1], "rb") as handle:
        data = pickle.load(handle)
    run = data["runs"]["tiny"]
    key = next(iter(run["actor"]))
    baseline = pickle.loads(paths[0].read_bytes())["runs"]
    original = run["actor"][key]
    run["actor"][key] = original.reshape(1, *original.shape)
    run["rows"][0]["extra"] = original
    run["lines"].pop()
    changed = off.differences(baseline, data["runs"])
    assert ("tiny", "actor", key) in changed and ("tiny", "rows", 0, "extra") in changed
    assert ("tiny", "metric count") in changed
    run["actor"][key] = original + 1
    run["rows"][0]["logp"] = run["rows"][0]["logp"] * 2
    with open(paths[1], "wb") as handle:
        pickle.dump(data, handle)
    problems = off.differences(pickle.load(open(paths[0], "rb"))["runs"], data["runs"])
    assert ("tiny", "actor", key) in problems and ("tiny", "rows", 0, "logp") in problems
    first = pickle.load(open(paths[0], "rb"))["runs"]
    assert off.largest_gaps(first, first) == {"tiny": {"weights": 0.0, "rows": 0.0}}
    gaps = off.largest_gaps(first, data["runs"])["tiny"]
    assert abs(gaps["weights"] - 1.0) < 1e-6 and gaps["rows"] > 0
    assert off.main(["compare", *map(str, paths)]) == 1
