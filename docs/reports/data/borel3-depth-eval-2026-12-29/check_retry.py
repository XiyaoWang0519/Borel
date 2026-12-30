"""Check the intermediate single-hand prototype against the paired CPU run."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import zipfile

from check_probe import summary


def check(reference, variants):
    assert set(reference) == set(range(12)) | {99}
    assert set(variants) == {"trials", "stress"}
    totals = {}
    for name, rows in variants.items():
        assert set(rows) == ({1, 3} if name == "stress" else set(reference))
        counts = Counter()
        for rep, data in rows.items():
            base = reference[rep]["reference"]
            alt, seen = data["result"], data["counts"]
            assert alt["moves"] == base["moves"] and alt["retries"] == []
            a, b = alt["report"].copy(), base["report"].copy()
            ea, eb = a.pop("evaluator").copy(), b.pop("evaluator").copy()
            assert ea.pop("batch_size") == (1 if rep == 99 else 2) and eb.pop("batch_size") is None
            assert ea == eb and not ea["replayed_deals"] and a == b
            n = sum(len(trace) for game in base["moves"] for trace in (game[0], game[2], game[3]))
            assert n == seen["queries"] and seen.get("changed", 0) == 0
            singles, ties = seen.get("singles", 0), seen.get("ties", 0)
            if name == "stress":
                assert (n + 11) // 13 <= singles <= (n + 11) // 13 + ties
            else:
                assert ties == singles
            assert 0 <= ties <= singles <= n and seen.get("prior", 0) >= 0
            if rep != 99:
                counts.update(seen)
        totals[name] = dict(test_groups=len(rows) - int(99 in rows), **counts)
    # Descriptive only, these were run later than the first two methods.
    trial = {i: dict(record, batched=variants["trials"][i]["result"]) for i, record in reference.items()}
    totals["prototype"] = summary(trial, False, False)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    assert __debug__
    if args.pack:
        with zipfile.ZipFile(args.pilot, "x") as out:
            for folder in ("trials", "stress"):
                for f in sorted((args.pack / folder).glob("rep-*.json.gz")):
                    out.writestr(zipfile.ZipInfo(folder + "/" + f.name), f.read_bytes())

    def load(file):
        result = {}
        with zipfile.ZipFile(file) as src:
            for key in src.namelist():
                group, name = key.split("/")
                rep = int(name[4:6])
                assert name == f"rep-{rep:02d}.json.gz" and rep not in result.setdefault(group, {})
                result[group][rep] = json.loads(gzip.decompress(src.read(key)))
        return result

    result = check(load(args.first)["cpu"], load(args.pilot))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
