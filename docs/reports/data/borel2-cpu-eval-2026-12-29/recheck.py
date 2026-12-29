"""Read paired single-thread measurements, with no model or engine imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

SEED = 2026122903


def memory(path: Path, metadata: dict) -> dict:
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows) == 9
    order = [0, 1] * 4
    random.Random(2026122909).shuffle(order)
    peaks = []
    for i, (row, first) in enumerate(zip(rows, order + [0], strict=True)):
        assert row["first"] == first
        a, b = row["pair"]
        assert a["result"] == b["result"] and [a["source"], b["source"]] == metadata["routers"]
        for r in (a, b):
            assert r["seed"] == 2026122909 + i and r["torch"] == metadata["torch"]
            assert r["shape"] == [64, 8192, 8, 8, 48] and r["peak_kib"] >= r["start_kib"] > 0
            assert bool(r["trace"]) == (i == 8)
        if i < 8:
            peaks.append([a["peak_kib"], b["peak_kib"]])
    tensors = [max(sample["trace"].values()) for sample in rows[-1]["pair"]]
    assert tensors == [8192 * 8 * 8 * 48 * 4, 256 * 8 * 8 * 48 * 4]
    mib = np.asarray(peaks) / 1024
    return dict(tensor_bytes=tensors, rss_range_mib=[mib.min(0).tolist(), mib.max(0).tolist()],
                rss_median_mib=np.median(mib, axis=0).tolist(),
                rss_saved_range_mib=np.quantile(mib[:, 0] - mib[:, 1], [0, 1]).tolist())


def recheck(path: Path) -> dict:
    data = [json.loads(row) for row in path.read_text().splitlines()]
    metadata, warmup, *rows, done = data
    assert metadata["kind"] == "configuration" and metadata["threads"] == [1, 1]
    assert metadata["source"] == "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
    assert metadata["engine"] == "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
    assert metadata["policies"] == ["e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
                                    "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"]
    assert metadata["danlm"] == "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"
    assert metadata["routers"] == ["7892511ad2c567b6283742be471611a26eaa257e42e276ef8b4e5ebeb8961c16",
                                   "bfabbeab391131b6e9dfcbadf3a195771737017c7af2f250c8ab29a69a031336"]
    assert metadata["eval_config"]["kv_cache"] and metadata["eval_config"]["batch_size"] == 8
    assert warmup["kind"] == "excluded_warmup" and warmup["scores"] > warmup["longest"] > 256
    assert warmup["calls"] == 172 and warmup["scores"] == 22154
    assert warmup["sha256"] == "28279305fa3e9eafe984ee960d27741f6ae9c748c35bc568e87c489abcac5f21"
    assert len({r["deal_hash"] for r in rows}) == 24
    assert len(rows) == 24 and done == {"kind": "done"}
    summary = {}
    order_rng = random.Random(SEED)
    for which, (name, n, start) in enumerate([("batch", 8, 3291500000), ("danlm", 2, 3291600000)]):
        records = rows[which::2]
        order = [0, 1] * 6
        order_rng.shuffle(order)
        for i, row in enumerate(records):
            assert (row["kind"], row["i"], row["seed"]) == (name, i, start+1000*i)
            assert row["deals"] == n and row["first"] == order[i]
            assert len(row["results"]) == (n if name == "batch" else 2 * n)
            legs = row["results"]
            if name == "batch":
                legs = [pair[k] for pair in legs for k in ("first", "swapped")]
            else:
                assert all(r["status"] == "ok" and not r["failure"] for r in legs)
            for leg in legs:
                order_key, reward_key = ("order", "seat_return") if name == "batch" else ("finish_order", "rewards")
                seats = leg[order_key]
                assert sorted(seats) == [0, 1, 2, 3] and leg["decisions"] > 0
                winner = seats[0] % 2
                gain = 4 - seats.index(seats[0] ^ 2)
                assert leg[reward_key] == [gain if i % 2 == winner else -gain for i in range(4)]
                if name == "batch":
                    assert (leg["gain"], leg["winning_team"]) == (gain, winner)
        summary[name] = {}
        for metric in ("cpu", "wall"):
            seconds = np.array([[t[metric] for t in r["times_ns"]] for r in records]) * 1.e-9
            assert seconds.shape == (12, 2) and np.all(seconds > 0)
            ix = np.random.default_rng(SEED).integers(12, size=(10000, 12))
            a, b = seconds[ix].sum(axis=1).T
            old, new = seconds.sum(axis=0)
            summary[name][metric] = {
                "seconds": [old, new], "reduction": 1 - new / old,
                "reduction_ci95": np.quantile(1-b/a, [0.025, 0.975]).tolist(),
                "faster_groups": int(np.sum(seconds[:, 1] < seconds[:, 0])),
                "old_first_reduction": 1 - seconds[np.asarray(order)==0, 1].sum() / seconds[np.asarray(order)==0, 0].sum(),
                "new_first_reduction": 1 - seconds[np.asarray(order)==1, 1].sum() / seconds[np.asarray(order)==1, 0].sum(),
            }
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), summary=summary,
                memory=memory(path.with_name("memory.jsonl"), metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    print(json.dumps(recheck(parser.parse_args().log), indent=2))
