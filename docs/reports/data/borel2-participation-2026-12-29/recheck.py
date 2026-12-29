"""Recompute seat mix, snapshot ages and learner counts with just NumPy."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


def one_table(seats: tuple[bool, ...], weight: float, totals: dict) -> None:
    totals["tables_by_snapshot_count"][sum(seats)] += weight
    for i, snapshot in enumerate(seats):
        if snapshot:
            continue
        mate = seats[(i + 2) % 4]
        rivals = sum(seats) - int(mate)
        totals["learner_by_mate_and_rival_count"][int(mate)][rivals] += weight


def roles(*, masks=None, probability=None) -> dict:
    """Exactly enumerate the 16 table patterns. A set bit is a snapshot."""
    out = dict(tables_by_snapshot_count=[0] * 4, learner_by_mate_and_rival_count=[[0] * 3 for _ in range(2)])
    for seats in product((False, True), repeat=4):
        n = sum(seats)
        if n == 4:
            continue
        if masks is not None:
            weight = int(masks[sum(1 << i for i, value in enumerate(seats) if value)])
        else:
            # Marginalize the uniformly selected guaranteed learner.
            weight = (4 - n) / 4 * probability ** n * (1 - probability) ** (3 - n)
        one_table(seats, weight, out)
    tables = sum(out["tables_by_snapshot_count"])
    learners = np.asarray(out["learner_by_mate_and_rival_count"])
    assert np.isclose(learners.sum(), sum((4 - k) * v for k, v in enumerate(out["tables_by_snapshot_count"])))
    return dict(**out, learner_seats=learners.sum().item(), learners_per_table=learners.sum() / tables,
                all_current=out["tables_by_snapshot_count"][0] / tables,
                partner_snapshot=learners[1].sum() / learners.sum(),
                any_rival_snapshot=learners[:, 1:].sum() / learners.sum(),
                partner_and_rival_snapshot=learners[1, 1:].sum() / learners.sum())


def inventory(seats, pools, table_counts, start: int, end: int) -> dict:
    masks = np.bincount((seats != 0) @ np.array([1, 2, 4, 8]), minlength=16)
    assert masks[15] == 0
    realized = roles(masks=masks)
    source = np.repeat(np.arange(table_counts.size), table_counts.ravel())
    assert len(source) == len(seats)
    table, column = np.nonzero(seats)
    snapshots = seats[table, column].astype(np.int64)
    before = source[table] % (end - start) + start
    eligible = pools.reshape(-1, 20)[source[table]]
    recent = (snapshots[:, None] == eligible[:, :4]).any(axis=1)
    archived = (snapshots[:, None] == eligible[:, 4:]).any(axis=1)
    assert (recent | archived).all()
    ages = before - 2 * snapshots
    assert ages.min() >= 0 and (ages <= 4031).all()
    assert (recent == (ages <= 7)).all()
    assert (ages[archived] - before[archived] % 32 <= 4000).all()
    counts = dict(recent_only=int((recent & ~archived).sum()), archive_only=int((~recent & archived).sum()),
                  overlap=int((recent & archived).sum()))
    assert realized["learner_seats"] + len(ages) == 4 * len(seats)
    return dict(mix=realized, seats_by_pool=counts,
                ages=dict(at_most_seven=int((ages <= 7).sum()), above_thousand=int((ages > 1000).sum()),
                          above_four_thousand=int((ages > 4000).sum()), maximum=int(ages.max()),
                          quantiles=np.quantile(ages, [.25, .5, .75, .95]).tolist()))


def summarize(path: Path) -> dict:
    if not __debug__:
        raise RuntimeError("assertions required")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        population = data["population"].astype(np.int64)
        global_counts = data["global_counts"]
        rows, seats, pools, seconds = (data[key] for key in ("rows", "seats", "pools", "seconds"))
    assert rows.shape == (8, 16811, 7) and pools.shape == (8, 16811, 20)
    assert seconds.shape == (16811,) and np.isfinite(seconds).all() and seconds.min() > 0
    assert (rows >= 0).all() and (seats >= 0).all()
    cursor = 0
    writer = np.asarray(meta["initial"], dtype=np.int64)
    expected = 13
    output = {}
    for job, segment in meta["segments"].items():
        start, end = segment["start"], segment["reviewed_through"]
        assert start == expected and end > start
        expected = end
        window = slice(start - 13, end - 13)
        cols = dict(zip(meta["fields"], rows[:, window].transpose(2, 0, 1)))
        tables = cols["step_matches"].copy()
        tables[:, 0] += 128
        learner, learned, carry = (cols[k] for k in ("step_learner_rows", "update_samples", "carried_rows"))
        assert (learner + np.pad(carry[:, :-1], ((0, 0), (1, 0))) == learned + carry).all()
        assert learner.sum() == segment["learner_rows"] and learned.sum() == segment["update_samples"]
        assert carry[:, -1].sum() == segment["carried_rows"] and tables.sum() == segment["assigned_tables"]
        local = population[:, window]
        base = np.tile(writer, (8, 1))
        if job == "27769":
            base[1:] = 0
        delta = np.diff(local, axis=1, prepend=base[:, None, :])
        writer = local[0, -1]
        assert (delta >= 0).all() and (delta[:, :, 0] == learner).all()
        assert (delta[:, :, 1] + delta[:, :, 3] == tables * 4).all()
        assert (delta[:, :, 3] <= 3 * tables).all()
        assert (delta[:, :, 2] + learner <= 8192).all()
        assert delta[:, :, 2].sum() == segment["snapshot_decisions"]
        if job == "27769":
            step = delta[:, :, 2:].sum(axis=0)
            assert np.array_equal(step, global_counts[:, :2])
            assert np.array_equal(step.cumsum(axis=0), global_counts[:, 2:])
        ticks = seconds[window]
        assigned = seats[cursor:cursor + tables.sum()]
        cursor += len(assigned)
        actual = np.r_[0, np.count_nonzero(assigned, axis=1).cumsum()]
        assert np.array_equal(actual[tables.ravel().cumsum()], delta[:, :, 3].ravel().cumsum())
        assert segment["snapshot_seat_matches"] == np.count_nonzero(assigned)
        assert segment["decisions"] == (end - start) * 65536
        assert learner.sum() + segment["snapshot_decisions"] + segment["rule_decisions"] == segment["decisions"]
        metrics = inventory(assigned, pools[:, window], tables, start, end)
        updates = learned.sum(axis=0)
        rate = updates / ticks
        output[job] = dict(**segment, **metrics, update_seconds=float(ticks.sum()),
                           first_update=dict(collected=int(learner[:, 0].sum()), used=int(updates[0]),
                                             carry=int(carry[:, 0].sum())),
                           update_samples_range=[int(updates.min()), int(updates.max())],
                           rate_quantiles=np.quantile(rate, [.05, .50, .95]).tolist(),
                           learned_per_update_second=float(learned.sum() / ticks.sum()))
    assert cursor == len(seats) and expected == 16824
    total = {name: sum(s[name] for s in output.values()) for name in (
        "assigned_tables", "decisions", "learner_rows", "update_samples", "snapshot_decisions",
        "snapshot_seat_matches", "carried_rows", "rule_decisions")}
    assert total["learner_rows"] == total["update_samples"] + total["carried_rows"]
    overall = roles(masks=np.bincount((seats != 0) @ np.array([1, 2, 4, 8]), minlength=16))
    return dict(segments=output, overall=dict(**total, mix=overall),
                design={str(p): roles(probability=p) for p in (.50, .25)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(summarize(parser.parse_args().archive), indent=2, allow_nan=False))
