"""Recompute the matched throughput, total work and game results from the CSVs.

Run with Python 3.10+ and NumPy. No production checkpoint or game records required.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(name: str) -> list[dict[str, str]]:
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def totals_from_logs(data: dict) -> None:
    declared = read("measurements.json")["runs"]
    assert set(data) == set(declared)
    for tag, series in data.items():
        run = declared[tag]
        assert [int(r["update"]) for r in series] == list(range(1, len(series) + 1))
        assert all(int(r["decision"]) == 65536 for r in series)
        times = np.array([float(r["trainer_elapsed_s"]) for r in series])
        assert np.all(np.diff(times) > 0) and times[-1] == run["all_seconds"]
        np.testing.assert_allclose(
            np.diff(times), [float(r["wall_s"]) for r in series[1:]], atol=1.1e-6, rtol=0)
        for col, key in (("steps", "optimizer_steps"), ("samples", "sample_count"),
                         ("swaps", "candidate_swaps"), ("decision", "decisions_first_to_last")):
            assert sum(int(r[col]) for r in series) == run[key]


def short_trials(data: dict) -> None:
    for run in read("folded-controls.json"):
        first, last = run["window"]
        n, width = last + 1 - first, run["block"]
        rng = np.random.default_rng(run["seed"])
        starts = rng.integers(n, size=(run["draws"], -(-n // width)))
        take = ((starts[..., None] + np.arange(width)) % n).reshape(run["draws"], -1)[:, :n]

        def total(tags, field):
            values = np.array([[float(r[field]) for r in data[tag][first - 1:last]]
                               for tag in tags]).sum(axis=0)
            return np.r_[values.sum(), values[take].sum(axis=1)]

        for pair in run["comparisons"]:
            old = pair["controls"]
            new = [pair["candidate"]]
            for key, field in (("dps", "decision"), ("sps", "samples")):
                rate = total(new, field) / total(new, "wall_s")
                baseline = total(old, field) / total(old, "wall_s")
                delta = (rate / baseline - 1) * 100
                np.testing.assert_allclose(
                    [delta[0], *np.quantile(delta[1:], [.025, .975])],
                    pair[key], atol=.00015, rtol=0)
    print("Short trials and combined controls OK")


def timing(data: dict, record: dict) -> None:
    first, last = record["updates"]
    width = record["block"]
    length = last - first + 1
    starts = np.random.default_rng(12112026).integers(length, size=(10000, -(-length // width)))
    take = ((starts[..., None] + np.arange(width)) % length).reshape(len(starts), -1)[:, :length]

    def totals(tag, col):
        part = data[tag][first - 1:last]
        assert [int(r["update"]) for r in part] == list(range(first, last + 1))
        x = np.array([float(r[col]) for r in part])
        return np.r_[x.sum(), x[take].sum(axis=1)]

    old, new = record["tags"]
    secs = {t: totals(t, "wall_s") for t in (old, new)}
    for field, col in (("decisions", "decision"), ("samples", "samples"), ("optimizer", "steps")):
        rates = {t: totals(t, col) / secs[t] for t in secs}
        gain = 100 * (rates[new] / rates[old] - 1)
        ci = np.quantile(gain[1:], [.025, .975])
        np.testing.assert_allclose([gain[0], *ci], record["speedup"][field], atol=.00015, rtol=0)


def replay(data: dict, clocks: dict, comparison: dict) -> None:
    rates = []
    for t, n, secs in zip(comparison["tags"], comparison["updates"], comparison["elapsed_s"], strict=True):
        end = clocks[t, n]
        assert abs(end - secs) < 1e-5
        vals = [sum(int(r[k]) for r in data[t][:n]) for k in ("decision", "samples", "steps")]
        assert vals[0] == 65536 * n
        rates.append(np.array(vals) / end)
    gain = 100 * (rates[1] / rates[0] - 1)
    keys = ("decisions", "samples", "steps")
    np.testing.assert_allclose(gain, [comparison["speedup"][k] for k in keys], atol=.00015, rtol=0)
    print(comparison["tags"], comparison["updates"], "throughput change (%)", gain.round(2))


def paired(data: np.ndarray, seed: int, n: int, tail: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n, 100):
        indices = rng.integers(len(data), size=(min(100, n - start), len(data)))
        means.extend(data[indices].mean(axis=1))
    return np.quantile(means, [tail, 1 - tail])


def games() -> None:
    detail = defaultdict(list)
    for r in rows("per-deal.csv"):
        detail[r["group"] + "-" + r["arm"]].append(r)
    result = read("strength.json")
    for tag, obs in detail.items():
        ref = result[tag]
        assert [int(r["pair"]) for r in obs] == list(range(ref["n"]))
        gain = np.array([float(r["levels"]) for r in obs])
        np.testing.assert_allclose(gain.mean(), ref["gain"])
        np.testing.assert_allclose(paired(gain, ref["seed"], 2000, (1 - .95) / 2), ref["ci"])
        if obs[0]["wins"]:
            wins = np.array([int(r["wins"]) / 2 for r in obs])
            np.testing.assert_allclose(wins.mean(), ref["win"])
            np.testing.assert_allclose(paired(wins, 260111, 10000, .025), ref["win_ci"])
        withdrawn = tag in ('cs3-1', 'cs4-1')
        assert all(int(row['withdrawn']) == withdrawn for row in obs)
        assert bool(ref.get('withdrawn')) == withdrawn
        print(tag, len(obs), "paired deals", "withdrawn" if withdrawn else "verified")
    for key, comparison in result.items():
        if not key.endswith("-second_minus_first"):
            continue
        group = key.removesuffix("-second_minus_first")
        a, b = group + "-0", group + "-1"
        assert bool(comparison.get('withdrawn')) == bool(result[b].get('withdrawn'))
        assert result[a]["digest"] == result[b]["digest"]
        assert result[a]["baseline_sha256"] == result[b]["baseline_sha256"]
        for measure, field, factor in (("pair_scores", "levels", 1.), ("pair_wins", "wins", .5)):
            diff = np.array([factor * (float(y[field]) - float(x[field]))
                             for x, y in zip(detail[a], detail[b], strict=True)])
            np.testing.assert_allclose([diff.mean(), *paired(diff, 260111, 10000, .025)],
                                       comparison[measure], atol=1e-6, rtol=0)


def health() -> None:
    """Check all eight-worker summaries against exported per-update numbers."""
    index = {(r["run"], int(r["update"])): r for r in rows("health.csv")}
    for trial, item in read("health.json").items():
        control, test = read("matched.json")[trial]["clock"]["tags"]
        for tag in (control, test):
            series = [index[tag, i + 1] for i in range(item[tag]["n"])]
            for key, total in item[tag]["totals"].items():
                if key != "max_share_touched":
                    assert sum(int(float(r[key])) for r in series) == total
        for label in ("same_decisions", "same_time", "second_half"):
            if label not in item:
                continue
            report = item[label]
            (a, b), (c, d) = report["updates"]
            n = b - a + 1
            assert n == d - c + 1
            rng = np.random.default_rng(report["seed"])
            width = report["block"]
            start = rng.integers(n, size=(report["draws"], -(-n // width)))
            draw = ((start[..., None] + np.arange(width)) % n).reshape(len(start), -1)[:, :n]
            for field, series in report["measures"].items():
                x = np.array([float(index[control, i][field]) for i in range(a, b+1)])
                y = np.array([float(index[test, i][field]) for i in range(c, d+1)])
                delta = y - x
                interval = np.quantile(delta[draw].mean(axis=1), [.025, .975])
                np.testing.assert_allclose([x.mean(), y.mean(), delta.mean(), *interval],
                                           series, atol=1e-7, rtol=0)
        print(control, test, "training diagnostics OK")


def filled_bank(name: str = "aged-bt2.json") -> None:
    report = read(name)
    count = len(set(report["archived_updates"]))
    assert count == len(report["archived_updates"]) and 4 <= count <= 16
    if name.startswith("aged-b"):
        assert count == 16
    first, last = report["window"]
    n = last - first + 1
    width = report["block"]
    rng = np.random.default_rng(report["seed"])
    starts = rng.integers(n, size=(10000, -(-n // width)))
    take = ((starts[..., None] + np.arange(width)) % n).reshape(len(starts), -1)[:, :n]
    rate = {}
    for tag in report["tags"]:
        all_rows = report["raw"][tag]
        part = [row for row in all_rows if first <= row["update"] <= last]
        assert [row["update"] for row in part] == list(range(first, last + 1))
        np.testing.assert_allclose(np.cumsum([r["wall_s"] for r in all_rows]),
                                   [r["elapsed_s"] for r in all_rows], atol=.00002, rtol=0)

        def total(column):
            data = np.array([r[column] for r in part])
            return np.r_[data.sum(), data[take].sum(axis=1)]

        seconds = total("wall_s")
        rate[tag] = dict(decisions=65536 * n / seconds, samples=total("samples") / seconds,
                         steps=total("steps") / seconds)
    x, y = report["tags"]
    for field, value in report["stats"][y]["throughput_gain"].items():
        changes = 100 * (rate[y][field] / rate[x][field] - 1)
        np.testing.assert_allclose([changes[0], *np.quantile(changes[1:], [.025, .975])],
                                   value, atol=.00003, rtol=0)
    withdrawn = bool({x, y} & {'ct10', 'ct11'})
    assert bool(report.get('withdrawn')) == withdrawn
    print(count, "archived opponents", x, y, "withdrawn" if withdrawn else "verified")


def main() -> None:
    data = defaultdict(list)
    for r in rows("updates.csv"):
        data[r["arm"]].append(r)
    totals_from_logs(data)
    short_trials(data)
    clocks = {(r["tag"], int(r["update"])): float(r["wall"]) for r in rows("cumulative.csv")}
    for pair in read("matched.json").values():
        for period in pair["periods"]:
            timing(data, period)
        for key in ("same_decisions", "matched_wall"):
            if key in pair["clock"]:
                replay(data, clocks, pair["clock"][key])
    games()
    health()
    from windows import verify
    for path in sorted(ROOT.glob('window-*.csv')):
        verify(path)
    if (ROOT / "fixed-inputs.csv").exists():
        from aux_check import results
        assert results() == read("fixed-inputs.json")
        print("Common-input auxiliary tasks verified")
    if (ROOT / "blackwell.json").is_file():
        from sm120_check import verify as check_rtx
        check_rtx(read("blackwell.json"))
    if (ROOT / "recovery.json").is_file():
        from recovery import main as verify_recovery
        verify_recovery()
    assert (ROOT / "aged-bt2.json").exists()
    for path in sorted(ROOT.glob("aged-?t*.json")):
        filled_bank(path.name)


if __name__ == "__main__":
    main()
