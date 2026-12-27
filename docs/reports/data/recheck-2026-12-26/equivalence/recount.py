"""061. Run python -B THIS_FILE > recount.json, optionally adding
--root .work/architecture1218/outputs --export steps.json.gz to regenerate
the per-update counts from private full logs. No model files are loaded.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
REVISION = "0cb9860775bd01d5a60f7800fad4233920acc7e6"
PPO = "cf96a20fb31aea7d36f1f1397cbafd837e5fbbf7443cdf5362cd3cc518fd72b6"
GROUPS = dict(screen=68, next=42, bigger=4, other=2, newwide=2)
AUDITED = ("next", "bigger", "other")


def logs(root: Path):
    for path in sorted((root / "newest/screen").glob("*/metrics.jsonl")):
        yield f"screen/{path.parent.name}", path.read_bytes(), (path.parent / "spec0.json").read_bytes()
    for path in sorted(root.glob("plus*.tar")):
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if member.name.endswith("/metrics.jsonl"):
                    key = member.name.removesuffix("/metrics.jsonl")
                    yield key, archive.extractfile(member).read(), archive.extractfile(key+"/spec0.json").read()


def extract(root: Path, timings: dict) -> dict:
    # At 0cb9860 train/history_ppo.py:1350-53 increments steps only after
    # both optimizer.step() calls, then reports steps as minibatches at 1369.
    runs = {}
    fields = ("update", "decisions", "rounds", "matches", "update_samples",
              "actor_grad_norm", "entropy", "policy_loss", "value_loss", "approx_kl")
    for key, data, spec in logs(root):
        assert key not in runs and key in timings, key
        spec = json.loads(spec)
        source = spec["identity"]["source"]
        assert source["revision"] == REVISION and source["files"]["train/history_ppo.py"] == PPO
        assert spec["uid"] == key.split("/")[1]
        counts = []
        for i, (line, timing) in enumerate(zip(data.splitlines(), timings[key].splitlines(), strict=True), 1):
            metric, expected = json.loads(line), json.loads(timing)
            assert metric["update"] == i and all(metric[f] == expected[f] for f in fields), (key, i)
            counts.append(metric["minibatches"])
        runs[key] = dict(metrics_sha256=hashlib.sha256(data).hexdigest(),
                         timing_sha256=hashlib.sha256(timings[key]).hexdigest(), minibatches=counts)
    return runs


def steps(runs: dict, timings: dict, ext: zipfile.ZipFile) -> dict:
    assert runs.keys() == timings.keys()
    assert Counter(key.split("/")[0] for key in runs) == GROUPS
    summary = {}
    for group in GROUPS:
        audit = (json.loads(ext.read(f"next_summary/{group}-audit.json"))
                 if group in AUDITED else {})
        if group in AUDITED:
            assert len(audit) == GROUPS[group]
        trials = []
        for key, trial in sorted(runs.items()):
            folder, name = key.split("/")
            if folder != group:
                continue
            counts = trial["minibatches"]
            assert hashlib.sha256(timings[key]).hexdigest() == trial["timing_sha256"]
            assert len(counts) == len(timings[key].splitlines())
            assert all(type(n) is int and n > 0 for n in counts)
            if audit:
                assert audit[name]["optimizer_step"] == len(counts) != sum(counts)
            trials.append(counts)
        totals = list(map(sum, trials))
        summary[group] = dict(runs=len(trials), outer_updates=sum(map(len, trials)),
                              steps_per_optimizer=sum(totals), run_range=[min(totals), max(totals)],
                              per_update=Counter(v for trial in trials for v in trial))
    return summary


def gain(record: dict) -> list[float]:
    def score(leg):
        order = leg[1:5]
        assert sorted(order) == [0, 1, 2, 3]
        first = order[0]
        value = (1 - 2 * (first % 2)) * (4 - order.index((first + 2) % 4))
        assert value == leg[0]
        return value

    values = [(score(a) - score(b)) / 2 for a, b in record["rows"]]
    assert len(values) == record["n"] and math.isclose(stats.mean(values), record["gain"][0])
    return values


def interval(groups: list) -> dict:
    # Equal weight per fixed lineup. Each swapped pair contributes one observation.
    means = [stats.fmean(x) for x in groups]
    mean = stats.fmean(means)
    half = 1.96 * math.sqrt(sum(stats.variance(x) / len(x) for x in groups)) / len(groups)
    return dict(n=sum(map(len, groups)), group_means=means, mean=mean, ci95=[mean-half, mean+half])


def partners(ext: zipfile.ZipFile) -> dict:
    raw = json.loads(gzip.decompress(ext.read("next_summary/evidence.json.gz")))["raw"]
    tied, common, deals = [], [], set()
    rotation = []
    for i in (1, 2, 3):
        x, y = [raw[f"partner-{i}-{arm}-critic"] for arm in ("tied", "single")]
        z = json.loads(ext.read(f"newchecks/common-{i}-partner.json"))
        ref = raw[f"partner-{i%3+1}-tied-critic"]
        assert x["one_sha"] == y["one_sha"] == z["one_sha"] == ref["files"][1]
        assert x["files"][1] == y["files"][1] == z["files"][1]
        assert x["deals"] == y["deals"] and x["seed"] == y["seed"]
        rotation.append(dict(opponent_seed=x["b"][1], partner_seed=ref["b"][1]))
        deals.update((x["deals"], z["deals"]))
        tied.append([a-b for a, b in zip(gain(x), gain(y), strict=True)])
        common.append(gain(z))
    assert len(deals) == 6
    return dict(rotation=rotation, tied_minus_single=interval(tied), common_vs_critic=interval(common),
                training_start_ci=None, reason="All three lineups reuse another group's baseline as partner.")


def confidence_check(ext: zipfile.ZipFile) -> dict:
    """Exploratory MSE contrasts, conditional on the first-half constants and fitted weights."""
    def expectation(logits):
        assert len(logits) == 7
        weights = [math.exp(x - max(logits)) for x in logits]
        return sum((i - 3) * w for i, w in enumerate(weights)) / sum(weights)

    def actual(row):
        first, second = row["returns"]
        return stats.fmean(second) - stats.fmean(first)

    vs_zero, vs_average = [], []
    for i in (1, 2, 3):
        rows = json.loads(gzip.decompress(ext.read(f"newchecks/direct-{i}.json.gz")))["rows"]
        midpoint = len(rows) // 2
        constant = stats.fmean(actual(r) for r in rows[:midpoint] if r["confidence"] >= 0.9)
        for row in rows[midpoint:]:
            if row["confidence"] < 0.9:
                continue
            first, second = row["heads"]["spread"]["logits"][:2]
            y = actual(row)
            loss = (expectation(second) - expectation(first) - y) ** 2
            vs_zero.append(loss - y ** 2)
            vs_average.append(loss - (constant - y) ** 2)
    return dict(prediction_minus_zero=interval([vs_zero]),
                prediction_minus_first_half_high_confidence_mean=interval([vs_average]))


def main() -> None:
    if not __debug__:
        raise RuntimeError("run without -O to enable receipt checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(DATA/"borel2-architecture-2026-12-18/borel2-architecture-extension-2026-12-18.zip") as ext, \
         zipfile.ZipFile(DATA/"borel2-architecture-2026-12-18/borel2-architecture-traces-2026-12-18.zip") as traces:
        timings = {k.removesuffix("/timing.jsonl"): z.read(k) for z in (traces, ext)
                   for k in z.namelist() if k.endswith("/timing.jsonl") and k.split("/")[0] in GROUPS}
        runs = (extract(args.root, timings) if args.root else
                json.loads(gzip.decompress((HERE/"steps.json.gz").read_bytes())))
        summary = steps(runs, timings, ext)
        audited = {k: sum(summary[g][k] for g in AUDITED)
                   for k in ("runs", "outer_updates", "steps_per_optimizer")}
        result = dict(trainer_revision=REVISION, next_audit_subset=audited,
                      history_ppo_sha256=PPO, groups=summary, adam_per_parameter_steps_verified=False,
                      outer_updates=sum(s["outer_updates"] for s in summary.values()),
                      steps_per_optimizer=sum(s["steps_per_optimizer"] for s in summary.values()),
                      fixed_weights_paired_deals=partners(ext),
                      confidence_at_least_090_held_out_mse=confidence_check(ext))
        if args.export and args.root:
            data = json.dumps(runs, sort_keys=True, separators=(",", ":")).encode()
            args.export.write_bytes(gzip.compress(data, mtime=0))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
