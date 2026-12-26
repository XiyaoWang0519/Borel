"""Run with 8e78510 and original private input archives. See README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from bench.filtered_identity_oracle import STAGES
from bench.history_identification import LENGTHS
from bench.history_identification_probes import ARMS, EVAL_LENGTHS, RATES, SEEDS
from bench.history_identification_score import (
    bootstrap_weights, gain_matrix, history_rows, posterior, precision_audit,
)
from bench.history_opportunity_probe import ridge
from pair import RECORD, means, replay_pair

SOURCE = "8e7851088f213dbba0e34e6e927eca4f5bafb32f"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def quant(x: np.ndarray, alpha: float = .05) -> list:
    return np.quantile(x, [alpha / 2, 1 - alpha / 2]).tolist()


def bootstrap() -> np.ndarray:
    rng = np.random.default_rng(20261115731)
    # Match the original order: the three single-stage summaries ran first.
    for _ in range(2):
        boot = np.concatenate([rng.choice(np.arange(k, 192, 3), (5000, 64))
                               for k in range(3)], axis=1)
    return boot


def interval(x: np.ndarray, boot: np.ndarray, denominator: np.ndarray | None = None) -> dict:
    point, draws = x.mean(), x[boot].mean(1)
    if denominator is not None:
        point /= denominator.mean()
        draws /= denominator[boot].mean(1)
    return dict(mean=point, ci95=quant(draws))


def replay(questions: Path, program: Path) -> tuple[np.ndarray, dict]:
    protocol = read(questions / "protocol.json")
    for source, expected in protocol["sources"].items():
        path = Path("bench") / Path(source).name if Path(source).is_absolute() else Path(source)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    packet = bytearray()
    supports, counts, stages = [], [], []
    for i in range(192):
        root = questions / f"root-{i:03d}"
        result = read(root / "result.json")
        assert result["meta"]["index"] == i and result["meta"]["stage"] == STAGES[i % 3]
        stages.append(result["meta"]["stage"])
        counts.append(result["legal_candidates"][1:])
        with np.load(root / "probabilities.npz") as z:
            seeds = z["hidden_seeds"]
            assert len(np.unique(seeds)) == 256
            packet.extend((root / "state.bin").read_bytes())
            packet.extend(seeds.astype("<u8").tobytes())
            supports.append((z["type_prob"][:, 1:].any(0) * (1 << np.arange(11))).sum(1))
    raw = subprocess.check_output([program.resolve()], input=packet)
    data = np.frombuffer(raw, dtype=RECORD).reshape(192, 256)
    np.testing.assert_array_equal(data["count"], counts)
    np.testing.assert_array_equal(data["support"], supports)
    bad = data["retries"] > 0
    assert np.all(data["new_count"] > 0) and np.array_equal(data["old"][~bad], data["new"][~bad])
    w = data["weight"].reshape(192, 2, 128)
    assert np.all((w >= 0) & (w <= 1)) and np.all(w.sum(2) > 0)
    ess = w.sum(2) ** 2 / (w * w).sum(2)
    summary = dict(roots=len(stages), original_draws=data.size, invalid=int(bad.sum()),
                   invalid_by_stage=[int(bad[k::3].sum()) for k in range(3)],
                   affected_roots=int(bad.any(1).sum()), attempts_for_replacements=int(data["retries"].sum()),
                   max_retries=int(data["retries"].max()), final_draws=data.size,
                   forced_old=int((data["count"] == 1).sum()), forced_new=int((data["new_count"] == 1).sum()),
                   expected_legal_given_target_hands=w.sum(),
                   nonzero_weights=int((w > 0).sum()), min_nonzero_in_half=int((w > 0).sum(2).min()),
                   effective_sizes_min_p05_median_max=np.quantile(ess, [0, .05, .5, 1]).tolist(),
                   root_048_original_legal_per_half=(~bad[48]).reshape(2, 128).sum(1).tolist(),
                   root_048_nonzero_per_half=(w[48] > 0).sum(1).tolist(),
                   root_048_effective_sizes=ess[48].tolist(),
                   states_and_seeds_sha256=hashlib.sha256(packet).hexdigest(),
                   accepted_states_sha256=hashlib.sha256(data["new"].tobytes()).hexdigest())
    return data, summary


def kernels(questions: Path, history: Path, data: np.ndarray, prior: np.ndarray) -> dict:
    sources = {"old": [], "weighted": [], "old_full": []}
    for i, draws in enumerate(data):
        with np.load(questions / f"root-{i:03d}" / "probabilities.npz") as z:
            np.testing.assert_array_equal(prior, z["weights"])
            p = z["type_prob"][:, 1:].transpose(1, 0, 2)
            full = z["full_blocks"]
        assert (p >= 0).all() and (full >= 0).all()
        np.testing.assert_allclose(p.sum(2), 1., atol=1e-12, rtol=0)
        np.testing.assert_allclose(full.sum(2), 1., atol=1e-12, rtol=0)
        sources["old"].append(means(p, np.ones(256)))
        sources["weighted"].append(means(p, draws["weight"]))
        sources["old_full"].append((full[:4].mean(0), full[4:].mean(0)))
    result = {}
    for name, rows in sources.items():
        # Different questions have different public action vocabularies.
        result[name] = (np.stack([(a @ b.T + b @ a.T) / 2 for a, b in rows]),
                        np.stack([(a @ a.T + b @ b.T) / 2 for a, b in rows]))
    with np.load(history / "question-kernels.npz") as z:
        for name, label in (("old", "action_type"), ("old_full", "full_action")):
            for j, kind in enumerate(("cross", "square")):
                np.testing.assert_allclose(result[name][j], z[f"{label}_{kind}"], atol=1e-12, rtol=0)
    return result


def oracle(source: dict, prior: np.ndarray, boot: np.ndarray) -> dict:
    stats, arrays = {}, {}
    for name, (cross, square) in source.items():
        base = (prior @ cross) @ prior
        blind = 1 + (prior @ square) @ prior - 2 * base
        known = 1 + np.diagonal(square - 2 * cross, axis1=1, axis2=2) @ prior
        arrays[name] = dict(cross_gain=np.diagonal(cross, axis1=1, axis2=2) @ prior - base,
                            heldout_blind_brier=blind, heldout_identity_brier=known,
                            heldout_gain=blind - known)
        stats[name] = {k: interval(v, boot) for k, v in arrays[name].items()}
        stats[name]["relative_heldout_gain"] = interval(blind - known, boot, blind)
    stats["weighted_minus_old"] = {k: interval(arrays["weighted"][k] - arrays["old"][k], boot)
                                   for k in ("cross_gain", "heldout_gain")}
    return stats


def opportunity(history: Path, prior: np.ndarray) -> dict:
    # Repeat the original ridge fits on archived features. Replicates 24..31
    # belong only to the main test, and never enter these supplemental fits.
    rows = [(z, r) for z in range(20) for r in [*range(24), *range(32, 40)]]
    y = np.array([z for z, _ in rows])
    split = np.array([0 if r < 20 else 1 if r < 24 else 2 for _, r in rows])
    features = []
    for z, r in rows:
        with np.load(history / "histories" / f"z{z:02d}-r{r:03d}" / "opportunity.npz") as data:
            features.append(dict(data))
    predictions = {}
    for length in EVAL_LENGTHS:
        matrices = {name: [] for name in ("choice_only", "opportunity", "fisher", "combined")}
        for d in features:
            count = d["count"][:length].sum(0)
            n = count.sum()
            common = np.r_[count / max(n, 1), np.log1p(n), d["resolved"][:length].mean()]
            choice = d["choice"][:length].sum(0) / max(n, 1)
            residual = (d["residual"][:length].sum(0) / np.sqrt(count[:, None] + 1)).ravel()
            fisher = d["fisher"][:length].sum(0) / np.sqrt(n + 1)
            matrices["choice_only"].append(np.r_[common, choice])
            matrices["opportunity"].append(np.r_[common, choice, residual])
            matrices["fisher"].append(np.r_[common, fisher])
            matrices["combined"].append(np.r_[common, choice, residual, fisher])
        for name, x in matrices.items():
            predictions[name, length] = ridge(np.asarray(x), y, split, prior)[0]
    return predictions


def histories(history: Path, prior: np.ndarray, source: dict) -> dict:
    records, logs, exact, _, _ = history_rows(history)
    test = records[:, 1] >= 24
    labels = records[test, 0]
    np.testing.assert_array_equal(labels, np.repeat(np.arange(20), 8))
    hboot, qboot = bootstrap_weights(labels, prior)
    weights = prior[labels] / 8
    known = {k: gain_matrix(np.eye(20)[labels], labels, prior, cross)
             for k, (cross, _) in source.items()}

    def draw(values):
        return ((hboot @ values) * qboot).sum(1)

    def score(p, name, family=False):
        cross, square = source[name]
        gain = gain_matrix(p, labels, prior, cross)
        num = weights @ gain.mean(1)
        den = weights @ known[name].mean(1)
        draws = draw(gain)
        frac = draws / draw(known[name])
        stats = dict(gain=num, ci95=quant(draws), recovered_fraction=num / den,
                     fraction_ci95=quant(frac), heldout_forecast_gain=weights @ gain_matrix(
                         p, labels, prior, cross, square).mean(1))
        if family:
            stats["ci_familywise_12"] = quant(draws, .05 / 12)
        return stats, draws, frac

    saved = read(history / "summary.json")["curves"]
    supplemental = read(history / "opportunity-summary.json")["curves"]
    predictions = {(name, length): posterior(data[test, i], prior)
                   for name, data in (("likelihood", logs), ("resolved_rounds", exact))
                   for i, length in enumerate(LENGTHS) if length}
    # Feature creation sorted the 640 main histories by (identity, replicate).
    choices = read(history / "probe-choices.json")
    idx = [int(z * 32 + r) for z, r in records[test]]
    for arm in ARMS:
        files = [Path(choices[f"{arm}-{seed}"]["folder"]).name for seed in SEEDS]
        for seed, expected in zip(SEEDS, files):
            grid = [history / "probes" / f"{arm}-{seed}-{rate}" for rate in RATES]
            chosen = min(grid, key=lambda path: read(path / "selected.json")["validation_ce"])
            assert chosen.name == expected
        ensemble = np.mean([np.load(history / "probes" / f / "predictions.npy")[:, idx]
                            for f in files], axis=0)
        for length, p in zip(EVAL_LENGTHS, ensemble):
            predictions[arm, length] = p
    predictions.update(opportunity(history, prior))
    result = dict(weighted={}, primary={}, opportunity_vs_choice={})
    for (arm, length), p in predictions.items():
        family = arm in supplemental
        old, old_draws, old_fraction = score(p, "old", family)
        reference = (supplemental if family else saved)[arm][str(length)]["action_type"]
        for key, val in old.items():
            np.testing.assert_allclose(val, reference[key], atol=1e-9, rtol=1e-7)
        new, draws, fraction = score(p, "weighted", family)
        result["weighted"].setdefault(arm, {})[str(length)] = new
        if arm == "likelihood" and length == 3:
            result["primary"] = dict(old=old, weighted=new, old_full_action=score(p, "old_full")[0],
                weighted_minus_old=dict(gain=new["gain"] - old["gain"], ci95=quant(draws - old_draws),
                    recovered_fraction=new["recovered_fraction"] - old["recovered_fraction"],
                    fraction_ci95=quant(fraction - old_fraction)))
        if family and arm == "combined":
            base, base_draws, _ = score(predictions["choice_only", length], "weighted")
            result["opportunity_vs_choice"][str(length)] = dict(gain=new["gain"] - base["gain"],
                ci_familywise_12=quant(draws - base_draws, .05 / 12))
    result["higher_precision"] = precision_audit(history, prior, {"action_type_cross": source["weighted"][0]})
    return result


def pair_summary(info: dict, rows: list, boot: np.ndarray) -> dict:
    for label in ("action_type", "full_action"):
        info[label] = {}
        for kind in ("cross_gain", "heldout_gain", "conditional_gain"):
            values = {k: np.array([r[label][k][kind] for r in rows])
                      for k in rows[0][label] if kind in rows[0][label][k]}
            values["new_minus_old"] = values["rejected_and_replaced"] - values["old"]
            if "weighted" in values:
                values["weighted_minus_new"] = values["weighted"] - values["rejected_and_replaced"]
            info[label][kind] = {k: interval(v, boot) for k, v in values.items()}
    return info


def archived(work: Path, program: Path) -> tuple[dict, np.ndarray]:
    torch.set_num_threads(1)
    questions = work / "filtered-identity-oracle-2026-11-15"
    history = work / "history-identification-2026-11-15"
    prior = np.array(read(questions / "protocol.json")["identity"]["weights"])
    assert np.array_equal(prior, read(history / "protocol.json")["identity"]["weights"])
    data, summary = replay(questions, program)
    boot = bootstrap()
    source = kernels(questions, history, data, prior)
    result = dict(source=SOURCE, numpy=np.__version__, torch=torch.__version__, replay=summary,
                  archived_twenty=oracle(source, prior, boot), history=histories(history, prior, source))
    return result, data


def run(work: Path, program: Path, output: Path) -> None:
    result, data = archived(work, program)
    questions = work / "filtered-identity-oracle-2026-11-15"
    result["separate_pair"] = pair_summary(*replay_pair(work, questions, data), bootstrap())
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work, args.program, args.output)
