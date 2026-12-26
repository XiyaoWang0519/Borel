"""Recheck 064 after extract.py. No fitting uses the archived or fresh test groups.

PYTHONPATH=python:oracle:. python readouts.py --root .work --cache CACHE --ages 68722 36456
"""
import argparse
import gzip
import json
from pathlib import Path

import gd
import numpy as np
import torch

from extract import MODELS, OLD_SHA, forward, load
from eval.rerun import SeatRerunner

SEATS = ("next_opponent", "partner", "previous_opponent")


def flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).astype(float)


def ci(x: np.ndarray, mask: np.ndarray, matches: np.ndarray) -> list:
    """Original match-cluster sandwich interval for a decision-weighted mean."""
    y = np.asarray(x[mask], dtype=float).ravel()
    _, ids = np.unique(matches[mask], return_inverse=True)
    k = ids.max() + 1
    se = np.linalg.norm(np.bincount(ids, weights=y-y.mean())) / len(y) * np.sqrt(k / (k-1))
    return np.round([y.mean(), y.mean()-1.96*se, y.mean()+1.96*se], 8).tolist()


def average(loss: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return (loss * valid).sum(1) / valid.sum(1).clip(1)


def truth(z: dict, pts: list, keep: np.ndarray) -> dict:
    """Recreate labels and uniform visible-information controls at the original RNG offsets."""
    eng = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    eng.auto_pass = False
    out = []
    sample = set(keep)
    for i, (p, pick) in enumerate(pts):
        if i >= 7271 and i not in sample:
            continue
        st = p.match_state()
        acts = eng.legal_actions(st)
        assert [a.as_tuple() for a in acts] == p.candidates
        enc = np.stack([eng.encode_action(acts[j], st, p.seat) for j in pick])
        assert enc[0, gd.ACT_TYPE:gd.ACT_KEY].argmax() == z["tag"][i]
        seats = [(p.seat + j) % 4 for j in (1, 2, 3)]

        def counts(state):
            return [np.bincount(state.hand(s), minlength=54) for s in seats]

        def labels(row, hands):
            if row[gd.ACT_TYPE]:
                return np.zeros((len(hands), 3))
            y = gd.can_beat_labels(np.repeat(row[None], len(hands), 0), hands,
                                   np.full(len(hands), st.level, np.int32))
            return np.stack([y[:, 0] > 0, y[:, 0] == 2, y[:, 1]], 1)

        hidden = np.array(counts(st), np.uint8)
        assert np.array_equal(hidden.sum(1), z["hand"][i, 1:])
        expected = np.array(z["beat"][i])
        assert np.array_equal(labels(enc[0], hidden), np.stack(
            [expected[:, 0] > 0, expected[:, 0] == 2, expected[:, 1]], 1))
        prior = rp = None
        if i in sample:
            simulated = np.array([counts(st.determinize_uniform(p.seat, 60000000+i*64+j))
                                  for j in range(64)], np.uint8)
            prior = labels(enc[0], simulated.reshape(-1, 54)).reshape(64, 3, 3).mean(0).T
            v = simulated[:, :, :52].reshape(64, 3, 13, 4).sum(3)
            rp = np.stack([v.mean(0), (v >= 2).mean(0), (v >= 4).mean(0)])
        out.append((i, len(acts), enc[:, gd.ACT_TYPE:gd.ACT_TRIBUTE_FLAGS],
                    p.probs[pick], hidden, [labels(r, hidden) for r in enc[1:]], prior, rp))
    ids, sizes, choices, probs, hidden, pair, prior, rp = zip(*out)
    ids = np.array(ids)
    hidden = np.array(hidden)
    z = {k: v[ids] for k, v in z.items()}
    z.update(n=np.array(sizes), choice=np.array(choices), prob=np.array(probs), hidden=hidden,
             rank=hidden[:, :, :52].reshape(-1, 3, 13, 4).sum(3).astype(float),
             pair=np.array(pair), prior=np.array([v for v in prior if v is not None]),
             rp=np.array([v for v in rp if v is not None]), idx=ids)
    return z


class Sweep:
    """Complete selection pass first. Only the second pass can train on group 3."""

    def __init__(self, groups: np.ndarray, params: dict, refit: bool):
        self.g, self.params, self.refit = groups, params, refit
        self.train = groups < (4 if refit else 3)

    def fit(self, key: str, features: np.ndarray, y: np.ndarray, base: np.ndarray,
            valid: np.ndarray | None = None, mask: np.ndarray | None = None,
            fixed: float | None = None) -> np.ndarray:
        # Regression and clipping match the original. The live-seat mask weights
        # validation/test errors. The original multi-output fit uses all columns.
        train = self.train.copy()
        val = self.g == 3
        if mask is not None:
            train &= mask
            val &= mask
        x = flat(features)
        x = (x - x[train].mean(0)) / x[train].std(0).clip(.03)
        a = x[train]
        err = (y - base)[train]
        gram = a.T @ a
        b = a.T @ err
        eye = np.eye(a.shape[1]) * len(a)

        def predict(lam):
            if lam is None:
                return base
            pred = base + err.mean(0) + x @ np.linalg.solve(gram + lam*eye, b)
            return pred.clip(0, 1) if valid is not None else pred

        if fixed is not None:
            return predict(fixed)
        if not self.refit:
            def loss(lam):
                sq = (y[val] - predict(lam)[val])**2
                return sq.mean() if valid is None else average(sq, valid[val]).mean()
            assert key not in self.params
            self.params[key] = min([None, .01, .1, 1., 10., 100.], key=loss)
        return predict(self.params[key])


def crossfit(a: dict, z: dict, s: Sweep) -> np.ndarray:
    """Only labels within this pass's fitting groups may enter a readout."""
    x, pair = a["x"][:, 0], a["x"][:, 1:]
    b = z["beat"]
    y = flat(np.stack([b[:, :, 0] > 0, b[:, :, 0] == 2, b[:, :, 1]], 2))
    pred = np.zeros((len(x), 2, 9))
    folds = np.where(s.train, s.g, -1)
    for group in np.unique(folds):
        tr = s.train & (folds != group)
        te = folds == group
        center, scale = x[tr].mean(0), x[tr].std(0).clip(.03)
        u = (x[tr] - center) / scale
        avg = y[tr].mean(0)
        w = np.linalg.solve(u.T @ u + len(u)*.1*np.eye(u.shape[1]), u.T @ (y[tr]-avg))
        pred[te] = avg + (pair[te]-center)/scale @ w
    pred = pred.clip(0, 1) * np.repeat(z["hand"][:, 1:] > 0, 3, 1)[:, None, :]
    pred[z["choice"][:, 1:, 0] == 1] = 0
    return pred


def belief_counts(z: dict, a: dict) -> np.ndarray:
    counts = a["belief"].transpose(0, 2, 1).astype(float) * z["hidden"].sum(1)[:, None, :]
    return counts[:, :, :52].reshape(-1, 3, 13, 4).sum(3)


def branch(z: dict, contrast: np.ndarray, a: dict | None = None) -> dict:
    g, gain, h = z["g"], z["diff"].astype(float), z["hand"]
    old = (g >= 4) & (g < 8)
    prob = (z if a is None else a)["prob"][:, 1:]
    # Scores differ by exactly the log odds in real arithmetic. Use the
    # archived double-precision probabilities when full logits were not saved.
    assert np.isfinite(z["margin"]).all()
    margin = z["margin"] if a is None else a["scores"][:, 1]-a["scores"][:, 2]
    board = np.c_[h, z["follow"], np.log(z["n"]), flat(z["choice"][:, 1:])]
    params, out = {}, {}
    for refit in (False, True):
        s = Sweep(g, params, refit)
        bins = np.quantile(margin[s.train], np.linspace(.05, .95, 19))
        feat = np.c_[board, margin, prob, margin[:, None] > bins, np.log1p(abs(margin))]

        def expand(beat, rank):
            return np.c_[flat(beat), flat(rank), flat(beat[:, 1]-beat[:, 0]),
                         flat(beat)*np.tile(np.repeat(h[:, 1:] <= 5, 3, 1), (1, 2))]

        real = expand(z["pair"], z["rank"])
        blocks = {"true_counts_and_ability": real, "true_with_hands": np.c_[real, flat(z["hidden"])]}
        if a is not None:
            blocks["estimates"] = expand(crossfit(a, z, s), belief_counts(z, a))
        for name, y in [("gain", gain.clip(0)), ("loss", (-gain).clip(0)), ("net", gain)]:
            mean = np.full_like(y, y[s.train].mean())
            baseline = s.fit(name + "_board", feat, y, mean)
            act = s.fit(name + "_activation", contrast, y, baseline)
            direct = s.fit(name + "_direct", contrast, y, mean)

            def tally(p):
                return ci((y-act)**2 - (y-p)**2, old, z["match"])

            row = {}
            if refit:
                row["activation_mse"] = ci((act-y)**2, old, z["match"])
                row["activation_vs_board"] = ci((y-baseline)**2 - (y-act)**2, old, z["match"])
                if name == "net":
                    row["direct_switch_net"] = ci(gain * (direct > 0), old, z["match"])
                    row["activation_switch_net"] = ci(gain * (act > 0), old, z["match"])
            for key, x in blocks.items():
                p = s.fit(name + "_" + key, x, y, act)
                if refit:
                    row[key] = tally(p)
                    row[key + "_fixed_1"] = tally(s.fit("", x, y, act, fixed=1.))
            out[name] = row
    return {"params": params, "held": int(old.sum()), "matches": len(set(z["match"][old])), **out}


def recover_margin(z: dict, pts: list, runner: SeatRerunner) -> None:
    # Two archive probabilities underflowed. Re-evaluate their original two
    # candidates with the same frozen actor and check against the saved contrast.
    prob = z["prob"][:, 1:]
    bad = np.flatnonzero((prob.min(1) == 0) & (z["g"] < 8))
    z["margin"] = np.log(prob[:, 0].clip(1e-300)) - np.log(prob[:, 1].clip(1e-300))
    if len(bad):
        b = forward(runner.actors["68722"], runner.engine, [pts[i] for i in bad])
        assert np.abs(b["x"][:, 2]-b["x"][:, 1]-z["pairs"][bad]).mean() < 1e-4
        z["margin"][bad] = b["scores"][:, 1]-b["scores"][:, 2]
        z["prob"][bad] = b["prob"]


def probes(z: dict, a: dict) -> tuple:
    h, g, b, rp, prior = (z[k] for k in ("hand", "g", "beat", "rp", "prior"))
    live = h[:, 1:] > 0
    base = np.c_[h, 1/(h+1), z["follow"], z["choice"][:, 0], np.log(z["n"]),
                 flat(prior), flat(prior)**2]
    aux = np.c_[base, a["lead"], a["resp"], a["prob"][:, 0]]
    x, v = a["x"][:, 0], belief_counts(z, a)
    params, values = {}, {}
    for refit in (False, True):
        s = Sweep(g, params, refit)
        active = live.all(1)
        y = (z["first"] == 2).astype(float)[:, None]
        ctrl = np.c_[h, h**2, 1/(h+1), z["follow"], h == 1]
        mask = np.ones_like(y, bool)
        mean = np.full_like(y, y[active & s.train].mean())
        baseline = s.fit("first", ctrl, y, mean, mask, active)
        for k in ("private", "read", "state"):
            key = "partner_first_" + k
            p = s.fit(key, a[k], y, baseline, mask, active)
            values[key] = (((y-baseline)**2-(y-p)**2).ravel(), active)

        for threshold in (2, 4):
            y = (z["rank"] >= threshold).astype(float)
            valid = np.broadcast_to(live[:, :, None], y.shape)
            use = valid & s.train[:, None, None]
            u, public = rp[:, 0], rp[:, 1 if threshold == 2 else 2]
            features = [np.ones_like(u), u, u**2, public, public**2, public*u,
                        np.broadcast_to(h[:, 1:, None]/27, u.shape)]
            for extra in (False, True):
                if extra:
                    features.extend([v, v**2, v**3, public*v, u*v, (v-u)**2])
                f = np.stack(features, axis=-1)
                d = f[use]
                w = np.linalg.solve(d.T @ d + np.eye(len(features))*.5, d.T @ (y-public)[use])
                ref = flat((public + f @ w).clip(0, 1))
                for k in (["state"] if extra else ["private", "read", "state"]):
                    key = f"rank{threshold}_" + ("extra" if extra else k)
                    p = s.fit(key, a[k], flat(y), ref, flat(valid))
                    values[key] = (average((flat(y)-ref)**2-(flat(y)-p)**2, flat(valid)), g >= 0)

        for key, label, init in (
            ("any", b[:, :, 0] > 0, prior[:, 0]),
            ("ordinary", b[:, :, 0] == 2, prior[:, 1]),
            ("finish", b[:, :, 1], prior[:, 2]),
            ("bomb_only", b[:, :, 0] == 1, prior[:, 0]-prior[:, 1]),
        ):
            y = label.astype(float)
            ref = s.fit(key+"_board", base, y, init, live)
            old = s.fit(key+"_aux", aux, y, init, live)
            plus = s.fit(key+"_extra", x, y, old, live)
            diff = (old-y)**2-(plus-y)**2
            values[key+"_extra"] = (average(diff, live), g >= 0)
            if key == "any":
                controls = (ref, old)
                for j, seat in enumerate(SEATS):
                    values[seat+"_extra"] = (diff[:, j], live[:, j])
            layers = ["x"]
            if key == "any":
                layers += ["public", "private", "read", "state", "hiddenlast"]
                layers += sorted(k for k in a if k.startswith("cand"))
            for layer in layers:
                name = key + "_" + layer
                pred = s.fit(name, x if layer == "x" else a[layer], y, ref, live)
                values[name] = (average((y-ref)**2-(y-pred)**2, live), g >= 0)
                if name == "any_x":
                    valid = live[:, 0] & live[:, 2] & (y[:, 0] != y[:, 2])
                    move = np.sign(pred[:, 0]-pred[:, 2]) - np.sign(ref[:, 0]-ref[:, 2])
                    values["who"] = (.5 * move * np.sign(y[:, 0]-y[:, 2]), valid)
    return params, values, controls


def summarize(z: dict, values: dict) -> dict:
    return {tag: {k: ci(x, valid & test, z["match"]) for k, (x, valid) in values.items()}
            for tag, test in [("archive", (z["g"] >= 4) & (z["g"] < 8)), ("new", z["g"] >= 8)]}


@torch.inference_mode()
def intervene(z: dict, a: dict, controls: tuple, score: torch.nn.Module) -> dict:
    """Candidate removal in native units, same 48 seeded, equal-length controls as 064."""
    g, follow, matches = z["g"], z["follow"], z["match"]
    x = a["x"][:, 0]
    out = {}
    for j, seat in enumerate(SEATS):
        alive = z["hand"][:, j+1] > 0
        tr = (g < 4) & alive
        read = tr & follow
        eligible = alive & follow & (g >= 4)
        center = x[tr].astype(float).mean(0)
        design = x[tr] - center
        gram = design.T @ design
        for suffix, base in zip(("", "_extra"), controls):
            y = (z["beat"][:, j, 0] > 0) - base[:, j]
            r = y[tr] - y[tr].mean()
            rng = np.random.default_rng(517)
            targets = np.column_stack([r] + [rng.permutation(r) for _ in range(48)])
            w = np.linalg.solve(gram + np.eye(len(gram))*np.trace(gram)/len(gram)*.35,
                                design.T @ targets)
            directions = np.linalg.qr(w.T[:, :, None])[0][:, :, 0].astype("f")
            val = (x-x[read].astype(float).mean(0)) @ directions[0]
            err = y-y[read].mean()
            beta = (val[read] @ err[read]) / max(1e-8, val[read] @ val[read])
            benefit = err**2 - (err-beta*val)**2

            t = torch.from_numpy(x[eligible])
            vec = torch.from_numpy(directions)
            size = (t-torch.tensor(center, dtype=torch.float32)) @ vec[0]
            ref = score(t).flatten()
            assert np.allclose(ref.numpy(), a["scores"][eligible, 0], atol=.001)
            change = score(t[:, None]-size[:, None, None]*vec[None]).squeeze(-1)-ref[:, None]
            margin = (a["scores"][:, 0] - a["other"])[eligible, None]
            flip = ((margin + change.numpy() > 0) != (margin > 0)).astype(float)
            result = {}
            for tag, test in [("archive", g < 8), ("new", g >= 8)]:
                take = test[eligible]
                diff = flip[:, 0]-flip[:, 1:].mean(1)
                result[tag] = dict(n=int(take.sum()), target_flips=int(flip[take, 0].sum()),
                                   shuffled_flips_of_48=int(flip[take, 1:].sum()),
                                   diff_pp=ci(100*diff, take, matches[eligible]),
                                   axis_benefit=ci(benefit, test & eligible, matches))
            out[seat + suffix] = result
    return out


def bounds(z: dict, meta: dict) -> dict:
    """Worst-case finite-sample bounds, not confidence intervals."""
    out = {}
    for j, seat in enumerate(SEATS):
        for suffix in ("", "_extra"):
            key = seat + suffix
            for tag, cut in [("archive", (z["g"] >= 4) & (z["g"] < 8)), ("new", z["g"] >= 8)]:
                rec = meta["causal"]["68722"][key+"_flip"][tag]
                n = rec["size"]
                assert n == int((cut & z["follow"]).sum())
                live = int((cut & z["follow"] & (z["hand"][:, j+1] > 0)).sum())
                effect = round(rec["effect"][0]*n)
                placebo = round(rec["placebo"][0]*n*48) / 48
                low = max(0, effect-(n-live)) - min(live, placebo)
                high = min(live, effect) - max(0, placebo-(n-live))
                out.setdefault(key, {})[tag] = dict(n=live, excluded=n-live,
                    feasible_diff_pp=np.round([100*low/live, 100*high/live], 7).tolist())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ages", nargs="+", choices=MODELS, default=["68722", "36456"])
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    meta = json.loads(gzip.decompress(
        (Path(__file__).resolve().parents[2] / "theorem-neurons-2026-12-18.json.gz").read_bytes()))
    held, pts, pairs = load(args.root, meta)
    keep = np.flatnonzero(held["match"] % 1000 % args.stride == 0)
    z = truth(held, pts, keep)
    runner = SeatRerunner.from_checkpoints({"68722": str(args.root / MODELS["68722"])})
    assert runner.identities["68722"]["model_digest"] == meta["identities"]["68722"]["model_digest"]
    z["pairs"] = pairs
    recover_margin(z, pts, runner)
    del runner, pts
    old = {k: v[:len(pairs)] for k, v in z.items() if k not in ("prior", "rp", "pairs")}
    assert np.array_equal(old["idx"], np.arange(len(pairs)))
    out = {
        "source_base": "db24f422e217011faa2e8749f99a0cc5111722b5",
        "inputs_sha256": {"analysis.tgz": OLD_SHA, **meta["evidence_sha256"]},
        "method": "Pass 1 fits all stages on groups 0-2, selects on 3. Pass 2 locks parameters, refits through 3. Null keeps baseline. Estimates cross-fit only within the current pass.",
        "intervals": "Estimate, pointwise normal 95% match-cluster limits, decision-weighted, conditional on fitted models and directions. No correction for multiple comparisons.",
        "units": "Benefits are MSE reductions. Branch compares adding each block to board+activation. fixed_1 forces ridge 1. diff_pp is target minus mean of 48 matched shuffles in percentage points.",
        "full_old": branch(old, pairs),
        "full_old_note": "Final frozen contrast and recorded probabilities. Two underflowed runner-up scores recovered by CPU forward. No full per-candidate activations for estimated counts/ability.",
        "full_flip_bounds": bounds(held, meta),
        "bounds_note": "The original per-point flip files were not archived. These deterministic limits on the old final-model effect use aggregate counts and live-seat denominators, not sampling uncertainty.",
        "sample_rule": f"Within each group keep local match numbers divisible by {args.stride}. Same points for every re-evaluated age. Refit probes and interventions on this subsample only.",
        "sample": {},
    }
    take = np.searchsorted(z["idx"], keep)
    sample = {k: v if k in ("prior", "rp") else v[take] for k, v in z.items() if k != "pairs"}
    assert np.array_equal(sample["idx"], keep)
    out["groups"] = {str(i): {"points": int((sample["g"] == i).sum()),
                              "matches": len(set(sample["match"][sample["g"] == i]))}
                     for i in range(11)}
    results = {}
    for age in args.ages:
        a = dict(np.load(args.cache / f"{age}.npz"))
        runner = SeatRerunner.from_checkpoints({age: str(args.root / MODELS[age])})
        assert runner.identities[age]["model_digest"] == str(a["model_digest"]) == meta["identities"][age]["model_digest"]
        assert np.array_equal(a["keep"], keep)
        source = (sample["g"] == {"68722": 10, "36456": 9, "5828": 8}[age])
        if age == "68722":
            source |= sample["g"] < 8
        params, values, controls = probes(sample, a)
        results[age] = values
        contrast = a["x"][:, 2] - a["x"][:, 1]
        rec = {
            "model_digest": str(a["model_digest"]),
            "checkpoint_sha256": str(a["checkpoint_sha256"]),
            "recorded": int(source.sum()), "changed": int(a["changed"][source].sum()),
            "max_probability_error": float(abs(sample["prob"][source] - a["prob"][source]).max()),
            "readout_params": params, "readouts": summarize(sample, values),
            "intervention": intervene(sample, a, controls, runner.actors[age].candidate_router.score_head),
            "branch": branch(sample, contrast, a),
        }
        if age == "68722":
            ix = keep < 7271
            rec["mean_abs_contrast_error"] = float(abs(contrast[ix] - pairs[keep[ix]]).mean())
        out["sample"][age] = rec
        del runner
    if "36456" in results and "68722" in results:
        out["sample_final_minus_middle"] = summarize(sample, {
            key: (x-results["36456"][key][0], valid)
            for key, (x, valid) in results["68722"].items()
        })
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
