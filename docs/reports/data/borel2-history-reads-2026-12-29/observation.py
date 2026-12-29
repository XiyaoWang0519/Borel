"""Exploratory decomposition of the non-sequential observation at u16824."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from recheck import ARCHIVE, intervals, value_table

BLOCKS = {1: (108, 216), 2: (216, 648), 4: (968, 1430)}
SITES = {1: "unseen", 2: "played", 4: "last", 8: "sequence"}
OVERLAP = {0: 0, 7: 1, 8: 30, 15: 31}


def run(args) -> None:
    import torch
    from eval.policies import load_policy
    from probe import POLICIES
    from questions import questions
    from infra.history_artifacts import source_identity

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy = load_policy(str(args.actor))
    assert policy.policy_id == POLICIES["u16824"] and not policy.sample
    assert policy.actor.config.private_obs_mode == "full"
    items, _ = questions(args.archive)
    scores = []
    sites = []
    with torch.no_grad():
        for begin in range(0, len(items), 24):
            streams, seats, obs, cand = zip(*items[begin:begin + 24])
            off = np.cumsum([0] + list(map(len, cand)))
            cand = np.concatenate(cand)
            obs = np.stack(obs)
            ix = np.arange(len(obs))
            flip = ix ^ 1
            changed = np.zeros_like(obs, dtype=bool)
            counts = []
            for lo, hi in BLOCKS.values():
                changed[:, lo:hi] = obs[:, lo:hi] != obs[flip, lo:hi]
                counts.append(np.count_nonzero(changed[:, lo:hi], axis=1))
            assert np.array_equal(changed, obs != obs[flip])
            sites.extend(np.stack(counts, axis=1).tolist())
            scores_here = []
            for mask in range(16):
                public = [streams[i] for i in (flip if mask & 8 else ix)]
                current = obs.copy()
                for bit, (lo, hi) in BLOCKS.items():
                    if mask & bit:
                        current[:, lo:hi] = obs[flip, lo:hi]
                inputs = policy.batch_inputs(public, ix, np.asarray(seats), current, cand, off,
                                             round_index=np.zeros(len(ix), dtype=np.int64))
                logits, _ = policy.actor.score_candidates(inputs)
                assert torch.isfinite(logits).all()
                scores_here.append(logits.numpy())
            scores.extend(np.split(np.stack(scores_here), off[1:-1], axis=1))
            if begin % 120 == 0:
                print("scored", len(scores), flush=True)
    picks = np.stack([x.argmax(1) for x in scores])
    assert np.array_equal(picks[::2], picks[1::2, ::-1])
    logits = np.concatenate(scores, axis=1)
    np.savez_compressed(args.out.with_suffix(".npz"), logits=logits)
    with np.load(args.actor_logits) as first:
        for mask, other in OVERLAP.items():
            np.testing.assert_array_equal(logits[mask], first["logits"][other])
    result = dict(changed=sites, choices=picks.tolist(), policy=policy.policy_id,
                  source=source_identity()["source_sha256"], archive=ARCHIVE,
                  logit_sha256=hashlib.sha256(logits.tobytes()).hexdigest())
    args.out.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


def analyze(archive: dict, original: dict, extra: dict) -> dict:
    assert extra["archive"] == ARCHIVE and original["metadata"]["policy"] == extra["policy"]
    assert original["metadata"]["source"] == extra["source"]
    picks = np.asarray(extra["choices"])
    assert picks.shape == (710, 16) and np.issubdtype(picks.dtype, np.integer)
    assert np.array_equal(picks[::2], picks[1::2, ::-1])
    for mask, other in OVERLAP.items():
        assert np.array_equal(picks[:, mask], np.array(original["choices"])[:, other])
    scores = value_table(archive)
    assert (picks >= 0).all()
    gains = np.take_along_axis(scores, picks, axis=1).reshape(355, 2, 16).mean(1)
    assert np.isfinite(gains).all()
    data = {}
    for bit, name in SITES.items():
        data["gain_" + name] = gains[:, 0] - gains[:, bit]
        data["switch_" + name] = (picks[:, 0] != picks[:, bit]).reshape(-1, 2).mean(1)
        data["shapley_" + name] = sum(
            (gains[:, s] - gains[:, s | bit]) / (4 * math.comb(3, s.bit_count()))
            for s in range(16) if not s & bit)
    assert np.allclose(sum(data["shapley_" + k] for k in SITES.values()), gains[:, 0] - gains[:, 15])
    changed = np.asarray(extra["changed"]).reshape(-1, 2, 3)
    assert np.array_equal(changed[:, 0], changed[:, 1])
    return dict(pairs_with_different_fields=(changed[:, 0] > 0).sum(0).tolist(), estimates=intervals(data))


def main() -> None:
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("original", type=Path, help="u16824.json.gz or combined probe results")
    p.add_argument("out", type=Path)
    p.add_argument("--actor", type=Path, help="rescore using these weights")
    p.add_argument("--actor-logits", type=Path, help="u16824.npz from probe.py")
    args = p.parse_args()
    if args.actor:
        if not args.actor_logits:
            p.error("--actor needs --actor-logits")
        run(args)
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE
    archive, first, extra = [json.loads(gzip.decompress(f.read_bytes()))
                             for f in (args.archive, args.original, args.out)]
    result = analyze(archive, first.get("u16824", first), extra)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
