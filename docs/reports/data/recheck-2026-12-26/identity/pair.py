"""Paired CPU validation of rejection and conditional weighting on two archived policies."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import gd
import numpy as np
import torch

from bench.filtered_identity_oracle import (
    StreamBatch, aggregate, cross_metrics, encode_world, identity_gain, predict_worlds, synthetic_pair,
)
from train.history_model import load_history_checkpoint
from train.history_population import snapshot_weights, weights_digest

MODELS = {
    "danlm-u195450-2026-11-12/u195450.pt":
        "7967d4647f97b0dcebe31b31d5026ef52302ddd7072e443a92e7b5b481a1a85c",
    "danlm-main-league-2026-11-04/league-filtered/segments/lr-main/latest.pt":
        "8ccda705c2cb247ea71ca3399e2495dcbb6eae4b840bc46fd5abae1791790701",
}
RECORD = np.dtype([("old", "V344"), ("count", "<i4"), ("support", "<i4"),
                   ("retries", "<i4"), ("new_count", "<i4"), ("weight", "<f8"), ("new", "V344")])


def means(prob: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average the first and last 128 target hands separately for each policy."""
    w = weights.reshape(2, 128)
    w = w / w.sum(1, keepdims=True)
    return np.einsum("jhd,jh->jd", prob.reshape(2, 128, -1), w).reshape(2, *prob.shape[1:])


@torch.inference_mode()
def replay_pair(work: Path, questions: Path, data: np.ndarray) -> tuple[dict, list]:
    players = []
    info = []
    for path, expected in MODELS.items():
        model, _, meta = load_history_checkpoint(work / path, "cpu")
        model.eval().requires_grad_(False)
        model.causal_sdpa = True
        assert weights_digest(snapshot_weights(model)) == expected
        players.append(model)
        with (work / path).open("rb") as f:
            info.append(dict(update=meta["progress"]["updates"], policy_sha256=expected,
                             file_sha256=hashlib.file_digest(f, "sha256").hexdigest()))
    engine = gd.Engine()
    mixture = np.array([.5, .5])
    rows = []
    duplicate = copy.deepcopy(players[0])
    max_clone, max_serial, null = 0., 0., 0.
    for i, draws in enumerate(data):
        folder = questions / f"root-{i:03d}"
        with np.load(folder / "public.npz") as z:
            assert not z["tokens"][:, 150:158].any()
            stream = StreamBatch.from_arrays([(z["tokens"], z["rounds"], z["phases"])], "cpu")
        # Use a single forward for unchanged hands to keep the pairing exact.
        changed = draws["retries"] > 0
        states = [*draws["old"], *draws["new"][changed]]
        worlds = [encode_world(engine, gd.MatchState.deserialize(s.tobytes())) for s in states]
        assert [len(w["keys"]) for w in worlds] == [*draws["count"], *draws["new_count"][changed]]
        prob = [predict_worlds(a, stream, a.encode_batch(stream), worlds) for a in players]
        clone = predict_worlds(duplicate, stream, duplicate.encode_batch(stream), worlds[:32])
        single = predict_worlds(players[0], stream, players[0].encode_batch(stream), worlds[:4], 1)
        max_clone = max(max_clone, *(np.max(np.abs(x - y)) for x, y in zip(prob[0], clone)))
        max_serial = max(max_serial, *(.5 * np.abs(x - y).sum() for x, y in zip(prob[0], single)))
        # One canonical public vocabulary shared by old and new states.
        vocab = {}
        keys = [np.asarray([vocab.setdefault(key, len(vocab)) for key in w["keys"]]) for w in worlds]
        old = np.arange(256)
        corrected = old.copy()
        corrected[changed] = np.arange(256, len(states))
        # Build a sparse linear map from a world to its A/B group mean, avoiding
        # an allocation of [worlds x all unique actions] for every root.
        weights = draws["weight"].reshape(2, 128)
        weights = (weights / weights.sum(1, keepdims=True)).ravel()
        methods = ("old", "rejected_and_replaced", "weighted", "synthetic")
        result = {}
        for name, key, count in (("action_type", [w["kinds"] for w in worlds], 11),
                                 ("full_action", keys, len(vocab))):
            sums = np.zeros((4, 2, 2, count))
            gains = np.zeros(len(worlds))
            for j, ids in enumerate(key):
                columns, inverse = np.unique(ids, return_inverse=True)
                p = aggregate(np.stack([x[j] for x in prob]), inverse, len(columns))
                np.testing.assert_allclose(p.sum(1), 1., rtol=0, atol=1e-12)
                gains[j] = identity_gain(p, mixture)
                if j < 256:
                    sums[0, j // 128][:, columns] += p / 128
                    sums[2, j // 128][:, columns] += p * weights[j]
                if j >= 256 or not changed[j]:
                    slot = j if j < 256 else np.flatnonzero(changed)[j - 256]
                    sums[1, slot // 128][:, columns] += p / 128
                    synth = synthetic_pair(prob[0][j], worlds[j]["card_count"])
                    sums[3, slot // 128][:, columns] += aggregate(synth, inverse, len(columns)) / 128
            np.testing.assert_allclose(sums.sum(3), 1., rtol=0, atol=1e-12)
            result[name] = {m: cross_metrics(a, b, mixture) for m, (a, b) in zip(methods, sums)}
            for m, ids in (("old", old), ("rejected_and_replaced", corrected)):
                result[name][m]["conditional_gain"] = gains[ids].mean()
            a, b = (np.repeat(x[:1], 2, axis=0) for x in sums[1])
            null = max(null, abs(cross_metrics(a, b, mixture)["cross_gain"]))
        rows.append(result)
    assert [weights_digest(snapshot_weights(a)) for a in players] == list(MODELS.values())
    assert all(p.grad is None and not p.requires_grad for a in players for p in a.parameters())
    assert max_clone <= 1e-6 and max_serial < 1e-4 and null < 1e-14
    return dict(models=info, weights=mixture.tolist(), decisions=2 * (data.size + int(
        np.count_nonzero(data["retries"]))), clone_max_abs=max_clone, serial_max_tv=max_serial,
                duplicate_identity_gain_max=null), rows
