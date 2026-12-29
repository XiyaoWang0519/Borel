"""Diagnostic only. Swap the origin of public clues at each of five read sites."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from questions import ARCHIVE, questions

POLICIES = {
    "u16824": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "u16120": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "avg2": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
    "u10912": "3e0bb0c72f76e51667b6eae831537dc2a6424237c341d4e491024e7bc96350af",
    "u3844": "8a76f01a97d46369e2371abf839194936683e5ba6bd9135c7b231fb226975ceb",
}


def score_with_reviews(actor, inputs, state, context, origins, mask: int) -> torch.Tensor:
    exchange = actor.grid.exchange
    visits = []

    def review(index, board, slots, original):
        visits.append(index)
        assert original is context
        if index in (1, 3):
            bit = 8 if index == 1 else 16
            keys, values = origins[bool(mask & bit)]
            original = replace(original, keys=keys, values=values)
        return exchange(index, board, slots, original)

    with patch.object(actor.grid, "exchange", review):
        scores = actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                        obs=inputs.obs, rank_tokens=context)
    assert visits == [0, 1, 2, 3]
    return scores


def decision(actor, inputs, flip):
    captured = []
    hook = actor.grid.register_forward_pre_hook(lambda module, args: captured.append(args))
    try:
        ranks = actor.rank_out()
        state = actor.decision_states(None, inputs, rank_out=ranks)
    finally:
        hook.remove()
    context = actor.rank_tokens(ranks)
    assert len(captured) == 1 and len(captured[0]) == 7
    assert context.match.sort().values.tolist() == list(range(len(flip)))
    permutation = torch.empty_like(context.match)
    permutation[context.match] = context.match[flip]
    assert torch.equal(context.positions[permutation], context.positions)
    assert torch.equal(context.prefix[flip], context.prefix)
    assert torch.equal(context.seat[flip], context.seat)
    return state, context, captured[0], permutation


@torch.no_grad()
def probe(policy, items: list) -> tuple[list, float]:
    streams, seats, obs, candidates = zip(*items)
    n = len(streams)
    indexes = np.arange(n)
    flip = indexes ^ 1
    obs = np.stack(obs)
    cand = np.concatenate(candidates)
    off = np.cumsum([0] + list(map(len, candidates)))
    assert np.array_equal(np.diff(off), np.diff(off)[flip])
    actor = policy.actor
    assert actor.grid.review_rounds == {1, 3}
    scores = torch.empty((32, len(cand))).fill_(float("nan"))
    for start in range(4):
        key = bool(start & 2)
        x = policy.batch_inputs([streams[j] for j in (flip if key else indexes)], indexes,
                                np.asarray(seats), obs[flip] if start & 1 else obs, cand,
                                off, round_index=np.zeros(n, dtype=np.int64))
        reference, base, args, perm = decision(actor, x, flip)
        origins = {key: (base.keys, base.values),
                   not key: (base.keys[perm], base.values[perm])}
        for init in (0, 4):
            state, context = actor.grid(*args, cached_kv=origins[bool(init)])
            if bool(init) == key:
                assert torch.equal(state, reference) and torch.equal(base.slots, context.slots)
            for read in (0, 8, 16, 24):
                mask = start | init | read
                scores[mask] = score_with_reviews(actor, x, state, context, origins, mask)
        if start == 0:
            normal, _ = actor.score_candidates(x)
            assert torch.equal(normal, scores[0])
            ordinary = policy.act(x)
    assert torch.isfinite(scores).all()
    rows = [scores[:, lo:hi].numpy() for lo, hi in zip(off, off[1:])]
    assert np.array_equal([v[0].argmax() for v in rows], ordinary)
    max_diff = 0.
    for j in range(0, n, 2):
        a, b = rows[j], rows[j + 1][::-1]
        max_diff = max(max_diff, float(np.abs(a - b).max()))
        assert np.array_equal(a.argmax(1), b.argmax(1))
    assert max_diff < 1.e-3
    return rows, max_diff


def evaluate(tag: str, path: Path, items: list, archive: dict, directory: Path, batch: int) -> None:
    started = time.perf_counter()
    policy = load_policy(str(path))
    assert not policy.sample and policy.policy_id == POLICIES[tag]
    assert not policy.actor.training and policy.device.type == "cpu"
    assert all(p.dtype == torch.float32 for p in policy.actor.parameters() if p.is_floating_point())
    rows = []
    complement_error = 0.
    for offset in range(0, len(items), 2 * batch):
        part, diff = probe(policy, items[offset:offset + 2 * batch])
        complement_error = max(complement_error, diff)
        rows.extend(part)
        if offset % (16 * batch) == 0:
            print(tag, "questions", len(rows), "s", round(time.perf_counter() - started, 2))
    choices = np.stack([x.argmax(axis=1) for x in rows])
    past = "B" + tag[1:]
    archive_mismatches = None
    if past in archive["choices"]:
        assert archive["report"]["metadata"][past]["policy"] == policy.policy_id
        old = np.asarray(archive["choices"][past])[:, :, -1].reshape(-1)
        archive_mismatches = np.flatnonzero(old != choices[:, 0]).tolist()
    # Re-evaluate close margins and a systematic subset as single independent pairs.
    gaps = np.stack([np.diff(np.sort(-x, axis=1)[:, :2], axis=1)[:, 0] for x in rows])
    selected = sorted(set(range(0, len(rows) // 2, 37)) |
                      set(np.flatnonzero(gaps.min(axis=1) < 1.e-3) // 2))
    max_rebatch = 0.
    differences = []
    for i in selected:
        check, _ = probe(policy, items[2*i:2*i+2])
        for j, x in enumerate(check):
            idx = 2 * i + j
            max_rebatch = max(max_rebatch, float(np.abs(rows[idx] - x).max()))
            for mask in np.flatnonzero(choices[idx] != x.argmax(axis=1)):
                differences.append([idx, int(mask), int(x[mask].argmax())])
    with path.open("rb") as stream:
        file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(policy=policy.policy_id, file_sha256=file_sha256, archive_sha256=ARCHIVE,
        engine=engine_digest(), source=source_identity()["source_sha256"],
        torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
        batch_pairs=batch, max_complement_error=complement_error, old_mismatches=archive_mismatches,
        min_gap=float(gaps.min()), rebatched_pairs=len(selected), rebatched_max_error=max_rebatch,
        rebatched_choice_differences=differences)
    counts = list(map(len, (x[0] for x in rows)))
    logits = np.concatenate(rows, axis=1).astype("<f4")
    metadata["logit_sha256"] = hashlib.sha256(logits.tobytes()).hexdigest()
    np.savez_compressed(directory / f"{tag}.npz", logits=logits, counts=counts)
    content = dict(metadata=metadata, choices=choices.tolist())
    with gzip.open(directory / f"{tag}.json.gz", "wt") as out:
        json.dump(content, out, separators=(",", ":"))
    print(tag, round(time.perf_counter() - started, 1), metadata)
    assert not archive_mismatches and not differences


def main() -> None:
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("actors", nargs="+", help="tag=path to checkpoint")
    parser.add_argument("--batch", type=int, default=12, help="pairs per CPU batch")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    items, archive = questions(args.archive)
    print("Replayed", len(items), "questions", len(archive["records"]), "verified continuations")
    args.directory.mkdir(exist_ok=True, parents=True)
    for entry in args.actors:
        tag, path = entry.split("=", 1)
        evaluate(tag, Path(path), items, archive, args.directory, args.batch)


if __name__ == "__main__":
    main()
