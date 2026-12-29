"""Capture a frozen belief head on paired public histories, then adjudicate labels."""

from __future__ import annotations

import argparse
import hashlib
import gzip
import json
from pathlib import Path
import random
import time
import zipfile

import gd
import numpy as np
import torch

from capture import predict
from draw import ENGINE, N, PARTS, SOURCE, seed_for
from frames import View
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from pair_chance import holds_pair
from pairs import positions
from score import POLICIES
from train.rollout_targets import hidden_counts

GROUPS = ("low", "high", "swap")
ACTORS = ("u16824", "u10912", "theorem")


def true_label(hand, level, top):
    cards = np.repeat(np.arange(54), hand).tolist()
    actual = any(kind == "Pair" for kind, _, _ in gd.legal_actions(cards, level, ("Pair", top)))
    assert bool(holds_pair(hand, level, top)) == actual
    return actual


def examples():
    rng = random.Random(3294901000)
    n = 0
    for level in range(13):
        for key in range(15):
            for _ in range(64):
                cards = rng.sample(range(108), rng.randrange(1, 28))
                counts = np.bincount([c % 54 for c in cards], minlength=54)
                true_label(counts, level, key)
                n += 1
            for pair in (
                (4 * level + 1, 4 * level + 1),
                (4 * level + 1, 53),
                (4 * level + 1, 4 * level),
                (4 * level + 1, 16),
                (52, 52),
                (53, 53),
            ):
                true_label(np.bincount(pair, minlength=54), level, key)
                n += 1
    return n


def capture(path, part, policies, record):
    name = f"questions/part-{part:02}.json.gz"
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            blob = z.read(name)
    else:
        blob = (path / name).read_bytes()
    rows = json.loads(gzip.decompress(blob))
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    deals = generate_deals(N, seed_for(part))
    roots = []
    a, b = [], []
    index = []
    for row in rows:
        i = row["i"]
        assert i // N == part
        deal = deals[i % N]
        real, alternate = positions(engine, deal, row)
        roots.append(real.state)
        a.append(View(*real.inputs()))
        b.append(View(*alternate.inputs()))
        assert a[-1].identity() != b[-1].identity()
        index.append([i, GROUPS.index(row["group"]), len(row["a"]), row["seat"], deal.level, row["key"]])
    assert roots
    matrix = {}
    checks = {}
    for key, policy in policies.items():
        for code, visible in (("A", a), ("B", b), ("Z", a)):
            if code == "Z" and key != "u16824":
                continue
            arm = key + "_" + code
            matrix[arm] = np.concatenate(
                [predict(policy, visible[j : j + 32], code == "Z") for j in range(0, len(visible), 32)]
            )
            single = predict(policy, visible[:1], code == "Z")
            delta = float(np.abs(single - matrix[arm][:1]).max())
            assert delta < 5e-4
            checks[arm] = delta
    # The labels stay inside this referee and are read only after all scores.
    truth = []
    labels = []
    for state, view, fields in zip(roots, a, index, strict=True):
        hand = hidden_counts(state, view.seat)
        assert np.array_equal(hand.sum(0), view.unseen()) and np.array_equal(hand.sum(1), view.sizes())
        truth.append(hand)
        labels.append([true_label(h, fields[-2], fields[-1]) for h in hand])
    unseen = np.stack([view.unseen() for view in a])
    mask = unseen > 0
    summary = dict(
        source=SOURCE,
        engine=ENGINE,
        part=part,
        questions=hashlib.sha256(blob).hexdigest(),
        versions=record,
        checks=checks,
        torch=str(torch.__version__),
        numpy=np.__version__,
        batch=32,
        threads=torch.get_num_threads(),
    )
    signatures = np.array(
        [list(x.identity() + y.identity()) for x, y in zip(a, b, strict=True)], np.uint8
    )
    return dict(
        rows=np.array(index, np.int32),
        truth=np.stack(truth),
        labels=np.array(labels),
        inputs=signatures,
        metadata=np.array(json.dumps(summary, sort_keys=True, allow_nan=False)),
        **{k: v[mask] for k, v in matrix.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--parts", type=int, default=PARTS)
    p.add_argument("--engine-check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert __debug__ and source_identity()["source_sha256"] == SOURCE and engine_digest() == ENGINE
    if args.engine_check:
        print("engine_cases", examples(), flush=True)
    policies, receipts = {}, {}
    for arg in args.models:
        name, path = arg.split("=", 1)
        policy = load_policy(path)
        assert policy.policy_id == POLICIES[name] and not policy.sample and not policy.actor.training
        assert policy.device.type == "cpu" and "belief" in policy.actor.aux_head_names
        policies[name] = policy
        with open(path, "rb") as f:
            receipts[name] = dict(
                policy=policy.policy_id, sha256=hashlib.file_digest(f, "sha256").hexdigest()
            )
    assert tuple(policies) == ACTORS
    args.dest.mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        output = args.dest / f"pair-{part:02}.npz"
        if output.exists():
            with np.load(output, allow_pickle=False) as archive:
                info = json.loads(str(archive["metadata"]))
                assert info["versions"] == receipts and info["part"] == part
            continue
        start = time.monotonic()
        data = capture(args.source, part, policies, receipts)
        with output.open("xb") as f:
            np.savez_compressed(f, **data)
        print(
            part,
            len(data["rows"]),
            output.stat().st_size,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    assert source_identity()["source_sha256"] == SOURCE and engine_digest() == ENGINE


if __name__ == "__main__":
    main()
