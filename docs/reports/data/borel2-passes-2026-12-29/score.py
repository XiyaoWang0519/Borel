"""Score real and altered pass histories without access to the other hands."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import gd
import numpy as np
import torch

from draw import ENGINE, N, PARTS, SOURCE, seed_for
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from pairs import Position, positions

POLICIES = {
    "u16824": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "u16120": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "u10912": "3e0bb0c72f76e51667b6eae831537dc2a6424237c341d4e491024e7bc96350af",
    "theorem": "1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
}


@dataclass
class Visible:
    stream: object
    seat: int
    obs: np.ndarray
    cand: np.ndarray
    types: list[str]
    target: int | None

    @classmethod
    def from_position(cls, pos: Position) -> Visible:
        level = pos.state.level
        natural = [
            (m.key, i)
            for i, m in enumerate(pos.legal)
            if m.type == "Pair" and not m.wilds and 4 * level + 1 not in m.cards
        ]
        return cls(*pos.inputs(), [m.type for m in pos.legal], min(natural)[1] if natural else None)


def exchange_history(ctx):
    """Replace only the evidence for the two reviews, including its length and masks."""
    flip = torch.arange(len(ctx.match)) ^ 1
    assert ctx.match.sort().values.tolist() == list(range(len(flip)))
    perm = torch.empty_like(ctx.match)
    perm[ctx.match] = ctx.match[flip]
    assert torch.equal(ctx.seat[flip], ctx.seat)
    return replace(
        ctx,
        keys=ctx.keys[perm],
        values=ctx.values[perm],
        positions=ctx.positions[perm],
        prefix=ctx.prefix[flip],
    )


def score(actor, x, state, ctx, items, off, *, change=False):
    picked = [j for j, item in enumerate(items) if item.target is not None]
    indices = torch.tensor([off[j] + items[j].target for j in picked], dtype=torch.long)
    kwargs, predictions = {}, []
    if picked:
        assert "lead" in actor.aux_head_names and actor.config.response_mode == "auxiliary"
        kwargs.update(lead_rows=indices, lead_out=predictions, response_rows=indices, predict=True)

    def run():
        return actor.candidate_outputs(
            state, x.cand, x.offsets, rows=x.rows, obs=x.obs, rank_tokens=ctx, **kwargs
        )

    if change:
        swapped = exchange_history(ctx)
        original = actor.grid.exchange
        visits = []

        def modified(index, board, slots, context):
            assert context is ctx
            visits.append(index)
            return original(index, board, slots, swapped if index in (1, 3) else context)

        with patch.object(actor.grid, "exchange", modified):
            logits, response = run()
        assert visits == [0, 1, 2, 3]
    else:
        logits, response = run()
        expected, _ = actor.score_candidates(x)
        assert torch.equal(expected, logits)
    assert torch.isfinite(logits).all()
    scores = []
    for j, (lo, hi) in enumerate(zip(off, off[1:])):
        z = logits[lo:hi]
        pair = np.array(items[j].types) == "Pair"
        assert pair.any() and len(z) > 1
        top = int(z.argmax())
        scores.append(
            dict(
                choice=top,
                move=items[j].types[top],
                pair_probability=float(z.double().softmax(0)[pair].sum()),
                gap=float(-z.topk(2).values.diff()[0]),
            )
        )
    if predictions:
        (lead,) = predictions
        assert torch.isfinite(lead).all() and torch.isfinite(response).all()
        assert lead.shape == (len(picked), 5) and response.shape == (len(picked), 23)
        # At these leads all four seats remain. The next seat is the first opponent.
        passed = response.double().softmax(-1)[:, 1].tolist()
        led = lead.double().softmax(-1)[:, 0].tolist()
        for j, p, q in zip(picked, passed, led, strict=True):
            scores[j].update(next_pass=p, self_lead=q)
    return scores


@torch.no_grad()
def probe(policy, items: list[Visible]) -> list:
    n = len(items)
    assert n % 2 == 0
    actor = policy.actor
    off = np.cumsum([0] + [len(item.types) for item in items])
    x = policy.batch_inputs(
        [item.stream for item in items],
        np.arange(n),
        np.array([item.seat for item in items]),
        np.stack([item.obs for item in items]),
        np.concatenate([item.cand for item in items]),
        off,
        round_index=np.zeros(n, dtype=np.int64),
    )
    ranks = actor.rank_out()
    state = actor.decision_states(None, x, rank_out=ranks)
    ctx = actor.rank_tokens(ranks)
    values = score(actor, x, state, ctx, items, off)
    results = [dict(a=a, b=b) for a, b in zip(values[::2], values[1::2])]
    if actor.grid is not None:
        assert actor.grid.review_rounds == {1, 3}
        patched = score(actor, x, state, ctx, items, off, change=True)
        for result, review in zip(results, patched[::2], strict=True):
            result["reviews"] = review
    return results


def read_questions(directory: Path, part: int) -> tuple[list, list, str]:
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    deals = generate_deals(N, seed_for(part))
    data = (directory / f"part-{part:02}.json.gz").read_bytes()
    rows = json.loads(gzip.decompress(data))
    items, keys = [], []
    for row in rows:
        assert row["i"] // N == part
        both = positions(engine, deals[row["i"] % N], row)
        a, b = map(Visible.from_position, both)
        assert a.target == b.target and a.types == b.types
        items.extend((a, b))
        keys.append(dict(i=row["i"], group=row["group"], target=a.target, choices=len(a.types)))
    return items, keys, hashlib.sha256(data).hexdigest()


def evaluate(policy, items: list, keys: list) -> tuple[list, int, list]:
    results = []
    for j in range(0, len(items), 24):
        results.extend(probe(policy, items[j : j + 24]))
    checked, differences = 0, []
    for j, (key, result) in enumerate(zip(keys, results, strict=True)):
        if j == 0 or min(x["gap"] for x in result.values()) < 1.0e-3:
            (check,) = probe(policy, items[2 * j : 2 * j + 2])
            checked += 1
            for kind, value in check.items():
                if result[kind]["choice"] != value["choice"]:
                    differences.append((key, kind, value["choice"]))
        result.update(key)
    return results, checked, differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("actors", nargs="+", help="tag=policy_file")
    parser.add_argument("--parts", type=int, default=PARTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert source_identity()["source_sha256"] == SOURCE and engine_digest() == ENGINE
    policies, receipts = {}, {}
    for entry in args.actors:
        name, path = entry.split("=", 1)
        policy = load_policy(path)
        assert policy.device.type == "cpu" and not policy.sample and policy.policy_id == POLICIES[name]
        assert (policy.actor.grid is None) == (name == "theorem")
        policies[name] = policy
        with open(path, "rb") as src:
            receipts[name] = dict(
                policy=policy.policy_id, sha256=hashlib.file_digest(src, "sha256").hexdigest()
            )
    assert POLICIES.keys() == policies.keys()
    args.out.mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        started = time.monotonic()
        dest = args.out / f"part-{part:02}.json.gz"
        if dest.exists():
            continue
        items, keys, sha = read_questions(args.questions, part)
        raw = dict(
            part=part,
            source=SOURCE,
            engine=ENGINE,
            versions=receipts,
            rows={},
            questions_sha256=sha,
            checks={},
            differences={},
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=torch.get_num_threads(),
            batch_pairs=12,
        )
        for tag, policy in policies.items():
            rows, checked, differences = evaluate(policy, items, keys)
            raw["rows"][tag] = rows
            raw["checks"][tag] = checked
            raw["differences"][tag] = differences
        data = gzip.compress(json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
        with dest.open("xb") as out:
            out.write(data)
        print(
            part,
            len(keys),
            raw["checks"],
            raw["differences"],
            round(time.monotonic() - started, 1),
            flush=True,
        )
        assert not any(raw["differences"].values())


if __name__ == "__main__":
    main()
