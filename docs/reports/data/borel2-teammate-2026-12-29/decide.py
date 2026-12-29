"""Choose from fixed player-visible decision inputs. No deals or opponent hands enter choose()."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from draw import ENGINE, N, PARTS, SOURCE, seed_for
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from positions import Position, deposit, engine, load, signature
from train.public_history import PublicStream

IDS = {
    "u16824": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "theorem": "1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
    "u12028": "ffe9ef5246ded22ade3b08d178db308ec5013c4046f404783c6d0b235d84d28f",
    "u16120": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "avg2": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
}
BATCH = 32
CLOSE = 0.001


@dataclass
class View:
    seat: int
    stream: PublicStream
    obs: np.ndarray
    cand: np.ndarray


def inputs(policy, views):
    n = len(views)
    return policy.batch_inputs(
        [v.stream for v in views],
        np.arange(n),
        np.array([v.seat for v in views]),
        np.stack([v.obs for v in views]),
        np.concatenate([v.cand for v in views]),
        np.cumsum([0] + [len(v.cand) for v in views]),
        round_index=np.zeros(n, dtype=np.int64),
    )


@torch.inference_mode()
def choose(policy, views: list[View]) -> list[dict]:
    records = []
    for start in range(0, len(views), BATCH):
        block = views[start : start + BATCH]
        x = inputs(policy, block)
        logits, _ = policy.actor.score_candidates(x)
        assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
        for j, (view, scores) in enumerate(
            zip(block, np.split(logits.numpy(), x.offsets[1:-1]), strict=True)
        ):
            pick = int(scores.argmax())
            first, second = np.partition(scores, -2)[-2:][::-1]
            gap = float(first - second)
            record = dict(index=pick, gap=gap)
            if gap < CLOSE or (start + j) % 37 == 0:
                scalar = inputs(policy, [view])
                y = int(policy.act(scalar)[0])
                if y != pick:
                    record["batch_index"] = pick
                    record["index"] = y
                record["checked"] = True
            records.append(record)
    return records


def build(rows: list[dict], part: int) -> tuple[list[View], list[list], str]:
    ref = engine()
    deals = generate_deals(N, seed_for(part))
    views, actions = [], []
    digest = hashlib.sha256()
    for row in rows:
        pos = Position(ref, deals[row["i"] % N], row)
        obs = np.asarray(pos.state.observation(pos.seat), dtype=np.float32)
        cand = np.stack([ref.encode_action(a, pos.state, pos.seat) for a in pos.legal])
        v = View(pos.seat, pos.stream, obs, cand)
        assert cand.dtype == np.float32 and obs.dtype == np.float32
        views.append(v)
        actions.append([signature(a) for a in pos.legal])
        for x in (
            np.array([v.seat, v.stream.prefix, len(cand)], dtype="<i8"),
            *v.stream.arrays(),
            obs,
            cand,
        ):
            digest.update(x.tobytes())
    return views, actions, digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("actors", nargs="+")
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    assert (
        1 <= args.parts <= PARTS
        and engine_digest() == ENGINE
        and source_identity()["source_sha256"] == SOURCE
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = {k: Path(v) for k, v in (entry.split("=", 1) for entry in args.actors)}
    assert paths.keys() == IDS.keys()
    actors = {k: load_policy(str(path)) for k, path in paths.items()}
    metadata = {}
    for name, actor in actors.items():
        assert actor.policy_id == IDS[name] and not actor.sample and not actor.actor.training
        assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in actor.actor.parameters())
        with paths[name].open("rb") as src:
            metadata[name] = dict(
                policy=actor.policy_id, file=hashlib.file_digest(src, "sha256").hexdigest()
            )
    (args.directory / "answers").mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        output = args.directory / f"answers/part-{part:02}.json.gz"
        if output.exists():
            continue
        t0 = time.monotonic()
        questions, sha = load(args.directory, "questions", part)
        assert (
            questions["source"] == SOURCE and questions["engine"] == ENGINE and questions["part"] == part
        )
        views, actions, digest = build(questions["rows"], part)
        answers, checks, changed = {}, {}, {}
        for name, actor in actors.items():
            records = choose(actor, views)
            for row, r, legal in zip(questions["rows"], records, actions, strict=True):
                r.update(i=row["i"], t=row["t"], move=legal[r["index"]])
            answers[name] = records
            checks[name] = sum("checked" in r for r in records)
            changed[name] = sum("batch_index" in r for r in records)
        deposit(
            output,
            dict(
                part=part,
                source=SOURCE,
                engine=ENGINE,
                questions=sha,
                visible=digest,
                policies=metadata,
                torch=str(torch.__version__),
                numpy=np.__version__,
                batch=BATCH,
                threads=torch.get_num_threads(),
                close=CLOSE,
                answers=answers,
            ),
        )
        print(part, len(views), checks, changed, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
