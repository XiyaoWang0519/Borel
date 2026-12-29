"""Read only the public inputs first. Restore the other hands when scoring labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from capture import predict
from decide import IDS
from draw import ENGINE, N, PARTS, SOURCE, seed_for
from eval.duplicate import generate_deals, deal_set_sha256
from eval.policies import load_policy
from frames import View, score_labels
from infra.history_artifacts import engine_digest, source_identity
from positions import Position, engine, load, signature
from train.rollout_targets import hidden_counts

NAMES = ("u16824", "theorem", "u16120")
PROBES = (*NAMES, "blank")


def questions(rounds, choices, part):
    draw, sha = load(rounds, "draw", part)
    questions, qs = load(choices, "questions", part)
    answers, ans = load(choices, "answers", part)
    assert questions["draw"] == sha and answers["questions"] == qs
    assert all(
        r["part"] == part and r["source"] == SOURCE and r["engine"] == ENGINE
        for r in (draw, questions, answers)
    )
    assert {k: answers["policies"][k]["policy"] for k in NAMES} == {k: IDS[k] for k in NAMES}
    deals = generate_deals(N, seed_for(part))
    assert deal_set_sha256(deals) == draw["hash"]
    ref = engine()
    ids, inputs, states, answers_key = [], [], [], []
    legal = []
    for j, q in enumerate(questions["rows"]):
        if q["group"] != "lead" or q["sizes"][q["seat"] ^ 2] not in (1, 2):
            continue
        assert q["i"] // N == part
        pos = Position(ref, deals[q["i"] % N], q)
        view = View.make(pos.stream, ref, pos.state)
        n = int(view.sizes()[1])
        assert n == q["sizes"][q["seat"] ^ 2]
        kind = "Single" if n == 1 else "Pair"
        keys = sorted(set(a.key for a in pos.legal if a.type == kind))
        assert all(0 <= v < 15 for v in keys) and (n == 2 or keys)
        mask = np.zeros(15, bool)
        mask[keys] = True
        legal.append(mask)
        k = []
        for name in NAMES:
            decision = answers["answers"][name][j]
            a = pos.legal[decision["index"]]
            assert signature(a) == decision["move"] and (q["i"], q["t"]) == (
                decision["i"],
                decision["t"],
            )
            k.append(int(a.key) if a.type == kind else -1)
        answers_key.append(k)
        ids.append((q["i"], q["t"], q["level"], pos.seat))
        inputs.append(view)
        states.append(pos.state)
    visible = dict(
        rows=np.array(ids, np.int32),
        keys=np.array(answers_key, np.int8),
        legal=np.stack(legal),
        sizes=np.stack([v.sizes() for v in inputs]),
        unseen=np.stack([v.unseen() for v in inputs]),
        identity=np.stack([np.frombuffer(v.identity(), np.uint8) for v in inputs]),
    )
    stamp = dict(
        part=part,
        source=SOURCE,
        engine=ENGINE,
        rounds=sha,
        questions=qs,
        answers=ans,
        probes=PROBES,
        ids={k: IDS[k] for k in NAMES},
    )
    return inputs, states, visible, stamp


def control(views, states, rows):
    ref = engine()
    for i, (v, s) in enumerate(zip(views, states, strict=True)):
        alt = s.determinize_uniform(v.seat, 3313200000 + int(rows[i, 0]))
        if np.array_equal(hidden_counts(s, v.seat), hidden_counts(alt, v.seat)):
            continue
        w = View.make(v.stream, ref, alt)
        assert v.identity() == w.identity()
        return i, w
    raise AssertionError("need one genuine replacement per block")


def compute(views, alternate, policies):
    i, other = alternate
    scores, checks = [], {}
    for name in PROBES:
        p = policies[name if name != "blank" else "u16824"]

        def forward(v):
            return predict(p, v, blank=name == "blank")

        z = np.concatenate([forward(views[j : j + 32]) for j in range(0, len(views), 32)])
        ref = forward([views[i]])
        assert ref.tobytes() == forward([other]).tobytes()
        err = float(abs(z[i] - ref[0]).max())
        assert err < 5e-4
        checks[name] = dict(scalar_error=err, digest=hashlib.sha256(ref.tobytes()).hexdigest())
        scores.append(z)
    return np.stack(scores), checks


def process(args, part, policies):
    views, states, visible, info = questions(args.rounds, args.choices, part)
    alternate = control(views, states, visible["rows"])
    info["control"] = int(visible["rows"][alternate[0], 0])
    member = f"feed-{part:02}.npz"
    if policies is None:
        with (
            zipfile.ZipFile(args.out) as src,
            src.open(member) as f,
            np.load(f, allow_pickle=False) as z,
        ):
            saved = json.loads(str(z["meta"]))
            assert all(saved[k] == v for k, v in json.loads(json.dumps(info)).items())
            assert all(np.array_equal(a, z[k]) for k, a in visible.items())
            assert np.array_equal(score_labels(views, states, visible)[:, :, 1], z["mate"])
    else:
        scores, checks = compute(views, alternate, policies)
        # The judge uses the real partner cards only after storing all four predictions.
        actual = score_labels(views, states, visible)[:, :, 1]
        info.update(
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=torch.get_num_threads(),
            batch=32,
            files=args.files,
            checks=checks,
        )
        with (args.out / member).open("xb") as f:
            np.savez_compressed(
                f, meta=json.dumps(info, allow_nan=False), scores=scores, mate=actual, **visible
            )
    return len(views)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rounds", type=Path)
    ap.add_argument("choices", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--players", type=Path, nargs=3, help="u16824 Theorem u16120")
    ap.add_argument("--parts", type=int, default=PARTS)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    assert __debug__ and 1 <= a.parts <= PARTS and engine_digest() == ENGINE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    players = None
    if not a.replay:
        assert a.players and source_identity()["source_sha256"] == SOURCE
        a.out.mkdir(exist_ok=True, parents=True)
        a.files = {}
        players = {}
        for name, path in zip(NAMES, a.players, strict=True):
            with path.open("rb") as f:
                a.files[name] = hashlib.file_digest(f, "sha256").hexdigest()
            p = load_policy(str(path))
            assert p.policy_id == IDS[name] and not p.actor.training and not p.sample
            assert "belief" in p.actor.aux_head_names and "can_beat" not in p.actor.aux_head_names
            assert all(v.dtype == torch.float32 and v.device.type == "cpu" for v in p.actor.parameters())
            players[name] = p
    for part in range(a.parts):
        if not a.replay and (a.out / f"feed-{part:02}.npz").exists():
            continue
        t = time.monotonic()
        n = process(a, part, players)
        print(part, n, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
