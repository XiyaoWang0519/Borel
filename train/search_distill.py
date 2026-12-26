"""Offline search distillation. Only the frozen parent plays the recorded matches."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from eval.endgame_belief_search import Config, Parent, add_arguments, decide
from eval.history_policy import ACTOR_FORMAT, policy_identity, read_policy_payload
from infra.history_artifacts import engine_digest, sha256, source_identity
from infra.model_identity import model_digest
from train import ckpt
from train.borel3.play import Table, make_engine, play_rows
from train.common.inputs import DecisionInputs, StreamBatch
from train.history_policy_config import config_record


def collect(checkpoint: Path, output: Path, cfg: Config, *, matches: int, val_matches: int,
            seed: int, device: str, round_limit: int = 0) -> dict:
    if not 0 < val_matches < matches or round_limit < 0:
        raise ValueError("need separate train and validation matches and a nonnegative round limit")
    parent = Parent(checkpoint, device, cfg.depth)
    output.mkdir(parents=True)
    engine = make_engine()
    manifest = dict(parent_sha256=parent.checkpoint_sha256, model=parent.identity, engine=engine_digest(),
                    source=source_identity()["source_sha256"], config=asdict(cfg), device=device,
                    seed=seed, round_limit=round_limit, shards=[])
    for match in range(matches):
        split = "train" if match < matches - val_matches else "val"
        table = Table.new(engine, seed + match, match)
        rng = random.Random(seed + match)
        rows, rounds = [], []
        while True:
            while legal := table.pending(engine):
                draw = rng.getrandbits(64)
                label = decide(parent, cfg, engine, table, legal, draw)
                host = play_rows(engine, [table], [legal])
                rows.append(dict(**label, seed=draw, prefix=table.stream.prefix,
                                 seat=int(host.seat[0]), round=int(host.rounds[0]),
                                 obs=torch.from_numpy(host.obs[0]), cand=torch.from_numpy(host.cand)))
                table.play(engine, legal[label["baseline"]])
            result = engine.end_round(table.state)
            rounds.append(dict(order=list(result.order), returns=list(result.seat_return)))
            if table.state.winner >= 0 or len(rounds) == round_limit:
                break
            engine.begin_round(table.state)
        path = output / f"{split}-{match:06}.pt"
        events = tuple(torch.from_numpy(a.copy()) for a in table.stream.arrays())
        torch.save(dict(events=events, match=match, rows=rows, rounds=rounds), path)
        manifest["shards"].append(dict(file=path.name, sha256=sha256(path), match=match, split=split,
                                       rounds=len(rounds), decisions=len(rows),
                                       searched=sum("candidates" in r for r in rows),
                                       overrides=sum(r["override"] for r in rows)))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


def freeze_early(parent: Parent) -> None:
    actor = parent.actor.requires_grad_(False)
    if parent.allocation is None:
        if actor.candidate_router is None or len(actor.candidate_router.rounds) < 2:
            raise ValueError("late-only training requires at least two independent router rounds")
        actor.candidate_router.rounds[1:].requires_grad_(True)
    else:
        # Shared cycles have no independent late parameters. Keep them fixed.
        if not actor.config.shared:
            actor.reason[2:2 * parent.depth].requires_grad_(True)
        actor.readout.requires_grad_(True)


def batch_inputs(events, rows, device) -> DecisionInputs:
    # Cut at the last cited event, then use each row's own causal prefix.
    end = max(r["prefix"] for r in rows)
    streams = StreamBatch.from_arrays([tuple(t[:end].numpy() for t in events)], device)
    offsets = np.cumsum([0] + [len(r["cand"]) for r in rows])
    return DecisionInputs(streams, torch.zeros(len(rows), dtype=torch.long, device=device),
                          torch.tensor([r["prefix"] for r in rows], device=device),
                          torch.stack([r["obs"] for r in rows]).to(device),
                          torch.tensor([r["seat"] for r in rows], device=device),
                          torch.cat([r["cand"] for r in rows]).to(device),
                          torch.as_tensor(offsets, device=device),
                          round_index=torch.tensor([r["round"] for r in rows], device=device))


def objective(rows: list, logp: torch.Tensor, arm: str, beta: float):
    prior = logp.new_tensor([p for r in rows for p in r["pi_parent"]])
    kl = torch.nn.functional.kl_div(logp, prior, reduction="sum")
    entropy = -(logp.exp() * logp).sum()
    losses, agreements = [], []
    for r, lp in zip(rows, logp.split([len(r["pi_parent"]) for r in rows]), strict=True):
        if "candidates" not in r:
            continue
        if arm == "soft":
            losses.append(-(lp[r["candidates"]] * lp.new_tensor(r["pi_search"])).sum())
        else:
            losses.append(-lp[r["baseline" if arm == "control" else "choice"]])
        if r["override"]:
            agreements.append(lp.argmax() == r["choice"])
    loss = beta * kl / len(rows)
    if losses:
        loss = loss + torch.stack(losses).mean()
    correct = int(torch.stack(agreements).sum()) if agreements else 0
    return loss, np.array([len(rows), len(losses), len(agreements), correct,
                           float(kl.detach()), float(entropy.detach())])


def run_split(parent: Parent, directory: Path, shards: list, arm: str, beta: float,
              batch_size: int, optimizer=None) -> dict:
    stats = np.zeros(6)
    with torch.set_grad_enabled(optimizer is not None):
        for item in shards:
            data = torch.load(directory / item["file"], map_location="cpu", weights_only=True)
            if data["match"] != item["match"]:
                raise ValueError("match identity mismatch")
            for start in range(0, len(data["rows"]), batch_size):
                rows = data["rows"][start:start + batch_size]
                inputs = batch_inputs(data["events"], rows, parent.device)
                logp = parent.log_probs(inputs)
                loss, counts = objective(rows, logp, arm, beta)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite distillation loss")
                stats += counts
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parent.actor.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
    n, searched, overrides, correct, kl, entropy = stats
    return dict(decisions=int(n), searched=int(searched), overrides=int(overrides),
                override_agreement=float(correct / overrides) if overrides else None,
                kl=float(kl / n), entropy=float(entropy / n))


def save_actor(parent: Parent, checkpoint: Path, output: Path, report: dict) -> Path:
    src = read_policy_payload(checkpoint)
    if sha256(checkpoint) != parent.checkpoint_sha256:
        raise ValueError("parent changed during distillation")
    record = {k: src[k] for k in ("stage", "lineage", "teacher", "init", "seed", "token_schema")
              if k in src}
    record.update(model=parent.actor.state_dict(), distillation=report,
                  run_identity=dict(engine_digest=engine_digest(), source=source_identity()))
    if parent.allocation is None:
        path = output / "policy.actor.pt"
        record.update(artifact=ACTOR_FORMAT, model_config=config_record(parent.actor.config),
                      policy_id=policy_identity(parent.actor, model_digest(record["model"]),
                                                "heuristic", False),
                      config=dict(tribute_policy="heuristic", wild_usage="all"), progress={})
        torch.save(record, path)
    else:
        path = output / "policy.pt"
        record.update(model_config=src["model_config"], config=src["config"],
                      auxiliary={k: v for k, v in src["auxiliary"].items()
                                 if k.startswith("allocation.")}, optimizer={}, rng={}, progress={})
        ckpt.save_checkpoint(path, record)
    return path


def train(checkpoint: Path, directory: Path, output: Path, *, arm: str, device: str,
          freeze_early_rounds: bool = False, epochs: int = 1, batch_size: int = 16,
          lr: float = 3e-5, beta: float = 1.) -> Path:
    if (arm not in ("control", "hard", "soft") or min(epochs, batch_size) < 1
            or not 0 < lr < np.inf or not 0 <= beta < np.inf):
        raise ValueError("invalid training arguments")
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    parent = Parent(checkpoint, device, manifest["config"]["depth"])
    if manifest["parent_sha256"] != parent.checkpoint_sha256 or manifest["engine"] != engine_digest():
        raise ValueError("wrong parent or engine")
    splits = {"train": [], "val": []}
    seen = set()
    for item in manifest["shards"]:
        if item["match"] in seen or sha256(directory / item["file"]) != item["sha256"]:
            raise ValueError("overlap or corrupt shard")
        seen.add(item["match"])
        splits[item["split"]].append(item)
    if not splits["val"] or not any(s["searched"] for s in splits["train"]):
        raise ValueError("need searched training data and a validation set")
    if freeze_early_rounds:
        freeze_early(parent)
    optimizer = torch.optim.Adam((p for p in parent.actor.parameters() if p.requires_grad), lr=lr)
    output.mkdir(parents=True)
    report = dict(arm=arm, beta=beta, lr=lr, batch_size=batch_size, freeze_early_rounds=freeze_early_rounds,
                  manifest_sha256=sha256(path), parent_sha256=manifest["parent_sha256"],
                  depth=parent.depth, epochs=[])
    for _ in range(epochs):
        metrics = {}
        for split, shards in splits.items():
            metrics[split] = run_split(parent, directory, shards, arm, beta, batch_size,
                                       optimizer if split == "train" else None)
        report["epochs"].append(metrics)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return save_actor(parent, checkpoint, output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    a, b = sub.add_parser("collect"), sub.add_parser("train")
    for p in (a, b):
        p.add_argument("checkpoint", type=Path)
        p.add_argument("--device", default="cpu")
        p.add_argument("--output", type=Path, required=True)
    add_arguments(a)
    a.add_argument("--matches", type=int, required=True)
    a.add_argument("--val-matches", type=int, default=1)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--round-limit", type=int, default=0, help="0 plays whole matches")
    b.add_argument("--directory", type=Path, required=True)
    b.add_argument("--arm", choices=("control", "hard", "soft"), required=True)
    b.add_argument("--beta", type=float, default=1.)
    b.add_argument("--lr", type=float, default=3e-5)
    b.add_argument("--epochs", type=int, default=1)
    b.add_argument("--batch-size", type=int, default=16)
    b.add_argument("--freeze-early-rounds", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("mode") == "collect":
        cfg = Config(**{k: args.pop(k) for k in asdict(Config())})
        collect(cfg=cfg, **args)
    else:
        print(train(**args))


if __name__ == "__main__":
    main()
