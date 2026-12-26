"""Paired, single-round search with the acting model's own card beliefs."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import gd
import numpy as np
import torch

from eval.batched import _greedy_history_choices
from eval.borel3 import Borel3Policy
from eval.duplicate import deal_set_sha256, generate_deals, play_duplicate, summarize_duplicates
from eval.inputs import EvaluationFile
from eval.history_policy import HistoryPolicy, load_history_policy_payload, read_policy_payload
from infra.history_artifacts import engine_digest, source_identity
from infra.model_identity import model_digest
from train.borel3 import STAGE
from train.borel3.auxiliary import AllocationHead
from train.borel3.play import Table, decision_inputs, play_rows
from train.borel3.ppo import load_actor
from train.history_inference import BatchedHistoryCache


@dataclass(frozen=True)
class Config:
    max_cards: int = 28
    max_top1_prob: float = .95
    max_gap: float = .15
    worlds: int = 16
    top_k: int = 6
    min_margin: float = .1
    tau: float = .5
    depth: int = 4

    def __post_init__(self):
        if not (2 <= self.max_cards <= 108 and self.worlds >= 2 and self.top_k >= 2
                and 0 <= self.max_top1_prob <= 1 and 0 <= self.max_gap <= 1
                and 0 <= self.min_margin < np.inf and 0 < self.tau < np.inf
                and self.depth in (1, 2, 4)):
            raise ValueError("invalid search configuration")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for name, default in asdict(Config()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)


def calibration(obs: np.ndarray, belief: np.ndarray) -> np.ndarray:
    """Scale residual copies only. The engine locks public transfers before dealing."""
    known = obs[1687:].reshape(3, 54).T.astype(float)
    copies = obs[108:216].reshape(2, 54).sum(0) - known.sum(1)
    room = obs[648:732].reshape(3, 28).argmax(1) - known.sum(0)
    if (min(copies) < 0 or min(room) < 0 or copies.sum() != room.sum()
            or not np.isfinite(belief).all()):
        raise ValueError("inconsistent card beliefs")
    weights = np.zeros((54, 3))
    if not room.sum():
        return weights
    active = copies > 0
    # Keep every feasible edge positive, even with saturated FP32 logits.
    x = np.maximum(belief[active].astype(float), 1e-7)
    counts = copies[active, None]
    for _ in range(2048):
        x *= room / np.maximum(x.sum(0), 1e-100)
        x *= counts / x.sum(1, keepdims=True)
        if np.max(abs(x.sum(0) - room)) < 1e-6:
            weights[active] = x / counts
            return weights
    raise ValueError("seat calibration did not converge")


class Parent:
    def __init__(self, path: Path, device: str, depth: int):
        source = EvaluationFile(path)
        payload = read_policy_payload(path)
        if payload.get("run_identity", {}).get("engine_digest", engine_digest()) != engine_digest():
            raise ValueError("engine mismatch")
        self.depth = depth
        self.allocation = None
        if payload["stage"] == STAGE:
            actor = load_actor(path, device)
            self.policy = Borel3Policy(actor, depth)
            head = AllocationHead(actor.config)
            head.load_state_dict({k.removeprefix("allocation."): v
                                  for k, v in payload["auxiliary"].items()
                                  if k.startswith("allocation.")})
            self.allocation = head.to(device).eval()
        else:
            self.policy = load_history_policy_payload(path, payload, device)
            if not self.policy.heuristic_tribute or not hasattr(self.policy.actor, "belief_head"):
                raise ValueError("expected a belief actor with declared heuristic tribute")
        self.checkpoint_sha256 = source.digest()
        self.actor = self.policy.actor
        self.device = self.policy.device
        self.identity = model_digest(self.actor.state_dict())

    def log_probs(self, inputs):
        if self.allocation is not None:
            return self.actor(inputs, self.depth).log_probs
        return self.actor(inputs)

    def root(self, inputs):
        if self.allocation is not None:
            out = self.actor(inputs, self.depth)
            logits, _ = self.allocation(out.board, inputs.obs)
            expected = logits.softmax(-1) @ self.allocation.classes.float()
            known = inputs.obs[:, 1687:].reshape(-1, 3, 54).transpose(1, 2)
            return out.logits.log_softmax(0), (expected - known).clamp_min(0)[0]
        ranks = self.actor.rank_out()
        state = self.actor.decision_states(None, inputs, rank_out=ranks)
        logits = self.actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                             obs=inputs.obs, rank_tokens=self.actor.rank_tokens(ranks))
        return logits.log_softmax(0), self.actor.belief_logits(state)[0].softmax(-1)


@torch.no_grad()
def rollout(parent: Parent, engine: gd.Engine, table: Table, actions, worlds, candidates) -> np.ndarray:
    """One ragged batch per decision wave. Keys and public caches die with the root."""
    if engine.auto_pass:
        raise ValueError("rollouts require explicit passes")
    active = {}
    for world in worlds:
        for move in candidates:
            branch = Table(gd.MatchState.deserialize(world.serialize()), copy.deepcopy(table.stream))
            branch.play(engine, actions[move])
            active[len(active)] = branch
    values = np.empty(len(active))
    cache = BatchedHistoryCache(parent.actor) if parent.allocation is None else None
    while active:
        pending = {}
        for i, branch in active.items():
            legal = branch.pending(engine)
            if legal:
                pending[i] = legal
            else:
                values[i] = engine.end_round(branch.state).seat_return[table.state.to_move]
        active = {i: active[i] for i in pending}
        if not active:
            break
        tables, moves = list(active.values()), list(pending.values())
        if cache is None:
            inputs = decision_inputs(engine, tables, moves, parent.device)
            choices, _ = parent.actor.act(inputs, depth=parent.depth, caches=[t.cache for t in tables])
            choices = choices.tolist()
        else:
            rows = play_rows(engine, tables, moves)
            streams = [t.stream for t in tables]
            rounds = rows.rounds.tolist() if parent.actor.config.round_summary_tokens else None
            metadata, encoded = cache.encode([(i, 0) for i in active], streams, decision_rounds=rounds)
            inputs = parent.policy.batch_inputs(streams, np.arange(len(streams)), rows.seat,
                                               rows.obs, rows.cand, rows.offsets, metadata, rows.rounds)
            inputs.one_decision_per_stream = True
            choices = _greedy_history_choices(parent.policy, inputs, encoded, streams)
        for branch, legal, choice in zip(tables, moves, choices, strict=True):
            branch.play(engine, legal[int(choice)])
    return values.reshape(len(worlds), len(candidates))


@torch.no_grad()
def decide(parent: Parent, cfg: Config, engine: gd.Engine, table: Table, legal, seed: int,
           *, samples: list | None = None) -> dict:
    inputs = decision_inputs(engine, [table], [legal], parent.device)
    obs = inputs.obs[0].cpu().numpy()
    sizes = obs[648:732].reshape(3, 28).argmax(1)
    total = int(sizes.sum()) + len(table.state.hand(table.state.to_move))
    eligible = total <= cfg.max_cards and len(legal) >= 2
    if eligible:
        logp, belief = parent.root(inputs)
    else:
        logp = parent.log_probs(inputs)
    lp = logp.double().cpu().numpy()
    if not np.isfinite(lp).all():
        raise ValueError("invalid parent policy")
    ranking = np.argsort(-lp, kind="stable")
    base = int(ranking[0])
    probs = np.exp(lp)
    row = dict(pi_parent=probs.tolist(), baseline=base, choice=base, override=False,
               total_cards_left=total, active_players=1 + int(np.count_nonzero(sizes)))
    if not eligible or (probs[base] >= cfg.max_top1_prob
                        and probs[base] - probs[ranking[1]] >= cfg.max_gap):
        return row
    weights = calibration(obs, belief.cpu().numpy()).T.flatten().tolist()
    rng = random.Random(seed)
    worlds = [table.state.determinize_weighted(table.state.to_move, rng.getrandbits(64), weights)
              for _ in range(cfg.worlds)]
    if samples is not None:
        samples.extend(worlds)
    candidates = ranking[:cfg.top_k].tolist()
    values = rollout(parent, engine, table, legal, worlds, candidates)
    q = values.mean(0)
    se = (values - values[:, :1]).std(0, ddof=1) / np.sqrt(cfg.worlds)
    best = int(q.argmax())
    choice = candidates[best] if q[best] - q[0] > cfg.min_margin else base
    scores = lp[candidates] + (q - q.max()) / cfg.tau
    target = np.exp(scores - scores.max())
    row.update(candidates=candidates, q_search=q.tolist(), paired_se=se.tolist(),
               pi_search=(target / target.sum()).tolist(), choice=choice, override=choice != base)
    return row


class SearchPolicy(HistoryPolicy):
    def __init__(self, parent: Parent, cfg: Config):
        super().__init__(parent.actor, name="own-belief", device=str(parent.device))
        self.parent, self.cfg = parent, cfg
        self.checked = False
        self.times = []
        self.overrides = 0

    def select(self, engine, state, actions, rng) -> int:
        if state.phase != gd.Phase.Play:
            return engine.greedy(state)
        if len(actions) < 2:
            return 0
        seed = rng.getrandbits(64)
        worlds = [] if not self.checked else None
        start = time.perf_counter()
        row = decide(self.parent, self.cfg, engine, Table(state, self.stream), actions, seed,
                     samples=worlds)
        if "candidates" in row:
            self.times.append(1000 * (time.perf_counter() - start))
            self.overrides += row["override"]
        if worlds:
            for other in worlds:
                if all(other.hand(i) == state.hand(i) for i in range(4)):
                    continue
                replay = []
                check = decide(self.parent, self.cfg, engine, Table(other, self.stream),
                               engine.legal_actions(other), seed, samples=replay)
                if check != row or [w.serialize() for w in worlds] != [w.serialize() for w in replay]:
                    raise AssertionError("hidden-card invariance failed")
                self.checked = True
                break
        return row["choice"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_arguments(parser)
    args = parser.parse_args()
    cfg = Config(**{k: vars(args)[k] for k in asdict(Config())})
    if args.output.exists():
        parser.error("choose a new output file")
    parent = Parent(args.checkpoint, args.device, cfg.depth)
    search = SearchPolicy(parent, cfg)
    deals = generate_deals(args.deals, args.seed)
    results = [play_duplicate(d, search, parent.policy, args.seed + i) for i, d in enumerate(deals)]
    n = len(search.times)
    report = dict(**summarize_duplicates(results, args.seed), triggered=n, overrides=search.overrides,
                  override_rate=search.overrides / n if n else None,
                  mean_search_ms=float(np.mean(search.times)) if n else None,
                  hidden_invariance="passed" if search.checked else "no distinct world checked",
                  seed=args.seed, config=asdict(cfg), model=parent.identity, engine=engine_digest(),
                  checkpoint_sha256=parent.checkpoint_sha256, device=args.device,
                  source=source_identity()["source_sha256"],
                  deal_set_sha256=deal_set_sha256(deals))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
