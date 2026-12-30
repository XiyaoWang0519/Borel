"""Single-process Borel 3 reference PPO. All four seats play this lineage."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import gd
import numpy as np
import torch
from torch import Tensor, nn

from infra.history_artifacts import engine_digest, source_identity
from train import ckpt
from train.borel3 import DEPTHS, STAGE
from train.borel3.auxiliary import AllocationHead, FutureHead, RankCountHead
from train.borel3.attention import Candidates, Layer
from train.borel3.batched import LearnerHistory, RoundView
from train.borel3.critic_replay import CriticReplay
from train.borel3.critic_teacher import critic_distill_loss, evaluate_critic_targets
from train.borel3.history import PublicHistory
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, make_engine
from train.borel3.rollout import Rollout, collect
from train.common.critic import HistoryCritic
from train.common.inputs import candidate_slices
from train.common.segments import segment_entropy
from train.history_critic import RECOMMENDED_RANK_CRITIC
from train.history_policy_config import HistoryPolicyConfig
from train.history_transfers import configure_float32_precision, upload_arrays
from train.public_history import TOKEN_SCHEMA_VERSION


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1
    tables: int = 1
    epochs: int = 2
    depth: int = 1     # 0: uniform 1/2/4 at each decision
    branch_points: int = 1
    branch_depth: int = 1
    finish_share: float = 0.1
    allocation_coef: float = 0.05
    future_coef: float = 0.05
    lr: float = 3e-4
    clip: float = 0.2
    entropy: float = 0.01
    grad_clip: float = 10.0
    gae_lambda: float = 0.95
    batch_rows: int = 16
    batch_moves: int = 4096
    batch_history: int = 4096
    rank_count_coef: float = 0.05
    critic_distill_coef: float = 0.0
    critic_distill_points: int = 0
    critic_distill_top_k: int = 4
    critic_distill_beta: float = 5.0
    critic_distill_deep_only: bool = False
    fast: bool = False
    tf32: bool = False
    fast_learner: bool = False
    early_exit: bool = False
    plan_branches: bool = False
    batch_branches: bool = False
    prioritize_close: bool = False
    prioritize_endgame: bool = False

    def __post_init__(self) -> None:
        if self.prioritize_close and not self.plan_branches:
            raise ValueError("--prioritize-close requires --plan-branches")
        if self.prioritize_endgame and not self.plan_branches:
            raise ValueError("--prioritize-endgame requires --plan-branches")
        if self.batch_branches and not self.fast:
            raise ValueError("--batch-branches requires --fast")
        if self.early_exit and not self.fast:
            raise ValueError("--early-exit requires --fast")
        if self.fast_learner and not self.fast:
            raise ValueError("--fast-learner requires --fast")
        if self.depth not in (0, *DEPTHS) or self.branch_depth not in DEPTHS:
            raise ValueError("invalid collection or continuation depth")
        if (min(self.tables, self.epochs, self.batch_rows, self.batch_history, self.batch_moves) < 1
                or self.branch_points < 0 or self.seed < 0):
            raise ValueError("invalid self-play or batch size")
        if not 0 <= self.finish_share <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("finish_share and gae_lambda must be probabilities")
        if (not all(math.isfinite(x) for x in asdict(self).values())
                or min(self.allocation_coef, self.future_coef, self.rank_count_coef,
                       self.critic_distill_coef, self.critic_distill_beta, self.entropy) < 0
                or min(self.lr, self.clip, self.grad_clip) <= 0):
            raise ValueError("invalid PPO coefficient")
        if self.critic_distill_points < 0 or self.critic_distill_top_k < 2:
            raise ValueError("invalid critic_distill sampling configuration")
        if self.critic_distill_coef > 0 and self.critic_distill_points == 0:
            raise ValueError("critic_distill requires critic_distill_points > 0")


def chunks(rollout: Rollout, config: TrainConfig,
           group: np.ndarray | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Group by sampled depth. A single oversized decision stays intact."""
    data = rollout.buffer.compact()
    depths = np.asarray(rollout.depths)
    for k in DEPTHS:
        if group is None:
            rows = np.flatnonzero(depths == k)
        else:
            rows = group[depths[group] == k]
            # Bound padded candidate work as well as the real count.
            rows = rows[np.argsort(-data["cand_count"][rows], kind="stable")]
        start, moves, history = 0, 0, 0
        for i, row in enumerate(rows):
            n = int(data["cand_count"][row])
            stream = rollout.store.stream(data["env"][row], data["match"][row])
            rnd, p = int(data["round"][row]), int(data["prefix"][row])
            length = 1 + 4 * rnd + p - int(np.searchsorted(stream.rounds, rnd))
            padded = group is not None and (i - start + 1) * data["cand_count"][rows[start]] > config.batch_moves
            if i > start and (padded or i - start >= config.batch_rows or moves + n > config.batch_moves
                              or history + length > config.batch_history):
                yield k, rows[start:i]
                start, moves, history = i, 0, 0
            moves += n
            history += length
        if start < len(rows):
            yield k, rows[start:]


def learner_groups(rollout: Rollout, encoder: PublicHistory,
                   fast: bool, reason: tuple[Layer, ...] = ()
                   ) -> Iterator[tuple[np.ndarray | None, LearnerHistory | None]]:
    """Keep the public autograd graph local to a bounded group of tables."""
    if not fast:
        yield None, None
        return
    data = rollout.buffer.compact()
    groups = list(rollout.buffer.match_groups().items())
    for start in range(0, len(groups), 4):
        matches = groups[start:start + 4]
        views = []
        observers = np.full(len(rollout.buffer), -1, np.int64)
        for key, rows in matches:
            stream = rollout.store.stream(*key)
            rnd = int(data["round"][rows[0]])
            if np.any(data["round"][rows] != rnd):
                raise ValueError("expected a single training round per match")
            for seat in np.unique(data["seat"][rows]):
                chosen = rows[data["seat"][rows] == seat]
                observers[chosen] = len(views)
                views.append(RoundView.current(stream, int(seat), rnd, int(data["prefix"][chosen].max())))
        group = np.concatenate([rows for _, rows in matches])
        # Projecting unused independent layers gives them zero gradients
        # through the stack, so Adam would advance even on a shallow batch.
        active = reason
        if len(reason) > 2:
            active = reason[:2 * max(rollout.depths[row] for row in group)]
        yield group, LearnerHistory(encoder, views, observers, data["prefix"], reason=active)


def _read(path: Path | str) -> dict:
    payload = ckpt.load_checkpoint(path)
    if (payload.get("stage") != STAGE or payload.get("token_schema") != TOKEN_SCHEMA_VERSION
            or payload.get("init") != "random" or payload.get("teacher") is not None
            or not payload.get("lineage")):
        raise ValueError("expected a Borel 3 checkpoint from random self-play")
    if payload["run_identity"]["engine_digest"] != engine_digest():
        raise ValueError("engine digest mismatch")
    return payload


def load_actor(path: Path | str, device: str = "cpu") -> Borel3Actor:
    payload = _read(path)
    with torch.random.fork_rng(devices=[]):
        actor = Borel3Actor(Borel3Config(**payload["model_config"]))
    actor.load_state_dict(payload["model"])
    return actor.to(device).eval()


def _check_deals(tables: list[Table], count: int) -> None:
    """Training checkpoints omit pending decisions. Branch copies may be mid-round."""
    if len(tables) != count:
        raise ValueError("wrong table count in checkpoint")
    for table in tables:
        if not table.state.at_deal_start:
            raise ValueError("Borel 3 checkpoints require a fresh deal before any exchange or play")
        # The public history spans rounds 0..current-1 in order, including after a match reset.
        steps = np.diff(table.stream.rounds, prepend=-1, append=table.state.round_index)
        if steps[-1] != 1 or np.any((steps < 0) | (steps > 1)):
            raise ValueError("public round history does not match the checkpoint deal")


class Trainer:
    def __init__(self, model: Borel3Config, config: TrainConfig, device: str = "cpu") -> None:
        if config.fast and model.slots != 64:
            raise ValueError("the fast trainer requires 64 positions")
        self.config = config
        self.device = torch.device(device)
        self.set_precision()
        self.identity = dict(source=source_identity(), engine_digest=engine_digest())
        self.lineage = uuid4().hex
        self.version = self.samples = 0
        self.rng = np.random.default_rng(config.seed)
        self.sampler = torch.Generator(device=self.device).manual_seed(config.seed)
        torch.manual_seed(config.seed)
        self.actor = Borel3Actor(model).to(self.device)
        # Keep the critic's random initialization independent of actor shape.
        torch.manual_seed(config.seed + 1)
        self.critic = HistoryCritic(HistoryPolicyConfig(
            critic_seat_identity=True, **RECOMMENDED_RANK_CRITIC)).to(self.device)
        self._replays: dict[tuple[bool, int], CriticReplay] = {}
        self.aux = nn.ModuleDict({
            "allocation": AllocationHead(model),
            "future": FutureHead(model, plan_branches=config.plan_branches),
        }).to(self.device)
        if config.rank_count_coef:
            self.aux["rank_count"] = RankCountHead(model).to(self.device)
        self.policy = [*self.actor.parameters(), *self.aux.parameters()]
        self.optimizer = torch.optim.Adam([*self.policy, *self.critic.parameters()], lr=config.lr)
        self.engine = make_engine()
        self.tables = [self._new_table(0) for _ in range(config.tables)]

    def set_precision(self) -> None:
        """Select process-wide FP32 matmul settings for this single-process trainer."""
        if self.config.tf32 and (self.device.type != "cuda"
                                or torch.cuda.get_device_capability(self.device)[0] < 8):
            raise ValueError("TF32 requires an Ampere or newer CUDA device")
        if self.device.type == "cuda":
            configure_float32_precision(self.config.tf32)

    def _new_table(self, match: int) -> Table:
        return Table.new(self.engine, int(self.rng.integers(1, 2**63)), match)

    def collect(self) -> Rollout:
        cfg = self.config
        if any(t.state.phase in (gd.Phase.RoundEnd, gd.Phase.MatchEnd) for t in self.tables):
            raise ValueError("this round has already been collected")
        use_critic_distill = cfg.critic_distill_coef > 0 and cfg.critic_distill_points > 0
        critic_rng = (np.random.default_rng([cfg.seed, self.version, 0x4352])
                      if use_critic_distill else None)
        rollout = collect(self.engine, self.actor, self.tables, version=self.version,
                          depth=cfg.depth, sampler=self.sampler, rng=self.rng,
                          branch_rng=np.random.default_rng([cfg.seed, self.version, 0x4233]),
                          branch_points=cfg.branch_points, branch_depth=cfg.branch_depth,
                          finish_share=cfg.finish_share, fast=cfg.fast, early_exit=cfg.early_exit,
                          plan_branches=cfg.plan_branches, batch_branches=cfg.batch_branches,
                          prioritize_close=cfg.prioritize_close,
                          prioritize_endgame=cfg.prioritize_endgame,
                          critic_distill_points=(cfg.critic_distill_points if use_critic_distill else 0),
                          critic_distill_deep_only=cfg.critic_distill_deep_only,
                          critic_rng=critic_rng)
        if use_critic_distill and rollout.critic_roots:
            rollout.critic_targets = evaluate_critic_targets(
                self.engine, self.critic, rollout.critic_roots,
                top_k=cfg.critic_distill_top_k, beta=cfg.critic_distill_beta)
            rollout.critic_roots.clear()
        # Batch the critic once after play, still with the collection weights.
        # Keep these values even when subsequent epochs refresh GAE.
        rollout.buffer.compact()["old_value"] = self._values(rollout)
        return rollout

    @torch.no_grad()
    def _values(self, rollout: Rollout) -> np.ndarray:
        buffer = rollout.buffer
        data = buffer.compact()
        values = []
        limit = self._critic_config().batch_rows
        graph = self._replays.get((self.config.tf32, limit)) if self.config.fast_learner else None
        if graph is not None:
            inputs = upload_arrays((data["obs"], data["hidden"]), self.device, pinned=True)
        for start in range(0, len(buffer), limit):
            rows = slice(start, start + limit)
            if graph is not None and start + limit <= len(buffer):
                values.append(graph.replay(inputs[0][rows], inputs[1][rows]))
                continue
            obs = torch.as_tensor(data["obs"][rows], device=self.device)
            hidden = torch.as_tensor(data["hidden"][rows], device=self.device)
            values.append(self.critic(obs, hidden))
        return torch.cat(values).cpu().numpy()

    def _critic_config(self) -> TrainConfig:
        # The independent critic never reads candidates or public attention.
        # Keep its reference reduction order even for wider, sorted actor chunks.
        cfg = self.config
        if not cfg.fast:
            return cfg
        return replace(cfg, batch_rows=min(cfg.batch_rows, 16),
                       batch_history=min(cfg.batch_history, 4096))

    def _critic_backward(self, rollout: Rollout) -> float:
        buffer = rollout.buffer
        data = buffer.compact()
        totals = []
        config = self._critic_config()
        plan = [rows for _, rows in chunks(rollout, config)]
        graph = None
        if config.fast_learner and self.device.type == "cuda" and len(buffer) >= config.batch_rows:
            # One transfer in reduction order. Replay the common full shape,
            # preserving the exact locations of incomplete chunks.
            order = np.concatenate(plan)
            inputs = upload_arrays((data["obs"][order], data["hidden"][order],
                                    buffer.returns[order]), self.device, pinned=True)
            key = config.tf32, config.batch_rows
            if key not in self._replays:
                with torch.cuda.device(self.device):
                    self._replays[key] = CriticReplay(
                        self.critic, *(x[:config.batch_rows] for x in inputs))
            graph = self._replays[key]
            graph.begin(len(buffer))
        start = 0
        for rows in plan:
            if graph is not None:
                obs, hidden, target = (x[start:start+len(rows)] for x in inputs)
                start += len(rows)
                if len(rows) == config.batch_rows:
                    totals.append(graph.replay(obs, hidden, target))
                    continue
            else:
                obs = torch.as_tensor(data["obs"][rows], device=self.device)
                hidden = torch.as_tensor(data["hidden"][rows], device=self.device)
                target = torch.as_tensor(buffer.returns[rows], device=self.device)
            loss = (self.critic(obs, hidden) - target).square().sum() / len(buffer)
            loss.backward()
            totals.append(loss.detach())
        value = float(torch.stack(totals).sum())
        if not math.isfinite(value):
            raise FloatingPointError("non-finite Borel 3 critic loss")
        return value

    def _advantages(self, rollout: Rollout, epoch: int) -> None:
        buffer = rollout.buffer
        values = self._values(rollout) if epoch else buffer.compact()["old_value"]
        if buffer.finalize(values, lam=self.config.gae_lambda) != len(buffer):
            raise ValueError("reference learner requires fully settled rounds")
        adv = buffer.advantage
        if len(adv) > 1:
            adv[:] = (adv - adv.mean(dtype=np.float64)) / (adv.std(ddof=1, dtype=np.float64) + 1e-8)

    def losses(self, rollout: Rollout, rows: np.ndarray, depth: int,
               history: LearnerHistory | None = None) -> dict[str, Tensor]:
        """Chunk contributions to one full optimizer step, including sparse branch means."""
        cfg, buffer = self.config, rollout.buffer
        # PPO uses only the collecting exit. Auxiliary supervision may also
        # reach requested earlier exits, without generating extra PPO rows.
        depths = tuple(k for k in DEPTHS if k <= depth) if cfg.depth == 0 else (depth,)
        local = [i for i, row in enumerate(rows) if int(row) in rollout.pairs]
        boards = [] if cfg.fast_learner and not (local and cfg.future_coef) else None
        if cfg.fast_learner:
            # The public group already owns the event stream. Only upload the
            # observations, candidate lists and training labels for these rows.
            data = buffer.compact()
            counts = data["cand_count"][rows]
            src, offsets = candidate_slices(data["cand_start"][rows], counts)
            candidate_rows = np.repeat(np.arange(len(rows)), counts)
            obs, cand, offsets, candidate_rows, chosen, old_logp, adv, hidden = upload_arrays(
                (data["obs"][rows], data["cand"][src], offsets, candidate_rows,
                 offsets[:-1] + data["chosen"][rows], data["logp"][rows], buffer.advantage[rows],
                 data["hidden"][rows]), self.device, pinned=True)
        else:
            batch = buffer.training_batch(rows, rollout.store, self.device)
            inputs, fields = batch.inputs, batch.fields
            obs, cand, offsets, candidate_rows = inputs.obs, inputs.cand, inputs.offsets, inputs.rows
            chosen, old_logp, adv = batch.chosen, fields["logp"], fields["advantage"]
            hidden = fields["hidden"]
        if history is None:
            if cfg.fast_learner:
                raise ValueError("fast learner requires shared public history")
            outputs = self.actor.exits(inputs, depths)
        else:
            longest = int(buffer.compact()["cand_count"][rows].max())
            layout = Candidates.packed(offsets, candidate_rows, longest)
            public, visible = history.read(rows)
            outputs = self.actor._score(obs, cand, candidate_rows, layout, public, visible, depths,
                                        projected=history.projected, boards=boards)
        logp = outputs[depth].log_probs
        difference = logp[chosen] - old_logp
        ratio = difference.exp()
        policy = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        entropy = segment_entropy(logp, candidate_rows, len(rows))
        loss = dict(policy=policy.sum() / len(buffer), entropy=entropy.sum() / len(buffer))
        if history is None:
            value = self.critic(obs, hidden)
            loss["value"] = (value - fields["returns"]).square().sum() / len(buffer)
        if boards is None:
            boards = [o.board for o in outputs.values()]
        if cfg.fast_learner and (cfg.allocation_coef or cfg.rank_count_coef):
            # Every exit of this chunk has the same auxiliary weight.
            states = torch.cat(boards)
            visible = obs.repeat(len(boards), 1)
            labels = hidden.reshape(len(rows), -1).repeat(len(boards), 1)
            if cfg.allocation_coef:
                terms = self.aux["allocation"].loss(states, visible, labels, split_rank=True)
                loss["allocation"] = terms.view(len(boards), -1).mean(0).sum() / len(buffer)
            if cfg.rank_count_coef:
                terms = self.aux["rank_count"].loss(states, visible, labels)
                loss["rank_count"] = terms.view(len(boards), -1).mean(0).sum() / len(buffer)
        else:
            for name, coef in (("allocation", cfg.allocation_coef), ("rank_count", cfg.rank_count_coef)):
                if coef:
                    terms = [self.aux[name].loss(board, obs, hidden) for board in boards]
                    loss[name] = torch.stack(terms).mean(0).sum() / len(buffer)
        if local and cfg.future_coef:
            pairs = [rollout.pairs[int(rows[i])] for i in local]
            flat = offsets[local, None] + torch.tensor([p.actions for p in pairs], device=self.device)
            futures = [self.aux["future"].loss(o.features[flat], pairs) for o in outputs.values()]
            loss["future"] = torch.stack(futures).mean(0).sum() / len(rollout.pairs)
        if cfg.critic_distill_coef > 0 and rollout.critic_targets:
            local_cd = [i for i, row in enumerate(rows) if int(row) in rollout.critic_targets]
            if local_cd:
                targets = [rollout.critic_targets[int(rows[i])] for i in local_cd]
                loss["critic_distill"] = critic_distill_loss(
                    outputs[max(outputs)].logits, offsets, local_cd, targets
                ).sum() / len(rollout.critic_targets)
        loss["replay_error"] = difference.detach().abs().max()
        return loss

    def _backward(self, rollout: Rollout, epoch: int, metrics: dict) -> None:
        cfg = self.config
        reason = tuple(self.actor.reason) if cfg.fast_learner else ()
        for group, history in learner_groups(rollout, self.actor.history, cfg.fast, reason):
            for k, rows in chunks(rollout, cfg, group):
                losses = self.losses(rollout, rows, k, history)
                total = (losses["policy"] - cfg.entropy * losses["entropy"] + losses.get("value", 0)
                         + cfg.allocation_coef * losses.get("allocation", 0)
                         + cfg.rank_count_coef * losses.get("rank_count", 0)
                         + cfg.future_coef * losses.get("future", 0)
                         + cfg.critic_distill_coef * losses.get("critic_distill", 0))
                if not torch.isfinite(total):
                    raise FloatingPointError("non-finite Borel 3 loss")
                total.backward()
                for name, value in losses.items():
                    if name == "replay_error":
                        if epoch == 0:
                            metrics[name] = max(metrics.get(name, 0), float(value))
                    else:
                        metrics[name] = metrics.get(name, 0) + float(value.detach()) / cfg.epochs
            if history is not None:
                history.backward()
        if cfg.fast:
            metrics["value"] = metrics.get("value", 0) + self._critic_backward(rollout) / cfg.epochs

    def update(self) -> dict:
        cfg = self.config
        rollout = self.collect()
        metrics = {}
        for epoch in range(cfg.epochs):
            self._advantages(rollout, epoch)
            self.optimizer.zero_grad(set_to_none=True)
            self._backward(rollout, epoch, metrics)
            for params in (self.policy, self.critic.parameters()):
                nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
            self.optimizer.step()
        self.version += 1
        self.samples += len(rollout.buffer)
        if cfg.plan_branches:
            pairs = rollout.pairs.values()
            metrics.update(disagreement_pairs=sum(p.probability is None for p in pairs),
                           first_pairs=sum(all(f.first is not None for f in p.futures) for p in pairs),
                           margin_pairs=sum(p.to_end for p in pairs))
        if cfg.critic_distill_coef > 0:
            metrics.setdefault("critic_distill", 0.0)
            metrics["critic_distill_pairs"] = len(rollout.critic_targets)
        # The checkpoint boundary is the next deal, before any exchange.
        for i, table in enumerate(self.tables):
            if table.state.winner >= 0:
                self.tables[i] = self._new_table(table.stream.match_id + 1)
            else:
                self.engine.begin_round(table.state)
                table.cache.entries.clear()
        return dict(update=self.version, samples=self.samples, rows=len(rollout.buffer),
                    depths={k: rollout.depths.count(k) for k in DEPTHS},
                    pairs=len(rollout.pairs), **metrics)

    def save(self, path: Path | str) -> None:
        _check_deals(self.tables, self.config.tables)
        ckpt.save_checkpoint(path, dict(
            stage=STAGE, token_schema=TOKEN_SCHEMA_VERSION, init="random", teacher=None,
            run_identity=self.identity, lineage=self.lineage, config=asdict(self.config),
            model_config=asdict(self.actor.config), model=self.actor.state_dict(),
            critic=self.critic.state_dict(), auxiliary=self.aux.state_dict(),
            optimizer=self.optimizer.state_dict(), tables=[t.record() for t in self.tables],
            progress=dict(update=self.version, samples=self.samples),
            rng=dict(**ckpt.rng_state(self.rng), sampler=self.sampler.get_state(),
                     sampler_device=self.device.type)))

    @classmethod
    def resume(cls, path: Path | str, device: str = "cpu") -> Trainer:
        p = _read(path)
        if p.get("averaged_from"):
            raise ValueError("averaged checkpoints are for evaluation only")
        if p["run_identity"]["source"]["source_sha256"] != source_identity()["source_sha256"]:
            raise ValueError("source mismatch for Borel 3 resume")
        if p["rng"]["sampler_device"] != torch.device(device).type:
            raise ValueError("resume with the original sampler device type")
        # Early v1 checkpoints have no rank head or matching optimizer parameters.
        config = TrainConfig(**{"rank_count_coef": 0.0, "critic_distill_coef": 0.0,
                                "critic_distill_points": 0, "critic_distill_top_k": 4,
                                "critic_distill_beta": 5.0, "critic_distill_deep_only": False,
                                **p["config"]})
        tables = [Table.restore(t) for t in p["tables"]]
        _check_deals(tables, config.tables)
        trainer = cls(Borel3Config(**p["model_config"]), config, device)
        trainer.actor.load_state_dict(p["model"])
        trainer.critic.load_state_dict(p["critic"])
        trainer.aux.load_state_dict(p["auxiliary"])
        trainer.optimizer.load_state_dict(p["optimizer"])
        trainer.lineage = p["lineage"]
        trainer.version, trainer.samples = p["progress"]["update"], p["progress"]["samples"]
        trainer.tables = tables
        trainer.sampler.set_state(p["rng"]["sampler"])
        ckpt.restore_rng(p["rng"], trainer.rng)
        return trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new checkpoint directory")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--updates", type=int, required=True, help="additional whole-round updates")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    # Architecture and optimizer settings belong to the checkpoint on resume.
    for cls in (Borel3Config, TrainConfig):
        for name, default in asdict(cls()).items():
            if name == "architecture":
                continue
            arg = "--" + name.replace("_", "-")
            if isinstance(default, bool):
                parser.add_argument(arg, action=argparse.BooleanOptionalAction)
            else:
                parser.add_argument(arg, type=type(default), help=f"default {default}")
    args = parser.parse_args(argv)
    if min(args.threads, args.updates) < 1:
        parser.error("threads and updates must be positive")
    torch.set_num_threads(args.threads)
    model_args = {k: vars(args)[k] for k in asdict(Borel3Config()) if vars(args).get(k) is not None}
    train_args = {k: vars(args)[k] for k in asdict(TrainConfig()) if vars(args)[k] is not None}
    if args.resume:
        if model_args or train_args:
            parser.error("resume restores all architecture and training options")
        trainer = Trainer.resume(args.resume, args.device)
    else:
        trainer = Trainer(Borel3Config(**model_args), TrainConfig(**train_args), args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "metrics.jsonl").open("x") as log:
        for _ in range(args.updates):
            line = json.dumps(trainer.update(), allow_nan=False)
            trainer.save(args.output / "latest.pt")
            print(line, file=log, flush=True)
            print(line, flush=True)


if __name__ == "__main__":
    main()
