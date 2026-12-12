"""Count CPU ATen dispatches for a mixed-policy step and a real PPO minibatch.

Run the same file against each checkout with PYTHONPATH=python:oracle:. .
The reduced-width Lemma recipe uses PyTorch's CPU attention implementations.
Counts include views and backward, and exclude cache warmup and the optimizer.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from bench.training_revision import fingerprint
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_rollout import CollectStats


class Dispatches(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func)] += 1
        return func(*args, **(kwargs or {}))

    def result(self) -> dict:
        return dict(count=self.ops.total(), operations=dict(self.ops.most_common()))


def recipe() -> HistoryPPOConfig:
    return HistoryPPOConfig(
        seed=2026120701, num_envs=8, steps_per_update=160, minibatch_matches=2,
        num_threads=1, torch_threads=1, epochs=1, snapshot_updates=0, snapshot_greedy=True,
        width=32, layers=4, heads=4, action_width=32, fusion_width=64,
        critic_width=64, critic_layers=4, negative_slope=0.01, hidden_norm=True,
        private_hidden=32, private_layers=3, trunk_hidden=64, private_decoder_layers=3,
        private_query_slots=4, round_summary_tokens=4, round_summary_layers=2,
        private_obs_mode="full", private_rank_layers=4, private_rank_width=32,
        private_rank_heads=4, candidate_rank_readout=True, candidate_afterstate=True,
        candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
        candidate_router_slots=8, critic_seat_identity=True, learner_chosen_response=True,
        response_mode="auxiliary", aux_heads="next,belief,outcome,lead",
        causal_sdpa=True, rollout_kv_cache=True, rollout_paged_cache=True, rollout_page_span=True,
        rollout_batched_attention=True, rollout_wide_projection=True, rollout_decoder_kv_cache=True,
        rollout_compact_snapshot_kv=True, rollout_snapshot_decoder_kv_cache=True,
        batch_snapshot_policies=True, batch_snapshot_encoder=True,
        learner_batched_attention=True, learner_length_groups=2)


def measure(output: Path) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with redirect_stdout(sys.stderr):  # Keep the precision diagnostic out of the JSON result.
        trainer = HistoryTrainer(recipe(), output)
    for _ in range(2):
        trainer.population.snapshot(0)
    collector = trainer.collector
    # Train once so both snapshots and the current learner subsequently act,
    # and gradients flow through weights initialized at (or near) zero.
    trainer.update()
    with collector.frozen_weights():
        collector.collect(trainer.config.steps_per_update)
        collector.policy_decisions.clear()
        collector.choice_log = []
        stats = CollectStats()
        with Dispatches() as sample:
            collector.step(stats)
    decisions = collector.policy_decisions.copy()
    assert len(decisions) >= 2 and 0 in decisions
    trainer.learn_summary()
    rows = next(trainer.minibatches())
    data = trainer.buffer.compact()
    assert data["round"][rows].max() > 0
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    trainer.critic_optimizer.zero_grad(set_to_none=True)
    with Dispatches() as learn:
        terms = trainer.backward_minibatch(rows)
    gradients = [p.grad for model in (trainer.actor, trainer.critic) for p in model.parameters()]
    return dict(sample=sample.result(), learner=learn.result(), decisions_by_policy=decisions,
                minibatch_rows=len(rows), candidates=int(data["cand_count"][rows].sum()),
                max_round=int(data["round"][rows].max()), choices=fingerprint(collector.choice_log),
                rollout=fingerprint(data),
                loss=fingerprint(terms), gradients=fingerprint(gradients))


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(measure(Path(directory)), indent=2))
