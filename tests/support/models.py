"""Small model variants, distributed training settings and evaluation checkpoints."""
from __future__ import annotations

from dataclasses import replace

import torch

from tests.helpers import small_trainer
from train.history_config import HistoryPPOConfig
from train.history_model import (
    HistoryPolicyConfig,
    checkpoint_payload,
    fresh_player,
    save_history_checkpoint,
)

SMALL_TRUNK = dict(width=32, layers=1, heads=4, private_decoder_layers=2, private_query_slots=2,
             private_hidden=80, private_layers=3, trunk_hidden=112,
             action_width=24, fusion_width=96, critic_width=64, critic_layers=3)
TRUNK_HEADS = dict(response_mode="auxiliary", aux_heads="next,belief,outcome")
BASE = dict(width=32, layers=1, heads=4, max_rounds=4, action_width=16, fusion_width=24,
            critic_width=16, critic_layers=1, private_decoder_layers=1, private_query_slots=2,
            private_hidden=32, private_layers=2, trunk_hidden=64, negative_slope=0.01,
            hidden_norm=True, candidate_afterstate=True, candidate_router_rounds=2,
            candidate_router_width=32, candidate_router_heads=4, candidate_router_slots=4)
RANK = dict(private_rank_layers=2, private_rank_width=16, private_rank_heads=4,
            candidate_rank_readout=True)


def rank_config(**overrides) -> HistoryPolicyConfig:
    return HistoryPolicyConfig(**(BASE | RANK | overrides))


def nontrivial(actor):
    """Move every zero- or small-initialized piece off its start so each path is exercised."""
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        actor.trunk[-1].weight.copy_(torch.randn(actor.trunk[-1].weight.shape,
                                                 generator=generator) * 0.05)
        actor.candidate_router.g_b.fill_(0.4)
        actor.candidate_router.g_x.fill_(0.3)
        actor.candidate_router.score_head[-1].weight.mul_(20)
        for layer in actor.rank_encoder.layers:
            for table in (layer.B_seq, layer.B_power_rel):
                table.copy_(torch.randn(table.shape, generator=generator) * 0.5)
        if actor.cand_rank_gate is not None:
            actor.cand_rank_gate.fill_(0.7)
            actor.cand_rank_norm.bias.copy_(torch.randn(actor.cand_rank_norm.bias.shape,
                                                        generator=generator))
    return actor


def rank_actor(seed=17, **overrides):
    return nontrivial(fresh_player(rank_config(**overrides), seed)[0])


def small_config(**overrides) -> HistoryPPOConfig:
    return small_trainer(**({"updates": 2, "snapshot_updates": 1} | overrides))


EVAL_SMALL = HistoryPolicyConfig(width=32, layers=1, heads=4)


def make_checkpoint(tmp_path, **overrides):
    actor, critic = fresh_player(replace(EVAL_SMALL, **overrides), seed=17)
    ckpt = tmp_path / "actor.pt"
    save_history_checkpoint(ckpt, checkpoint_payload(actor, critic, lineage="test", seed=17))
    return ckpt, actor
