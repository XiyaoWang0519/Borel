"""Bucketed CUDA graphs of the learner's rollout decision forward.

The CPU tests cover the buckets and the option's validation. The CUDA tests
run the trainer's collector with ``rollout_decision_graphs`` on an actor with
the live recipe's structure (private MLP, three-layer private decoder over the
decoder K/V cache, trunk, factored scorer with afterstate and context) and
compare every graph result with the eager forward of the same inputs.
"""
import numpy as np
import pytest
import torch

from train.history_config import RESUME_OVERRIDES
from train.history_decision_graphs import (DecoderDecisionGraphs, candidate_bucket,
                                           row_bucket, span_bucket)
from train.history_model import HistoryActor, HistoryPolicyConfig
from train.history_ppo import HistoryPPOConfig, HistoryTrainer, build_parser, config_from_args

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ACTOR = dict(width=32, layers=1, heads=4, max_rounds=16,
             private_decoder_layers=3, private_query_slots=4,
             private_obs_mode="card_counter_tribute",
             private_hidden=64, private_layers=3, trunk_hidden=96,
             action_width=32, fusion_width=80, negative_slope=0.01, hidden_norm=True,
             candidate_afterstate=True, candidate_context=True)
RECIPE = dict(response_mode="auxiliary", aux_heads="next,belief,outcome,lead",
              obs_mask_warmup_updates=0, critic_seat_identity=True,
              causal_sdpa=True, rollout_kv_cache=True, rollout_paged_cache=True,
              rollout_page_span=True, rollout_batched_attention=True,
              rollout_wide_projection=True, rollout_prefill_learner_cache=True,
              rollout_decoder_kv_cache=True, factor_scorer_input=True,
              learner_batched_attention=True, learner_length_groups=2,
              num_envs=16, steps_per_update=24, minibatch_matches=4, epochs=1, seed=5)


def test_buckets():
    assert [candidate_bucket(c) for c in (1, 256, 257, 2048, 2049, 8192, 8193, 16384)] == [
        256, 256, 512, 2048, 3072, 8192, 10240, 16384]
    assert [row_bucket(n) for n in (1, 47, 48, 95, 128)] == [48, 48, 96, 96, 144]
    assert [span_bucket(s) for s in (1, 128, 129, 640)] == [128, 128, 256, 640]
    for n in range(1, 300):
        assert row_bucket(n) > n and row_bucket(n) % 48 == 0


def test_option_validation_and_resume_override():
    assert "rollout_decision_graphs" in RESUME_OVERRIDES
    with pytest.raises(ValueError, match="rollout_decision_graphs"):
        HistoryPPOConfig(rollout_kv_cache=True, rollout_decision_graphs=True)
    with pytest.raises(ValueError, match="rollout_decision_graphs"):
        HistoryPPOConfig(rollout_kv_cache=True, rollout_paged_cache=True,
                         rollout_private_graphs=True, rollout_decision_graphs=True)
    config = config_from_args(build_parser().parse_args(
        ["--output", "unused", "--rollout-kv-cache", "--rollout-paged-cache",
         "--rollout-decision-graphs"]))
    assert config.rollout_decision_graphs
    assert not HistoryPPOConfig().rollout_decision_graphs


def test_needs_a_cuda_actor():
    actor = HistoryActor(HistoryPolicyConfig(**ACTOR))
    with pytest.raises(ValueError, match="CUDA"):
        DecoderDecisionGraphs(actor)


@CUDA
def test_collector_graphs_match_eager_forward(tmp_path, monkeypatch):
    diffs, calls = [], []
    graph_log_probs = DecoderDecisionGraphs.log_probs

    def checked(self, inputs, encoded):
        out = graph_log_probs(self, inputs, encoded)
        with torch.no_grad():
            eager = self.actor.candidate_log_probs(inputs, encoded=encoded)
        assert out.shape == eager.shape and out.dtype == torch.float32
        diffs.append(float((out - eager).abs().max()))
        calls.append(dict(self.stats))
        return out

    monkeypatch.setattr(DecoderDecisionGraphs, "log_probs", checked)
    config = HistoryPPOConfig(**ACTOR, **RECIPE, rollout_decision_graphs=True)
    trainer = HistoryTrainer(config, tmp_path / "run", device="cuda")
    with torch.no_grad():
        # Spread the scores so the comparison is not of near-uniform values.
        trainer.actor.fusion[-1].weight.mul_(50.0)
    trainer.collector.collect(48, version=0)
    graphs = trainer.collector.learner_graphs
    assert graphs is not None and graphs.stats["captures"] > 0 and graphs.stats["hits"] > 0
    assert max(diffs) < 2e-5, max(diffs)

    # In-place weight changes between collections are read through the
    # retained storage; the graphs stay and keep matching the eager forward.
    captures, hits = graphs.stats["captures"], graphs.stats["hits"]
    metrics = graphs.metrics()
    assert set(metrics["entry_families"]) == {"state", "cand"}
    # One shared set of buffers, not one per graph.
    assert metrics["buffer_bytes"] < 64 << 20, metrics["buffer_bytes"]
    with torch.no_grad():
        for parameter in trainer.actor.parameters():
            parameter.mul_(1.01)
    diffs.clear()
    trainer.collector.collect(24, version=1)
    assert graphs.stats["invalidations"] == 0 and graphs.stats["hits"] > hits
    assert max(diffs) < 2e-5, max(diffs)
    assert graphs.stats["captures"] >= captures

    # Replacing a parameter's storage invalidates every graph.
    with torch.no_grad():
        trainer.actor.fusion[-1].weight.data = trainer.actor.fusion[-1].weight.data.clone()
    trainer.collector.collect(4, version=2)
    assert graphs.stats["invalidations"] == 1
    assert "learner_decision" in trainer.collector.graph_metrics()


@CUDA
def test_trainer_update_with_graphs_keeps_ratio_one(tmp_path):
    config = HistoryPPOConfig(**ACTOR, **RECIPE, rollout_decision_graphs=True)
    trainer = HistoryTrainer(config, tmp_path / "run", device="cuda")
    trainer.collector.collect(96, version=0)
    samples = trainer.buffer.finalize(trainer.refresh_values(), config.gamma, config.gae_lambda)
    assert samples > 0
    deviations = [float(trainer.minibatch_loss(rows)["ratio_deviation"])
                  for rows in trainer.minibatches()]
    assert deviations and max(deviations) < 1e-5, max(deviations)
    assert np.isfinite(trainer.buffer.compact()["logp"]).all()
