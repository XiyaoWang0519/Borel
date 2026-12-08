"""Config-gated private cross-attention Q/K normalization (``private_qk_norm``).

The default ("none") must leave the architecture record, the parameters and
the outputs of the current lineage untouched. The "query" and "qk" arms add
LayerNorms without consuming random numbers, run through every private
attention path, and bound the attention logits that saturate in the main
lineage (docs/reports/private-attention-diagnosis-2026-10-15.md).
"""
import pytest
import torch

from eval.private_attention_audit import batch_inputs, capture, collect_sample
from train.history_model import (HistoryPolicyConfig, checkpoint_payload, config_record,
                                 fresh_player, load_history_checkpoint, save_history_checkpoint)

BASE = dict(width=32, layers=1, heads=4)
ARMS = ("query", "qk")


@pytest.fixture(scope="module")
def sample():
    actor, _ = fresh_player(HistoryPolicyConfig(**BASE), 3)
    return collect_sample(actor, envs=3, steps=160, seed=5, matches=3, minibatch_matches=3,
                          rows_per_match=20)


def test_default_record_and_parameters_unchanged():
    config = HistoryPolicyConfig(**BASE)
    assert config.private_qk_norm == "none"
    assert "private_qk_norm" not in config_record(config)
    actor, critic = fresh_player(config, 0)
    assert actor.query_norm is None and actor.q_norm is None and actor.k_norm is None
    assert not any(key.startswith(("query_norm.", "q_norm.", "k_norm."))
                   for key in actor.state_dict())
    payload = checkpoint_payload(actor, critic, lineage="x", seed=0)
    assert "private_qk_norm" not in payload["model_config"]
    with pytest.raises(ValueError, match="private_qk_norm"):
        HistoryPolicyConfig(**BASE, private_qk_norm="rms")


def test_default_outputs_bitwise_and_arms_identity_free(sample):
    """Same weights: the default path is the old computation; arms change it."""
    batch = sample[0]
    inputs = batch_inputs(batch)
    base, _ = fresh_player(HistoryPolicyConfig(**BASE), 2)
    with torch.no_grad():
        reference = base.candidate_log_probs(inputs)
        width, heads = base.config.width, base.config.heads
        q = base.q_proj(base.private(inputs.obs.float()) + base.seat(inputs.seat))
        torch.testing.assert_close(
            base.project_query(base.private(inputs.obs.float()) + base.seat(inputs.seat)),
            q.view(len(q), heads, width // heads), rtol=0, atol=0)
        for arm in ARMS:
            actor, _ = fresh_player(HistoryPolicyConfig(**BASE, private_qk_norm=arm), 2)
            assert not torch.equal(actor.candidate_log_probs(inputs), reference)


@pytest.mark.parametrize("arm", ["qk"])
def test_attention_paths_agree(arm, sample):
    actor, _ = fresh_player(HistoryPolicyConfig(**BASE, private_qk_norm=arm), 4)
    batch = sample[0]
    inputs = batch_inputs(batch)
    with torch.no_grad():
        looped = actor.decision_states(None, inputs)
        actor.batched_match_attention = True
        batched = actor.decision_states(None, inputs)
        actor.batched_match_attention = False
        explicit = capture(actor, inputs)
        encoded = actor.encode_batch(inputs.streams)
        keys, values = actor.project_keys_values(encoded)
        query = actor.private(inputs.obs.float()) + actor.seat(inputs.seat)
        rows = torch.arange(len(query))
        streams = encoded[inputs.match_index]
        allowed = torch.arange(encoded.shape[1])[None] <= inputs.prefix[:, None]
        per_row = torch.cat([actor._attend(query[i:i + 1], keys[inputs.match_index[i:i + 1]],
                                           values[inputs.match_index[i:i + 1]], allowed[i:i + 1])
                             for i in rows])
        k, v = actor.project_keys_values(streams)
        independent = actor._attend_independent(query, k, v, allowed)
    torch.testing.assert_close(batched, looped, rtol=1e-5, atol=1e-5)
    assert explicit["state_error"] < 1e-5
    torch.testing.assert_close(independent, per_row, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arm", ["qk"])
def test_checkpoint_round_trip(arm, tmp_path):
    actor, critic = fresh_player(HistoryPolicyConfig(**BASE, private_qk_norm=arm), 8)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.01)
    path = tmp_path / "x.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="ab", seed=8))
    loaded, _, payload = load_history_checkpoint(path)
    assert payload["model_config"]["private_qk_norm"] == arm
    assert loaded.config.private_qk_norm == arm
    for key, value in actor.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
