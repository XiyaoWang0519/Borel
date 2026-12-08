"""Config-gated private-query/reader fusion (``private_fusion``).

The default ("sum") must leave the architecture record, the parameters and
the outputs of the current lineage bitwise untouched. The "split" arm adds
only a trailing ``reader_norm`` LayerNorm, reuses ``attention_norm`` as the
q_proj input norm and fuses the reader output under its own gain, fixing the
query-dominated fusion of docs/reports/qknorm-fusion-isolation-2026-10-16.md
and private-attention-audit-checkpoints-2026-10-18.md.
"""

import pytest
import torch

from eval.private_attention_audit import batch_inputs, capture, collect_sample
from train.history_model import (DecisionInputs, HistoryPolicyConfig, MatchGroup, StreamBatch,
                                 checkpoint_payload, config_record, fresh_player,
                                 load_history_checkpoint, save_history_checkpoint)
from train.history_ppo import build_parser, config_from_args

BASE = dict(width=32, layers=1, heads=4)


@pytest.fixture(scope="module")
def sample():
    actor, _ = fresh_player(HistoryPolicyConfig(**BASE), 3)
    return collect_sample(actor, envs=3, steps=160, seed=5, matches=3, minibatch_matches=3,
                          rows_per_match=20)


def old_fusion(actor, query, attended):
    """The pre-refactor sum fusion, written out inline."""
    state = actor.attention_norm(query + attended)
    return actor.output_norm(state + actor.feed_forward(state))


def manual_fusion(actor, query, attended):
    """The split formula, written out inline."""
    reading = actor.attention_norm(query)
    state = reading + actor.reader_norm(attended)
    return actor.output_norm(state + actor.feed_forward(state))


def grouped(inputs):
    """A copy of ``inputs`` with matches split into two length groups."""
    matches = torch.unique(inputs.match_index)
    groups = []
    for picked in (matches[::2], matches[1::2]):
        if not len(picked):
            continue
        rows = torch.isin(inputs.match_index, picked).nonzero(as_tuple=True)[0]
        local = torch.searchsorted(picked, inputs.match_index[rows])
        groups.append(MatchGroup(matches=picked, rows=rows, local_match=local,
                                 tokens=int(inputs.streams.tokens.shape[1])))
    clone = DecisionInputs(streams=inputs.streams, match_index=inputs.match_index,
                           prefix=inputs.prefix, obs=inputs.obs, seat=inputs.seat,
                           cand=inputs.cand, offsets=inputs.offsets,
                           match_groups=groups)
    return clone


def per_decision(inputs):
    """One stream per decision, for the batched-private-attention path."""
    s, n = inputs.streams, inputs.decisions
    return DecisionInputs(streams=StreamBatch(s.tokens[inputs.match_index],
                                              s.rounds[inputs.match_index],
                                              s.phases[inputs.match_index],
                                              s.lengths[inputs.match_index]),
                          match_index=torch.arange(n), prefix=inputs.prefix,
                          obs=inputs.obs, seat=inputs.seat, cand=inputs.cand,
                          offsets=inputs.offsets, one_decision_per_stream=True)


def test_default_record_and_parameters_unchanged():
    config = HistoryPolicyConfig(**BASE)
    assert config.private_fusion == "sum"
    assert "private_fusion" not in config_record(config)
    actor, _critic = fresh_player(config, 0)
    assert actor.reader_norm is None
    assert not any(key.startswith("reader_norm.") for key in actor.state_dict())
    payload = checkpoint_payload(actor, _critic, lineage="x", seed=0)
    assert "private_fusion" not in payload["model_config"]
    with pytest.raises(ValueError, match="private_fusion"):
        HistoryPolicyConfig(**BASE, private_fusion="rms")


def test_sum_outputs_bitwise_on_every_path(sample):
    """The default arm is the old computation, written out inline."""
    actor, _ = fresh_player(HistoryPolicyConfig(**BASE), 2)
    inputs = batch_inputs(sample[0])
    with torch.no_grad():
        query = actor.private(inputs.obs.float()) + actor.seat(inputs.seat)
        encoded = actor.encode_batch(inputs.streams)
        keys, values = actor.project_keys_values(encoded)
        # plain (per-match loop over encoded streams)
        attended = actor._attend_encoded(query, encoded, inputs.match_index, inputs.prefix,
                                         False)
        want = old_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, inputs), want)
        assert torch.equal(actor.decision_states(encoded, inputs), want)
        # batched match attention (several decisions per match, one padded call)
        actor.batched_match_attention = True
        attended = actor._attend_by_match(query, keys, values, inputs.match_index,
                                          inputs.prefix)
        want = old_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, inputs), want)
        actor.batched_match_attention = False
        # length-grouped learner encode
        grouped_inputs = grouped(inputs)
        attended = actor._attend_length_groups(query, grouped_inputs)
        want = old_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, grouped_inputs), want)
        # batched private attention (one decision per stream)
        each = per_decision(inputs)
        each_keys, each_values = actor.project_keys_values(actor.encode_batch(each.streams))
        allowed = torch.arange(each.streams.tokens.shape[1] + 1)[None] <= each.prefix[:, None]
        actor.batched_private_attention = True
        attended = actor._attend_independent(query, each_keys, each_values, allowed)
        want = old_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, each), want)
        actor.batched_private_attention = False
        # windowed control
        windowed, _ = fresh_player(HistoryPolicyConfig(**BASE, window=8), 2)
        query = windowed.private(inputs.obs.float()) + windowed.seat(inputs.seat)
        stream, lengths = windowed._windowed(inputs)
        keys, values = windowed.project_keys_values(stream)
        allowed = torch.arange(stream.shape[1])[None] <= lengths[:, None]
        attended = windowed._attend(query, keys, values, allowed)
        want = old_fusion(windowed, query, attended)
        assert torch.equal(windowed.decision_states(None, inputs), want)


@pytest.mark.parametrize("qk", ["none"])
def test_split_decision_states_equal_the_manual_formula(qk, sample):
    actor, _ = fresh_player(HistoryPolicyConfig(**BASE, private_fusion="split",
                                                private_qk_norm=qk), 4)
    inputs = batch_inputs(sample[0])
    with torch.no_grad():
        query = actor.private_query(inputs)
        reading = actor.attention_norm(query)
        # plain path
        encoded = actor.encode_batch(inputs.streams)
        keys, values = actor.project_keys_values(encoded)
        attended = actor._attend_encoded(reading, encoded, inputs.match_index,
                                         inputs.prefix, False)
        want = manual_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, inputs), want)
        assert torch.equal(actor.decision_states(encoded, inputs), want)
        # batched match attention
        actor.batched_match_attention = True
        attended = actor._attend_by_match(reading, keys, values, inputs.match_index,
                                          inputs.prefix)
        want = manual_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, inputs), want)
        actor.batched_match_attention = False
        # length groups
        grouped_inputs = grouped(inputs)
        attended = actor._attend_length_groups(reading, grouped_inputs)
        want = manual_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, grouped_inputs), want)
        # batched private attention
        each = per_decision(inputs)
        each_keys, each_values = actor.project_keys_values(actor.encode_batch(each.streams))
        allowed = torch.arange(each.streams.tokens.shape[1] + 1)[None] <= each.prefix[:, None]
        actor.batched_private_attention = True
        attended = actor._attend_independent(reading, each_keys, each_values, allowed)
        want = manual_fusion(actor, query, attended)
        assert torch.equal(actor.decision_states(None, each), want)
        actor.batched_private_attention = False
        # the audit's explicit recomputation agrees (it uses the same methods)
        assert capture(actor, inputs)["state_error"] < 1e-5


def test_cli_config_and_checkpoint_round_trip(tmp_path):
    assert config_from_args(build_parser().parse_args(["--output", "x"])).private_fusion == "sum"
    args = build_parser().parse_args(
        ["--output", "x", "--private-fusion", "split", "--private-qk-norm", "qk"])
    config = config_from_args(args)
    assert config.private_fusion == "split"
    assert config.policy_config().private_fusion == "split"
    assert config.policy_config().private_qk_norm == "qk"
    actor, critic = fresh_player(HistoryPolicyConfig(**BASE, private_fusion="split",
                                                     private_qk_norm="qk"), 8)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.01)
    path = tmp_path / "x.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="ab", seed=8))
    loaded, _, payload = load_history_checkpoint(path)
    assert payload["model_config"]["private_fusion"] == "split"
    assert payload["model_config"]["private_qk_norm"] == "qk"
    assert loaded.config.private_fusion == "split"
    for key, value in actor.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
