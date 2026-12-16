"""15-rank structured private frontend and candidate rank readout (``--private-rank-layers``,
``--candidate-rank-readout``; train/history_rank_encoder.py).

Covers the plan's acceptance list (docs/reports/rank-field-frontend-plan-2026-12-06.md):
default off is the unchanged model; the observation split is lossless at every level and
mask; power order matches the engine; candidate rank weights and the pass mask; the
fail-closed scorer contract; scalar, cached, learner and merged snapshot paths agree;
gradients reach every new parameter; a Route A + router trainer trains, saves, slims and
resumes; the unsupported fast paths refuse. CUDA cases skip on a CPU host.
"""
from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

import gd
import numpy as np
import pytest
import torch

from eval.duplicate import generate_deals
from eval.tribute import generate_tribute_deals
from eval.history_policy import HistoryPolicy
from eval.steering import steer_actor
from test_history_candidate_router_integration import position, real_step
from test_history_snapshot_batch import _DecoderStep, _merged_decoder
from test_history_snapshot_offload import MERGED, comparable, device_of, run_collector
from train import history_rank_encoder as hre
from train.history_config import RESUME_OVERRIDES, build_parser, config_from_args
from train.history_decoder import mask_public_obs
from train.history_inference import BatchedHistoryCache
from train.history_model import (HistoryPolicyConfig, checkpoint_payload, config_record,
                                 fresh_player, load_history_checkpoint, save_history_checkpoint,
                                 segment_log_softmax)
from train.history_paged_cache import PagedHistoryCache
from train.history_population import copy_actor, weights_digest
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_snapshot_batch import SnapshotHeads

pytestmark = pytest.mark.usefixtures("single_thread", "no_tf32")

ATOL = 3e-5
NEW_FIELDS = ("private_rank_layers", "private_rank_width", "private_rank_heads",
              "candidate_rank_readout")
BASE = dict(width=32, layers=1, heads=4, max_rounds=4, action_width=16, fusion_width=24,
            critic_width=16, critic_layers=1, private_decoder_layers=1, private_query_slots=2,
            private_hidden=32, private_layers=2, trunk_hidden=64, negative_slope=0.01,
            hidden_norm=True, candidate_afterstate=True, candidate_router_rounds=2,
            candidate_router_width=32, candidate_router_heads=4, candidate_router_slots=4)
RANK = dict(private_rank_layers=2, private_rank_width=16, private_rank_heads=4,
            candidate_rank_readout=True)
ROUTE_A = dict(round_summary_tokens=4)


def close(actual, expected, atol=ATOL):
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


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


def scored(actor, inputs):
    """``candidate_outputs`` logits through the documented two-call contract."""
    rank_out = actor.rank_out()
    state = actor.decision_states(None, inputs, rank_out=rank_out)
    return actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                   obs=inputs.obs,
                                   rank_tokens=actor.rank_tokens(rank_out))[0]


def real_positions(policy, count=6, seed=17):
    deals = generate_deals(count, seed) + generate_tribute_deals(2, seed)
    return [position(policy, deal) for deal in deals]


def synthetic_obs(level: int, rows: int, seed: int) -> torch.Tensor:
    """Random 0/1 observations with valid level one-hots: every position carries a value."""
    rng = np.random.default_rng(seed)
    obs = (rng.random((rows, gd.OBS_DIM)) < 0.35).astype(np.uint8)
    obs[:, 748:787] = 0
    obs[:, 748 + level] = 1
    obs[np.arange(rows), 761 + rng.integers(0, 13, rows)] = 1
    obs[np.arange(rows), 774 + rng.integers(0, 13, rows)] = 1
    return torch.as_tensor(obs)


# ---- 1. default off -----------------------------------------------------------------------

def _digest(module) -> str:
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# Recorded at baed63f (before the rank frontend existed), CPU generator, seed 7.
# Critic uses only Linear/LayerNorm so its SHA-256 is identical across arm64 and x86_64;
# actor includes TransformerEncoderLayer whose float init can vary by 1 ULP across CPU arches.
LEGACY_SMALL = dict(width=16, layers=1, heads=4, action_width=8, fusion_width=8, critic_width=8)
ROUTE_A_ROUTER = dict(width=32, layers=1, heads=4, action_width=16, fusion_width=24,
                      critic_width=16, critic_layers=1, max_rounds=4, private_decoder_layers=1,
                      round_summary_tokens=4, candidate_router_rounds=4,
                      candidate_router_width=32, candidate_router_heads=4,
                      candidate_router_slots=4, private_hidden=32, trunk_hidden=64)
BAED63F_CRITIC_INIT = {
    "legacy": "53d87c7b685de382dde1b1c42d1396a9371c00afcfac0955bfa777b21bed753d",
    "route_a": "fe55f4cb0a7e5598ceb390c662d2ab299b00ae7a140f12cd18ac309d9af26cdb",
}


@pytest.mark.parametrize("name, config", [("legacy", LEGACY_SMALL), ("route_a", ROUTE_A_ROUTER)])
def test_default_off_initialization_is_unchanged(name, config):
    actor, critic = fresh_player(HistoryPolicyConfig(**config), 7)
    explicit = dict(config, private_rank_layers=0, candidate_rank_readout=False)
    actor2, critic2 = fresh_player(HistoryPolicyConfig(**explicit), 7)
    assert _digest(critic) == BAED63F_CRITIC_INIT[name]
    assert (_digest(actor), _digest(critic)) == (_digest(actor2), _digest(critic2))
    assert actor.rank_encoder is None and actor.cand_rank_proj is None
    assert actor.private is not None
    assert not any(k.startswith(("rank_encoder.", "cand_rank_")) for k in actor.state_dict())


def test_default_off_record_cli_and_resume_contract():
    record = config_record(HistoryPolicyConfig(**BASE))
    assert not set(NEW_FIELDS) & set(record)
    assert HistoryPolicyConfig(**record) == HistoryPolicyConfig(**BASE)
    on = config_record(rank_config())
    assert {k: on[k] for k in NEW_FIELDS} == RANK
    assert HistoryPolicyConfig(**on) == rank_config()
    assert not set(NEW_FIELDS) & RESUME_OVERRIDES
    args = build_parser().parse_args(["--output", "x"])
    assert not set(NEW_FIELDS) & set(config_record(config_from_args(args).policy_config()))
    args = build_parser().parse_args([
        "--output", "x", "--private-hidden", "32", "--trunk-hidden", "64",
        "--private-decoder-layers", "1", "--candidate-router-rounds", "2",
        "--private-rank-layers", "4", "--private-rank-width", "192",
        "--private-rank-heads", "8", "--candidate-rank-readout"])
    policy = config_from_args(args).policy_config()
    assert (policy.private_rank_layers, policy.private_rank_width, policy.private_rank_heads,
            policy.candidate_rank_readout) == (4, 192, 8, True)


@pytest.mark.parametrize("overrides, message", [
    (dict(private_rank_layers=-1), "must not be negative"),
    (dict(private_hidden=0, trunk_hidden=0), "requires private_hidden"),
    (dict(private_rank_width=18), "divisible"),
    (dict(private_rank_heads=0), "positive"),
    (dict(candidate_rank_readout=True, private_rank_layers=0), "candidate_rank_readout requires"),
    (dict(candidate_router_rounds=0), "candidate_rank_readout requires"),
])
def test_invalid_configurations_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        HistoryPolicyConfig(**(BASE | RANK | overrides))
    with pytest.raises(ValueError, match=message):
        HistoryPPOConfig(**(BASE | RANK | overrides))


def test_botzone_export_accepts_the_rank_field(tmp_path):
    # The NumPy Botzone actor implements the rank frontend since Dec 8, 2026 (parity in
    # tests/test_botzone.py); without the private trunk it is still refused.
    from eval.botzone.export import export
    from eval.botzone.numpy_actor import validate_architecture

    no_router = rank_config(candidate_router_rounds=0, candidate_rank_readout=False)
    validate_architecture(config_record(no_router))
    actor, critic = fresh_player(no_router, 1)
    path = tmp_path / "rank.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="rank", seed=1))
    export(path, tmp_path / "out.npz")
    assert (tmp_path / "out.npz").exists()
    record = config_record(no_router)
    record["private_hidden"] = 0
    with pytest.raises(ValueError, match="rank field"):
        validate_architecture(record)


# ---- 2. lossless observation split ---------------------------------------------------------

def test_planes_and_global_partition_the_observation():
    assert hre.CARD_PLANE_STARTS[:12] == tuple(range(0, 648, 54))
    assert hre.CARD_PLANE_STARTS[12:] == (805, 859, 968, 1022, 1122, 1176, 1276, 1330,
                                          1439, 1501, 1563, 1625, 1687, 1741, 1795)
    joined = np.sort(np.concatenate((hre.CARD_INDEX, hre.GLOBAL_INDEX)))
    assert np.array_equal(joined, np.arange(gd.OBS_DIM))
    assert (len(hre.CARD_INDEX), len(hre.GLOBAL_INDEX)) == (27 * 54, 391)


@pytest.mark.parametrize("mode", ["full", "card_counter_tribute", "card_counter"])
def test_split_is_lossless_at_every_level_and_mask(mode):
    for level in range(13):
        raw = synthetic_obs(level, 24, seed=level)
        obs = mask_public_obs(raw, mode)
        nat, bj, rj, glob, round_level = hre.rank_features(obs)
        assert nat.shape == (24, 13, 138) and bj.shape == rj.shape == (24, 27)
        assert glob.shape == (24, 391)
        assert torch.equal(hre.compose_obs(nat, bj, rj, glob), obs)
        assert torch.equal(round_level, torch.full((24,), level))
        planes = hre.card_planes(obs)
        hearts = planes[:, :, :52].reshape(24, 27, 13, 4)[..., 1].transpose(1, 2)
        wild = nat[:, :, 108:135]
        assert torch.equal(wild[:, level], hearts[:, level])
        others = [r for r in range(13) if r != level]
        assert not wild[:, others].any()
        assert torch.equal(nat[:, :, 135:], obs[:, 748:787].reshape(24, 3, 13).transpose(1, 2))
        assert torch.equal(bj, planes[:, :, 52]) and torch.equal(rj, planes[:, :, 53])


def test_real_observations_round_trip_with_jokers_and_tributes():
    policy = HistoryPolicy(fresh_player(rank_config(), 3)[0])
    seen_jokers = seen_tribute = False
    for _, inputs in real_positions(policy, count=8):
        obs = inputs.obs.float()
        nat, bj, rj, glob, level = hre.rank_features(obs)
        assert torch.equal(hre.compose_obs(nat, bj, rj, glob), obs)
        assert torch.equal(bj[:, 0], obs[:, 52]) and torch.equal(rj[:, 1], obs[:, 54 + 53])
        seen_jokers |= bool(bj[:, :2].any() or rj[:, :2].any())
        seen_tribute |= bool(obs[:, 1439:1687].any())
        assert int(level) == int(obs[0, 748:761].argmax())
    assert seen_jokers and seen_tribute


# ---- 3. power order -----------------------------------------------------------------------

def test_power_table_matches_the_engine_for_every_level():
    for level in range(13):
        for rank in range(15):
            assert hre.POWER_TABLE[level, rank] == gd.power(rank, level)
        assert sorted(hre.POWER_TABLE[level]) == list(range(15))
        bucket = hre.POWER_REL_BUCKET[level]
        for i in range(16):
            for j in range(16):
                expected = (29 if 15 in (i, j) else
                            gd.power(i, level) - gd.power(j, level) + 14)
                assert bucket[i, j] == expected
    encoder = fresh_player(rank_config(), 1)[0].rank_encoder
    assert torch.equal(encoder.power_table, torch.as_tensor(hre.POWER_TABLE))
    # Constant tables are not checkpoint state.
    assert not any(k.endswith(("card_index", "global_index", "power_table", "power_rel_bucket"))
                   for k in encoder.state_dict())


# ---- 4. candidate rank weights and readout --------------------------------------------------

def cand_of(*cards):
    """One candidate vector [154] holding ``cards`` (card ids, a repeated id is the 2nd copy)."""
    vector = torch.zeros(154, dtype=torch.uint8)
    for card in cards:
        vector[card + (54 if vector[card] else 0)] = 1
    return vector


def card(rank, suit):
    return rank * 4 + suit


def test_candidate_rank_weights_by_play_type():
    eights, fives = 6, 3
    plays = {
        "888+55": cand_of(card(eights, 0), card(eights, 1), card(eights, 2),
                          card(fives, 0), card(fives, 3)),
        "555+88": cand_of(card(fives, 0), card(fives, 1), card(fives, 2),
                          card(eights, 0), card(eights, 3)),
        "straight_flush": cand_of(*(card(r, 2) for r in range(4, 9))),
        "straight_with_wild": cand_of(card(0, 0), card(1, 1), card(2, 2), card(3, 3),
                                      card(11, 1)),
        "joker_bomb": cand_of(52, 52, 53, 53),
        "bomb_6": cand_of(*(card(9, s) for s in range(4)), card(9, 0), card(9, 1)),
        "pass": cand_of(),
    }
    top_idx, w, has_cards = hre.extract_cand_rank_weights(torch.stack(list(plays.values())))
    rows = dict(zip(plays, range(len(plays))))

    def weights(name):
        r = rows[name]
        return {int(i): float(x) for i, x in zip(top_idx[r], w[r]) if x > 0}

    assert weights("888+55") == pytest.approx({eights: 0.6, fives: 0.4})
    assert weights("555+88") == pytest.approx({fives: 0.6, eights: 0.4})
    assert weights("straight_flush") == pytest.approx({r: 0.2 for r in range(4, 9)})
    assert weights("straight_with_wild") == pytest.approx({0: .2, 1: .2, 2: .2, 3: .2, 11: .2})
    assert weights("joker_bomb") == pytest.approx({13: 0.5, 14: 0.5})
    assert weights("bomb_6") == pytest.approx({9: 1.0})
    assert weights("pass") == {} and not w[rows["pass"]].any()
    assert has_cards[:, 0].tolist() == [1, 1, 1, 1, 1, 1, 0]
    assert w.dtype == torch.float32


def test_top_five_ranks_hold_every_card_of_every_legal_candidate():
    policy = HistoryPolicy(fresh_player(rank_config(), 3)[0])
    count = 0
    for _, inputs in real_positions(policy, count=10, seed=29):
        cand = inputs.cand
        top_idx, w, has_cards = hre.extract_cand_rank_weights(cand)
        cards = cand[:, :108].float().sum(-1)
        counts = cand[:, :54].float() + cand[:, 54:108].float()
        rank_cnt = torch.cat((counts[:, :52].view(-1, 13, 4).sum(-1), counts[:, 52:]), -1)
        assert torch.equal(rank_cnt.gather(1, top_idx).sum(-1), cards)
        assert torch.equal(has_cards[:, 0], (cards > 0).float())
        assert torch.allclose(w.sum(-1), (cards > 0).float())
        count += len(cand)
    assert count > 100


def test_pass_adds_exactly_zero_even_with_a_norm_bias():
    actor = rank_actor()
    assert actor.cand_rank_norm.bias.abs().min() > 0
    policy = HistoryPolicy(actor)
    passes = plays = 0
    with torch.no_grad():
        for _, inputs in real_positions(policy, count=8):
            rank_out = []
            actor.decision_states(None, inputs, rank_out=rank_out)
            addon = hre.candidate_rank_addon(actor.cand_rank_proj(rank_out[0]), inputs.rows,
                                             inputs.cand, actor.cand_rank_norm,
                                             actor.cand_rank_gate)
            empty = inputs.cand[:, :108].sum(-1) == 0
            assert torch.equal(addon[empty], torch.zeros_like(addon[empty]))
            assert (addon[~empty].abs().sum(-1) > 0).all()
            passes += int(empty.sum())
            plays += int((~empty).sum())
    assert passes > 0 and plays > 0


def test_zero_gate_is_exactly_the_plain_router():
    actor = rank_actor()
    with torch.no_grad():
        actor.cand_rank_gate.zero_()
    policy = HistoryPolicy(actor)
    with torch.no_grad():
        for _, inputs in real_positions(policy, count=3):
            rank_out = []
            state = actor.decision_states(None, inputs, rank_out=rank_out)
            gated = actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                           obs=inputs.obs, rank_tokens=rank_out[0])
            actions = actor.action_tower(actor.candidate_features(inputs.cand, inputs.rows,
                                                                  inputs.obs))
            plain = actor.candidate_router(state, actions, inputs.rows, offsets=inputs.offsets)
            assert torch.equal(gated, plain)


@torch.no_grad()
def test_uint8_candidates_are_converted_once_per_forward(monkeypatch):
    actor = rank_actor().eval()
    step = _DecoderStep([(1, 4, 2)], seed=91)
    inputs = step.inputs_with_round(step.groups()[0], "cpu")
    assert len(step.cand) > len(step.obs)
    original = torch.Tensor.float
    calls = []

    def tracked(tensor, *args, **kwargs):
        # Include card and wild-count slices, which retain the candidate row count.
        if tensor.dtype == torch.uint8 and tensor.ndim == 2 and len(tensor) == len(step.cand):
            calls.append(tensor.shape)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", tracked)
    scored(actor, inputs)
    assert calls == [step.cand.shape]
    calls.clear()
    _merged_decoder(step, {1: actor}, "cpu")
    assert calls == [step.cand.shape]


def test_scorer_fails_closed_without_rank_tokens():
    actor = rank_actor()
    _, inputs = real_positions(HistoryPolicy(actor), count=1)[0]
    with torch.no_grad():
        state = actor.decision_states(None, inputs)
        with pytest.raises(ValueError, match="candidate_rank_readout requires rank_tokens"):
            actor.candidate_logits(state, inputs.cand, inputs.offsets, obs=inputs.obs)
        with pytest.raises(ValueError, match="candidate_rank_readout requires rank_tokens"):
            actor.candidate_outputs(state, inputs.cand, inputs.offsets, obs=inputs.obs)
    # Without the readout the rank tokens are optional.
    plain = rank_actor(candidate_rank_readout=False)
    with torch.no_grad():
        state = plain.decision_states(None, inputs)
        plain.candidate_logits(state, inputs.cand, inputs.offsets, obs=inputs.obs)


# ---- 5. paths agree ------------------------------------------------------------------------

def trainer_config(**overrides) -> HistoryPPOConfig:
    values = dict(BASE | RANK, num_envs=3, steps_per_update=120, seed=17, torch_threads=1,
                  minibatch_matches=3, epochs=1, updates=2, snapshot_probability=1.0,
                  snapshot_updates=1, batch_snapshot_policies=True, snapshot_greedy=True,
                  rollout_kv_cache=True, rollout_paged_cache=True,
                  response_mode="auxiliary", response_coef=0.1,
                  aux_heads="next,belief,outcome,lead", aux_coef=0.1)
    values.update(overrides)
    return HistoryPPOConfig(**values)


@pytest.mark.parametrize("obs_mode", ["full", "card_counter_tribute"])
def test_scalar_cached_learner_and_merged_paths_agree(tmp_path, obs_mode):
    trainer = HistoryTrainer(trainer_config(steps_per_update=12, snapshot_probability=0.0,
                                            private_obs_mode=obs_mode), tmp_path)
    trainer.collect()
    selected = np.arange(len(trainer.buffer))[::2]
    step = real_step(trainer, selected)
    levels = {int(level) for level in hre.round_level(torch.as_tensor(step.obs).float())}
    policies = {i: rank_actor(31 + i, private_obs_mode=obs_mode).eval() for i in (1, 2)}
    # Sparse high slots: identities 1 and 2 land behind seven retired ones.
    heads = SnapshotHeads()
    fillers = {100 + i: rank_actor(60 + i, private_obs_mode=obs_mode).eval() for i in range(7)}
    for identity, actor in fillers.items():
        heads.slot(identity, actor)
    heads.retain({101, 105})
    groups, layout, _, merged = _merged_decoder(step, policies, "cpu", heads=heads,
                                                compact_kv=True)
    assert len(groups) == 2 and sorted(heads.slots[i].index for i in (1, 2)) == [0, 2]
    assert layout.slots >= 3
    references = []
    with torch.no_grad():
        for group in groups:
            actor = policies[group.identity]
            policy = HistoryPolicy(actor)
            scalar = []
            for row in group.rows:
                full = step.streams[(step.env_id[row], step.match_id[row])]
                prefix = int(step.prefix[row])
                stream = full.__class__(full.match_id)
                for token, rnd, phase in zip(full.tokens[:prefix], full.rounds[:prefix],
                                             full.phases[:prefix]):
                    stream.append_token(token, rnd, phase)
                a, b = step.offsets[row:row + 2]
                inp = policy.batch_inputs([stream], np.array([0]), step.seat[row:row + 1],
                                          step.obs[row:row + 1], step.cand[a:b],
                                          np.array([0, b - a]),
                                          round_index=step.round_index[row:row + 1])
                scalar.append(actor.candidate_log_probs(inp))
            reference = torch.cat(scalar)
            references.append(reference)
            inputs = step.inputs(group, "cpu")
            inputs.round_index = torch.as_tensor(step.round_index[group.rows])
            for cache in (BatchedHistoryCache(actor), PagedHistoryCache(actor)):
                _, encoded = cache.encode(group.keys, group.streams)
                close(actor.candidate_log_probs(inputs, encoded), reference)
                cache.clear()
            inputs = trainer.buffer.training_batch(selected[group.rows], trainer.store, "cpu",
                                                    fields=(), length_groups=2, width=32).inputs
            close(segment_log_softmax(scored(actor, inputs), inputs.rows, inputs.decisions),
                  reference)
    close(merged, torch.cat(references))
    assert levels


def test_merged_rank_heads_match_with_cpu_actors_on_the_device(tmp_path, device):
    """CPU-resident snapshot actors, stacked weights on the rollout device."""
    trainer = HistoryTrainer(trainer_config(steps_per_update=12, snapshot_probability=0.0),
                             tmp_path)
    trainer.collect()
    step = real_step(trainer, np.arange(len(trainer.buffer)))
    # Frozen like population snapshots (the encoder's kernel choice depends on it).
    on_cpu = {i: rank_actor(41 + i).eval().requires_grad_(False) for i in (1, 2)}
    # copy_actor returns train mode; keep both sides on the same encoder kernels.
    on_device = {i: copy_actor(a, device).eval() for i, a in on_cpu.items()}
    # Stack weights directly from CPU actors onto ``device`` and confirm exact tensor parity
    # with stacking from on-device actors, plus identical merged decoder log-probs.
    ref_heads = SnapshotHeads(encoder=True, device=device)
    cpu_heads = SnapshotHeads(encoder=True, device=device)
    for i in (1, 2):
        ref_heads.slot(i, on_device[i])
        cpu_heads.slot(i, on_cpu[i])
    assert set(ref_heads.tensors) == set(cpu_heads.tensors)
    for name, tensor in cpu_heads.tensors.items():
        assert tensor.device.type == torch.device(device).type, name
        assert torch.equal(tensor, ref_heads.tensors[name]), name
    _, _, _, reference = _merged_decoder(step, on_device, device, heads=ref_heads)
    _, _, _, offloaded = _merged_decoder(step, on_device, device, heads=cpu_heads)
    if torch.device(device).type == "cpu":
        assert torch.equal(reference, offloaded)
    else:
        close(reference, offloaded)
    assert all(device_of(a).type == "cpu" for a in on_cpu.values())


def test_route_a_rollout_with_cpu_snapshots_is_identical(device):
    config = rank_config(**ROUTE_A)
    on_device = {i: nontrivial(fresh_player(config, 40 + i)[0]).to(device).requires_grad_(False)
                 for i in range(6)}
    on_cpu = {i: (a if i == 0 else copy_actor(a, "cpu")) for i, a in on_device.items()}
    reference = run_collector(device, on_device, **MERGED)
    offloaded = run_collector(device, on_cpu, **MERGED)
    from test_history_snapshot_batch import assert_same_collection
    # Choices match bit-for-bit; CUDA float reductions allow 1-ULP tolerance.
    atol = 0.0 if torch.device(device).type == "cpu" else 2e-6
    assert_same_collection(reference, offloaded, float_atol=atol)
    assert offloaded.snapshot_heads.slots
    assert any(name.startswith("rk.") for name in offloaded.snapshot_heads.tensors)
    assert any(name.startswith("rr.") for name in offloaded.snapshot_heads.tensors)


def test_route_a_learner_rows_match_the_reference_forward(tmp_path):
    """Paged cache + Route A collection logp against the learner's uncached forward."""
    trainer = HistoryTrainer(trainer_config(round_summary_tokens=4, steps_per_update=160,
                                            rollout_page_span=True,
                                            rollout_decoder_kv_cache=True,
                                            snapshot_probability=0.0), tmp_path)
    nontrivial(trainer.actor)
    trainer.collect()
    rows = np.arange(len(trainer.buffer))
    batch = trainer.buffer.training_batch(rows, trainer.store, "cpu", fields=("logp",))
    assert int(batch.inputs.round_index.max()) >= 1     # later rounds read summaries
    with torch.no_grad():
        log_probs = segment_log_softmax(scored(trainer.actor, batch.inputs), batch.inputs.rows,
                                        batch.inputs.decisions)
    close(log_probs[batch.chosen], batch.fields["logp"])


def test_steering_and_the_danlm_arena_forward_the_rank_tokens(monkeypatch):
    from eval.danlm import batched_arena
    from eval.danlm.batched_arena import SlabHistoryCache, Uploader

    actor = rank_actor().eval()
    policy = HistoryPolicy(actor)
    deal = generate_deals(1, 23)[0]
    state, inputs = position(policy, deal)
    with torch.no_grad():
        expected = scored(actor, inputs)
    engine = gd.Engine()
    actions = list(range(int(inputs.offsets[-1])))
    slot = SimpleNamespace(stream=policy.stream, slot=0)
    request = SimpleNamespace(payload=[slot, engine, state, actions, int(inputs.seat[0]),
                                       inputs.obs[0].numpy(), inputs.cand.numpy(), 0])
    upload = Uploader("cpu")
    monkeypatch.setitem(batched_arena._W, "cache", SlabHistoryCache(actor, 2, upload, capacity=64))
    monkeypatch.setitem(batched_arena._W, "actor_dev", actor)
    monkeypatch.setitem(batched_arena._W, "upload", upload)
    logits, _, base = batched_arena._queue_ours([request])
    close(logits, expected)
    assert base is None
    direction = np.zeros(actor.config.state_width, np.float32)
    direction[0] = 1.0
    steer_actor(actor, direction, 0.0)
    logits, _, base = batched_arena._queue_ours([request])
    close(logits, expected)
    close(base, expected)
    with torch.no_grad():
        close(actor.candidate_log_probs(inputs),
              segment_log_softmax(expected, inputs.rows, inputs.decisions))


def test_batched_evaluation_matches_the_scalar_greedy_policy():
    from eval.batched import EvalConfig, play_duplicate_batch
    from eval.duplicate import play_duplicate_teams

    actor = rank_actor().eval()
    team = (HistoryPolicy(actor), HistoryPolicy(rank_actor(19).eval()))
    opponents = (HistoryPolicy(rank_actor(23).eval()), HistoryPolicy(rank_actor(29).eval()))
    deals = generate_deals(2, 41)
    expected = [play_duplicate_teams(d, team, opponents, 7 + i) for i, d in enumerate(deals)]
    assert play_duplicate_batch(deals, team, opponents, 7, EvalConfig(batch_size=2)) == expected


# ---- 6. gradients --------------------------------------------------------------------------

def test_policy_gradient_reaches_every_new_parameter():
    actor = rank_actor()
    policy = HistoryPolicy(actor)
    loss = 0.0
    for _, inputs in real_positions(policy, count=4):
        log_probs = segment_log_softmax(scored(actor, inputs), inputs.rows, inputs.decisions)
        loss = loss - (log_probs * torch.linspace(-1, 1, len(log_probs))).sum()
    loss.backward()
    encoder = actor.rank_encoder
    named = {"nat_in_proj": encoder.nat_in_proj.weight, "bj_in_proj": encoder.bj_in_proj.weight,
             "rj_in_proj": encoder.rj_in_proj.weight,
             "global_in_proj": encoder.global_in_proj.weight, "seq_emb": encoder.seq_emb,
             "power_emb": encoder.power_emb.weight, "global_emb": encoder.global_emb,
             "out_proj": encoder.out_proj.weight, "cand_rank_proj": actor.cand_rank_proj.weight,
             "cand_rank_norm": actor.cand_rank_norm.bias, "cand_rank_gate": actor.cand_rank_gate}
    for index, layer in enumerate(encoder.layers):
        named[f"B_seq.{index}"] = layer.B_seq
        named[f"B_power_rel.{index}"] = layer.B_power_rel
        named[f"qkv.{index}"] = layer.qkv.weight
    for name, parameter in named.items():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    # Zero-initialized bias tables learn from the first step of a fresh actor too.
    fresh = fresh_player(rank_config(), 2)[0]
    _, inputs = real_positions(HistoryPolicy(fresh), count=1)[0]
    segment_log_softmax(scored(fresh, inputs), inputs.rows, inputs.decisions)[0].backward()
    for layer in fresh.rank_encoder.layers:
        assert not layer.B_seq.any() and layer.B_seq.grad.abs().sum() > 0
        assert layer.B_power_rel.grad.abs().sum() > 0


# ---- 7. trainer: the shared live-recipe end-to-end ------------------------------------------
# Every live option that runs on a small CPU model: Route A, the rank frontend and readout,
# the router, slope + hidden norm, afterstate, critic seat identity, full observations, the
# chosen-only response auxiliary, all four auxiliary heads, TF32, the cached and merged
# rollout paths and the nearest-pair archive. One update, save, slim, resume.

def e2e_config(**overrides) -> HistoryPPOConfig:
    return trainer_config(**(dict(round_summary_tokens=4, num_envs=4, steps_per_update=200,
                                  seed=3, minibatch_matches=2, snapshot_greedy=False,
                                  critic_seat_identity=True, private_obs_mode="full",
                                  learner_chosen_response=True, tf32=True, updates=1,
                                  batch_snapshot_encoder=True, rollout_page_span=True,
                                  rollout_decoder_kv_cache=True,
                                  rollout_snapshot_decoder_kv_cache=True,
                                  population_archive_filter="nearest_pair",
                                  population_archive_every=1, population_archive_size=4,
                                  population_behavior_probe_rows=16) | overrides))


def test_learner_graphs_are_opt_in(tmp_path):
    assert not e2e_config().learner_cuda_graphs
    assert "learner_cuda_graphs" in RESUME_OVERRIDES
    with pytest.raises(ValueError, match="learner_cuda_graphs"):
        e2e_config(learner_cuda_graphs=True, causal_sdpa=False)
    with pytest.raises(ValueError, match="CUDA training device"):
        HistoryTrainer(e2e_config(learner_cuda_graphs=True, causal_sdpa=True),
                       tmp_path, device="cpu")


def test_learner_graphs_two_chunks_live_update_and_fallback(tmp_path, device, monkeypatch):
    """On CPU, exercise the padded math. On CUDA, capture and replay actual graphs."""
    from train.history_learner_graphs import LearnerGraphs

    cuda = torch.device(device).type == "cuda"
    config = e2e_config(tf32=False, learner_batched_attention=True, causal_sdpa=True,
                        steps_per_update=352, microbatch_matches=1, learner_cuda_graphs=cuda)
    t = HistoryTrainer(config, tmp_path, device=device)
    t.collect()
    t.learn_summary()
    groups = list(t.buffer.match_groups().values())
    rows = np.concatenate([g[-12:] for g in groups[:2]])
    assert len(t.buffer.match_chunks(rows, 1)) == 2
    if cuda:
        graphs = t.learner_graphs
    else:
        monkeypatch.setattr("train.history_learner_graphs._capture", lambda block, args: block.fn)
        graphs = LearnerGraphs(t.actor, 1)

    def step(cache):
        t.learner_graphs = cache
        t.actor_optimizer.zero_grad(set_to_none=True)
        t.critic_optimizer.zero_grad(set_to_none=True)
        terms = t.backward_minibatch(rows)
        grads = torch.cat([p.grad.detach().flatten() for p in t.actor.parameters()
                           if p.grad is not None])
        assert torch.isfinite(grads).all()
        return terms["policy_loss"], grads

    for _ in range(2):
        expected = step(None)
        actual = step(graphs)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
        t.actor_optimizer.step()
    for part in ("rank", "stream", "summary"):
        assert graphs.counts[part] >= 2
    # The graph must not impose a length limit or truncate a longer example.
    graphs.positions = graphs.decisions = 1
    torch.testing.assert_close(step(graphs), step(None), rtol=3e-4, atol=3e-5)
    for part in ("rank", "stream", "summary"):
        assert graphs.counts[part + "_eager"] >= 1


def test_trainer_trains_saves_slims_and_resumes(tmp_path, device, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_slim import make_slim

    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device", lambda self: "cpu")
    output = tmp_path / "run"
    trainer = HistoryTrainer(e2e_config(), output, device=device)
    trainer._snapshot_population()
    summarizer = {n: p.detach().clone() for n, p in trainer.actor.round_summarizer.named_parameters()}
    line = trainer.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["critic_grad_norm"] > 0
    for key in ("policy_loss", "value_loss", "response_loss", "next_loss", "belief_loss",
                "outcome_loss", "lead_loss"):
        if key in line:
            assert math.isfinite(line[key]), key
    assert line["snapshot_heads"]["slots"]
    assert trainer.buffer.compact()["round"].max() >= 1, "the learner must see summarized rounds"
    assert trainer.collector.seat_lookup_misses == 0
    for parameter in list(trainer.actor.parameters()) + list(trainer.critic.parameters()):
        assert torch.isfinite(parameter).all()
    after = dict(trainer.actor.round_summarizer.named_parameters())
    assert any(not torch.equal(summarizer[n], after[n]) for n in summarizer), "summarizer must learn"
    assert all(device_of(m).type == "cpu" for m in trainer.population.models.values())
    heads = trainer.collector.snapshot_heads
    assert any(name.startswith("rk.") for name in heads.tensors)
    assert all(t.device.type == torch.device(device).type for t in heads.tensors.values())
    checkpoint = trainer.save()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert {k: payload["model_config"][k] for k in NEW_FIELDS} == RANK
    assert payload["config"]["round_summary_tokens"] == 4
    assert json.loads((output / "manifest.json").read_text())["config"]["round_summary_tokens"] == 4
    assert any(k.startswith("rank_encoder.") for k in payload["model"])

    slim = tmp_path / "slim.pt"
    record = make_slim(checkpoint, slim)
    assert record["dropped"] == ["population"]
    actor, _, _ = load_history_checkpoint(slim, "cpu")
    assert weights_digest(actor.state_dict()) == weights_digest(
        {k: v.cpu() for k, v in trainer.actor.state_dict().items()})

    # A resume keeps the checkpoint's architecture whatever the command line says.
    resumed = HistoryTrainer(e2e_config(updates=2, round_summary_tokens=8), tmp_path / "resumed",
                             device=device, resume=checkpoint)
    assert resumed.lineage == trainer.lineage
    assert resumed.config.round_summary_tokens == resumed.actor.config.round_summary_tokens == 4
    assert all(device_of(m).type == "cpu" for m in resumed.population.models.values())
    for a, b in zip(trainer.actor.parameters(), resumed.actor.parameters()):
        assert torch.equal(a, b)
    line = resumed.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["snapshot_heads"]["slots"]
    assert comparable(line)


def test_joint_learner_replays_fresh_decisions_across_resume(tmp_path, device):
    """Re-score the second collection from raw public events, including a warm match.

    The collector has stacked weights, paged histories and decoder keys. The
    reference uses none of them. A saved row can belong to an older policy
    while its trajectory is unfinished, so compare only this collection.
    """
    cuda = device == "cuda"
    if cuda:
        from test_history_snapshot_batch import _require_grouped_cuda
        _require_grouped_cuda()
    cfg = e2e_config(
        updates=2, steps_per_update=112, heads=2, epochs=2, tf32=cuda,
        snapshot_greedy=True, causal_sdpa=True, learner_batched_attention=True,
        learner_length_groups=2, rollout_joint_learner=True, rollout_batched_attention=True,
        rollout_wide_projection=True, rollout_compact_snapshot_kv=True,
        rollout_prefill_learner_cache=True, microbatch_matches=2,
        microbatch_candidates=22000, balance_candidates=True,
        fused_adam=cuda, candidate_router_triton=cuda, rollout_grouped_router=cuda,
        rollout_triton_paged_attention=cuda)
    trainer = HistoryTrainer(cfg, tmp_path / "continuous", device=device)
    trainer._snapshot_population()
    before = trainer.actor.bos.detach().clone()
    trainer.update()
    assert not torch.equal(before, trainer.actor.bos)
    assert 0 not in trainer.collector.snapshot_heads.slots
    assert not trainer.collector.caches[0].entries
    resumed = HistoryTrainer(cfg, tmp_path / "resumed", device=device, resume=trainer.save())
    # A resume preserves optimizer and weights but starts fresh games.
    assert len(trainer.store) and not len(resumed.store) and not len(resumed.buffer)
    assert not resumed.collector.caches and not resumed.collector.assignments
    for run in (trainer, resumed):
        assert run.collector.joint_learner and run.collector.snapshot_greedy
        stats = run.collect()
        heads = run.collector.snapshot_heads
        assert 0 in heads.slots and len(heads.slots) > 1
        data = run.buffer.compact()
        rows = np.flatnonzero(data["version"] == 1)
        assert len(rows) == stats.learner_rows > 0
        if run is trainer:
            assert data["round"][rows].max() >= 1
        # Use the original trained actor as the independent reference for
        # both collections. The match seeds after a resume differ by design.
        inputs, chosen = run.buffer.decision_inputs(rows, run.store, run.device)
        with torch.no_grad():
            expected = trainer.actor.candidate_log_probs(inputs)[chosen]
        close(torch.as_tensor(data["logp"][rows], device=device), expected,
              atol=0.01 if cuda else ATOL)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second CUDA device")
def test_learner_graphs_cuda_noncurrent_device(tmp_path, monkeypatch):
    initial = torch.cuda.current_device()
    other = torch.device("cuda", 0 if initial else 1)
    with torch.cuda.device(other):
        # The actor uses the original device, despite a different ambient device.
        test_learner_graphs_two_chunks_live_update_and_fallback(
            tmp_path, f"cuda:{initial}", monkeypatch)
        assert torch.cuda.current_device() == other.index
        # Reusing the default capture stream across GPUs would replay on the wrong GPU.
        config = e2e_config(learner_cuda_graphs=True, causal_sdpa=True)
        with pytest.warns(UserWarning, match="another GPU"):
            trainer = HistoryTrainer(config, tmp_path / "other", device=other)
        assert trainer.learner_graphs is None
    assert torch.cuda.current_device() == initial
