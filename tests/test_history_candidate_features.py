"""The opt-in candidate scorer inputs, the critic's seat input and the
``card_counter_tribute`` observation mode (``train.history_candidates``).

With every option off the player must stay the earlier one. With them on, the
features must be what their definitions say, use only the acting seat's own
hand, and every hand-written fast path must compute the same function as the
reference forward.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

import tests.test_history_large_trunk as large_trunk
import tests.test_history_snapshot_batch as snapshot_batch
from eval.botzone.numpy_actor import NumpyHistoryActor
from train.history_candidates import (ACT_WILDS, AFTERSTATE_DIM, HAND_DIM, MAX_HAND,
                                      MAX_RANK_COPIES, NUM_CARD_IDS, OBS_WILD_HELD, RANKS,
                                      SEAT_AGE_SCALE, SEAT_FEATURES, afterstate_features,
                                      candidate_context, seat_features)
from train.history_config import build_parser, config_from_args, parse_resume_overrides
from train.history_decoder import (CARD_COUNTER_OBS_KEEP_SLICES, PRIVATE_OBS_MODES,
                                   private_obs_keep_mask)
from train.history_model import (HIDDEN_DIM, HistoryPolicyConfig, config_record, fresh_player,
                                 segment_log_softmax)
from train.history_ppo import HistoryPPOConfig, HistoryTrainer

SMALL = dict(large_trunk.SMALL, **large_trunk.HEADS)
NEW = dict(candidate_afterstate=True, candidate_context=True, critic_seat_identity=True)
ARMS = [dict(candidate_afterstate=True), dict(candidate_context=True), dict(NEW),
        dict(NEW, negative_slope=0.01, hidden_norm=True)]
ARM_IDS = ["afterstate", "context", "all", "all+fix"]
OBS_LEVEL = 748      # kObsLevels: round level one-hot, then own and other team


def _collected(tmp_path, snapshot_first=False, **overrides):
    config = HistoryPPOConfig(**{**dict(SMALL, num_envs=3, steps_per_update=120, seed=17,
                                        torch_threads=1, minibatch_matches=3, snapshot_updates=1,
                                        snapshot_probability=1.0, epochs=1, updates=1),
                                 **overrides})
    trainer = HistoryTrainer(config, tmp_path)
    if snapshot_first:                 # a resident snapshot before the first match is seated
        trainer._snapshot_population()
    trainer.collect()
    return trainer


def test_afterstate_features_are_the_remaining_hand(tmp_path):
    data = _collected(tmp_path / "plain").buffer.compact()
    obs, cand, counts = data["obs"], data["cand"], data["cand_count"]
    rows = np.repeat(np.arange(len(obs)), counts)
    assert len(rows) == len(cand) > 200
    features = afterstate_features(torch.as_tensor(obs), torch.as_tensor(cand),
                                   torch.as_tensor(rows)).numpy()
    assert features.shape == (len(cand), AFTERSTATE_DIM) and set(np.unique(features)) <= {0.0, 1.0}
    held = obs[:, :NUM_CARD_IDS].astype(int) + obs[:, NUM_CARD_IDS:HAND_DIM]
    played = cand[:, :NUM_CARD_IDS].astype(int) + cand[:, NUM_CARD_IDS:HAND_DIM]
    left = held[rows] - played
    assert left.min() >= 0, "a legal candidate plays cards the hand does not hold"
    np.testing.assert_array_equal(features[:, :NUM_CARD_IDS], left >= 1)
    np.testing.assert_array_equal(features[:, NUM_CARD_IDS:HAND_DIM], left >= 2)
    per_rank = left[:, :52].reshape(-1, RANKS, 4).sum(-1)
    copies = features[:, HAND_DIM:HAND_DIM + RANKS * MAX_RANK_COPIES].reshape(-1, RANKS, MAX_RANK_COPIES)
    np.testing.assert_array_equal(copies.sum(-1), per_rank)
    size = features[:, HAND_DIM + RANKS * MAX_RANK_COPIES:-3]
    assert size.shape[1] == MAX_HAND + 1
    np.testing.assert_array_equal(size.argmax(-1), left.sum(-1))
    np.testing.assert_array_equal(size.sum(-1), 1)
    # Wild cards left: the heart card (suit index 1 in "S H C D" order is checked
    # against the engine's own count) of the round's level rank still in hand.
    level = obs[:, OBS_LEVEL:OBS_LEVEL + 13].argmax(-1)
    wild_held = obs[:, OBS_WILD_HELD:OBS_WILD_HELD + 3].argmax(-1)
    suits = held[np.arange(len(obs))[:, None], level[:, None] * 4 + np.arange(4)[None]]
    heart = [s for s in range(4) if np.array_equal(suits[:, s], wild_held)]
    assert len(heart) == 1, "exactly one suit of the level rank is the wild card"
    wild_card = level * 4 + heart[0]
    wild_left = left[np.arange(len(cand)), wild_card[rows]]
    np.testing.assert_array_equal(features[:, -3:].argmax(-1), wild_left)
    np.testing.assert_array_equal(cand[:, ACT_WILDS:ACT_WILDS + 3].argmax(-1),
                                  played[np.arange(len(cand)), wild_card[rows]])
    # A pass leaves the whole hand.
    passes = np.flatnonzero(played.sum(-1) == 0)
    assert len(passes) > 0
    np.testing.assert_array_equal(features[passes, :HAND_DIM], obs[rows[passes], :HAND_DIM])


def test_afterstate_reads_only_the_own_hand_and_the_candidate(tmp_path):
    data = _collected(tmp_path / "plain").buffer.compact()
    obs, cand = torch.as_tensor(data["obs"]), torch.as_tensor(data["cand"])
    rows = torch.repeat_interleave(torch.arange(len(obs)), torch.as_tensor(data["cand_count"]))
    base = afterstate_features(obs, cand, rows)
    scrambled = obs.clone()
    keep = torch.zeros(obs.shape[1], dtype=torch.bool)
    keep[:HAND_DIM] = True
    keep[OBS_WILD_HELD:OBS_WILD_HELD + 3] = True
    scrambled[:, ~keep] = 1 - scrambled[:, ~keep]      # every other observation bit flipped
    assert torch.equal(afterstate_features(scrambled, cand, rows), base)


def test_candidate_context_is_the_per_decision_maximum():
    generator = torch.Generator().manual_seed(3)
    features = torch.randn(11, 5, generator=generator)
    rows = torch.tensor([0, 0, 0, 1, 3, 3, 3, 3, 4, 4, 4])
    context = candidate_context(features, rows, 5)
    for decision in (0, 1, 3, 4):
        torch.testing.assert_close(context[decision], features[rows == decision].max(0).values,
                                   rtol=0, atol=0)
    assert torch.equal(context[2], torch.zeros(5))      # no candidates: zeros, never -inf
    order = torch.tensor([10, 4, 0, 6, 1, 8, 3, 5, 2, 9, 7])   # not grouped: same result
    assert torch.equal(candidate_context(features[order], rows[order], 5), context)


def test_seat_features_definition():
    seat = np.array([0, 1, 3])
    version = np.array([100, 100, 7])
    updates = np.array([[-1, 90, -1, 100], [-1, 90, -1, 100], [5, -1, -1, -1]])
    out = seat_features(seat, version, updates)
    assert out.shape == (3, SEAT_FEATURES) and out.dtype == np.float32
    age = lambda a: np.float32(np.log2(1.0 + a) / SEAT_AGE_SCALE)
    np.testing.assert_allclose(out[0], [1, age(10), 0, 0, 1, age(0)])     # seats 1, 2, 3
    np.testing.assert_allclose(out[1], [0, 0, 1, age(0), 0, 0])           # seats 2, 3, 0
    np.testing.assert_allclose(out[2], [1, age(2), 0, 0, 0, 0])           # seats 0, 1, 2
    assert np.array_equal(seat_features(seat, version, np.full((3, 4), -1)),
                          np.zeros((3, SEAT_FEATURES), np.float32))


@pytest.mark.parametrize("base", [{}, SMALL])
def test_options_off_is_the_unchanged_model(base):
    plain = HistoryPolicyConfig(**base)
    record = config_record(plain)
    assert not {"candidate_afterstate", "candidate_context", "critic_seat_identity"} & set(record)
    assert plain.action_inputs == plain.act_dim
    assert plain.fused_width == plain.state_width + plain.action_width
    assert plain.critic_inputs == plain.obs_dim + HIDDEN_DIM
    full = HistoryPolicyConfig(**base, **NEW)
    assert {k: config_record(full)[k] for k in NEW} == NEW
    assert HistoryPolicyConfig(**config_record(full)) == full
    actor, critic = fresh_player(full, 5)
    assert actor.action_tower[0].in_features == plain.act_dim + AFTERSTATE_DIM
    assert actor.fusion[0][0].in_features == plain.state_width + 2 * plain.action_width
    assert critic.tower[0].in_features == plain.obs_dim + HIDDEN_DIM + SEAT_FEATURES
    if full.response_mode != "none":
        assert actor.response_head[0][0].in_features == full.fused_width
        assert actor.response_bridge.out_features == full.fused_width
    # One option at a time changes only its own layer.
    for name, layer in (("candidate_afterstate", "action_tower"), ("candidate_context", "fusion")):
        only, _ = fresh_player(HistoryPolicyConfig(**base, **{name: True}), 5)
        reference, _ = fresh_player(plain, 5)
        changed = {k.split(".")[0] for k, v in only.state_dict().items()
                   if v.shape != reference.state_dict()[k].shape}
        assert layer in changed and changed <= {layer, "response_head", "response_bridge"}


def test_cli_resume_and_botzone_boundary():
    args = build_parser().parse_args(["--output", "x", "--candidate-afterstate",
                                      "--candidate-context", "--critic-seat-identity",
                                      "--private-obs-mode", "card_counter_tribute"])
    config = config_from_args(args)
    policy = config.policy_config()
    assert policy.candidate_afterstate and policy.candidate_context and policy.critic_seat_identity
    assert policy.private_obs_mode == "card_counter_tribute"
    default = config_from_args(build_parser().parse_args(["--output", "x"])).policy_config()
    assert not (default.candidate_afterstate or default.candidate_context
                or default.critic_seat_identity)
    for name in (*NEW, "private_obs_mode"):       # new parameters or inputs: never on resume
        with pytest.raises(ValueError):
            parse_resume_overrides([f"{name}=true"])
    for unsupported in ({"candidate_afterstate": True}, {"candidate_context": True}):
        with pytest.raises(ValueError, match="candidate_afterstate or candidate_context"):
            NumpyHistoryActor({}, {"width": 32, "heads": 4, "layers": 1, "max_rounds": 16,
                                   **unsupported})


def test_card_counter_tribute_keeps_the_public_tribute_blocks():
    assert "card_counter_tribute" in PRIVATE_OBS_MODES
    obs_dim = HistoryPolicyConfig().obs_dim
    counter = private_obs_keep_mask(obs_dim, torch.device("cpu"), mode="card_counter")[0].bool()
    tribute = private_obs_keep_mask(obs_dim, torch.device("cpu"), mode="card_counter_tribute")[0].bool()
    added = torch.zeros(obs_dim, dtype=torch.bool)
    added[1439:1849] = True                      # kObsTribute and kObsKnownHoldings
    assert obs_dim == 1849 and torch.equal(tribute, counter | added)
    assert not (counter & added).any()
    assert CARD_COUNTER_OBS_KEEP_SLICES == ((0, 216), (648, 968), (1430, 1439))
    # Still masked: each seat's played cards and last actions (read from the history).
    assert not tribute[216:648].any() and not tribute[968:1430].any()


def test_afterstate_actor_needs_the_observations_and_context_couples_one_decision(tmp_path):
    trainer = _collected(tmp_path / "new", **NEW)
    actor = trainer.actor.eval()
    rows = np.arange(0, len(trainer.buffer), 9)
    inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, trainer.device)
    with torch.no_grad():
        state = actor.decision_states(None, inputs)
        with pytest.raises(ValueError, match="obs=inputs.obs"):
            actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows)
        logits = actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                        obs=inputs.obs)
        # Changing one candidate of decision d moves the other logits of d and nothing else.
        counts = inputs.counts
        target = int(torch.nonzero(counts >= 3)[0])
        first = int(inputs.offsets[target])
        cand = inputs.cand.clone()
        cand[first] = 1                               # a synthetic candidate: every feature set
        moved = actor.candidate_logits(state, cand, inputs.offsets, rows=inputs.rows, obs=inputs.obs)
    same_decision = inputs.rows == target
    assert torch.equal(moved[~same_decision], logits[~same_decision])
    assert not torch.equal(moved[same_decision][1:], logits[same_decision][1:])
    assert torch.isfinite(segment_log_softmax(logits, inputs.rows, inputs.decisions)).all()


def test_scalar_and_cached_batched_play_match_with_new_inputs(tmp_path, monkeypatch):
    # Full-prefix scalar policy against the batched KV-cache evaluator, deal by deal.
    for name, value in dict(NEW, private_obs_mode="card_counter_tribute", negative_slope=0.01,
                            hidden_norm=True).items():
        monkeypatch.setitem(large_trunk.LARGE, name, value)
    large_trunk.test_large_duplicate_scalar_and_batched_match_each_leg(tmp_path)


@pytest.mark.parametrize("arm", ARMS, ids=ARM_IDS)
@pytest.mark.parametrize("obs_mode,private_layers", [("card_counter", 3), ("card_counter_tribute", 3)])
def test_merged_snapshot_head_matches_reference_with_new_inputs(obs_mode, private_layers, arm,
                                                                monkeypatch):
    original = snapshot_batch._decoder_config
    monkeypatch.setattr(snapshot_batch, "_decoder_config",
                        lambda **kwargs: replace(original(**kwargs), **arm))
    snapshot_batch.test_large_trunk_merged_and_compact_match_uncached_identities(
        obs_mode, private_layers, monkeypatch)


@pytest.mark.parametrize("arm", [ARMS[2], ARMS[3]], ids=["all", "all+fix"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_rollout_fast_paths_match_the_learner_with_new_inputs(tmp_path, device, arm):
    # Every rollout speed flag of the main run on (plus the Triton paged attention on
    # CUDA); the collector's stored log-probabilities must match the learner's
    # recomputation. The CUDA case is part of the launch gate.
    snapshot_batch._check_rollout_speed_flags(
        tmp_path, device, private_hidden=64, private_layers=3, trunk_hidden=96,
        private_obs_mode="card_counter_tribute", **arm)


def test_critic_seat_input_reaches_the_learner(tmp_path):
    trainer = _collected(tmp_path / "seats", snapshot_first=True, **NEW)
    data = trainer.buffer.compact()
    rows = np.arange(len(trainer.buffer))
    seats = trainer.critic_seats(rows)
    assert trainer.collector.seat_lookup_misses == 0
    assert seats.shape == (len(rows), SEAT_FEATURES)
    assert np.array_equal(seats[:, 0::2], np.ones((len(rows), 3), np.float32))   # probability 1
    # The stored features are the collector's own assignments, row by row.
    for i in rows[:: max(1, len(rows) // 40)]:
        key = (int(data["env"][i]), int(data["match"][i]))
        taken = trainer.collector.seat_updates[key]
        expected = seat_features(data["seat"][i:i + 1], data["version"][i:i + 1], taken[None])[0]
        np.testing.assert_array_equal(seats[i], expected)
        assert taken[int(data["seat"][i])] == -1      # stored rows are learner seats
    obs = torch.as_tensor(data["obs"][:64])
    hidden = torch.as_tensor(data["hidden"][:64])
    with torch.no_grad():
        learner_only = trainer.critic(obs, hidden)
        torch.testing.assert_close(learner_only, trainer.critic(
            obs, hidden, torch.zeros(len(obs), SEAT_FEATURES)), rtol=0, atol=0)
        assert not torch.equal(learner_only, trainer.critic(
            obs, hidden, torch.ones(len(obs), SEAT_FEATURES)))
    line = trainer.update()
    assert np.isfinite(line["value_loss"]) and line["critic_grad_norm"] > 0
    assert line["critic_seat_lookup_misses"] == 0
    saved = torch.load(trainer.save(), weights_only=False)
    assert {k: saved["model_config"][k] for k in NEW} == NEW
    resumed = HistoryTrainer(HistoryPPOConfig(updates=int(saved["progress"]["updates"]) + 1),
                             tmp_path / "resumed", resume=trainer.save())
    assert resumed.critic.config.critic_seat_identity and resumed.collector.identity_update
    assert np.isfinite(resumed.update()["value_loss"])
    assert resumed.collector.seat_lookup_misses == 0
