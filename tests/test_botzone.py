"""Botzone bot: protocol conversions, NumPy actor parity, round reconstruction.

The end-to-end test plays games through the local judge and checks that the
bot's play at every decision equals the torch ``HistoryPolicy`` run on the
referee's true state and stream.
"""
import json
import random
from dataclasses import asdict, replace

import gd
import numpy as np
import pytest
import torch

from eval.botzone import judge, mirror
from eval.botzone.bot import Bot
from eval.botzone.export import export
from eval.botzone.numpy_actor import NumpyHistoryActor
from eval.botzone.protocol import (
    RoundLog,
    card_to_gd,
    claim_faces,
    claim_matches,
    face_to_bz,
    level_to_gd,
    physical_claim,
    reading_ranks,
)
from tests.support.grid import grid_match as grid_match
from train.history_model import (
    DecisionInputs,
    HistoryPolicyConfig,
    PublicStream,
    StreamBatch,
    checkpoint_payload,
    fresh_player,
    save_history_checkpoint,
)

SMALL = HistoryPolicyConfig(width=32, layers=2, heads=4, action_width=24, fusion_width=24,
                            critic_width=16, critic_layers=1, response_mode="auxiliary",
                            aux_heads="next,belief,outcome")


# The decoder actor of the Nov 30, 2026 run, at test size: private trunk and
# multi-slot decoder, leaky units, hidden norms, masked observation,
# candidate afterstate and context.
DECODER = HistoryPolicyConfig(width=32, layers=2, heads=4, action_width=24, fusion_width=24,
                              critic_width=16, critic_layers=1, response_mode="auxiliary",
                              aux_heads="next,belief,outcome,lead", private_hidden=40,
                              private_layers=3, trunk_hidden=48, private_decoder_layers=2,
                              private_query_slots=3, private_obs_mode="card_counter_tribute",
                              negative_slope=0.01, hidden_norm=True,
                              candidate_afterstate=True, candidate_context=True)


# The Lemma/Theorem structure (Dec 7, 2026), at test size: the decoder actor with the
# 15-rank private frontend, candidate rank readout, candidate router with independent
# rounds, per-round summaries, full observation and candidate afterstate.
LEMMA = HistoryPolicyConfig(width=32, layers=2, heads=4, action_width=24, fusion_width=24,
                            critic_width=16, critic_layers=1, response_mode="auxiliary",
                            aux_heads="next,belief,outcome,lead", private_hidden=40,
                            private_layers=3, trunk_hidden=48, private_decoder_layers=2,
                            private_query_slots=3, negative_slope=0.01, hidden_norm=True,
                            candidate_afterstate=True, candidate_router_rounds=2,
                            candidate_router_width=32, candidate_router_heads=4,
                            candidate_router_slots=3, round_summary_tokens=8,
                            round_summary_layers=2, private_rank_layers=2,
                            private_rank_width=24, private_rank_heads=4,
                            candidate_rank_readout=True)
BOREL2 = replace(LEMMA, candidate_router_rounds=4, candidate_router_slots=8,
                 round_summary_tokens=4, grid_layers=2, grid_width=16,
                 critic_rank_layers=1, critic_rank_width=32, critic_rank_heads=4,
                 critic_teaching=True)
# The rank frontend alone feeds the private state; no router, no candidate readout.
RANK_FIELD = replace(DECODER, private_obs_mode="full", private_rank_layers=2,
                     private_rank_width=24, private_rank_heads=4)
CONFIGS = {"single_reader": SMALL, "decoder": DECODER, "lemma": LEMMA, "borel2": BOREL2,
           "rank_field": RANK_FIELD}

# Exercise process startup and packaging once with the full feature set.
# NumPy/Torch parity, the judge and split tensor archives still use every actor.
deployment_player = pytest.mark.parametrize("player", ["lemma"], indirect=True)


def spread(actor):
    """Fresh init zeroes the trunk's last layer and shrinks the scorer's, which would
    hide the decoder from the logits; spread every weight instead."""
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.1)


@pytest.fixture(scope="module", params=list(CONFIGS))
def player(request, tmp_path_factory):
    torch.set_num_threads(1)
    actor, critic = fresh_player(CONFIGS[request.param], seed=11)
    if request.param != "single_reader":
        spread(actor)
    root = tmp_path_factory.mktemp("botzone")
    path = root / "small.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=11))
    weights = root / "small.npz"
    export(path, weights)
    return actor, path, weights


# ---- protocol ------------------------------------------------------------------

def test_cards_and_levels():
    assert card_to_gd(0) == gd.card_id("HA") and card_to_gd(54) == gd.card_id("HA")
    assert card_to_gd(4) == gd.card_id("H2") and card_to_gd(1) == gd.card_id("DA")
    assert card_to_gd(2) == gd.card_id("SA") and card_to_gd(3) == gd.card_id("CA")
    assert card_to_gd(51) == gd.card_id("CK") and card_to_gd(52) == 52 and card_to_gd(107) == 53
    faces = sorted(card_to_gd(c) for c in range(108))
    assert faces == sorted(list(range(54)) * 2)
    for face in range(54):
        assert {face_to_bz(face, 0), face_to_bz(face, 1)} == {
            c for c in range(108) if card_to_gd(c) == face}
    assert [level_to_gd(x) for x in ("2", "10", "J", "A")] == [0, 8, 9, 12]


def test_claims_name_exactly_one_reading():
    rng = random.Random(5)
    checked = 0
    for _ in range(60):
        deck = [c for c in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hand, level = sorted(deck[:27]), rng.randrange(13)
        readings = gd.legal_actions(hand, level, None)
        by_cards = {}
        for kind, key, cards in readings:
            k = key[1] if isinstance(key, tuple) else key
            by_cards.setdefault(tuple(sorted(cards)), []).append((kind, k))
        for cards, options in by_cards.items():
            for kind, key in options:
                declared = claim_faces(kind, key, list(cards), level)
                assert declared is not None, (kind, key, cards, level)
                checked += 1
                used = [face_to_bz(f, list(cards[:i]).count(f)) for i, f in enumerate(cards)]
                ids = physical_claim(list(cards), declared, used)
                if len(ids) <= 8:
                    assert len(set(ids)) == len(ids)
                assert sorted(ranks for ranks in reading_ranks(kind, key, list(cards), level)) == \
                    sorted(c // 4 if c < 52 else c - 39 for c in declared)
                matching = [o for o in options if claim_matches(o[0], o[1], list(cards), level, ids)]
                assert matching == [(kind, key)], (cards, level, kind, key, matching)
    assert checked > 10_000


def test_fullhouse_with_level_triple_and_wild_pair():
    level = 5                                               # sevens
    cards = gd.cards("S7 H7 H7 C7 D7")
    declared = claim_faces("FullHouse", 12, cards, level)
    assert sorted(c // 4 for c in declared) == [0, 0, 5, 5, 5]
    assert claim_faces("Bomb", 12, cards, level) == cards
    alternate = [face_to_bz(f) for f in gd.cards("S7 C7 D7 C4 D4")]
    assert claim_matches("FullHouse", 12, cards, level, alternate)
    assert not claim_matches("FullHouse", 12, cards, level, [face_to_bz(c) for c in cards])


def test_round_log_reads_both_history_formats():
    deal = {"stage": "deal", "deliver": list(range(27)), "your_id": 1,
            "global": {"level": "5", "tribute": 0, "first": -1, "last": -1}}
    positional = {"stage": "play", "done": [], "pass_on": -1,
                  "history": [[], [], [[40], [40]], [[], []]], "global": {"level": "5"}}
    wiki = {"stage": "play", "done": [], "pass_on": -1, "global": {"level": "5"},
            "history": [{"player": 3, "response": [[40], [40]]},
                        {"player": 0, "response": [[], []]}]}
    platform = {"stage": "play", "done": [], "pass_on": -1, "global": {"level": "5"},
                "history": [{}, {}, {"player": 3, "response": [[40], [40]]},
                            {"player": 0, "response": [[], []]}]}
    for request in (positional, wiki, platform):
        log = RoundLog.from_turns([deal, request], [[]])
        assert log.me == 1 and log.level == 3
        assert [(m.seat, m.action, m.is_pass) for m in log.moves] == [(3, [40], False),
                                                                      (0, [], True)]
        assert log.leader_hint == 3
        assert log.positional == (request is positional)


def test_replay_accepts_a_raw_empty_list_for_own_pass():
    # The judge expands this to [[], []] in the next player's history.
    log = RoundLog()
    log.feed({"stage": "deal", "your_id": 1}, [])
    log.feed({"stage": "play", "history": [
        {"player": 0, "response": [[53], [53]]},
    ]}, [])
    assert [(m.seat, m.is_pass) for m in log.moves] == [(0, False), (1, True)]


@pytest.mark.parametrize("blank", [[], {}])
def test_opening_lead_does_not_select_positional_history(blank):
    # No earlier play exists. Empty platform padding must not enable the
    # inference of missing passes when a player beats a partner who went out.
    lead = {"stage": "play", "history": [blank] * 4}
    response = [[40], [40]]
    log = RoundLog()
    log.feed({"stage": "deal", "your_id": 0})
    log.feed(lead, response)
    log.feed({"stage": "play", "history": [
        {"player": 0, "response": response},
        {"player": 1, "response": [[], []]},
        {"player": 2, "response": [[], []]},
        {"player": 3, "response": [[], []]},
    ]})
    assert not log.positional
    assert [move.seat for move in log.moves] == [0, 1, 2, 3]


# ---- the NumPy actor -------------------------------------------------------------

def torch_logits(actor, stream, obs, seat, cand, round_index):
    """The torch actor's logits for one decision (the reference forward)."""
    inputs = DecisionInputs(
        streams=StreamBatch.from_streams([stream], "cpu"),
        match_index=torch.zeros(1, dtype=torch.long),
        prefix=torch.tensor([stream.prefix]), obs=torch.as_tensor(obs[None]),
        seat=torch.tensor([seat]), cand=torch.as_tensor(cand),
        offsets=torch.tensor([0, len(cand)]), round_index=torch.tensor([int(round_index)]))
    with torch.no_grad():
        rank_out = actor.rank_out()
        state_t = actor.decision_states(None, inputs, rank_out=rank_out)
        return actor.candidate_logits(state_t, inputs.cand, inputs.offsets, obs=inputs.obs,
                                      rank_tokens=actor.rank_tokens(rank_out)).numpy()


def test_numpy_actor_matches_torch(player, rounds=1):
    """Play decisions of a match (``rounds`` rounds) scored by both forwards."""
    actor, _, weights = player
    numpy_actor = NumpyHistoryActor.load(weights)
    numpy_actor.router_block = 5             # several candidate blocks per decision
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.new_match(state, 7)
    stream = PublicStream()
    rng = random.Random(3)
    from eval.history_policy import apply_and_observe

    class Listener:
        def observe(self, event):
            stream.append(event)

    compared = {}
    while True:
        if int(state.phase) == int(gd.Phase.RoundEnd):
            engine.end_round(state)
            if int(state.phase) == int(gd.Phase.MatchEnd) or int(state.round_index) + 1 >= rounds:
                break
            engine.begin_round(state)
            continue
        if int(state.phase) not in (1, 2, 3):
            break
        actions = engine.legal_actions(state)
        seat = int(state.to_move)
        r = int(state.round_index)
        if int(state.phase) == 3 and len(actions) > 1 and compared.get(r, 0) < 40:
            obs = np.asarray(state.observation(seat), dtype=np.float32)
            cand = np.stack([engine.encode_action(a, state, seat) for a in actions]).astype(np.float32)
            expected = torch_logits(actor, stream, obs, seat, cand, r)
            tokens, rounds_, phases = stream.arrays()
            got = numpy_actor.logits(tokens, rounds_, phases, obs, seat, cand, r)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=1e-4)
            compared[r] = compared.get(r, 0) + 1
        apply_and_observe(engine, state, actions[rng.randrange(len(actions))], (Listener(),))
    assert all(compared.get(r, 0) >= 20 for r in range(rounds)), compared


@pytest.mark.parametrize("model", [LEMMA, BOREL2], ids=["lemma", "borel2"])
def test_round_summaries_match_torch_across_rounds(tmp_path, model):
    """Rounds 1.. read the summaries of the finished rounds; also with fewer kept rounds
    (``max_rounds``) than finished ones."""
    torch.set_num_threads(1)
    for max_rounds in (16, 2):
        actor, critic = fresh_player(replace(model, max_rounds=max_rounds), seed=11)
        spread(actor)
        path, weights = tmp_path / f"r{max_rounds}.pt", tmp_path / f"r{max_rounds}.npz"
        save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=11))
        export(path, weights)
        test_numpy_actor_matches_torch((actor, path, weights), rounds=4)


@pytest.mark.parametrize("reviews", ["", "2", "1,3"])
def test_grid_context_is_private_and_reusable(match, tmp_path, reviews):
    """Interleave two decisions and score the first again, including pass."""
    from tests.support.grid import grid_streams

    torch.set_num_threads(1)
    actor, critic = fresh_player(replace(BOREL2, grid_reviews=reviews), seed=19)
    spread(actor)
    path, archive = tmp_path / "grid.pt", tmp_path / "grid.npz"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="grid", seed=19))
    export(path, archive)
    with np.load(archive, allow_pickle=False) as weights:
        keys = {k for k in actor.state_dict() if k.startswith("grid.")}
        assert keys and keys.issubset(weights.files)
        assert not any(k.startswith(("teaching_head.", "critic.", "response_head.")) for k in weights)
    player = NumpyHistoryActor.load(archive)
    history, records = match
    rnd, prefix, seat, obs, cand = records[-1]
    stream, = grid_streams(history, [prefix])
    encoded, positions = player.memory(*stream.arrays(), rnd)
    public = encoded.copy()
    state, context = player.decision(encoded, obs, seat, rnd, positions)
    original = context.slots.copy()
    expected = torch_logits(actor, stream, obs, seat, cand, rnd)
    with pytest.raises(ValueError, match="grid context"):
        player.candidate_logits(state, cand, obs, rank_tokens=original)
    first = player.candidate_logits(state, cand, obs, rank_tokens=context)
    np.testing.assert_allclose(first, expected, atol=2e-5, rtol=1e-4)
    _, _, other_seat, other_obs, _ = records[0]
    player.decision(encoded, other_obs, other_seat, rnd, positions)
    again = player.candidate_logits(state, cand, obs, rank_tokens=context)
    np.testing.assert_array_equal(again, first, strict=True)
    np.testing.assert_array_equal(context.slots, original)
    np.testing.assert_array_equal(encoded, public)


def test_botzone_tribute_deal_reads_an_empty_past(player):
    """A Botzone deal that opens with tribute is round 1 of a match the bot never saw: its
    stream starts at round 1. The NumPy actor scores it as the torch reference does on the
    same stream (an empty round 0 summarized); judge games cover the replay end to end."""
    actor, _, weights = player
    numpy_actor = NumpyHistoryActor.load(weights)
    engine = gd.Engine(gd.RuleConfig.botzone(), gd.ActionConfig.full())
    engine.auto_pass = False
    rng = random.Random(12)
    deck = [c for c in range(54) for _ in range(2)]
    rng.shuffle(deck)
    deal = gd.DealSpec()
    deal.hands = [sorted(deck[27 * s:27 * (s + 1)]) for s in range(4)]
    deal.level, deal.team_levels, deal.owner = 4, [4, 4], -1
    deal.prev_order = [0, 1, 3, 2]          # the dweller (seat 2) pays the banker
    state = gd.MatchState()
    engine.set_deal(state, deal)
    assert int(state.round_index) == 1
    stream = PublicStream()
    from eval.history_policy import apply_and_observe

    class Listener:
        def observe(self, event):
            stream.append(event)

    compared = 0
    while int(state.phase) in (1, 2, 3) and compared < 15:
        actions = engine.legal_actions(state)
        seat = int(state.to_move)
        if int(state.phase) == 3 and len(actions) > 1:
            obs = np.asarray(state.observation(seat), dtype=np.float32)
            cand = np.stack([engine.encode_action(a, state, seat) for a in actions]).astype(np.float32)
            expected = torch_logits(actor, stream, obs, seat, cand, 1)
            tokens, rounds, phases = stream.arrays()
            assert set(rounds.tolist()) == {1}
            got = numpy_actor.logits(tokens, rounds, phases, obs, seat, cand, 1)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=1e-4)
            compared += 1
        apply_and_observe(engine, state, actions[rng.randrange(len(actions))], (Listener(),))
    assert compared >= 10


def test_player_caches_only_reused_weights():
    from collections import Counter

    from eval.botzone.export import _byte_planes
    from eval.botzone.numpy_actor import _Weights

    reads = Counter()
    matrix = np.arange(15, dtype=np.float32).reshape(5, 3)

    class Archive(dict):
        def __getitem__(self, key):
            reads[key] += 1
            return super().__getitem__(key)

    tower = "action_tower.0.weight"
    norm = "candidate_router.layers.0.ln_b1.bias"
    large = "candidate_router.layers.0.q_proj_b.weight"
    source = Archive({tower: _byte_planes(matrix), norm: matrix[0], large: matrix})
    weights = _Weights(source)
    for _ in range(2):
        np.testing.assert_array_equal(weights[tower], matrix)
        np.testing.assert_array_equal(weights[norm], matrix[0])
        np.testing.assert_array_equal(weights[large], matrix)
    assert reads == {tower: 1, norm: 1, large: 2}


@pytest.mark.parametrize("storage", ["compact", "packed"])
def test_lossless_export_is_bit_exact(player, tmp_path, storage):
    _, checkpoint, weights = player
    packed = tmp_path / f"{storage}.npz"
    export(checkpoint, packed, **{storage: True})
    with np.load(weights, allow_pickle=False) as full, np.load(packed, allow_pickle=False) as archive:
        assert full.files == archive.files
        assert str(full["__config__"]) == str(archive["__config__"])
        if storage == "compact":
            assert any(archive[k].dtype == np.uint8 for k in archive.files)
        else:
            assert any(archive[k].dtype.names for k in archive.files)
        for source in (packed, archive):
            actor = NumpyHistoryActor.load(source)
            for k in full.files:
                if k == "__config__":
                    continue
                want, got = full[k], actor.w[k]
                assert got.dtype == want.dtype == np.float32
                assert got.shape == want.shape and got.tobytes() == want.tobytes()
    with pytest.raises(ValueError, match="float32"):
        export(checkpoint, packed, dtype="float16", **{storage: True})


def test_packed_storage_preserves_literal_bytes_and_odd_tail(tmp_path):
    from eval.botzone.export import _pack_fp32
    from eval.botzone.numpy_actor import SplitWeights, _Weights

    # Include all 256 possible high bytes, both signed zeros, infinities,
    # subnormals and noncanonical NaN payloads. Exercise a noncontiguous input.
    bits = np.full(95 * 97, 0x3f800001, dtype="<u4")
    bits[:256] = np.arange(256, dtype=np.uint32) << 24
    bits[256:262] = [1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc01234, 0xff800001]
    bits[-1] = 0x80123456
    matrix = bits.view("<f4").reshape(95, 97).T
    same = np.ones((128, 64), dtype=np.float32)
    spread = np.tile(bits[:256], 32).reshape(128, 64).view("<f4")
    path = tmp_path / "mixed.npz"
    source = dict(matrix=matrix, same=same, spread=spread, tiny=matrix[:3])
    np.savez(path, **{key: _pack_fp32(a) for key, a in source.items()})
    with np.load(path, allow_pickle=False) as part:
        assert part["matrix"]["indices"].size > 0
        assert part["same"]["indices"].size == 0
        assert part["spread"].dtype == part["tiny"].dtype == np.float32
        for reader in (part, SplitWeights([part])):
            weights = _Weights(reader)
            for key, array in source.items():
                restored = weights[key]
                assert restored.shape == array.shape and restored.dtype == np.float32
                assert restored.tobytes() == array.tobytes()


def test_packed_storage_rejects_incompatible_flags(tmp_path):
    from eval.botzone.export import main

    with pytest.raises(ValueError, match="mutually exclusive"):
        export("absent.pt", tmp_path / "bad.npz", compact=True, packed=True)
    for flags in (["--compact"], ["--dtype", "float16"]):
        with pytest.raises(SystemExit, match="2"):
            main(["absent.pt", str(tmp_path / "bad.npz"), "--packed", *flags])


def test_float16_weights_widen_to_float32(player, tmp_path):
    """FP16 storage: half the tensor bytes, FP32 arithmetic, the same greedy choices on
    the test actor."""
    actor, checkpoint, weights = player
    half = tmp_path / "half.npz"
    export(checkpoint, half, dtype="float16")
    full_actor, half_actor = NumpyHistoryActor.load(weights), NumpyHistoryActor.load(half)
    with np.load(half) as z:
        assert all(z[k].dtype == np.float16 for k in z.files
                   if not k.startswith("__") and k != "obs_mask_prob")
        assert json.loads(str(z["__config__"]))["weight_dtype"] == "float16"
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.new_match(state, 9)
    stream = PublicStream()
    rng = random.Random(8)
    from eval.history_policy import apply_and_observe

    class Listener:
        def observe(self, event):
            stream.append(event)

    compared = 0
    while int(state.phase) == 3 and compared < 20:
        actions = engine.legal_actions(state)
        seat = int(state.to_move)
        if len(actions) > 1:
            obs = np.asarray(state.observation(seat), dtype=np.float32)
            cand = np.stack([engine.encode_action(a, state, seat) for a in actions]).astype(np.float32)
            tokens, rounds, phases = stream.arrays()
            a = full_actor.logits(tokens, rounds, phases, obs, seat, cand, 0)
            b = half_actor.logits(tokens, rounds, phases, obs, seat, cand, 0)
            assert b.dtype == np.float32
            np.testing.assert_allclose(b, a, atol=0.05)
            if compared == 0:
                for path, expected in ((weights, a), (half, b)):
                    with np.load(path, allow_pickle=False) as archive:
                        actor = NumpyHistoryActor.load(archive)
                        actual = actor.logits(tokens, rounds, phases, obs, seat, cand, 0)
                        np.testing.assert_array_equal(actual, expected, strict=True)
            compared += 1
        apply_and_observe(engine, state, actions[rng.randrange(len(actions))], (Listener(),))
    assert compared >= 10


# The decoder fixture covers the Nov 30 options (masked observation, candidate
# context); this adds the B+ actor's set: full observation, afterstate without
# context, on the single reader.
@pytest.mark.parametrize("option", [
    {"negative_slope": 0.01, "hidden_norm": True, "candidate_afterstate": True}],
    ids=lambda o: "-".join(o))
def test_numpy_single_reader_options_match_torch(option, tmp_path):
    torch.set_num_threads(1)
    actor, critic = fresh_player(replace(SMALL, **option), seed=11)
    spread(actor)
    path, weights = tmp_path / "small.pt", tmp_path / "small.npz"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=11))
    export(path, weights)
    test_numpy_actor_matches_torch((actor, path, weights))


# ---- reconstruction ----------------------------------------------------------------

def test_token_stream_equals_public_stream():
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.new_match(state, 2)
    ours, theirs = mirror.TokenStream(), PublicStream()
    from eval.history_policy import apply_and_observe

    class Both:
        def observe(self, event):
            ours.append(event)
            theirs.append(event)

    while int(state.phase) in (1, 2, 3):
        actions = engine.legal_actions(state)
        apply_and_observe(engine, state, actions[engine.greedy(state)], (Both(),))
    tokens, rounds, phases = ours.arrays()
    np.testing.assert_array_equal(tokens, theirs.tokens)
    np.testing.assert_array_equal(rounds, theirs.rounds)
    np.testing.assert_array_equal(phases, theirs.phases)


def test_actor_inputs_do_not_depend_on_the_hidden_filling(player):
    """Different fillings of the unseen hands give the same observation,
    candidates and public stream at every bot decision."""
    _, _, weights = player
    bot = Bot(weights)
    checked = []
    original = bot._respond

    def spy(log):
        if log.stage == "play":
            views = []
            for seed in (0, 1, 2):
                built = mirror.rebuild(log, seed=seed)
                actions = built.state.legal_actions()
                obs, cand = mirror.decision_arrays(built, actions)
                views.append((obs, cand, *built.stream.arrays()))
            for other in views[1:]:
                for a, b in zip(views[0], other):
                    np.testing.assert_array_equal(a, b)
            checked.append(1)
        return original(log)

    bot._respond = spy
    rng = random.Random(4)
    for kind in ("none", "single", "double", "double"):
        seats = [judge.InProcessSeat(bot), judge.GreedySeat(), judge.InProcessSeat(bot),
                 judge.GreedySeat()]
        judge.Referee(seats, random.Random(rng.getrandbits(32))).play_game(kind)
    assert len(checked) > 50


@pytest.mark.parametrize("history_format", ["botzone", "positional"])
def test_judge_games_match_the_torch_policy(player, history_format):
    _, checkpoint, weights = player
    report = judge.run(["bot", "greedy", "bot", "greedy"], 12, 9, str(weights),
                       reference=str(checkpoint), history_format=history_format)
    counts = report["counts"]
    assert report["illegal"] == []
    assert not any(key.startswith("note_") for key in counts), report["note_samples"]
    assert counts.get("agree_different", 0) == 0
    assert counts["agree_same"] > 200


@deployment_player
def test_bot_process_both_modes(player):
    _, _, weights = player
    import sys
    command = f"{sys.executable} -m eval.botzone.bot --weights {weights}"
    for seats in (["proc:" + command, "greedy", "bot", "greedy"],
                  ["proc:" + command + " --traditional", "greedy", "greedy", "greedy"]):
        report = judge.run(seats, 1, 3, str(weights), swap=False)
        assert report["illegal"] == [], report
        assert not any(key.startswith("note_") for key in report["counts"]), report


@deployment_player
def test_packed_zip_runs_without_gd_or_torch(player, tmp_path):
    """The upload archive runs from a clean path: no repo, no gd, no torch."""
    import sys

    from eval.botzone.pack import pack

    _, _, weights = player
    archive = tmp_path / "gz_bot.zip"
    pack(weights, archive, embed=True)
    guard = tmp_path / "guard"
    guard.mkdir()
    # Any import of gd or torch fails inside the bot process.
    (guard / "gd.py").write_text("raise ImportError('gd is not available on Botzone')\n")
    (guard / "torch.py").write_text("raise ImportError('torch is not available on Botzone')\n")
    command = f"{sys.executable} {archive}"
    env_path = str(guard)
    import os
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = env_path
    try:
        report = judge.run(["proc:" + command, "greedy", "proc:" + command + " --traditional",
                            "greedy"], 1, 4, None, swap=False)
    finally:
        if old is None:
            del os.environ["PYTHONPATH"]
        else:
            os.environ["PYTHONPATH"] = old
    assert report["illegal"] == [], report
    assert not any(key.startswith("note_") for key in report["counts"]), report


@deployment_player
def test_traditional_deal_leaves_model_tensors_on_disk(player, monkeypatch, capsys):
    import io
    import sys

    from eval.botzone.bot import main

    reads = set()
    original = np.lib.npyio.NpzFile.__getitem__

    def record(archive, name):
        reads.add(name)
        return original(archive, name)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", record)
    deal = {"stage": "deal", "deliver": list(range(27)), "your_id": 0,
            "global": {"level": "2", "tribute": 0, "first": -1, "last": -1}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(deal) + "\n"))
    main(["--weights", str(player[2])])
    assert json.loads(capsys.readouterr().out)["response"] == []
    assert "__config__" in reads
    assert reads <= {"__config__", "obs_mask_prob"}


def test_single_file_legacy_blas(monkeypatch):
    """Only old Linux wheels on compatible CPUs should override autodetection."""
    import os
    import sys
    from unittest.mock import mock_open

    from eval.botzone.pack import SINGLE_RUNTIME

    def target(flags, version=(3, 6), preset=None):
        with monkeypatch.context() as patch:
            env = {} if preset is None else {"OPENBLAS_CORETYPE": preset}
            patch.setattr(os, "environ", env)
            patch.setattr(sys, "version_info", version)
            patch.setattr(sys, "platform", "linux")
            reader = mock_open(read_data=flags or "")
            if flags is None:
                reader.side_effect = PermissionError
            patch.setattr("builtins.open", reader)
            exec(SINGLE_RUNTIME, {})
            return env.get("OPENBLAS_CORETYPE")

    common = "flags : avx2 fma"
    wide = common + " avx512f avx512cd avx512bw avx512dq avx512vl"
    assert target(wide) == "SkylakeX"
    assert target(wide + "\n" + common) == "Haswell"
    assert target(common + "\nflags : avx2") is None
    assert target(None) is None and target("") is None
    assert target(wide, version=(3, 12)) is None
    assert target(wide, preset="user") == "user"


@deployment_player
def test_single_file_package_uses_versioned_weights(player, tmp_path):
    import shutil
    import subprocess
    import sys

    from eval.botzone.pack import pack_single
    data = tmp_path / 'data'
    data.mkdir()
    shutil.copy(player[2], data / 'versioned.npz')
    script = tmp_path / 'bot.py'
    pack_single(script, 'versioned.npz', search=True)
    request = {'requests': [{'stage': 'deal', 'deliver': list(range(27)), 'your_id': 0,
                            'global': {'level': '2', 'tribute': 0, 'first': -1, 'last': -1}}],
               'responses': []}
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                            input=json.dumps(request)+'\n', text=True, capture_output=True,
                            check=True, timeout=10)
    out = json.loads(result.stdout)
    assert out['response'] == []
    with np.load(player[2], allow_pickle=False) as archive:
        config = json.loads(str(archive["__config__"]))
    assert config["checkpoint"] == player[1].name
    assert json.loads(out["debug"])["checkpoint"] == config["checkpoint_id"][:12]


@pytest.mark.parametrize("storage", [{}, {"compact": True}, {"packed": True}])
def test_split_upload_keeps_each_tensor_and_the_greedy_choice(player, tmp_path, storage):
    import subprocess
    import sys
    import zipfile

    from eval.botzone.bot import answer
    from eval.botzone.pack import main

    _, checkpoint, weights = player
    source = tmp_path / "release.npz"
    script = tmp_path / "bot.py"
    export(checkpoint, source, **storage)
    main([str(source), str(script), "--split"])
    with zipfile.ZipFile(source) as original:
        seen = []
        for i in range(1, 9):
            with zipfile.ZipFile(tmp_path / "data" / f"release-{i}.npz") as part:
                assert part.namelist()
                for name in part.namelist():
                    assert part.getinfo(name).compress_type == original.getinfo(name).compress_type
                    assert part.read(name) == original.read(name)
                    seen.append(name)
        assert sorted(seen) == sorted(original.namelist())

    deal = {"stage": "deal", "your_id": 0, "deliver": random.Random(17).sample(range(108), 27),
            "global": {"level": "2", "tribute": 0, "first": -1, "last": -1}}
    turns = [deal, {"stage": "play", "history": [{}] * 4, "pass_on": -1, "done": []}]
    expected = answer(Bot(str(weights)), turns, [[]])
    run = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path, timeout=10,
                         input=json.dumps({"requests": turns, "responses": [[]]}) + "\n",
                         text=True, capture_output=True, check=True)
    actual = json.loads(run.stdout)
    debug = json.loads(actual["debug"])
    assert not debug.get("notes") and not json.loads(expected["debug"]).get("notes")
    assert debug["checkpoint"] == json.loads(expected["debug"])["checkpoint"]
    assert actual["response"] == expected["response"]


def test_split_weight_reader_preserves_array_layout_and_rejects_objects(tmp_path):
    from eval.botzone.numpy_actor import SplitWeights

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.savez(tmp_path / "one.npz", first=a, half=a.astype(np.float16))
    np.savez_compressed(tmp_path / "two.npz", second=a + 1, column=np.asfortranarray(a),
                        objects=np.array([None], dtype=object))
    with np.load(tmp_path / "one.npz", allow_pickle=False) as one, np.load(
            tmp_path / "two.npz", allow_pickle=False) as two:
        weights = SplitWeights([one, two])
        for part, key in ((one, "first"), (two, "second"), (one, "half"), (two, "column")):
            expected, actual = part[key], weights[key]
            assert actual.dtype == expected.dtype
            assert actual.flags.f_contiguous == expected.flags.f_contiguous
            np.testing.assert_array_equal(actual, expected)
        with pytest.raises(ValueError, match="allow_pickle=False"):
            weights["objects"]


def test_split_weight_reader_checks_crc_and_supports_newer_headers(tmp_path):
    import io
    import zipfile

    from eval.botzone.numpy_actor import SplitWeights

    a = np.arange(7, dtype=np.float32)
    source = tmp_path / "mixed.npz"
    with zipfile.ZipFile(source, "w") as part:
        for version in (1, 2):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, a, version=(version, 0), allow_pickle=False)
            part.writestr(f"v{version}.npy", buf.getvalue())
    # Corrupt the last byte of the first stored payload, keeping its header intact.
    raw = bytearray(source.read_bytes())
    raw[raw.index(a.tobytes()) + a.nbytes - 1] ^= 1
    source.write_bytes(raw)
    with np.load(source, allow_pickle=False) as part:
        weights = SplitWeights([part])
        np.testing.assert_array_equal(weights["v2"], a)
        with pytest.raises(zipfile.BadZipFile):
            weights["v1"]


def test_export_rejects_unsupported_architecture(tmp_path):
    from tests.support.models import make_checkpoint  # only this test needs a checkpoint
    ckpt, actor = make_checkpoint(tmp_path, private_decoder_layers=1)
    with pytest.raises(ValueError) as numpy_error:
        NumpyHistoryActor({}, asdict(actor.config))
    destination = tmp_path / "bad.npz"
    with pytest.raises(ValueError) as export_error:
        export(ckpt, destination)
    assert str(export_error.value) == str(numpy_error.value)
    assert not destination.exists()


@pytest.mark.parametrize("change", [
    dict(private_hidden=0, private_layers=1, private_query_slots=1, trunk_hidden=0,
         candidate_rank_readout=False, private_rank_layers=0),  # router on the single reader
], ids=["router_single_reader"])
def test_numpy_actor_rejects_unimplemented_lemma_variants(change):
    config = {**asdict(LEMMA), **change}
    with pytest.raises(ValueError):
        NumpyHistoryActor({}, config)
