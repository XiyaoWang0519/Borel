"""Evaluation side of learned tribute and simultaneous double exchanges.

A double tribute and a double back-tribute are simultaneous (RULES.md 9.2):
the engine asks one seat after the other, but the first choice stays private
until the phase settles. These tests pin that every evaluator follows that
(the scalar event helper, the batched runner, DanLM arenas, the Botzone
mirror and the browser table), and that a history checkpoint can be played
with learned or heuristic exchanges and compared with itself.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import random
import threading

import gd
import numpy as np
import pytest
import torch

from eval.batched import play_duplicate_batch
from eval.duplicate import generate_deals, play_duplicate, play_round_seats
from eval.history_events import apply_and_observe, held_exchange_count
from eval.history_policy import HistoryPolicy, load_history_policy
from eval.policies import GreedyPolicy, checkpoint_path_from_spec, load_policy
from eval.tribute import (assert_same_play_model, evaluate_tribute_duplicates,
                          generate_tribute_deals, load_same_checkpoint_arms)
from train.history_model import (HistoryPolicyConfig, PublicStream, checkpoint_payload,
                                 fresh_player, save_history_checkpoint)
from train.public_history import public_token

TINY = HistoryPolicyConfig(width=16, layers=1, heads=2, action_width=16, fusion_width=16,
                           critic_width=16, critic_layers=1)
PLAY, TRIBUTE, BACK = int(gd.Phase.Play), int(gd.Phase.Tribute), int(gd.Phase.BackTribute)
EXCHANGE = (TRIBUTE, BACK)


def _save(path, seed, config=None):
    torch.set_num_threads(1)
    actor, critic = fresh_player(TINY, seed=seed)
    # Spread the weights so the actor's exchange choices differ from the heuristic.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=seed,
                                                     config=config))
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return _save(tmp_path_factory.mktemp("learned") / "tiny.pt", 3)


@pytest.fixture(scope="module")
def learned_checkpoint(tmp_path_factory):
    return _save(tmp_path_factory.mktemp("learned") / "learned.pt", 3,
                 {"tribute_policy": "learned"})


def double_deals(count: int, seed: int = 41) -> list[gd.DealSpec]:
    """Tribute deals that open a double tribute (no anti-tribute)."""
    out = []
    for deal in generate_tribute_deals(400, seed):
        order = list(deal.prev_order)
        if order[0] % 2 != order[1] % 2:
            continue
        state = gd.MatchState()
        gd.Engine().set_deal(state, deal)
        if int(state.phase) == TRIBUTE:
            out.append(deal)
        if len(out) == count:
            return out
    raise AssertionError("not enough double-tribute deals")


def partner_single_deals(count: int, seed: int = 43) -> list[gd.DealSpec]:
    """Single tribute paid to the payer's own partner."""
    out = []
    for deal in generate_tribute_deals(400, seed):
        order = list(deal.prev_order)
        if order[0] % 2 == order[1] % 2 or order[0] % 2 != order[3] % 2:
            continue
        state = gd.MatchState()
        gd.Engine().set_deal(state, deal)
        if int(state.phase) == TRIBUTE:
            out.append(deal)
        if len(out) == count:
            return out
    raise AssertionError("not enough partner-tribute deals")


def last_for_exchange(phase: int, count: int, greedy: int) -> int:
    """A fixed non-heuristic exchange rule both paths can follow."""
    return count - 1 if phase in EXCHANGE else greedy


# ---- scalar and batched streams ------------------------------------------------

class LastExchangeRecorder:
    """Greedy play, last exchange candidate; records the public stream."""
    needs_history = True
    name = "last-exchange"

    def __init__(self):
        self.stream = PublicStream()
        self.events = []

    def start_match(self, match_id=-1):
        self.stream.reset(match_id)
        self.events.clear()

    def observe(self, event):
        self.stream.append(event)
        self.events.append(event)

    def select(self, engine, state, actions, rng):
        return last_for_exchange(int(state.phase), len(actions), engine.greedy(state))


def vecenv_events(deal):
    env = gd.VecEnv(1, 1, 0, log_public_actions=True)
    env.reset([deal])
    events, done = [], False
    while not done:
        batch = env.pending()
        events.extend(env.drain_public_actions())
        done = any(r.match_id == 0 for r in env.drain_finished_rounds())
        if done:
            break
        offsets = np.asarray(batch.offsets)
        phases = np.asarray(batch.phase)
        greedy = np.asarray(batch.greedy_choice)
        choices = np.array([last_for_exchange(int(phases[i]), int(offsets[i + 1] - offsets[i]),
                                              int(greedy[i])) for i in range(len(phases))],
                           dtype=np.int32)
        env.step(choices)
    return [e for e in events if e.match_id == 0 and e.round_index == 1]


def test_scalar_stream_matches_vecenv_on_double_exchanges_with_non_heuristic_choices():
    for deal in double_deals(4):
        recorder = LastExchangeRecorder()
        recorder.start_match()
        engine, state = gd.Engine(), gd.MatchState()
        engine.set_deal(state, deal)
        play_round_seats(engine, state, [recorder] * 4, seed=0)
        events = vecenv_events(deal)
        tokens, rounds, phases = recorder.stream.arrays()
        np.testing.assert_array_equal(tokens, np.stack([public_token(e) for e in events]))
        np.testing.assert_array_equal(phases, [int(e.phase) for e in events])
        assert [e.seat for e in recorder.events] == [int(e.seat) for e in events]
        exchange = [e for e in recorder.events if e.phase in EXCHANGE]
        order = list(deal.prev_order)
        tributes = [e for e in exchange if e.phase == TRIBUTE]
        backs = [e for e in exchange if e.phase == BACK]
        # Canonical order: Third then Dweller; both counts after settlement.
        assert [e.seat for e in tributes] == [order[2], order[3]]
        assert [e.cards_left for e in tributes] == [26, 26]
        assert [e.cards_left for e in backs] == [27, 27]
        assert sorted(e.seat for e in backs) == sorted(order[:2])


def test_first_exchange_choice_is_held_until_the_phase_settles():
    deal = double_deals(1)[0]
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.set_deal(state, deal)
    heard = []
    sink = type("Sink", (), {"observe": lambda self, e: heard.append(e)})()
    while int(state.phase) in EXCHANGE:
        phase = int(state.phase)
        before = len(heard)
        event = apply_and_observe(engine, state, engine.legal_actions(state)[0], [sink])
        if int(state.phase) == phase:          # the first of two: nothing public yet
            assert event is None and len(heard) == before
            assert held_exchange_count(state) == 1
        else:
            assert len(heard) == before + 2 and event is heard[-1]
            assert held_exchange_count(state) == 0
    # A copy taken mid-exchange cannot settle: an event would go missing.
    state = gd.MatchState()
    engine.set_deal(state, deal)
    apply_and_observe(engine, state, engine.legal_actions(state)[0], [sink])
    copy = gd.MatchState.deserialize(state.serialize())
    with pytest.raises(RuntimeError, match="held exchange"):
        apply_and_observe(engine, copy, engine.legal_actions(copy)[0], [sink])


@pytest.mark.parametrize("tribute_policy", ["heuristic", "learned"])
def test_batched_history_play_equals_scalar_on_exchange_deals(checkpoint, tribute_policy):
    policy = load_history_policy(checkpoint, tribute_policy=tribute_policy)
    deals = double_deals(3) + partner_single_deals(2)
    scalar = [play_duplicate(deal, policy, GreedyPolicy(), seed=i) for i, deal in enumerate(deals)]
    batched = play_duplicate_batch(deals, (policy, policy), (GreedyPolicy(), GreedyPolicy()))
    assert scalar == batched


def test_learned_scalar_and_batched_actually_choose_exchanges(checkpoint, monkeypatch):
    learned = load_history_policy(checkpoint, tribute_policy="learned")
    heuristic = load_history_policy(checkpoint)
    calls = Counter()
    original = HistoryPolicy.act

    def act(self, inputs, generator=None, encoded=None):
        calls[self.tribute_policy] += 1
        return original(self, inputs, generator, encoded)

    monkeypatch.setattr(HistoryPolicy, "act", act)
    deal = double_deals(1)[0]
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.set_deal(state, deal)
    learned.start_match()
    exchange_calls = 0
    while int(state.phase) in EXCHANGE:
        actions = engine.legal_actions(state)
        before = calls["learned"]
        index = learned.select(engine, state, actions, random.Random(0))
        exchange_calls += calls["learned"] - before
        # One candidate takes no forward pass; several take one.
        assert calls["learned"] - before == (len(actions) > 1)
        apply_and_observe(engine, state, actions[index], [learned])
    assert exchange_calls > 0
    heuristic.start_match()
    state = gd.MatchState()
    engine.set_deal(state, deal)
    before = calls["heuristic"]
    while int(state.phase) in EXCHANGE:
        actions = engine.legal_actions(state)
        assert heuristic.select(engine, state, actions, random.Random(0)) == engine.greedy(state)
        apply_and_observe(engine, state, actions[engine.greedy(state)], [heuristic])
    assert calls["heuristic"] == before


def test_second_returner_inputs_ignore_the_first_return(checkpoint):
    """Invisibility gate, scalar evaluator: whatever the first returner holds
    back, the second returner's stream, observation, candidates and logits are
    the same."""
    policy = load_history_policy(checkpoint, tribute_policy="learned")
    checked = 0
    for deal in double_deals(6):
        engine, state = gd.Engine(), gd.MatchState()
        engine.auto_pass = False
        engine.set_deal(state, deal)
        policy.start_match()
        while int(state.phase) == TRIBUTE:
            apply_and_observe(engine, state, engine.legal_actions(state)[engine.greedy(state)],
                              [policy])
        first = engine.legal_actions(state)
        if len(first) < 2:
            continue
        views = []
        for action in first:
            branch = gd.MatchState.deserialize(state.serialize())
            view = HistoryPolicy(policy.actor, heuristic_tribute=False)
            view.start_match()
            view.stream = copy.deepcopy(policy.stream)
            apply_and_observe(engine, branch, action, [view])
            assert int(branch.phase) == BACK
            actions = engine.legal_actions(branch)
            inputs = view.decision_inputs(engine, branch, actions)
            with torch.inference_mode():
                logits = view.actor.candidate_log_probs(inputs)
            views.append((np.asarray(view.stream.arrays()[0]), inputs.obs.numpy(),
                          inputs.cand.numpy(), logits.numpy()))
        for other in views[1:]:
            for a, b in zip(views[0], other):
                np.testing.assert_array_equal(a, b)
        checked += 1
    assert checked >= 3


# ---- the override and same-checkpoint A/B ---------------------------------------

def test_tribute_policy_override_and_checkpoint_default(checkpoint, learned_checkpoint):
    plain = load_history_policy(checkpoint)
    assert plain.heuristic_tribute and plain.tribute_policy == "heuristic"
    assert "/tribute=" not in plain.name
    forced = load_history_policy(checkpoint, tribute_policy="learned")
    assert not forced.heuristic_tribute and forced.name.endswith("/tribute=learned")
    assert forced.checkpoint_id == plain.checkpoint_id
    trained = load_policy(str(learned_checkpoint))
    assert not trained.heuristic_tribute and trained.checkpoint_tribute_policy == "learned"
    back = load_policy(str(learned_checkpoint), tribute_policy="heuristic")
    assert back.heuristic_tribute and back.name.endswith("/tribute=heuristic")
    spec = load_policy(f"tribute=learned:{checkpoint}")
    assert not spec.heuristic_tribute
    assert load_policy(f"tribute=learned:sample:{checkpoint}").sample
    assert checkpoint_path_from_spec(f"tribute=heuristic:{learned_checkpoint}") == learned_checkpoint
    with pytest.raises(ValueError):
        load_history_policy(checkpoint, tribute_policy="sometimes")
    with pytest.raises(ValueError, match="conflicting"):
        load_policy(f"tribute=learned:{checkpoint}", tribute_policy="heuristic")
    with pytest.raises(ValueError):
        load_policy("tribute=learned:greedy")
    assert isinstance(load_policy("tribute=heuristic:greedy"), GreedyPolicy)


def test_same_checkpoint_tribute_evaluation_reports_every_group(checkpoint, tmp_path):
    agent, opponent = load_same_checkpoint_arms(str(checkpoint))
    assert not agent.heuristic_tribute and opponent.heuristic_tribute
    assert agent.actor is not opponent.actor
    deals = double_deals(3) + partner_single_deals(3) + generate_tribute_deals(4, 77)
    report = evaluate_tribute_duplicates(agent, opponent, deals, seed=5, bootstrap_samples=50,
                                         plain_deals=2)
    assert report["deals"] == len(deals)
    assert report["exchange_deals"] + report["anti_tribute_deals"] == len(deals)
    assert report["multi_candidate_decisions"] >= report["learned_multi_candidate_decisions"] > 0
    assert report["deals_with_changed_choices"] > 0
    partner = report["partner_single_tribute"]
    assert partner["deals"] >= 3 and len(partner["bootstrap_95_ci"]) == 2
    assert report["breakdown"]["single_partner"]["deals"] >= 3
    assert report["no_exchange_play_check"] == {"deals": 2, "nonzero_pair_differences": 0}
    lo, hi = report["bootstrap_95_ci"]
    assert lo <= report["mean_net_levels_per_round"] <= hi
    # Only the agent's own exchanges differ from the heuristic.
    assert all(c["different_from_heuristic"] is False
               for r in report["results"] for leg in r["diagnostics"] for c in leg["choices"]
               if c["policy"] == "opponent")
    json.dumps(report, allow_nan=False)
    # The CLI writes the same report.
    from eval.tribute import main
    out = tmp_path / "tribute.json"
    main(["--checkpoint", str(checkpoint), "--deals", "3", "--seed", "11",
          "--bootstrap-samples", "20", "--output", str(out)])
    written = json.loads(out.read_text())
    assert written["mode"] == "same_checkpoint_learned_vs_heuristic"
    assert written["duplicate"]["deals"] == 3


def test_tribute_evaluation_rejects_mismatched_arms(checkpoint, tmp_path):
    agent, opponent = load_same_checkpoint_arms(str(checkpoint))
    with pytest.raises(ValueError, match="learned tribute agent"):
        assert_same_play_model(opponent, agent)
    other = _save(tmp_path / "other.pt", 4)
    stranger = load_history_policy(other)
    with pytest.raises(ValueError, match="not the same model"):
        assert_same_play_model(agent, stranger)


def test_legacy_mlp_pair_still_accepted():
    from eval.policies import ModelPolicy
    from train.model import GuandanModel, ModelConfig

    torch.manual_seed(51)
    model = GuandanModel(ModelConfig(state_width=16, state_layers=1, action_width=16,
                                     action_layers=1, fusion_width=16, fusion_layers=1))
    learned = ModelPolicy(model, heuristic_tribute=False)
    heuristic = ModelPolicy(model, heuristic_tribute=True)
    assert_same_play_model(learned, heuristic)
    report = evaluate_tribute_duplicates(learned, heuristic, generate_tribute_deals(3, 9),
                                         seed=2, bootstrap_samples=20)
    assert report["deals"] == 3 and report["no_exchange_play_check"] is None


# ---- DanLM arenas ----------------------------------------------------------------

def test_pure_danlm_second_returner_ignores_the_first_return():
    from eval.danlm import pure

    class ZeroModel:
        def __call__(self, tokens, seat, hand, legal):
            return np.zeros(len(legal), np.float32)

    checked = 0
    for deal in double_deals(6):
        engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
        engine.auto_pass = False
        probe = gd.MatchState()
        engine.set_deal(probe, deal)
        first_tokens = None
        tribute_actions = []
        while int(probe.phase) == TRIBUTE:
            action = engine.legal_actions(probe)[engine.greedy(probe)]
            tribute_actions.append(action)
            engine.apply(probe, action)
        returns = engine.legal_actions(probe)
        if len(returns) < 2:
            continue
        seen = []
        for index in range(len(returns)):
            player = pure.DanLMPlayer(ZeroModel())
            branch = gd.MatchState()
            engine.set_deal(branch, deal)
            player.begin_round(deal, branch)
            player.start_match()
            for action in tribute_actions:
                apply_and_observe(engine, branch, action, [player])
            first = player.decide(branch)
            first_tokens = first.tokens if first_tokens is None else first_tokens
            assert first.tokens == first_tokens
            apply_and_observe(engine, branch, engine.legal_actions(branch)[index], [player])
            second = player.decide(branch)
            seen.append((second.tokens, second.hand.tobytes()))
            # Both returners see the same two gives, with receivers hidden.
            assert second.tokens[:-3] == first.tokens[:-3]
        assert all(view == seen[0] for view in seen)
        checked += 1
    assert checked >= 3


def _danlm_or_skip():
    pytest.importorskip("danzero.engine.game")
    from eval.danlm import arena

    if not (arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT).is_file():
        pytest.skip("DanLM checkpoint not present")
    return arena


def _with_danlm_path():
    import os
    import sys

    root = os.environ.get("DANLM_ROOT", ".work/external/DanLM")
    if os.path.isdir(root) and root not in sys.path:
        sys.path.insert(0, root)


def test_lockstep_arena_back_records_are_simultaneous_and_learned_tribute_runs(checkpoint,
                                                                              monkeypatch):
    _with_danlm_path()
    arena = _danlm_or_skip()
    seats = arena.DanLMSeats()
    records_seen = []
    for agent in seats.agents:
        original = agent.select_tribute_back

        def back(hand, legal, back_to, records, _original=original):
            records_seen.append([tuple(r) if isinstance(r, tuple) else
                                 (r.giver, r.receiver, r.card) if hasattr(r, "giver") else repr(r)
                                 for r in records])
            return _original(hand, legal, back_to, records)
        agent.select_tribute_back = back
    policy = load_history_policy(checkpoint, tribute_policy="learned")
    exchange_choices = Counter()
    original_act = HistoryPolicy.act

    def act(self, inputs, generator=None, encoded=None):
        if int(inputs.obs[0, int(gd.OBS_PHASE):int(gd.OBS_PHASE) + 3].argmax()) != 0:
            exchange_choices["learned"] += 1
        return original_act(self, inputs, generator, encoded)

    monkeypatch.setattr(HistoryPolicy, "act", act)
    pairs = 0
    for i, deal in enumerate(double_deals(4)):
        # DanLM returns in both legs' banker seats: ours pay, theirs return.
        order = list(deal.prev_order)
        kinds = tuple("danlm" if s in order[:2] else "ours" for s in range(4))
        records_seen.clear()
        record = arena.LockstepRound(deal, kinds, policy, seats, random.Random(i)).play()
        assert record.status == "ok"
        if len(records_seen) == 2:
            assert records_seen[0] == records_seen[1]
            pairs += 1
    assert pairs >= 3
    assert exchange_choices["learned"] > 0


# ---- Botzone -----------------------------------------------------------------------

def test_pyengine_matches_gd_through_simultaneous_exchanges():
    from eval.botzone import pyengine as pe

    deals = double_deals(4) + partner_single_deals(3)
    partner_bits = 0
    for deal in deals:
        engine, state = gd.Engine(), gd.MatchState()
        engine.auto_pass = False
        engine.set_deal(state, deal)
        mirror = pe.State([list(h) for h in deal.hands], int(deal.level),
                          list(deal.team_levels), -1, list(deal.prev_order))
        while int(state.phase) in EXCHANGE:
            seat = int(state.to_move)
            assert mirror.to_move == seat and mirror.phase == int(state.phase)
            for s in range(4):
                np.testing.assert_array_equal(pe.encode_observation(mirror, s),
                                              np.asarray(state.observation(s), np.float32))
                assert sorted(mirror.hand(s)) == sorted(state.hand(s))
            if int(state.phase) == TRIBUTE:
                partner_bits += int(state.observation(seat)[int(gd.OBS_ROLES) + 5])
            actions = engine.legal_actions(state)
            index = len(actions) - 1                 # not the heuristic's pick
            card = int(actions[index].cards[0])
            mine = next(a for a in mirror.legal_actions() if a.cards == [card])
            engine.apply(state, actions[index])
            mirror.apply(mine)
            assert [(t.payer, t.receiver, t.card, t.back) for t in mirror.tribute_moves] == \
                [tuple(t) for t in state.tribute_moves]
        assert mirror.phase == int(state.phase) == PLAY
    assert partner_bits == 3       # the payer of each partner tribute knows it


@pytest.fixture(scope="module")
def botzone_weights(checkpoint, tmp_path_factory):
    from eval.botzone.export import export

    root = tmp_path_factory.mktemp("botzone-learned")
    learned, plain = root / "learned.npz", root / "plain.npz"
    assert export(checkpoint, learned, tribute_policy="learned")["tribute_policy"] == "learned"
    assert export(checkpoint, plain)["tribute_policy"] == "heuristic"
    return learned, plain


def test_exported_tribute_policy_and_old_exports(botzone_weights, tmp_path):
    from eval.botzone.numpy_actor import NumpyHistoryActor
    from eval.botzone.pack import pack

    learned, plain = botzone_weights
    assert NumpyHistoryActor.load(learned).tribute_policy == "learned"
    assert NumpyHistoryActor.load(plain).tribute_policy == "heuristic"
    # An export from before the marker existed: heuristic.
    with np.load(plain, allow_pickle=False) as z:
        config = json.loads(str(z["__config__"]))
        arrays = {k: z[k] for k in z.files if k != "__config__"}
    config.pop("tribute_policy")
    config.pop("heuristic_tribute")
    old = tmp_path / "old.npz"
    np.savez(old, __config__=np.array(json.dumps(config)), **arrays)
    assert NumpyHistoryActor.load(old).tribute_policy == "heuristic"
    assert pack(learned, tmp_path / "bot.zip", embed=True)["tribute_policy"] == "learned"


def test_botzone_learned_exchanges_mask_the_sibling_and_match_torch(checkpoint, botzone_weights):
    """At every exchange decision of the bot: the sibling's announced card
    changes nothing the actor reads, and the NumPy choice equals the torch
    learned-tribute policy on the same inputs."""
    from eval.botzone import judge, mirror
    from eval.botzone.bot import Bot

    learned, _ = botzone_weights
    reference = load_history_policy(checkpoint, tribute_policy="learned")
    bot = Bot(str(learned))
    assert bot.learned_tribute
    checked = Counter()
    original = bot._respond

    def spy(log):
        if log.stage in ("tribute", "return") and not log.resist:
            cards = log.tribute_cards if log.stage == "tribute" else log.return_cards
            siblings = [s for s in cards if s != log.me]
            built = mirror.rebuild(log)
            actions = built.state.legal_actions()
            obs, cand = mirror.decision_arrays(built, actions)
            view = (obs, cand, *built.stream.arrays())
            if siblings:
                hidden = copy_log(log, log.stage, siblings[0])
                other = mirror.rebuild(hidden)
                other_obs, other_cand = mirror.decision_arrays(other, other.state.legal_actions())
                for a, b in zip(view, (other_obs, other_cand, *other.stream.arrays())):
                    np.testing.assert_array_equal(a, b)
                checked["sibling_masked"] += 1
            if len(actions) > 1:
                inputs = reference.batch_inputs([built.stream], np.array([0]), np.array([log.me]),
                                                obs[None], cand, np.array([0, len(cand)]),
                                                round_index=np.array([built.state.round_index]))
                expected = list(actions[int(reference.act(inputs)[0])].physical)
                answer = original(log)
                assert answer == expected
                assert "learned_" + log.stage in bot.notes
                checked["learned_" + log.stage] += 1
                return answer
        return original(log)

    bot._respond = spy
    rng = random.Random(6)
    for kind in ("double", "double", "double", "single", "double", "double"):
        seats = [judge.InProcessSeat(bot), judge.GreedySeat(), judge.InProcessSeat(bot),
                 judge.GreedySeat()]
        judge.Referee(seats, random.Random(rng.getrandbits(32))).play_game(kind)
        seats = [judge.GreedySeat(), judge.InProcessSeat(bot), judge.GreedySeat(),
                 judge.InProcessSeat(bot)]
        judge.Referee(seats, random.Random(rng.getrandbits(32))).play_game(kind)
    assert checked["sibling_masked"] > 0
    assert checked["learned_tribute"] + checked["learned_return"] > 0


def copy_log(log, stage, sibling):
    """The same request log with a sibling's announced exchange card withheld."""
    hidden = copy.copy(log)
    hidden.tribute_cards = dict(log.tribute_cards)
    hidden.return_cards = dict(log.return_cards)
    (hidden.tribute_cards if stage == "tribute" else hidden.return_cards).pop(sibling)
    return hidden


# ---- browser table -------------------------------------------------------------------

def same_face_return_deal() -> gd.DealSpec:
    """Double tribute after a double win by 0 and 2, where both returners hold
    one copy of the same low card (the spade three)."""
    three = gd.card_id("S3")
    pool = Counter({c: 2 for c in range(54)})
    hands = [[], [], [], []]
    for seat, card in ((0, gd.card_id("HR")), (0, gd.card_id("HR")), (0, three), (2, three)):
        hands[seat].append(card)
        pool[card] -= 1
    rest = sorted(pool.elements())
    random.Random(8).shuffle(rest)
    for seat in range(4):
        need = 27 - len(hands[seat])
        hands[seat].extend(rest[:need])
        rest = rest[need:]
    deal = gd.DealSpec()
    deal.hands = [sorted(h) for h in hands]
    deal.level = 12
    deal.team_levels = [12, 5]
    deal.owner = 0
    deal.prev_order = [0, 2, 1, 3]
    return deal


def _table(learned: bool):
    from play.server import Game, PlayServer

    torch.set_num_threads(1)
    actor, _ = fresh_player(HistoryPolicyConfig(
        width=32, layers=2, heads=4, action_width=24, fusion_width=24, critic_width=16,
        critic_layers=1, response_mode="auxiliary", aux_heads="next,belief,outcome,lead"), seed=3)
    server = PlayServer.__new__(PlayServer)
    server.actor, server.lock = actor.eval(), threading.Lock()
    server.win_mapping = None
    server.heuristic_tribute = not learned
    game = Game(server, seed=7)
    game.state = gd.MatchState()
    game.engine.set_deal(game.state, same_face_return_deal())
    game.events = []
    game.model.start_match(1)
    return game


def test_table_reads_settled_moves_when_both_returns_are_the_same_face():
    game = _table(learned=False)
    st = game.state
    three = gd.card_id("S3")
    while int(st.phase) == TRIBUTE:
        game.apply(game.engine.legal_actions(st)[game.engine.greedy(st)])
    tributes = [e for e in game.events if e["kind"] == "tribute"]
    assert len(tributes) == 2
    receivers = {e["from"]: e["to"] for e in tributes}
    count = 0
    while int(st.phase) == BACK:
        seat = int(st.to_move)
        action = next(a for a in game.engine.legal_actions(st) if a.cards == [three])
        game.apply(action)
        count += 1
        backs = [e for e in game.events if e["kind"] == "back"]
        # The first return is not shown before the second is chosen.
        assert len(backs) == (0 if count == 1 else 2)
    backs = [e for e in game.events if e["kind"] == "back"]
    assert {(e["from"], e["to"], e["card"]) for e in backs} == \
        {(r, p, three) for p, r in receivers.items()}
    assert [(e["from"], e["to"], e["card"]) for e in backs] == \
        [(p, r, c) for p, r, c, back in st.tribute_moves if back]


def test_table_learned_model_hints_and_plays_exchanges():
    game = _table(learned=True)
    assert not game.model.heuristic_tribute
    st = game.state
    while int(st.phase) == TRIBUTE:
        game.apply(game.engine.legal_actions(st)[game.engine.greedy(st)])
    assert int(st.phase) == BACK
    if int(st.to_move) != 0:                     # the partner (seat 2) returns first
        acts = game.engine.legal_actions(st)
        game.apply(acts[game.model.select(game.engine, st, acts, random.Random(0))])
    assert game.waiting_for_human() and int(st.phase) == BACK
    view = game.view()
    assert view["pending"]["kind"] == "back" and view["pending"]["model_hint"] is True
    hints = game.hints()
    assert len(hints) == len(game.engine.legal_actions(st)) > 1
    assert sum(h["prob"] for h in hints) == pytest.approx(1.0)
    assert all(len(h["cards"]) == 1 and h["type"] == "还贡" for h in hints)
    # With heuristic exchanges the model has no view there: no hints.
    heuristic = _table(learned=False)
    st = heuristic.state
    while not (heuristic.waiting_for_human() and int(st.phase) == BACK):
        heuristic.apply(heuristic.engine.legal_actions(st)[heuristic.engine.greedy(st)])
    assert heuristic.view()["pending"]["model_hint"] is False
    assert heuristic.hints() == []
