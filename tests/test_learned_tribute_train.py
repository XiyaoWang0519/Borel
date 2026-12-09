"""Learned tribute in training (``--tribute-policy learned``, plan of 2026-12-08, module B).

* Gate 1, model level: in a double tribute and a double back-tribute, the first
  teammate's card leaves the second teammate's observation, candidates, public
  prefix and actor logits bit for bit unchanged, uncached and through the
  rollout KV and paged caches, with the round-summary and rank-frontend actor.
* Gate 2: two simultaneous learner teammates form one time step of the team
  trajectory: each row bootstraps from the first row after the phase, neither
  from the other, and swapping their order changes nothing.
* A forced single-candidate exchange row executes but is not a PPO row.
* The response and lead heads train on Play rows only, also when a minibatch
  has none; belief/outcome/next run on exchange rows as well.
* End to end: the live recipe's options with learned tribute train, log the
  exchange metrics, save ``config["tribute_policy"]`` and resume; the policy
  cannot be switched on resume. The default stays the heuristic path.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import random

import gd
import numpy as np
import pytest
import torch

from train.advantages import compute_gae, compute_gae_simultaneous
from train.history_config import (REWARD_SEMANTICS, RESUME_OVERRIDES, TRIBUTE_POLICIES,
                                  build_parser, config_from_args, parse_resume_overrides,
                                  reward_semantics)
from train.history_model import HistoryPolicyConfig, PLAY_PHASE, fresh_player
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_response import next_leader_labels, opponent_response_labels
from train.history_rollout import (HIDDEN_DIM, HistoryCollector, MatchEventStore,
                                   SequenceRolloutBuffer)

TRIBUTE = int(gd.Phase.Tribute)
BACK = int(gd.Phase.BackTribute)
LEVEL_A = 12

SMALL = dict(width=32, layers=1, heads=4, max_rounds=4, action_width=16, fusion_width=24,
             critic_width=16, critic_layers=1)
LIVE = dict(SMALL, private_decoder_layers=1, private_query_slots=2, private_hidden=32,
            private_layers=2, trunk_hidden=64, negative_slope=0.01, hidden_norm=True,
            candidate_afterstate=True, candidate_router_rounds=2, candidate_router_width=32,
            candidate_router_heads=4, candidate_router_slots=4, private_rank_layers=2,
            private_rank_width=16, private_rank_heads=4, candidate_rank_readout=True,
            round_summary_tokens=4)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def double_deal(seed: int = 5) -> gd.DealSpec:
    """Double win by 0 and 2 at level A. Both payers (1 and 3) top out at two
    tied kings and no higher card, so each has two tribute candidates; the
    receivers then have many back-tribute candidates each."""
    pool = Counter({c: 2 for c in range(54)})
    hands: list[list[int]] = [[], [], [], []]
    for seat, text in ((1, "SK"), (1, "DK"), (3, "CK"), (3, "HK")):
        hands[seat].append(gd.card_id(text))
        pool[gd.card_id(text)] -= 1
    rest = sorted(pool.elements())
    random.Random(seed).shuffle(rest)
    for seat in (1, 3):
        low = [c for c in rest if c < 52 and c // 4 <= 10][:27 - len(hands[seat])]
        for c in low:
            hands[seat].append(c)
            rest.remove(c)
    hands[0], hands[2] = rest[:27], rest[27:]
    deal = gd.DealSpec()
    deal.hands = [sorted(h) for h in hands]
    deal.level = LEVEL_A
    deal.team_levels = [LEVEL_A, 5]
    deal.owner = 0
    deal.prev_order = [0, 2, 1, 3]
    return deal


def forced_second_deal() -> gd.DealSpec:
    """Seat 1 has two tied kings; seat 3 holds a black joker, its only tribute."""
    deal = double_deal()
    hands = [list(h) for h in deal.hands]
    joker = 52     # SB
    assert joker in hands[0] + hands[2]
    owner = 0 if joker in hands[0] else 2
    give = hands[3].pop()                     # a low card of seat 3
    hands[owner].remove(joker)
    hands[owner].append(give)
    hands[3].append(joker)
    deal.hands = [sorted(h) for h in hands]
    return deal


def make_env(deal: gd.DealSpec, seed: int = 9) -> gd.VecEnv:
    env = gd.VecEnv(1, num_threads=1, seed=seed, log_public_actions=True, log_env_limit=1)
    env.reset(deals=[deal])
    return env


def collector_for(actor, env, cache: str, generator_seed: int = 11, **kwargs) -> HistoryCollector:
    collector = HistoryCollector(env, actor, MatchEventStore(), SequenceRolloutBuffer(),
                                 torch.Generator().manual_seed(generator_seed),
                                 kv_cache=cache != "none", paged_cache=cache == "paged",
                                 tribute_policy="learned", **kwargs)
    collector.started = True
    return collector


# ---- configuration ----------------------------------------------------------------

def test_config_default_cli_validation_and_resume_contract():
    assert HistoryPPOConfig().tribute_policy == "heuristic"
    assert TRIBUTE_POLICIES == ("heuristic", "learned")
    args = build_parser().parse_args(["--output", "x"])
    assert config_from_args(args).tribute_policy == "heuristic"
    args = build_parser().parse_args(["--output", "x", "--tribute-policy", "learned"])
    assert config_from_args(args).tribute_policy == "learned"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--output", "x", "--tribute-policy", "random"])
    with pytest.raises(ValueError, match="tribute_policy"):
        HistoryPPOConfig(tribute_policy="random")
    with pytest.raises(ValueError, match="habit"):
        HistoryPPOConfig(tribute_policy="learned", habit_pack="pack.pt", snapshot_updates=0)
    assert "tribute_policy" not in RESUME_OVERRIDES
    with pytest.raises(ValueError, match="resume-set"):
        parse_resume_overrides(["tribute_policy=learned"])
    assert reward_semantics("heuristic") == REWARD_SEMANTICS
    learned = reward_semantics("learned")
    assert learned["tribute"].startswith("learned") and "simultaneous_steps" in learned
    # A checkpoint saved before the field existed resumes as heuristic.
    stored = {k: v for k, v in vars(HistoryPPOConfig()).items() if k != "tribute_policy"}
    assert HistoryPPOConfig.from_payload(stored).tribute_policy == "heuristic"


# ---- Gate 1: the second simultaneous decision sees the same world --------------------

class Recorder:
    """Wrap an actor's decision path to record each policy call's inputs and logits."""

    def __init__(self, actor) -> None:
        self.calls: list[dict] = []
        states, logits = actor.decision_states, actor.candidate_logits

        def decision_states(encoded, inputs, *args, **kwargs):
            self.calls.append(dict(obs=inputs.obs.clone(), cand=inputs.cand.clone(),
                                   prefix=inputs.prefix.clone(), seat=inputs.seat.clone()))
            return states(encoded, inputs, *args, **kwargs)

        def candidate_logits(*args, **kwargs):
            out = logits(*args, **kwargs)
            self.calls[-1]["logits"] = out.detach().clone()
            return out

        actor.decision_states = decision_states
        actor.candidate_logits = candidate_logits


def drive(actor_config: dict, cache: str, forced: dict[int, int]) -> dict:
    """Step a fixed double-exchange deal; ``forced[step]`` overrides the choice of
    that vector step (a candidate index). Returns what the learner's policy call
    at each step read, plus the public stream at that point."""
    actor = fresh_player(HistoryPolicyConfig(**actor_config), 23)[0].eval()
    recorder = Recorder(actor)
    env = make_env(double_deal())
    collector = collector_for(actor, env, cache)
    original = collector._apply_downloads
    step = {"n": 0}

    def apply(pending, rows, stats):
        original(pending, rows, stats)
        if step["n"] in forced:     # -1: the last candidate
            rows.choices[0] = forced[step["n"]] % int(rows.counts[0])

    collector._apply_downloads = apply
    seen = {}
    for n in range(4):
        step["n"] = n
        before = len(recorder.calls)
        batch = env.pending()
        counts = int(np.asarray(batch.offsets)[1])
        collector.step()
        assert len(recorder.calls) == before + 1, "every exchange row here has a choice"
        call = recorder.calls[-1]
        stream = collector.store.stream(0, 0)
        tokens, rounds, phases = (a[:int(call["prefix"][0])].copy() for a in stream.arrays())
        seen[n] = dict(call, counts=counts, tokens=tokens, rounds=rounds, phases=phases)
    return seen


def assert_same_view(a: dict, b: dict) -> None:
    for key in ("obs", "cand", "prefix", "seat", "logits"):
        assert torch.equal(a[key], b[key]), key
    for key in ("tokens", "rounds", "phases"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("actor_config", [SMALL, LIVE], ids=["plain", "live"])
@pytest.mark.parametrize("cache", ["none", "kv", "paged"])
def test_gate1_second_payer_and_returner_see_the_same_world(actor_config, cache):
    # Payer 1 (step 0) pays SK or DK; returner 2 (step 2) returns its first or last option.
    branches = [drive(actor_config, cache, {0: 0, 2: 0}), drive(actor_config, cache, {0: 1, 2: 0}),
                drive(actor_config, cache, {0: 0, 2: -1})]
    first = branches[0]
    seats = [int(first[n]["seat"][0]) for n in range(4)]
    assert seats[:2] == [1, 3] and sorted(seats[2:]) == [0, 2]
    assert all(first[n]["counts"] >= 2 for n in range(4))
    # The two payers read the same prefix (nothing is public between them); so do
    # the two returners, two tokens later (both tributes, revealed together).
    assert int(first[0]["prefix"][0]) == int(first[1]["prefix"][0])
    assert int(first[2]["prefix"][0]) == int(first[3]["prefix"][0]) == int(first[0]["prefix"][0]) + 2
    # Step 1 (second payer): payer 1's card changes nothing it reads.
    assert_same_view(branches[0][1], branches[1][1])
    # Step 3 (second returner): returner 2's card changes nothing it reads.
    assert_same_view(branches[0][3], branches[2][3])
    # The test does distinguish the branches: the revealed tributes differ.
    assert not np.array_equal(branches[0][2]["tokens"], branches[1][2]["tokens"])


def test_gate1_cached_logits_match_the_uncached_forward():
    """Both payers read the same prefix: the learner's cache encodes no new token
    between them, and still returns the reference function."""
    reference = drive(LIVE, "none", {0: 0, 2: 0})
    for cache in ("kv", "paged"):
        cached = drive(LIVE, cache, {0: 0, 2: 0})
        for n in range(4):
            torch.testing.assert_close(cached[n]["logits"], reference[n]["logits"],
                                       rtol=0, atol=3e-5)


# ---- Gate 2: simultaneous teammates share one time step ------------------------------

def synthetic_buffer(order: tuple[int, int], phase: int, values: dict, reward: float = 1.5,
                     tail: int = 3) -> tuple[SequenceRolloutBuffer, dict]:
    """Team 1 (seats 1, 3) trajectory of one round: two simultaneous exchange rows in
    ``order``, then ``tail`` Play rows. Returns the buffer and each row's key."""
    buffer = SequenceRolloutBuffer(obs_dim=8, act_dim=4)
    keys = [("exchange", s) for s in order] + [("play", k) for k in range(tail)]
    phases = [phase, phase] + [PLAY_PHASE] * tail
    seats = list(order) + [1, 3, 1][:tail]
    for key, ph, seat in zip(keys, phases, seats):
        buffer.add_step(keep=np.ones(1, bool), env_id=np.zeros(1), match_id=np.zeros(1),
                        round_index=np.ones(1), seat=np.array([seat]), phase=np.array([ph]),
                        obs=np.zeros((1, 8), np.uint8), hidden=np.zeros((1, HIDDEN_DIM), np.uint8),
                        cand=np.zeros((2, 4), np.uint8), offsets=np.array([0, 2]),
                        chosen=np.zeros(1), logp=np.zeros(1, np.float32), prefix=np.zeros(1),
                        version=0)
    buffer.finish_round(0, 0, 1, [-reward, reward])
    buffer.finalize(np.asarray([values[k] for k in keys], np.float32), gamma=0.97, lam=0.9)
    return buffer, {k: i for i, k in enumerate(keys)}


@pytest.mark.parametrize("phase", [TRIBUTE, BACK])
@pytest.mark.parametrize("tail", [3, 0])
def test_gate2_swapping_simultaneous_teammates_changes_nothing(phase, tail):
    values = {("exchange", 1): 0.31, ("exchange", 3): -0.27,
              ("play", 0): 0.12, ("play", 1): 0.44, ("play", 2): -0.08}
    a, ka = synthetic_buffer((1, 3), phase, values, tail=tail)
    b, kb = synthetic_buffer((3, 1), phase, values, tail=tail)
    for key in ka:
        assert a.advantage[ka[key]] == b.advantage[kb[key]], key
        assert a.returns[ka[key]] == b.returns[kb[key]], key
    gamma, lam = 0.97, 0.9
    if tail:
        # Play rows: plain GAE of the Play suffix, unchanged by what preceded it.
        play = [values[("play", k)] for k in range(tail)]
        adv, ret = compute_gae(np.asarray([play]), np.asarray([[0, 0, 1.5]]),
                               np.asarray([[False, False, True]]), gamma, lam)
        for k in range(tail):
            assert a.advantage[ka[("play", k)]] == adv[0, k]
        v_next, a_next = np.float64(np.float32(play[0])), np.float64(adv[0, 0])
        step_reward, live = 0.0, 1.0
    else:
        v_next = a_next = 0.0
        step_reward, live = 1.5, 0.0     # the exchange step ends the trajectory
    for seat in (1, 3):
        v = np.float64(np.float32(values[("exchange", seat)]))
        expected = step_reward + gamma * v_next * live - v + gamma * lam * live * a_next
        assert a.advantage[ka[("exchange", seat)]] == pytest.approx(expected, abs=1e-6)
        assert a.returns[ka[("exchange", seat)]] == pytest.approx(expected + v, abs=1e-6)
    # Neither bootstraps from the other: identical returns (V_r cancels).
    assert a.returns[ka[("exchange", 1)]] == a.returns[ka[("exchange", 3)]]
    # The old sequential estimate would differ (one extra gamma*lam, the teammate's V).
    seq_adv, _ = compute_gae(np.asarray([[values[k] for k in ka]], np.float32),
                             np.asarray([[0.0] * (len(ka) - 1) + [1.5]]),
                             np.asarray([[False] * (len(ka) - 1) + [True]]), gamma, lam)
    assert seq_adv[0, 0] != a.advantage[ka[("exchange", 1)]]


def test_simultaneous_gae_equals_plain_gae_on_single_steps():
    rng = np.random.default_rng(4)
    values = rng.normal(size=(5, 9)).astype(np.float32)
    rewards = np.zeros((5, 9), np.float32)
    lengths = np.array([9, 4, 1, 7, 0])
    mask = np.arange(9)[None] < lengths[:, None]
    dones = np.zeros((5, 9), bool)
    for i, n in enumerate(lengths):
        if n:
            rewards[i, n - 1] = rng.normal()
            dones[i, n - 1] = True
    steps = np.broadcast_to(np.arange(9), (5, 9)).copy()
    for a, b in zip(compute_gae(values, rewards, dones, 0.99, 0.95, mask=mask),
                    compute_gae_simultaneous(values, rewards, dones, steps, 0.99, 0.95, mask=mask)):
        assert np.array_equal(a, b)


def test_simultaneous_step_after_an_earlier_step_is_order_invariant():
    """General case: an earlier step bootstraps from the mean of a simultaneous step."""
    v = np.array([[0.2, 0.5, -0.3, 0.1]])
    w = np.array([[0.2, -0.3, 0.5, 0.1]])
    r = np.array([[0.0, 0.0, 0.0, 2.0]])
    d = np.array([[False, False, False, True]])
    steps = np.array([[0, 1, 1, 2]])
    a_adv, a_ret = compute_gae_simultaneous(v, r, d, steps, 0.9, 0.8)
    b_adv, b_ret = compute_gae_simultaneous(w, r, d, steps, 0.9, 0.8)
    assert a_adv[0, 0] == b_adv[0, 0] and a_ret[0, 0] == b_ret[0, 0]
    assert a_adv[0, 1] == b_adv[0, 2] and a_adv[0, 2] == b_adv[0, 1]
    assert a_ret[0, 1] == a_ret[0, 2]
    # Earlier step: V_next and A_next are the means over the simultaneous rows.
    a3 = 2.0 - 0.1
    a_sim = [0.0 + 0.9 * 0.1 - x + 0.9 * 0.8 * a3 for x in (0.5, -0.3)]
    expected = 0.9 * np.mean([0.5, -0.3]) - 0.2 + 0.9 * 0.8 * np.mean(a_sim)
    assert a_adv[0, 0] == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError, match="time steps"):
        compute_gae_simultaneous(v, r, d, np.array([[0, 2, 2, 3]]))


def test_gate2_collected_double_exchange_rows_share_one_step():
    """Real rollout of the fixed deal with learner teammates on both sides."""
    actor, critic = fresh_player(HistoryPolicyConfig(**SMALL), 3)
    env = make_env(double_deal())
    collector = collector_for(actor, env, "paged")
    collector.step()
    first_round = int(collector.buffer.compact()["round"][0])
    while not any(t.complete and t.round == first_round for t in collector.buffer.trajectories):
        collector.step()
    data = collector.buffer.compact()
    values = np.random.default_rng(0).normal(size=len(collector.buffer)).astype(np.float32)
    collector.buffer.finalize(values, 1.0, 0.95)
    for team, phase, seats in ((1, TRIBUTE, (1, 3)), (0, BACK, (2, 0))):
        t = next(t for t in collector.buffer.trajectories
                 if t.round == first_round and t.team == team)
        assert t.complete
        rows = np.asarray(t.rows)
        assert data["phase"][rows[:2]].tolist() == [phase, phase]
        assert sorted(data["seat"][rows[:2]].tolist()) == sorted(seats)
        assert data["prefix"][rows[0]] == data["prefix"][rows[1]]
        assert data["phase"][rows[2]] == PLAY_PHASE
        ret = collector.buffer.returns[rows[:2]]
        assert ret[0] == ret[1], "simultaneous rows bootstrap from the same next step"
        assert "rule_choice" in data and (data["rule_choice"][rows[:2]] >= 0).all()


# ---- forced single candidates -----------------------------------------------------

def test_forced_single_candidate_executes_and_is_not_stored():
    actor = fresh_player(HistoryPolicyConfig(**SMALL), 3)[0]
    env = make_env(forced_second_deal())
    collector = collector_for(actor, env, "kv", record_choices=True)
    collector.step()        # seat 1: two kings, a policy row
    collector.step()        # seat 3: the joker only
    stored = collector.buffer.compact()
    assert stored["seat"].tolist() == [1] and stored["phase"].tolist() == [TRIBUTE]
    assert collector.choice_log[1].tolist() == [0]
    assert collector.policy_decisions[0] == 1
    collector.step()        # the back-tribute: both tributes are now public
    stream = collector.store.stream(0, 0)
    assert stream.phases[:2].tolist() == [TRIBUTE, TRIBUTE]
    assert sorted(int(t[:4].argmax()) for t in stream.tokens[:2]) == [1, 3]


def test_heuristic_collector_stores_no_exchange_rows():
    actor = fresh_player(HistoryPolicyConfig(**SMALL), 3)[0]
    env = make_env(double_deal())
    collector = HistoryCollector(env, actor, MatchEventStore(), SequenceRolloutBuffer(),
                                 torch.Generator().manual_seed(1), record_choices=True)
    collector.started = True
    greedy = []
    for _ in range(6):
        batch = env.pending()
        greedy.append((int(batch.phase[0]), int(np.asarray(batch.greedy_choice)[0])))
        collector.step()
    data = collector.buffer.compact()
    assert (data["phase"] == PLAY_PHASE).all() and "rule_choice" not in data
    for (phase, rule), choice in zip(greedy, collector.choice_log):
        if phase != PLAY_PHASE:
            assert choice.tolist() == [rule]
    assert 0 not in collector.policy_decisions or collector.policy_decisions[0] == len(data["seat"])


# ---- auxiliary heads on mixed and exchange-only minibatches ---------------------------

def learned_config(**overrides) -> HistoryPPOConfig:
    values = dict(LIVE, num_envs=3, steps_per_update=160, seed=17, torch_threads=1,
                  minibatch_matches=3, epochs=1, updates=1, snapshot_probability=1.0,
                  snapshot_updates=1, batch_snapshot_policies=True, snapshot_greedy=True,
                  rollout_kv_cache=True, rollout_paged_cache=True, response_mode="auxiliary",
                  response_coef=0.1, learner_chosen_response=True,
                  aux_heads="next,belief,outcome,lead", aux_coef=0.1,
                  critic_seat_identity=True, tribute_policy="learned")
    values.update(overrides)
    return HistoryPPOConfig(**values)


def test_response_and_lead_use_play_rows_only(tmp_path):
    trainer = HistoryTrainer(learned_config(), tmp_path / "run")
    trainer.collect()
    trainer.collector.invalidate_learner_cache()
    samples = trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    assert samples
    rows = trainer.buffer.samples
    data = trainer.buffer.compact()
    exchange = rows[data["phase"][rows] != PLAY_PHASE]
    play = rows[data["phase"][rows] == PLAY_PHASE]
    assert len(exchange) and len(play)
    # Exchange rows are refused by the label builders themselves.
    for labels in (opponent_response_labels, next_leader_labels):
        with pytest.raises(ValueError, match="Play rows only"):
            labels(trainer.buffer, trainer.store, exchange[:1])
    # A mixed minibatch: the Play rows' labels and losses equal a Play-only batch's.
    mixed = np.sort(np.concatenate([exchange, play]))
    with torch.no_grad():
        terms = trainer.minibatch_loss(mixed)
        only = trainer.minibatch_loss(play)
    for key in ("response_loss", "response_accuracy", "lead_loss", "lead_accuracy"):
        torch.testing.assert_close(terms[key], only[key], rtol=0, atol=2e-5)
    for key in ("belief_loss", "outcome_loss", "next_loss"):
        assert torch.isfinite(terms[key])
    # No Play row at all: zero response/lead losses, finite, and backward works.
    trainer.actor.zero_grad(set_to_none=True)
    terms = trainer.minibatch_loss(exchange)
    for key in ("response_loss", "lead_loss", "policy_loss", "value_loss", "aux_loss"):
        assert torch.isfinite(terms[key]), key
    assert float(terms["response_loss"].detach()) == 0.0
    assert float(terms["lead_loss"].detach()) == 0.0
    (terms["policy_total"] + terms["value_total"]).backward()
    grads = [p.grad for p in trainer.actor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


# ---- end to end: train, log, save, resume ---------------------------------------------

def test_end_to_end_learned_tribute_trains_saves_and_resumes(tmp_path):
    output = tmp_path / "run"
    trainer = HistoryTrainer(learned_config(), output)
    assert trainer.collector.tribute_policy == "learned"
    line = trainer.update()
    for key in ("policy_loss", "value_loss", "response_loss", "next_loss", "belief_loss",
                "outcome_loss", "lead_loss"):
        assert math.isfinite(line[key]), key
    exchange = line["exchange"]
    assert set(exchange) == set(HistoryTrainer.EXCHANGE_BUCKETS)
    assert sum(b["count"] for b in exchange.values()) > 0
    for bucket in exchange.values():
        assert set(bucket) == {"count", "norm_entropy", "rule_agree", "adv_mean", "adv_std"}
        if bucket["count"]:
            assert 0.0 <= bucket["norm_entropy"] <= 1.0 + 1e-6
            assert 0.0 <= bucket["rule_agree"] <= 1.0
            assert math.isfinite(bucket["adv_mean"]) and bucket["adv_std"] >= 0
        else:
            assert bucket["norm_entropy"] is None and bucket["rule_agree"] is None
    lines = [json.loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["exchange"] == exchange
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["tribute_policy"] == manifest["config"]["tribute_policy"] == "learned"
    assert manifest["reward"] == reward_semantics("learned")
    checkpoint = trainer.save()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["config"]["tribute_policy"] == "learned"
    # The command line cannot switch it: the stored config wins on resume ...
    resumed = HistoryTrainer(learned_config(updates=5, tribute_policy="heuristic"),
                             tmp_path / "resumed", resume=checkpoint)
    assert resumed.config.tribute_policy == resumed.collector.tribute_policy == "learned"
    for _ in range(4):      # a resume restarts environments: wait for finished rounds
        line = resumed.update()
        assert set(line["exchange"]) == set(HistoryTrainer.EXCHANGE_BUCKETS)
        if line["update_samples"]:
            break
    assert line["update_samples"] and math.isfinite(line["policy_loss"])
    # ... and --resume-set refuses it.
    with pytest.raises(ValueError, match="resume-set"):
        HistoryTrainer(learned_config(updates=3), tmp_path / "switched", resume=checkpoint,
                       resume_overrides=parse_resume_overrides(["tribute_policy=heuristic"]))


def test_default_heuristic_run_is_unchanged(tmp_path):
    output = tmp_path / "run"
    config = learned_config(tribute_policy="heuristic")
    trainer = HistoryTrainer(config, output)
    assert trainer.collector.tribute_policy == "heuristic"
    line = trainer.update()
    assert "exchange" not in line
    data = trainer.buffer.compact()
    assert "rule_choice" not in data
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["reward"] == REWARD_SEMANTICS and manifest["tribute_policy"] == "heuristic"
    payload = trainer.payload()
    assert payload["config"]["tribute_policy"] == "heuristic"
