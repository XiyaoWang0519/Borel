"""CPU end-to-end candidate router acceptance (loop-transformer plan §§4.5/5.1/6).

The tiny models use genuine engine candidates and public histories. The shared
depth policy must replay the *sampled* depth, not its configured maximum; old
snapshots, in contrast, always run their full configured depth.
"""
from dataclasses import replace

import gd
import numpy as np
import pytest
import torch

from eval.batched import EvalConfig, play_duplicate_batch
from eval.botzone.export import export
from eval.botzone.numpy_actor import validate_architecture
from eval.duplicate import generate_deals, play_duplicate_teams
from eval.history_policy import HistoryPolicy, apply_and_observe, explicit_passes
from eval.policies import load_policy
from eval.private_attention_audit import capture
from tests.test_history_snapshot_batch import Step, _merged_decoder
from train.history_config import parse_resume_overrides
from train.history_inference import BatchedHistoryCache
from train.history_model import (
    HistoryPolicyConfig, PublicStream, checkpoint_payload, config_record,
    extend_actor, fresh_player, load_history_checkpoint, save_history_checkpoint,
    segment_log_softmax, with_negative_slope,
)
from train.history_paged_cache import PagedHistoryCache
from train.history_ppo import HistoryPPOConfig, HistoryTrainer

ATOL = 3e-5
SMALL = dict(width=32, layers=1, heads=4, private_decoder_layers=1,
             private_query_slots=2, private_hidden=32, private_layers=2,
             trunk_hidden=64, action_width=32, fusion_width=64,
             critic_width=64, critic_layers=3, negative_slope=0.01,
             candidate_afterstate=True, private_obs_mode="card_counter_tribute",
             hidden_norm=True, critic_seat_identity=True)
ROUTER = dict(candidate_router_rounds=2, candidate_router_width=32,
              candidate_router_heads=4, candidate_router_slots=4)
HEADS = dict(response_mode="auxiliary", aux_heads="next,belief,outcome,lead")


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def model_config(shared, **overrides):
    return HistoryPolicyConfig(**(SMALL | ROUTER | dict(candidate_share_rounds=shared)
                                  | overrides))


def trainer_config(shared, **overrides):
    return HistoryPPOConfig(**(SMALL | ROUTER | HEADS | dict(
        candidate_share_rounds=shared, num_envs=3, steps_per_update=120, seed=17,
        torch_threads=1, minibatch_matches=3, epochs=1, updates=2,
        snapshot_probability=1.0, snapshot_updates=1, batch_snapshot_policies=True,
        snapshot_greedy=True, rollout_kv_cache=True, rollout_paged_cache=True)
        | overrides))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=ATOL)


def save_player(path, actor, critic):
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="router-test", seed=17))
    return path


def logits(actor, inputs):
    state = actor.decision_states(None, inputs)
    return actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                   obs=inputs.obs, loop_steps=inputs.loop_steps)[0]


def nontrivial(actor):
    # Exercise interactions and history even before a full training update.
    with torch.no_grad():
        actor.trunk[-1].weight.normal_(std=0.05)
        actor.candidate_router.g_b.fill_(0.4)
        actor.candidate_router.g_x.fill_(0.3)
        actor.candidate_router.score_head[-1].weight.mul_(20)


def position(policy, deal):
    engine, state = gd.Engine(), gd.MatchState()
    engine.set_deal(state, deal)
    policy.start_match()
    with explicit_passes(engine, [policy]):
        apply_and_observe(engine, state, engine.legal_actions(state)[engine.greedy(state)],
                          [policy])
        actions = engine.legal_actions(state)
    return state, policy.decision_inputs(engine, state, actions)


def test_default_off_legacy_record_and_model():
    cfg = HistoryPolicyConfig()
    assert not (set(config_record(cfg)) & {*ROUTER, "candidate_share_rounds"})
    # Loading the legacy architecture dictionary ignores dormant router dimensions.
    old = HistoryPolicyConfig(**config_record(cfg))
    explicit = replace(old, candidate_router_rounds=0, candidate_router_width=32,
                       candidate_router_heads=4, candidate_router_slots=4)
    actor, critic = fresh_player(old, 17)
    other, other_critic = fresh_player(explicit, 17)
    assert actor.candidate_router is other.candidate_router is None
    assert actor.fusion is not None and other.fusion is not None
    for a, b in [(actor, other), (critic, other_critic)]:
        assert list(dict(a.named_parameters())) == list(dict(b.named_parameters()))
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
        assert not any("candidate_router" in k for k in a.state_dict())
    _, inp = position(HistoryPolicy(actor), generate_deals(1, 7)[0])
    with torch.no_grad():
        expected, actual = actor(inp), other.eval()(inp)
    assert torch.isfinite(expected).all() and torch.equal(expected, actual)


@pytest.mark.parametrize("shared", [False, True], ids=["option-a", "shared-loop"])
def test_hidden_hands_do_not_enter_public_or_acting_seat_encoding(shared):
    actor, _ = fresh_player(model_config(shared), 17)
    nontrivial(actor)
    policy = HistoryPolicy(actor)
    deal = generate_deals(1, 17)[0]
    original, before = position(policy, deal)
    # Preserve the publicly observed first play, both public counts and the
    # next actor's hand. Swap the two uninvolved opponents' actual hands.
    excluded = {int(deal.leader), int(original.to_move)}
    a, b = sorted(set(range(4)) - excluded)
    hands = [list(h) for h in deal.hands]
    assert hands[a] != hands[b]
    hands[a], hands[b] = hands[b], hands[a]
    deal.hands = hands
    changed, after = position(policy, deal)
    assert original.hand(a) != changed.hand(a)
    assert original.to_move == changed.to_move
    for key in ("tokens", "rounds", "phases", "lengths"):
        assert torch.equal(getattr(before.streams, key), getattr(after.streams, key))
    assert torch.equal(before.obs, after.obs)
    assert torch.equal(before.cand, after.cand)
    with torch.no_grad():
        public = actor.encode_batch(before.streams)
        altered = actor.encode_batch(after.streams)
        assert torch.equal(public, altered)
        assert torch.equal(actor.candidate_log_probs(before, public),
                           actor.candidate_log_probs(after, altered))


def real_step(trainer, selected):
    """Present real buffer rows in the merged snapshot test helper's layout."""
    data = trainer.buffer.compact()
    step = Step.__new__(Step)
    for key, source in (("env_id", "env"), ("match_id", "match"), ("prefix", "prefix"),
                        ("obs", "obs"), ("seat", "seat"), ("counts", "cand_count"),
                        ("round_index", "round")):
        setattr(step, key, data[source][selected])
    step.identities = 1 + step.env_id % 2
    step.streams = {key: trainer.store.stream(*key)
                    for key in zip(step.env_id.tolist(), step.match_id.tolist())}
    step.offsets = np.r_[0, np.cumsum(step.counts)]
    step.cand = np.concatenate([data["cand"][start:start + count]
                                for start, count in zip(data["cand_start"][selected], step.counts)])
    return step


@pytest.mark.parametrize("shared", [False, True], ids=["option-a", "shared-loop"])
def test_four_path_log_probability_parity(tmp_path, shared):
    trainer = HistoryTrainer(trainer_config(shared, steps_per_update=12,
                                            snapshot_probability=0.0), tmp_path)
    trainer.collect()
    selected = np.arange(len(trainer.buffer))[::2]
    step = real_step(trainer, selected)
    # Actual candidate sets from two identities: distinct resident parameters.
    policies = {i: fresh_player(trainer.actor.config, 31 + i)[0].eval() for i in (1, 2)}
    for actor in policies.values():
        nontrivial(actor)
    groups, layout, _, merged = _merged_decoder(step, policies, "cpu", compact_kv=True)
    assert len(groups) == 2
    assert layout.group_cands[-1][-1] == len(step.cand)
    references = []
    with torch.no_grad():
        for group in groups:
            actor = policies[group.identity]
            policy = HistoryPolicy(actor)
            scalar = []
            for row in group.rows:
                full = step.streams[(step.env_id[row], step.match_id[row])]
                prefix = int(step.prefix[row])
                stream = PublicStream(full.match_id)
                for token, rnd, phase in zip(full.tokens[:prefix], full.rounds[:prefix],
                                             full.phases[:prefix]):
                    stream.append_token(token, rnd, phase)
                a, b = step.offsets[row:row + 2]
                inp = policy.batch_inputs([stream], np.array([0]), step.seat[row:row + 1],
                                          step.obs[row:row + 1], step.cand[a:b],
                                          np.array([0, b-a]),
                                          round_index=step.round_index[row:row + 1])
                scalar.append(actor.candidate_log_probs(inp))
            reference = torch.cat(scalar)
            references.append(reference)
            # Both production KV implementations, over this identity's actual
            # ragged batch, including full streams with causal future tokens.
            inputs = step.inputs(group, "cpu")
            inputs.round_index = torch.as_tensor(step.round_index[group.rows])
            for cache in (BatchedHistoryCache(actor), PagedHistoryCache(actor)):
                _, encoded = cache.encode(group.keys, group.streams)
                close(actor.candidate_log_probs(inputs, encoded), reference)
                cache.clear()
            # The learner groups the same rows by match and calls candidate_outputs.
            inputs = trainer.buffer.training_batch(selected[group.rows], trainer.store, "cpu",
                                                    fields=(), length_groups=2, width=32).inputs
            close(segment_log_softmax(logits(actor, inputs), inputs.rows, inputs.decisions),
                  reference)
    close(merged, torch.cat(references))


def check_auxiliary_gradients(trainer):
    cfg, actor = trainer.config, trainer.actor
    assert trainer.buffer.finalize(trainer.refresh_values(), cfg.gamma, cfg.gae_lambda) > 0
    rows = trainer.buffer.samples
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    terms = trainer.minibatch_loss(rows)
    for name in ("policy_loss", "response_loss", "next_loss", "belief_loss",
                 "outcome_loss", "lead_loss", "policy_total"):
        assert torch.isfinite(terms[name]), name
    terms["policy_total"].backward()
    for gate in (actor.candidate_router.g_b, actor.candidate_router.g_x):
        assert gate.grad is not None and torch.isfinite(gate.grad).all()
        assert torch.count_nonzero(gate.grad[-1])
    for head in (actor.lead_head, actor.response_head):
        grads = [p.grad for p in head.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)

    # Explicitly check the policy-only gradient of the final board gate, and
    # that each auxiliary head receives exactly the post-router feature.
    batch = trainer.buffer.training_batch(rows[:24], trainer.store, "cpu", fields=())
    inputs = batch.inputs
    inputs.loop_steps = None  # exercise every round irrespective of sampled K
    actor.zero_grad(set_to_none=True)
    state = actor.decision_states(None, inputs)
    actions = actor.action_tower(actor.candidate_features(inputs.cand, inputs.rows, inputs.obs))
    raw, x_out = actor.candidate_router(state, actions, inputs.rows, return_features=True)
    lead = []
    policy, response = actor.candidate_outputs(
        state, inputs.cand, inputs.offsets, predict=True, rows=inputs.rows, obs=inputs.obs,
        response_rows=batch.chosen, lead_rows=batch.chosen, lead_out=lead)
    assert torch.equal(policy, raw)
    assert torch.equal(lead[0], actor.lead_head(x_out[batch.chosen]))
    assert torch.equal(response, actor.response_head(x_out[batch.chosen]))
    (-segment_log_softmax(policy, inputs.rows, inputs.decisions)[batch.chosen].mean()).backward()
    assert torch.count_nonzero(actor.candidate_router.g_b.grad[-1])
    actor.zero_grad(set_to_none=True)


def verify_probabilities(actor, buffer, store, rows, cfg):
    """Independent per-decision FP64 mixture, not the collector's sampler."""
    batch = buffer.training_batch(rows, store, "cpu", fields=("logp", "behaviour_logp"))
    inputs = batch.inputs
    with torch.no_grad():
        scores = logits(actor, inputs).double()
        expected, behaviour = [], []
        for start, end, choice in zip(inputs.offsets[:-1], inputs.offsets[1:], batch.chosen):
            local = scores[start:end]
            chosen = choice - start
            expected.append(local.log_softmax(0)[chosen])
            mix = ((1 - cfg.rollout_epsilon) * (local / cfg.rollout_temperature).softmax(0)
                   + cfg.rollout_epsilon / len(local))
            behaviour.append(mix.log()[chosen])
        target = torch.stack(expected).float()
        mixed = torch.stack(behaviour).float()
        for k in inputs.loop_steps.unique():
            mask = inputs.loop_steps == k
            close(target[mask], batch.fields["logp"][mask])
            close(mixed[mask], batch.fields["behaviour_logp"][mask])
            # Independently invoke a fixed scalar depth on one representative
            # row per K. This also catches permutation mistakes inside the
            # heterogeneous-depth router's active-row compaction.
            eligible = torch.nonzero(mask & (inputs.counts > 1)).flatten()
            if len(eligible):
                i = int(eligible[0])
                single = buffer.training_batch(rows[i:i + 1], store, "cpu", fields=()).inputs
                single.loop_steps = None
                states = actor.decision_states(None, single)
                fixed = actor.candidate_logits(
                    states, single.cand, single.offsets, rows=single.rows,
                    obs=single.obs, loop_steps=int(k))
                close(fixed, scores[inputs.offsets[i]:inputs.offsets[i + 1]].float())
        assert not torch.equal(batch.fields["logp"], batch.fields["behaviour_logp"])


# The option-a arm (no shared loop) is covered by the live-recipe end-to-end in
# test_history_rank_encoder; the shared loop's sampled depths are tested only here.
@pytest.mark.parametrize("shared", [True], ids=["shared-loop"])
def test_ppo_auxiliaries_and_resume(tmp_path, shared, monkeypatch):
    overrides = (dict(candidate_router_rounds=3, candidate_loop_steps="1:0.25,2:0.35,3:0.40",
                      rollout_temperature=1.25, rollout_epsilon=0.05) if shared else {})
    cfg = trainer_config(shared, **overrides)
    trainer = HistoryTrainer(cfg, tmp_path / "start")
    trainer._snapshot_population()  # Exercise actual frozen snapshot inference on update one.
    real_collect = trainer.collect
    checked = False

    def collect():
        nonlocal checked
        stats = real_collect()
        if not checked:
            checked = True
            data = trainer.buffer.compact()
            rows = np.arange(len(trainer.buffer))
            if shared:
                assert data["loop_steps"].dtype == np.uint8
                assert set(data["loop_steps"]) == {1, 2, 3}
                verify_probabilities(trainer.actor, trainer.buffer, trainer.store, rows, cfg)
                shuffled = np.random.default_rng(9).permutation(rows)
                verify_probabilities(trainer.actor, trainer.buffer, trainer.store, shuffled, cfg)
                loaded, _, _ = load_history_checkpoint(trainer.save(tmp_path / "pre-update.pt"))
                verify_probabilities(loaded, trainer.buffer, trainer.store, shuffled, cfg)
            else:
                assert "loop_steps" not in data
            check_auxiliary_gradients(trainer)
        return stats

    monkeypatch.setattr(trainer, "collect", collect)
    if shared:
        next_iteration = trainer.buffer.next_iteration
        carried = []

        def carry():
            data = trainer.buffer.compact()
            keep = np.flatnonzero(~np.isin(data["traj"],
                                         [i for i, t in enumerate(trainer.buffer.trajectories)
                                          if t.complete]))
            expected = data["loop_steps"][keep].copy()
            result = next_iteration()
            if len(keep):
                actual = trainer.buffer.compact()["loop_steps"]
                assert actual.dtype == np.uint8
                np.testing.assert_array_equal(actual, expected)
                carried.append(len(keep))
            return result

        monkeypatch.setattr(trainer.buffer, "next_iteration", carry)
    for update in (1, 2):
        line = trainer.update()
        assert line["update"] == update and line["update_samples"] > 0
        assert line["actor_grad_norm"] > 0 and line["critic_grad_norm"] > 0
        assert np.isfinite(line["policy_loss"]) and np.isfinite(line["value_loss"])
        assert line["snapshot_heads"]["writes"] > 0
        assert trainer.collector.seat_lookup_misses == 0
    if shared:
        assert carried, "test must exercise unfinished-round depth retention"
    path = trainer.save()
    restored, _, _ = load_history_checkpoint(path)
    _, inputs = position(HistoryPolicy(trainer.actor), generate_deals(1, 51)[0])
    with torch.no_grad():
        assert torch.equal(logits(trainer.actor, inputs), logits(restored, inputs))
    resume_overrides = (parse_resume_overrides(["candidate_loop_steps=2:0.5,3:0.5"])
                        if shared else {})
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "resume", resume=path,
                             resume_overrides=resume_overrides)
    assert resumed.config.candidate_loop_steps == ("2:0.5,3:0.5" if shared else "")
    assert resumed.config.rollout_paged_cache and resumed.config.batch_snapshot_policies
    if shared:
        resumed_collect = resumed.collect

        def collect_resumed():
            stats = resumed_collect()
            data = resumed.buffer.compact()
            fresh = data["version"] == 2
            assert fresh.any() and set(data["loop_steps"][fresh]) == {2, 3}
            verify_probabilities(resumed.actor, resumed.buffer, resumed.store,
                                 np.flatnonzero(fresh), resumed.config)
            return stats

        monkeypatch.setattr(resumed, "collect", collect_resumed)
    line = resumed.update()
    assert line["update"] == 3 and line["update_samples"] > 0
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0


@pytest.mark.parametrize("shared", [False, True], ids=["option-a", "shared-loop"])
def test_checkpoint_head_extension_slope_and_explicit_rejections(tmp_path, shared):
    cfg = model_config(shared, response_mode="auxiliary", aux_heads="next,belief,outcome")
    actor, critic = fresh_player(cfg, 17)
    nontrivial(actor)
    path = save_player(tmp_path / "base.pt", actor, critic)
    actor, critic, _ = load_history_checkpoint(path)
    _, inputs = position(HistoryPolicy(actor), generate_deals(1, 17)[0])
    extended = extend_actor(actor, replace(cfg, aux_heads=HEADS["aux_heads"]))
    sloped, slope_critic = with_negative_slope(actor, critic, 0.2)
    assert sloped.candidate_router.negative_slope == 0.2
    for base, new in ((actor, sloped), (critic, slope_critic)):
        assert all(torch.equal(p, q) for p, q in zip(base.parameters(), new.parameters()))
    with torch.no_grad():
        original = logits(actor, inputs)
        assert torch.equal(original, logits(extended, inputs))
        changed = logits(sloped, inputs)
        assert torch.isfinite(changed).all() and not torch.equal(original, changed)
    # The NumPy Botzone actor implements independent router rounds (Dec 8, 2026;
    # parity in tests/test_botzone.py) but still refuses shared ones.
    refusals = [lambda: capture(actor, None)]
    if shared:
        refusals += [lambda: validate_architecture(config_record(cfg)),
                     lambda: export(path, tmp_path / "must-not-exist.npz")]
    else:
        validate_architecture(config_record(cfg))
    for use in refusals:
        with pytest.raises(ValueError, match="candidate_router"):
            use()
    assert not (tmp_path / "must-not-exist.npz").exists()
    if not shared:
        with pytest.raises(ValueError, match="shared"):
            load_policy(f"loop=2:{path}")


def test_shared_eval_depth_override_and_extrapolation(tmp_path):
    actor, critic = fresh_player(model_config(True, candidate_router_rounds=3), 17)
    nontrivial(actor)
    path = save_player(tmp_path / "shared.pt", actor, critic)
    shallow, deep = [load_policy(f"loop={k}:{path}") for k in (1, 5)]
    assert shallow.actor.eval_loop_steps == 1 and deep.actor.eval_loop_steps == 5
    _, inputs = position(deep, generate_deals(1, 31)[0])
    with torch.no_grad():
        first, last = logits(shallow.actor, inputs), logits(deep.actor, inputs)
    assert torch.isfinite(first).all() and torch.isfinite(last).all()
    assert not torch.equal(first, last)
    team, opponent = (deep, deep), (shallow, shallow)
    deals = generate_deals(2, 203)
    scalar = [play_duplicate_teams(deal, team, opponent, 203) for deal in deals]
    batched = play_duplicate_batch(deals, team, opponent, 203,
                                   EvalConfig(batch_size=2, kv_cache=True))
    assert scalar == batched


def test_pure_arena_merge_rejects_mixed_eval_loop_steps():
    from eval.danlm.pure_arena import merge

    def shard(offset: int, loop_steps: int | None) -> dict:
        rec = {
            "checkpoint_sha256": "a" * 64,
            "danlm_weights_sha256": "b" * 64,
            "seed": 2026111001,
            "tribute_fraction": 0.5,
            "source_sha256": "c" * 64,
            "deals": 1,
            "deal_offset": offset,
            "elapsed_seconds": 1.0,
            "decisions": 10,
            "danlm_declared_wild_choices": 0,
            "per_deal": [{"deal": 0, "scored": True, "score": 0.5, "round_wins": 1,
                          "tribute": "none"}],
        }
        if loop_steps is not None:
            rec["eval_loop_steps"] = loop_steps
        return rec

    with pytest.raises(ValueError, match="eval_loop_steps"):
        merge([shard(0, 2), shard(1, 4)], bootstrap_samples=10)
    with pytest.raises(ValueError, match="eval_loop_steps"):
        merge([shard(0, None), shard(1, 4)], bootstrap_samples=10)
    merged = merge([shard(0, 4), shard(1, 4)], bootstrap_samples=10)
    assert merged["eval_loop_steps"] == 4
    assert merged["deals"] == 2
