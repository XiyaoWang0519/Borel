"""Opt-in merged snapshot inference (``batch_snapshot_policies``).

Acceptance tier 2 for frozen snapshot seats: the merged call over stacked head
weights computes the same per-candidate log-probabilities as each identity's
own ``candidate_log_probs`` up to FP32 reduction order, and draws the same
uniforms from the same generator in the same order. With the flag off the
collector is untouched (bitwise). Joint inference also covers the learner when explicitly
enabled. Its sampling rule is unchanged.
"""
import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from tests.support.comparison import SNAPSHOT_KEYS
from tests.support.snapshots import (
    ACT_DIM,
    ATOL,
    SPECS,
    Step,
    check_rollout_speed_flags,
    decoder_players,
    DecoderStep,
    merged_decoder,
    require_grouped_cuda,
    assert_same_collection,
    check_compact_decoder,
    config,
    merged,
    players,
    reference,
    run_collector,
)
from train import history_rollout as rollout
from train.history_model import HistoryPolicyConfig, StreamBatch, fresh_player
from train.history_ppo import (
    HistoryPPOConfig,
    HistoryTrainer,
    build_parser,
    config_from_args,
    parse_resume_overrides,
)
from train.history_snapshot_batch import (
    SnapshotHeads,
    _head_values,
    head_signature,
    merged_greedy,
    merged_log_probs,
    merged_sample,
    validate_actor,
)

pytestmark = pytest.mark.usefixtures("exact_torch")

MAX_DIFFERENCE = {}


@pytest.mark.parametrize("name,response_mode", [
    ("one-per-stream", "auxiliary"), ("multi-decision", "auxiliary"), ("single-row-identity", "none")])
def test_merged_log_probs_match_each_identity(device, name, response_mode):
    step = Step(SPECS[name], seed=list(SPECS).index(name), shorter_prefix=name == "multi-decision")
    policies = players({i for i, _, _ in SPECS[name]}, device, response_mode)
    groups, layout, fields, log_probs = merged(step, policies, device)
    expected = reference(step, policies, groups, device)
    assert log_probs.shape == expected.shape and log_probs.dtype == torch.float32
    difference = float((log_probs - expected).abs().max())
    MAX_DIFFERENCE[(device, name, response_mode)] = difference
    print(f"max |merged - per-identity| log-prob {device} {name} {response_mode}: {difference:.3e}")
    assert difference < ATOL
    assert layout.identity_streams == all(g.one_decision_per_stream for g in groups)


def test_merged_path_reads_each_identitys_own_weights(device):
    # Same inputs, the weights of one identity perturbed: only its rows move.
    step = Step(SPECS["one-per-stream"], seed=3)
    policies = players((1, 2, 3, 4), device)
    groups, layout, _, before = merged(step, policies, device)
    with torch.no_grad():
        policies[3].fusion[1].bias.add_(0.5)
        policies[3].feed_forward[0].weight.mul_(1.5)
    _, _, _, after = merged(step, policies, device)
    moved = np.zeros(len(before), bool)
    start = 0
    for group in groups:
        size = int(step.counts[group.rows].sum())
        moved[start:start + size] = group.identity == 3
        start += size
    delta = (after - before).abs().cpu().numpy()
    assert delta[~moved].max() == 0
    assert delta[moved].max() > 1e-4
    assert float((after - reference(step, policies, groups, device)).abs().max()) < ATOL


@pytest.mark.parametrize("name", ["one-per-stream", "multi-decision", "single-row-identity"])
def test_sampling_matches_per_identity_act_and_generator(device, name):
    step = Step(SPECS[name], seed=11, shorter_prefix=name == "multi-decision")
    policies = players({i for i, _, _ in SPECS[name]}, device)
    groups, layout, fields, log_probs = merged(step, policies, device)
    for seed in range(5):
        generators = [torch.Generator(device=device).manual_seed(seed) for _ in range(2)]
        choice, logp = merged_sample(log_probs, layout, fields, generators[0])
        expected = []
        with torch.no_grad():
            for group in groups:
                expected.append(policies[group.identity].act(
                    step.inputs(group, device), generators[1],
                    max_candidates=group.max_candidates)[0])
        # Same uniforms, same order: the generator advanced exactly as before.
        assert torch.equal(generators[0].get_state(), generators[1].get_state())
        # Choices agree unless float noise flips a near tie (none on these seeds).
        assert torch.equal(choice, torch.cat(expected))
        counts = torch.as_tensor(step.counts[layout.rows], device=device)
        assert bool(((choice >= 0) & (choice < counts)).all())
        starts = torch.as_tensor(np.concatenate(([0], np.cumsum(step.counts[layout.rows])))[:-1],
                                 device=device)
        assert torch.equal(logp, log_probs[starts + choice])


def test_sampled_choices_follow_each_identitys_distribution(device):
    step = Step([(1, 3, 3), (2, 1, 1), (4, 2, 2)], seed=5, max_candidates=6)
    policies = players((1, 2, 4), device)
    for actor in policies.values():     # flatter policies exercise every candidate
        with torch.no_grad():
            actor.fusion[1].weight.mul_(0.2)
    groups, layout, fields, log_probs = merged(step, policies, device)
    probabilities = reference(step, policies, groups, device).exp().cpu().numpy()
    generator = torch.Generator(device=device).manual_seed(123)
    draws = 4000
    counts = step.counts[layout.rows]
    starts = np.concatenate(([0], np.cumsum(counts)))
    hits = [np.zeros(c) for c in counts]
    for _ in range(draws):
        choice = merged_sample(log_probs, layout, fields, generator)[0].cpu().numpy()
        for row, c in enumerate(choice):
            hits[row][c] += 1
    for row, count in enumerate(counts):
        expected = probabilities[starts[row]:starts[row + 1]]
        observed = hits[row] / draws
        assert 0.5 * np.abs(observed - expected).sum() < 0.04
        if count > 1:
            chi2 = float((((hits[row] - draws * expected) ** 2) / (draws * expected)).sum())
            df = count - 1
            assert chi2 < df + 8 * math.sqrt(2 * df) + 10    # far tail, deterministic seed


def test_head_slots_refresh_on_every_resident_set_change(device):
    policies = players((1, 2, 3), device)
    heads = SnapshotHeads(capacity=1)

    def assert_slot(identity, actor):
        index = heads.slot(identity, actor)
        for name, value in _head_values(actor).items():
            assert torch.equal(heads.tensors[name][index], value), name
        return index

    first = assert_slot(1, policies[1])
    second = assert_slot(2, policies[2])        # added: capacity grows, slot 1 intact
    assert (first, second) == (0, 1) and heads.capacity >= 2
    assert_slot(1, policies[1])
    writes = heads.writes
    assert heads.slot(1, policies[1]) == first and heads.writes == writes   # unchanged: no copy
    with torch.no_grad():                       # in-place update (version bump)
        policies[1].q_proj.weight.add_(1.0)
    assert assert_slot(1, policies[1]) == first and heads.writes == writes + 1
    policies[1].load_state_dict(policies[3].state_dict())
    assert_slot(1, policies[1])
    replacement = fresh_player(config(), 99)[0].to(device)  # same identity, new actor object
    assert assert_slot(2, replacement) == second
    heads.retain({2})                           # identity 1 pruned: its slot is reused
    assert set(heads.slots) == {2}
    assert assert_slot(3, policies[3]) == first
    writes = heads.writes
    with torch.no_grad():                       # rebound storage, same version counter
        policies[3].seat.weight.data = policies[3].seat.weight.data.clone() + 1
    assert assert_slot(3, policies[3]) == first and heads.writes == writes + 1
    assert heads.bytes == sum(t.numel() * 4 for t in heads.tensors.values())


def test_refuses_unsupported_actors(device):
    hooked = fresh_player(config(), 2)[0].to(device)
    hooked.q_proj.register_forward_hook(lambda *args: None)
    with pytest.raises(ValueError, match="hooks"):
        SnapshotHeads().slot(1, hooked)
    heads = SnapshotHeads()
    heads.slot(1, fresh_player(config(), 3)[0].to(device))
    with pytest.raises(ValueError, match="one architecture"):
        heads.slot(2, fresh_player(config(width=64, heads=4), 3)[0].to(device))


# ---- collector ---------------------------------------------------------------------


def test_collector_merged_matches_per_identity_rollout(device):
    (plain, plain_stats), (fast, fast_stats) = (
        run_collector(device, merge, kv_cache=True, profile=True) for merge in (False, True))
    # Tier 2 allows different snapshot choices; on these seeds the float noise
    # flips none, so the whole rollout (learner rows, sampler state) is identical.
    assert_same_collection(plain, fast)
    for before, after in zip(plain_stats, fast_stats):
        same = {k: v for k, v in asdict(before).items()
                if k not in rollout.PROFILE_STATS and k != "policy_batches"}
        assert same == {k: v for k, v in asdict(after).items()
                        if k not in rollout.PROFILE_STATS and k != "policy_batches"}
        # One merged snapshot call per step that has snapshot rows.
        assert after.policy_call_rows["learner"] == before.policy_call_rows["learner"]
        merged_calls = after.policy_call_rows["snapshot"]
        assert sum(merged_calls.values()) <= after.steps < sum(
            before.policy_call_rows["snapshot"].values())
        assert (sum(size * n for size, n in merged_calls.items())
                == sum(size * n for size, n in before.policy_call_rows["snapshot"].items()))
        assert set(after.group_phase_seconds["snapshot"]) == {"public_cache_or_collation",
                                                             "actor_and_sampling"}
    assert fast.snapshot_heads is not None and plain.snapshot_heads is None


def test_collector_refreshes_heads_when_snapshots_change(device):
    # Matches pin identities; new matches bring new identities (added), old ones
    # leave (pruned), identity 2 is replaced by a new actor object and identity 1
    # is updated in place between collects. A stale stacked copy would change
    # the snapshot choices (and so the whole rollout) against the plain run.
    def seats(env, match):
        base = 1 + (env + 2 * match) % 5
        return [0, base, 1 + (base % 5), 1 + ((base + 2) % 5)]

    def between(chunk, policies, collector):
        with torch.no_grad():
            if chunk == 0:
                policies[2] = fresh_player(config(), 77)[0].to(device)
            if chunk == 1:
                policies[1].fusion[1].bias.add_(0.3)

    runs = [run_collector(device, merge, kv_cache=True, steps=60, seat_policy=seats,
                          between=between, policies=players(range(6), device))[0]
            for merge in (False, True)]
    assert_same_collection(*runs)
    heads = runs[1].snapshot_heads
    active = {int(i) for seats_ in runs[1].assignments.values() for i in seats_} - {0}
    assert set(heads.slots) <= active and heads.writes > len(heads.slots)


def test_flag_off_is_the_unchanged_collector(device):
    # Default and explicit False take the identical path (no stacked heads);
    # the pre-existing bitwise suites pin that path to its legacy references.
    runs = [run_collector(device, merge, kv_cache=True)[0] for merge in (None, False)]
    assert runs[0].batch_snapshot_policies is False
    assert_same_collection(*runs)
    assert all(r.snapshot_heads is None for r in runs)


def test_switching_between_collects_keeps_one_consistent_stream(device):
    modes = []

    def between(chunk, policies, collector):
        modes.append(collector.batch_snapshot_policies)
        collector.batch_snapshot_policies = chunk == 1

    reference_run = run_collector(device, False, kv_cache=True)[0]
    switched = run_collector(device, True, kv_cache=True, between=between)[0]
    assert modes == [True, False, True]
    assert_same_collection(reference_run, switched)


def test_cli_and_resume(tmp_path):
    args = build_parser().parse_args(["--output", str(tmp_path), "--batch-snapshot-policies"])
    assert config_from_args(args).batch_snapshot_policies
    assert not config_from_args(build_parser().parse_args(["--output", "x"])).batch_snapshot_policies
    base = dict(width=16, layers=1, heads=4, num_envs=2, steps_per_update=40, epochs=1,
                minibatch_matches=1, snapshot_updates=1, seed=5, causal_sdpa=True,
                rollout_kv_cache=True)
    trainer = HistoryTrainer(HistoryPPOConfig(**base), tmp_path / "start")
    trainer.update()
    checkpoint = trainer.save()
    overrides = parse_resume_overrides(["batch_snapshot_policies=true"])
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "resumed", resume=checkpoint,
                             resume_overrides=overrides)
    assert resumed.config_changes[-1] == dict(
        at_update=1, changes={"batch_snapshot_policies": [False, True]})
    arms = [resumed.update()["rollout_batch_snapshot_policies"] for _ in range(2)]
    assert arms == [True, True]
    manifest = (tmp_path / "resumed" / "manifest.json").read_text()
    assert '"batch_snapshot_policies": true' in manifest


def test_trainer_with_merged_snapshots_trains_identically(tmp_path):
    # A resume restarts the environments, so every new match draws snapshot
    # seats at once. Tier 2 in general; on this seed no snapshot choice flips,
    # so metrics, weights and the sampler state match the per-identity trainer.
    base = dict(width=16, layers=1, heads=4, num_envs=4, steps_per_update=96, epochs=1,
                minibatch_matches=1, snapshot_updates=1, seed=5, causal_sdpa=True,
                rollout_kv_cache=True, snapshot_probability=1.0)
    start = HistoryTrainer(HistoryPPOConfig(**base), tmp_path / "start")
    for _ in range(3):
        start.update()
    checkpoint = start.save()
    trainers, lines = {}, {}
    for name, merge in (("plain", "false"), ("merged", "true")):
        trainer = HistoryTrainer(HistoryPPOConfig(updates=6), tmp_path / name, resume=checkpoint,
                                 resume_overrides=parse_resume_overrides(
                                     [f"batch_snapshot_policies={merge}"]))
        lines[name] = [trainer.update() for _ in range(3)]
        trainers[name] = trainer
    assert all(line["snapshot_heads"].get("slots") for line in lines["merged"])
    assert not any(line["snapshot_heads"] for line in lines["plain"])
    for before, after in zip(lines["plain"], lines["merged"]):
        assert after["collection_policy_batches"] <= before["collection_policy_batches"]
        assert ({k: v for k, v in before.items() if k not in SNAPSHOT_KEYS}
                == {k: v for k, v in after.items() if k not in SNAPSHOT_KEYS})
    assert (sum(line["collection_policy_batches"] for line in lines["merged"])
            < sum(line["collection_policy_batches"] for line in lines["plain"]))
    for a, b in zip(trainers["plain"].actor.parameters(), trainers["merged"].actor.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(trainers["plain"].generator.get_state(),
                       trainers["merged"].generator.get_state())


# ---- sequence decoder & masked-observation merged snapshots --------------------------


def _router_players(identities, device, *, decoder=True):
    cfg = HistoryPolicyConfig(
        width=32, layers=1, heads=4, max_rounds=8, action_width=16,
        fusion_width=24, critic_width=16, response_mode="auxiliary",
        private_decoder_layers=2 if decoder else 0,
        private_query_slots=4 if decoder else 1,
        private_hidden=64 if decoder else 0, private_layers=3 if decoder else 2,
        trunk_hidden=48 if decoder else 0,
        private_obs_mode="card_counter_tribute" if decoder else "full",
        candidate_afterstate=True, negative_slope=0.01,
        candidate_router_rounds=3, candidate_router_width=32,
        candidate_router_heads=4, candidate_router_slots=4,
    )
    policies = {}
    with torch.no_grad():
        for ident in identities:
            actor = fresh_player(cfg, 80 + ident)[0].to(device)
            if decoder:
                actor.trunk[-1].weight.normal_(std=0.05)
                actor.private_decoder.reader_bias.normal_(std=0.2)
                actor.private_decoder.query_round.weight.normal_(std=0.2)
            # Exercise nontrivial trained logits and inter-round contributions.
            actor.candidate_router.score_head[-1].weight.mul_(50.0)
            actor.candidate_router.g_b.fill_(0.4)
            actor.candidate_router.g_x.fill_(0.3)
            policies[ident] = actor
    return policies


def _assert_router_reference(step, policies, groups, layout, fields, result, device,
                             *, include_extra=True):
    logp, logits = result
    expected_lp, expected_logits, choices, chosen_lp = [], [], [], []
    with torch.no_grad():
        for group in groups:
            actor = policies[group.identity]
            inp = (step.inputs_with_round(group, device) if include_extra
                   else step.inputs(group, device))
            expected_lp.append(actor.candidate_log_probs(inp))
            expected_logits.append(actor.candidate_logits(
                actor.decision_states(None, inp), inp.cand, inp.offsets,
                rows=inp.rows, obs=inp.obs,
            ))
            choice, lp = actor.act(inp, greedy=True)
            choices.append(choice)
            chosen_lp.append(lp)
    torch.testing.assert_close(logp, torch.cat(expected_lp), atol=3e-5, rtol=0)
    torch.testing.assert_close(logits, torch.cat(expected_logits), atol=3e-5, rtol=0)
    choice, lp = merged_greedy(logp, logits, layout, fields)
    assert torch.equal(choice, torch.cat(choices))
    torch.testing.assert_close(lp, torch.cat(chosen_lp), atol=3e-5, rtol=0)


@pytest.mark.parametrize("include_extra", [False, True])
def test_merged_router_matches_each_identity(device, include_extra):
    step = DecoderStep([(1, 7, 4), (3, 3, 1)], seed=37, zero_prefix_rows=(0,))
    # Active identities appear in reverse slot order, with an inactive slot gap.
    policies = _router_players((3, 2, 1), device)
    heads = SnapshotHeads(capacity=2)
    for ident, actor in policies.items():
        heads.slot(ident, actor)
    groups, layout, fields, result = merged_decoder(
        step, policies, device, heads, include_extra=include_extra,
        compact_kv=include_extra, return_logits=True,
    )
    assert layout.slots == 3
    ends = np.cumsum([step.counts[g.rows].sum() for g in groups]).tolist()
    assert layout.group_cands == list(zip([0, *ends[:-1]], ends))
    _assert_router_reference(step, policies, groups, layout, fields, result, device,
                             include_extra=include_extra)


def test_merged_router_extreme_skew_without_candidate_padding(device, monkeypatch):
    import train.history_snapshot_batch as snapshot
    import train.history_snapshot_router as snapshot_router

    step = DecoderStep([(1, 1, 1), (2, 2, 1)], seed=22)
    step.counts = np.where(step.identities == 1, 1, 300)
    step.offsets = np.concatenate(([0], np.cumsum(step.counts)))
    step.cand = np.random.default_rng(23).integers(
        0, 2, size=(int(step.offsets[-1]), ACT_DIM), dtype=np.uint8,
    )
    policies = _router_players((1, 2), device)
    original_pad = snapshot._pad
    original_plan = snapshot_router._plan_candidate_buckets
    original_report = snapshot_router.report_attention
    planned = []
    report_calls = []

    def row_only_pad(values, index, size):
        assert size in (2, 4)  # streams or rows, never S * Cm == 1200
        return original_pad(values, index, size)

    def track_plan(*args, **kwargs):
        buckets = original_plan(*args, **kwargs)
        planned.append([(bk.slots, bk.padded_rows) for bk in buckets])
        return buckets

    def track_report(q_b, k_x, v_x, rows, n, **kwargs):
        report_calls.append((n, len(k_x)))
        return original_report(q_b, k_x, v_x, rows, n, **kwargs)

    monkeypatch.setattr(snapshot, "_pad", row_only_pad)
    monkeypatch.setattr(snapshot_router, "_pad", row_only_pad)
    monkeypatch.setattr(snapshot_router, "_plan_candidate_buckets", track_plan)
    monkeypatch.setattr(snapshot_router, "report_attention", track_report)
    groups, layout, fields, result = merged_decoder(
        step, policies, device, return_logits=True,
    )
    assert layout.group_cands == [(0, 1), (1, 601)]
    # Extreme 1 vs 600 skew isolates both identities with zero candidate padding.
    assert planned == [[((0,), 1), ((1,), 600)]]
    # Cross-attention runs once per round across all identities without padding.
    assert report_calls == [(3, 601)] * policies[1].config.candidate_router_rounds
    _assert_router_reference(step, policies, groups, layout, fields, result, device)


def test_merged_router_multi_bucket_batching_and_triton(device):
    import train.history_snapshot_batch as snapshot
    from train.history_candidate_router import router_triton_available

    # 8 identities spanning small, medium, and one large outlier: exercises multi-slot
    # baddbmm buckets alongside an isolated single-slot outlier bucket.
    counts_by_id = [2, 3, 5, 7, 11, 19, 25, 220]
    spec = [(ident, 1, 1) for ident in range(1, len(counts_by_id) + 1)]
    step = DecoderStep(spec, seed=53)
    step.counts = np.asarray(counts_by_id, dtype=np.int64)
    step.offsets = np.concatenate(([0], np.cumsum(step.counts)))
    step.cand = np.random.default_rng(54).integers(
        0, 2, size=(int(step.offsets[-1]), ACT_DIM), dtype=np.uint8,
    )
    policies = _router_players(tuple(range(1, len(counts_by_id) + 1)), device)
    groups, layout, fields, result = merged_decoder(
        step, policies, device, return_logits=True,
    )
    buckets = snapshot._plan_candidate_buckets(
        list(range(len(counts_by_id))), layout.group_cands, torch.device(device),
    )
    assert 2 <= len(buckets) <= 4
    assert sum(bk.padded_rows for bk in buckets) < 1.5 * sum(counts_by_id)
    _assert_router_reference(step, policies, groups, layout, fields, result, device)

    if router_triton_available(torch.device(device), torch.float32, 3, 8):
        from train.history_decoder import extract_stream_pos

        heads2 = SnapshotHeads(capacity=len(policies))
        slots = [heads2.slot(g.identity, policies[g.identity]) for g in groups]
        memory = torch.zeros((layout.streams, layout.length, policies[1].config.width),
                             device=device)
        pos_seat = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
        pos_round = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
        for g, (s0, s1) in zip(groups, layout.group_streams):
            sb = StreamBatch.from_streams(g.streams, device)
            enc = policies[g.identity].encode_batch(sb)
            span = enc.shape[1]
            memory[s0:s1, :span].copy_(enc)
            ps, pr = extract_stream_pos(sb, span, policies[1].config.max_rounds, torch.device(device))
            pos_seat[s0:s1, :span].copy_(ps[:, :span].to(torch.uint8))
            pos_round[s0:s1, :span].copy_(pr[:, :span].to(torch.uint8))
        triton_res = merged_log_probs(
            heads2, layout, fields, memory,
            pos_seat=pos_seat, pos_round=pos_round, group_slots=slots,
            candidate_router_triton=True, return_logits=True,
        )
        for a, b in zip(triton_res, result):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=0)


def test_plan_candidate_buckets_matches_real_skew_distribution():
    import train.history_snapshot_batch as snapshot

    counts = [1, 2, 3, 4, 5, 6, 8, 8, 9, 9, 13, 21, 33, 36, 432]
    ends = np.cumsum(counts).tolist()
    group_cands = list(zip([0, *ends[:-1]], ends))
    buckets = snapshot._plan_candidate_buckets(list(range(len(counts))), group_cands, torch.device("cpu"))
    assert len(buckets) <= 3
    assert sum(bk.padded_rows for bk in buckets) / sum(counts) < 1.25
    assert buckets[-1].single and buckets[-1].width == 432


@pytest.mark.parametrize("block,k,n", [(16, 201, 97), (32, 128, 384), (64, 512, 511)])
def test_grouped_router_cuda_rounding_and_boundaries(block, k, n):
    require_grouped_cuda()
    from train.history_grouped_router import _Projection

    def rounded(x):
        # TF32 keeps 10 fraction bits, with ties away from zero.
        return ((x.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)

    torch.manual_seed(412)
    bounds = [(0, 1), (1, 1), (1, 83), (83, 84)]
    slots = [1, 0, 4, 2]
    projection = _Projection(slots, bounds, torch.device("cuda"), block, tf32=True)
    x = torch.randn(84, k, device="cuda")
    b = torch.randn(5, n, device="cuda")
    w = torch.randn(5, n, k, device="cuda") / k ** 0.5
    # A cancelling bias can turn a small accumulation error into a large
    # relative error. Compare the dot products before adding it.
    xr, wr = rounded(x), rounded(w)
    reference = torch.cat([torch.nn.functional.linear(xr[i:j], wr[slot])
                           for slot, (i, j) in zip(slots, bounds)])
    product = projection(xr, wr, torch.zeros_like(b))
    torch.testing.assert_close(product, reference, atol=5e-6, rtol=2e-5)

    # With the reduction order fixed, both layouts must round the original
    # inputs, pick the right bias and apply the activation exactly.
    bias = torch.cat([b[slot].expand(j - i, -1) for slot, (i, j) in zip(slots, bounds)])
    expected = torch.nn.functional.leaky_relu(product + bias, 0.01)
    for weights in (w, w.transpose(1, 2).contiguous().transpose(1, 2)):
        torch.testing.assert_close(projection(x, weights, b, 0.01), expected, atol=0, rtol=0)


@pytest.mark.parametrize("shape,parts", [((15, 384), 1), ((15, 8, 48), 2), ((15, 8, 8, 64), 3)])
def test_grouped_router_cuda_layer_norm_unbound_heads(shape, parts):
    require_grouped_cuda()
    from train.history_grouped_router import _norm
    torch.manual_seed(23)
    shape = (*shape[:-2], parts, *shape[-2:]) if parts > 1 else (parts, *shape)
    x = torch.randn(shape, device="cuda").unbind(-3)[-1]
    d = x.shape[-1]
    w = torch.randn(4, d, device="cuda")
    b = torch.randn_like(w)
    slots = torch.randint(4, (len(x),), device="cuda")
    result = _norm(x, w, b, slots, 1e-5)
    expected = torch.stack([torch.nn.functional.layer_norm(v, (d,), w[i], b[i])
                            for v, i in zip(x, slots.tolist())])
    torch.testing.assert_close(result, expected, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("width", [192, 256])
@torch.no_grad()
def test_grouped_router_cuda_sparse_rank_slots(width, monkeypatch):
    require_grouped_cuda()
    import train.history_snapshot_batch as snapshot
    from tests.support.models import rank_actor

    players = {k: rank_actor(10 + k, max_rounds=8, private_rank_width=width,
                             private_rank_heads=8).eval().to("cuda") for k in (1, 2, 3, 11)}
    heads = SnapshotHeads(capacity=12)
    # A sparse span, with the busiest identity at its upper end.
    for i in range(1, 12):
        heads.slot(i, players.get(i, players[1]))
    heads.retain({1, 2, 3, 11})
    calls = []
    stacked = snapshot.rank_field_stacked

    def track(*args, **kwargs):
        calls.append(kwargs.get("groups") is not None)
        return stacked(*args, **kwargs)

    monkeypatch.setattr(snapshot, "rank_field_stacked", track)
    for busy, packed in ((3, False), (11, True)):
        step = DecoderStep([(1, 1, 1), (2, 2, 2), (busy, 37, 4)], seed=46)
        kwargs = dict(candidate_router_triton=True)
        _, _, _, expected = merged_decoder(step, players, "cuda", heads, **kwargs)
        _, layout, fields, lp = merged_decoder(
            step, players, "cuda", heads, grouped_router=True, **kwargs)
        assert calls[-2:] == [False, packed]
        delta = (lp.exp() - expected.exp()).abs()
        tv = delta.new_zeros(len(layout.rows)).index_add_(0, fields["cand_row"], delta) / 2
        assert tv.max() < 0.003
        torch.testing.assert_close(lp, expected, atol=0.01, rtol=0.002)


def test_grouped_router_cuda_real_candidates_and_slot_reuse():
    require_grouped_cuda()
    policies = _router_players((1, 2, 3, 4), "cuda")
    heads = SnapshotHeads(capacity=2)
    for identity in (3, 4, 2, 1):
        heads.slot(identity, policies[identity])
    heads.retain({1, 3})
    step = DecoderStep([(1, 3, 1), (2, 1, 1), (3, 2, 1)], seed=53)
    step.counts = np.array([200, 1, 12, 1, 21, 5], np.int64)
    step.offsets = np.concatenate(([0], np.cumsum(step.counts)))
    step.cand = np.random.default_rng(54).integers(
        0, 2, size=(int(step.offsets[-1]), ACT_DIM), dtype=np.uint8)
    kwargs = dict(return_logits=True, candidate_router_triton=True)
    for _ in range(2):
        _, layout, fields, expected = merged_decoder(step, policies, "cuda", heads, **kwargs)
        _, _, _, result = merged_decoder(step, policies, "cuda", heads, grouped_router=True, **kwargs)
        for y, ref in zip(result, expected):
            assert y.shape == (len(step.cand),)
            torch.testing.assert_close(y, ref, atol=0.01, rtol=0.002)
        diff = (result[0].exp() - expected[0].exp()).abs()
        tv = diff.new_zeros(len(layout.rows)).index_add_(0, fields["cand_row"], diff) / 2
        assert tv.max() < 0.003
        with torch.no_grad():
            policies[2].candidate_router.score_head[-1].bias.add_(1.0)


def test_merged_router_head_invalidation_and_single_group(device):
    policies = _router_players((1,), device, decoder=False)
    actor = policies[1]
    heads = SnapshotHeads()
    slot = heads.slot(1, actor)
    params = dict(actor.candidate_router.named_parameters())
    def check_cache():
        # Expand the three transiently fused projections and check each
        # individual weight against the named parameters of the original actor.
        split = {"kv_proj_x": ["k_proj_x", "v_proj_x"],
                 "qkv_proj_sa": ["q_proj_sa", "k_proj_sa", "v_proj_sa"],
                 "kv_proj_b": ["k_proj_b", "v_proj_b"]}
        cached = {}
        for key, value in heads.tensors.items():
            if not key.startswith("cr."):
                continue
            name, tensor = key[3:], value[slot]
            for projection, names in split.items():
                if projection in name:
                    cached.update((name.replace(projection, part), piece)
                                  for part, piece in zip(names, tensor.chunk(len(names))))
                    break
            else:
                cached[name] = tensor
        torch.testing.assert_close(cached, params, rtol=0, atol=0)

    check_cache()
    changes = ["g_b", "score_head.2.weight", "rounds.0.q_proj_b.weight",
               "rounds.0.v_proj_x.weight", "rounds.0.k_proj_sa.bias", "rounds.0.k_proj_b.weight"]
    for name in changes:
        before = head_signature(actor)
        writes = heads.writes
        with torch.no_grad():
            params[name].add_(0.2)
        assert head_signature(actor) != before
        assert heads.slot(1, actor) == slot
        assert heads.writes == writes + 1
        check_cache()
        heads.slot(1, actor)
        assert heads.writes == writes + 1
    # Also cover the old non-decoder row-side path and single identity layout.
    step = Step([(1, 4, 2)], seed=37)
    groups, layout, fields, lp = merged(step, policies, device, heads)
    assert layout.group_cands == [(0, len(fields["cand_row"]))]
    torch.testing.assert_close(lp, reference(step, policies, groups, device), atol=3e-5, rtol=0)


@pytest.mark.parametrize("malformation", ["norm", "linear", "gate", "activation", "dtype", "hook"])
def test_merged_router_validation_rejects_malformed_module(malformation):
    actor = _router_players((1,), "cpu")[1]
    router = actor.candidate_router
    if malformation == "norm":
        router.coda_norm.eps = 1e-3
    elif malformation == "linear":
        router.rounds[0].q_proj_b = torch.nn.Linear(32, 31)
    elif malformation == "gate":
        router.g_b = torch.nn.Parameter(torch.zeros(1, 32))
    elif malformation == "activation":
        router.score_head[1] = torch.nn.ReLU()
    elif malformation == "dtype":
        router.score_head.double()
    else:
        router.score_head.register_forward_hook(lambda *args: None)
    with pytest.raises(ValueError, match="candidate router|forward hooks"):
        validate_actor(actor)


def test_compact_snapshot_kv_long_prefix_slot_gap_and_shared_streams(device, monkeypatch):
    import train.history_snapshot_batch as snapshot

    step = DecoderStep([(1, 8, 5), (3, 3, 1)], seed=37, longest=180, zero_prefix_rows=(0,))
    policies = decoder_players((1, 2, 3), device, decoder_layers=3, query_slots=4,
                                obs_mode="card_counter")
    heads = SnapshotHeads()
    for identity, actor in policies.items():
        heads.slot(identity, actor)
    _, layout, fields, expected = merged_decoder(step, policies, device, heads)
    assert layout.length >= 64 and layout.slots == 3
    dense_linear = snapshot._linear

    def no_padded_kv(x, tensors, name, slots):
        assert not name.endswith("_kv")
        return dense_linear(x, tensors, name, slots)

    monkeypatch.setattr(snapshot, "_linear", no_padded_kv)
    _, _, _, actual = merged_decoder(step, policies, device, heads, compact_kv=True)
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=0)
    generators = [torch.Generator(device=device).manual_seed(77) for _ in range(2)]
    before, after = [merged_sample(logp, layout, fields, gen)[0]
                     for logp, gen in zip((expected, actual), generators)]
    assert torch.equal(before, after)
    assert torch.equal(generators[0].get_state(), generators[1].get_state())


@pytest.mark.parametrize("obs_mode,private_layers", [("full", 1)])
def test_large_trunk_merged_and_compact_match_uncached_identities(obs_mode, private_layers, monkeypatch):
    check_compact_decoder(obs_mode, private_layers, monkeypatch)


@pytest.mark.parametrize("decoder_layers,query_slots,obs_mode,spec_name", [
    (3, 4, "full", "one-per-stream"),
    (3, 4, "full", "multi-decision"),
    (3, 4, "full", "mixed"),
    (1, 1, "full", "mixed"),
])
def test_merged_decoder_log_probs_and_sampling_match_each_identity(
    device, decoder_layers, query_slots, obs_mode, spec_name
):
    step = DecoderStep(SPECS[spec_name], seed=10 + list(SPECS).index(spec_name),
                        zero_prefix_rows=(0, 3))
    idents = sorted({i for i, _, _ in SPECS[spec_name]})
    policies = decoder_players(
        idents, device,
        decoder_layers=decoder_layers, query_slots=query_slots, obs_mode=obs_mode,
    )

    for include_extra in (True, False) if decoder_layers > 0 else (False,):
        groups, layout, fields, log_probs = merged_decoder(
            step, policies, device, include_extra=include_extra
        )
        with torch.no_grad():
            expected = torch.cat([
                policies[g.identity].candidate_log_probs(
                    step.inputs_with_round(g, device) if include_extra else step.inputs(g, device)
                )
                for g in groups
            ])
        assert log_probs.shape == expected.shape and log_probs.dtype == torch.float32
        diff = float((log_probs - expected).abs().max())
        assert diff < ATOL

        if include_extra or decoder_layers == 0:
            g0 = torch.Generator(device=device).manual_seed(77)
            g1 = torch.Generator(device=device).manual_seed(77)
            choice, chosen_logp = merged_sample(log_probs, layout, fields, g0)
            with torch.no_grad():
                ref_choice = torch.cat([
                    policies[g.identity].act(
                        step.inputs_with_round(g, device) if decoder_layers > 0
                        else step.inputs(g, device),
                        g1, max_candidates=g.max_candidates,
                    )[0]
                    for g in groups
                ])
            assert torch.equal(g0.get_state(), g1.get_state())
            assert torch.equal(choice, ref_choice)
            assert torch.isfinite(chosen_logp).all()


def test_merged_decoder_slot_refresh_invalidation(device):
    step = DecoderStep(SPECS["one-per-stream"], seed=21, zero_prefix_rows=())
    policies = decoder_players((1, 2, 3, 4), device,
                                decoder_layers=3, query_slots=4, obs_mode="card_counter")
    for actor in policies.values():
        with torch.no_grad():
            actor.fusion[-1].weight.mul_(20.0)
            actor.private_decoder.slot_proj.weight.mul_(10.0)
    heads = SnapshotHeads(capacity=2)
    groups, _, _, before = merged_decoder(step, policies, device, heads=heads)
    writes_before = heads.writes

    # Unchanged policies incur zero slot rewrites.
    merged_decoder(step, policies, device, heads=heads)
    assert heads.writes == writes_before

    # Mutate identity 2's fusion weights in place, identity 1's decoder weights,
    # and identity 3's reader_bias storage; identity 4 stays untouched.
    with torch.no_grad():
        w2 = policies[2].fusion[-1].weight
        w2.add_(torch.linspace(-0.5, 0.5, w2.numel(), device=w2.device).view_as(w2))
        w1 = policies[1].private_decoder.layers[1].rel_seat_proj.weight
        w1.add_(torch.linspace(-1.0, 1.0, w1.numel(), device=w1.device).view_as(w1))
        policies[1].private_decoder.layers[1].out_proj.weight.mul_(10.0)
        policies[1].private_decoder.layers[1].out_proj.bias.add_(0.5)
        rb3 = policies[3].private_decoder.reader_bias.data
        policies[3].private_decoder.reader_bias.data = (
            rb3.clone() + torch.linspace(-1.0, 1.0, len(rb3), device=rb3.device)
        )
    _, _, _, after = merged_decoder(step, policies, device, heads=heads)
    assert heads.writes == writes_before + 3

    untouched = np.zeros(len(before), dtype=bool)
    per_ident_masks: dict[int, np.ndarray] = {}
    cursor = 0
    for g in groups:
        size = int(step.counts[g.rows].sum())
        mask = np.zeros(len(before), dtype=bool)
        mask[cursor:cursor + size] = True
        per_ident_masks[g.identity] = mask
        if g.identity == 4:
            untouched[cursor:cursor + size] = True
        cursor += size
    delta = (after - before).abs().cpu().numpy()
    assert delta[untouched].max() == 0.0
    for ident in (1, 2, 3):
        assert delta[per_ident_masks[ident]].max() > 1e-4, ident

    with torch.no_grad():
        expected = torch.cat([
            policies[g.identity].candidate_log_probs(step.inputs_with_round(g, device))
            for g in groups
        ])
    assert float((after - expected).abs().max()) < ATOL


def test_collector_merged_decoder_matches_per_identity_rollout(device):
    policies = decoder_players((0, 1, 2, 3), device,
                                decoder_layers=3, query_slots=4, obs_mode="card_counter")
    cache_opts = dict(kv_cache=True, paged_cache=True, page_span=True, batch_snapshot_encoder=True)
    plain, plain_stats = run_collector(device, False, steps=48, policies=policies,
                                       profile=True, **cache_opts)
    fast, fast_stats = run_collector(device, True, steps=48, policies=policies,
                                     profile=True, **cache_opts)
    assert_same_collection(plain, fast)
    assert fast.snapshot_heads is not None and fast.snapshot_heads.slots
    for before, after in zip(plain_stats, fast_stats):
        assert after.policy_call_rows["learner"] == before.policy_call_rows["learner"]
        assert sum(after.policy_call_rows["snapshot"].values()) <= after.steps


def test_trainer_merged_decoder_nearest_pair_update_and_resume(tmp_path):
    base = dict(
        width=32,
        layers=1,
        heads=4,
        max_rounds=8,
        response_mode="auxiliary",
        aux_heads="next,belief,outcome",
        private_decoder_layers=3,
        private_query_slots=4,
        private_obs_mode="card_counter",
        population_archive_filter="nearest_pair",
        population_archive_every=1,
        population_archive_size=4,
        population_behavior_probe_rows=16,
        snapshot_updates=1,
        snapshot_probability=1.0,
        num_envs=8,
        steps_per_update=128,
        epochs=1,
        minibatch_matches=2,
        seed=17,
        rollout_kv_cache=True,
        rollout_paged_cache=True,
        rollout_page_span=True,
        batch_snapshot_policies=True,
        batch_snapshot_encoder=True,
        updates=2,
    )
    trainer = HistoryTrainer(HistoryPPOConfig(**base), tmp_path / "run")
    trainer._snapshot_population()
    l1 = trainer.update()
    l2 = trainer.update()
    assert l1["snapshot_heads"].get("slots")
    assert l2["snapshot_heads"].get("slots")
    assert len(trainer.population.archive) >= 1
    assert np.isfinite(l2["actor_grad_norm"]) and l2["actor_grad_norm"] > 0

    ckpt = trainer.save()
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "resumed", resume=ckpt)
    l3 = resumed.update()
    assert l3["snapshot_heads"].get("slots")
    assert np.isfinite(l3["actor_grad_norm"]) and l3["actor_grad_norm"] > 0
    assert resumed.population.archive_diversity_stats()["archive_filter"] == "nearest_pair"


def test_rollout_speed_flags_resume_and_ppo_recomputation(tmp_path, device):
    check_rollout_speed_flags(tmp_path / "sequence", device)
    check_rollout_speed_flags(tmp_path / "large-trunk", device,
                               private_hidden=64, private_layers=3, trunk_hidden=96)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second CUDA device")
def test_grouped_router_cuda_noncurrent_device():
    from train.history_grouped_router import _norm, _Projection

    current = torch.cuda.current_device()
    device = torch.device("cuda", 1 - current if current in (0, 1) else 0)
    if torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip("TF32 requires Ampere or newer")
    x = torch.arange(96, dtype=torch.float32, device=device).view(3, 32)
    w = torch.eye(32, device=device)[None]
    b = torch.ones(1, 32, device=device)
    projection = _Projection([0], [(0, 3)], device, 16)
    y = projection(x, w, b)
    torch.testing.assert_close(y, x + 1)
    owner = torch.zeros(3, dtype=torch.long, device=device)
    z = _norm(y, b, b, owner, 1e-5)
    torch.testing.assert_close(z, torch.nn.functional.layer_norm(y, (32,)) + 1)
    assert torch.cuda.current_device() == current
