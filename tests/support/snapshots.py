"""Ragged batches and shared checks for dense, compact and merged inference."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.support.history import make_env
from train import history_rollout as rollout
from train.rollout.planning import PolicyBatch
from train.history_model import (
    DecisionInputs,
    HistoryPolicyConfig,
    PublicStream,
    StreamBatch,
    fresh_player,
)
from train.history_ppo import (
    HistoryPPOConfig,
    HistoryTrainer,
    build_parser,
    config_from_args,
    parse_resume_overrides,
)
from train.history_snapshot_batch import (
    LAYOUT_FIELDS,
    SnapshotHeads,
    decoder_extra_arrays,
    merged_layout,
    merged_log_probs,
    merged_sample,
)
from train.public_history import TOKEN_DIM

# Merged vs per-identity log-probabilities, FP32 (observed ~1e-6; see report).
ATOL = 2e-5
OBS_DIM, ACT_DIM = 1849, 154


def config(response_mode="auxiliary", width=32, heads=4):
    return HistoryPolicyConfig(width=width, layers=1, heads=heads, action_width=16,
                               fusion_width=24, critic_width=16, response_mode=response_mode)


def players(identities, device, response_mode="auxiliary", seed=40):
    return {i: fresh_player(config(response_mode), seed + i)[0].to(device) for i in identities}


def token(rng):
    value = np.zeros(TOKEN_DIM, np.uint8)
    value[rng.integers(4)] = 1
    value[4 + rng.choice(146, size=rng.integers(0, 6), replace=False)] = 1
    value[158 + rng.integers(TOKEN_DIM - 158)] = 1
    return value


class Step:
    """A synthetic pending batch: interleaved identities, ragged candidates, and
    either one decision per stream or several decisions sharing streams."""

    def __init__(self, spec, seed, max_candidates=9, longest=40, shorter_prefix=False):
        rng = np.random.default_rng(seed)
        identities = np.concatenate([[i] * rows for i, rows, _ in spec])
        order = rng.permutation(len(identities))
        self.identities = identities[order]
        n = len(identities)
        self.env_id = np.zeros(n, np.int64)
        self.match_id = np.zeros(n, np.int64)
        self.streams = {}
        env = 0
        for identity, rows, streams in spec:
            where = np.flatnonzero(self.identities == identity)
            owners = np.concatenate([np.arange(streams), rng.integers(streams, size=rows - streams)])
            for row, owner in zip(where, owners):
                self.env_id[row] = env + owner
                self.match_id[row] = 3
            for owner in range(streams):
                stream = PublicStream(3)
                for _ in range(int(rng.integers(0, longest))):
                    stream.append_token(token(rng), int(rng.integers(0, 3)), int(rng.integers(0, 4)))
                self.streams[(env + owner, 3)] = stream
            env += streams
        self.counts = rng.integers(1, max_candidates + 1, size=n)
        self.counts[0] = 1
        self.offsets = np.concatenate(([0], np.cumsum(self.counts))).astype(np.int64)
        self.obs = rng.integers(0, 2, size=(n, OBS_DIM), dtype=np.uint8)
        self.cand = rng.integers(0, 2, size=(int(self.offsets[-1]), ACT_DIM), dtype=np.uint8)
        self.seat = rng.integers(0, 4, size=n).astype(np.int64)
        self.prefix = np.asarray([self.streams[(e, m)].prefix
                                  for e, m in zip(self.env_id, self.match_id)], np.int64)
        if shorter_prefix:
            self.prefix = (self.prefix * rng.random(n)).astype(np.int64)

    def groups(self):
        result = []
        for identity in np.unique(self.identities):
            rows = np.flatnonzero(self.identities == identity)
            keys = list(zip(self.env_id[rows].tolist(), self.match_id[rows].tolist()))
            unique = list(dict.fromkeys(keys))
            result.append(PolicyBatch(int(identity), rows, unique,
                                               [self.streams[k] for k in unique],
                                               len(keys) == len(unique),
                                               int(self.counts[rows].max())))
        return result

    def inputs(self, group, device):
        rows = group.rows
        index = {key: i for i, key in enumerate(group.keys)}
        keys = zip(self.env_id[rows].tolist(), self.match_id[rows].tolist())
        src = rollout.ragged_index(self.offsets[rows], self.counts[rows])
        return DecisionInputs(
            streams=StreamBatch.from_streams(group.streams, device),
            match_index=torch.as_tensor([index[k] for k in keys], device=device),
            prefix=torch.as_tensor(self.prefix[rows], device=device),
            obs=torch.as_tensor(self.obs[rows], device=device),
            seat=torch.as_tensor(self.seat[rows], device=device),
            cand=torch.as_tensor(self.cand[src], device=device),
            offsets=torch.as_tensor(np.concatenate(([0], np.cumsum(self.counts[rows]))),
                                    device=device),
            one_decision_per_stream=group.one_decision_per_stream)


def merged(step, policies, device, heads=None):
    """The collector's merged path on a synthetic step (dense public encoding)."""
    groups = step.groups()
    heads = heads or SnapshotHeads()
    slots = [heads.slot(g.identity, policies[g.identity]) for g in groups]
    layout = merged_layout(groups, slots, step.prefix, step.obs, step.seat, step.cand,
                           step.offsets, step.counts, step.env_id, step.match_id)
    fields = {name: torch.as_tensor(array, device=device)
              for name, array in zip(LAYOUT_FIELDS, layout.arrays)}
    width = next(iter(policies.values())).config.width
    memory = torch.zeros(layout.streams, layout.length, width, device=device)
    with torch.no_grad():
        for group, (first, last) in zip(groups, layout.group_streams):
            encoded = policies[group.identity].encode_batch(
                StreamBatch.from_streams(group.streams, device))
            memory[first:last, :encoded.shape[1]] = encoded
        log_probs = merged_log_probs(heads, layout, fields, memory)
    return groups, layout, fields, log_probs


def reference(step, policies, groups, device):
    """Each identity's own ``candidate_log_probs``, in merged candidate order."""
    with torch.no_grad():
        return torch.cat([policies[g.identity].candidate_log_probs(step.inputs(g, device))
                          for g in groups])


SPECS = {
    "one-per-stream": [(1, 5, 5), (2, 1, 1), (3, 9, 9), (4, 2, 2)],
    "single-identity": [(3, 7, 7)],
    "single-row-identity": [(1, 1, 1)],
    "multi-decision": [(1, 6, 3), (2, 1, 1), (3, 8, 2)],
    "mixed": [(1, 4, 4), (2, 5, 2), (5, 3, 3)],
}


def run_collector(device, merge, *, kv_cache, steps=36, policies=None, seat_policy=None,
                  between=None, **kwargs):
    policies = policies or players((0, 1, 2, 3), device)
    if merge is not None:
        kwargs["batch_snapshot_policies"] = merge
    collector = rollout.HistoryCollector(
        make_env(6, 23), policies[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator(device=device).manual_seed(31), device=device,
        seat_policy=seat_policy or (lambda env, match: [0, 1 + env % 3, 2, 1 + (env + match) % 3]),
        resolve_policy=policies.__getitem__, record_choices=True, kv_cache=kv_cache, **kwargs)
    stats = []
    for chunk in range(3):
        stats.append(collector.collect(steps // 3))
        if between is not None:
            between(chunk, policies, collector)
    return collector, stats


def assert_same_collection(plain, merged_run, *, float_atol: float = 0.0):
    assert len(plain.choice_log) == len(merged_run.choice_log)
    for before, after in zip(plain.choice_log, merged_run.choice_log):
        assert before.tobytes() == after.tobytes()
    for name, before in plain.buffer.compact().items():   # learner rows, bit for bit
        after = merged_run.buffer.compact()[name]
        assert before.dtype == after.dtype and before.shape == after.shape
        if float_atol > 0 and before.dtype.kind == "f":
            assert np.allclose(before, after, rtol=0.0, atol=float_atol), name
        else:
            assert before.tobytes() == after.tobytes()
    assert torch.equal(plain.generator.get_state(), merged_run.generator.get_state())
    assert plain.policy_decisions == merged_run.policy_decisions


def _decoder_config(
    *,
    decoder_layers: int = 3,
    query_slots: int = 4,
    obs_mode: str = "card_counter",
    response_mode: str = "auxiliary",
    aux_heads: str = "",
    private_layers: int = 2,
    private_hidden: int = 0,
    **features,
) -> HistoryPolicyConfig:
    return HistoryPolicyConfig(
        width=32,
        layers=1,
        heads=4,
        max_rounds=8,
        action_width=16,
        fusion_width=24,
        critic_width=16,
        response_mode=response_mode,
        aux_heads=aux_heads,
        private_decoder_layers=decoder_layers,
        private_query_slots=query_slots,
        private_obs_mode=obs_mode,
        private_layers=private_layers,
        private_hidden=private_hidden,
        trunk_hidden=48 if private_hidden else 0,
        **features,
    )


def decoder_players(
    identities,
    device: str,
    **cfg_kwargs,
) -> dict[int, object]:
    cfg = _decoder_config(**cfg_kwargs)
    result = {}
    for ident in identities:
        actor = fresh_player(cfg, 80 + ident)[0].to(device)
        with torch.no_grad():
            # Break zero-init on reader_bias/query_round/slot_proj so all decoder paths are exercised.
            if actor.private_decoder is not None:
                actor.private_decoder.reader_bias.normal_(std=0.2)
                actor.private_decoder.query_round.weight.normal_(std=0.2)
                for layer in actor.private_decoder.layers:
                    layer.rel_seat_proj.weight.normal_(std=0.1)
                    layer.rel_round_proj.weight.normal_(std=0.1)
                    layer.rel_step_proj.weight.normal_(std=0.1)
        result[ident] = actor
    return result


class DecoderStep(Step):
    """Synthetic step with multi-round streams, explicit ``round_index``, and zero-prefix rows."""

    def __init__(self, spec, seed: int, *, zero_prefix_rows: tuple[int, ...] = (), longest=36):
        super().__init__(spec, seed, max_candidates=7, longest=longest, shorter_prefix=True)
        rng = np.random.default_rng(seed + 900)
        for row in zero_prefix_rows:
            if row < len(self.prefix):
                self.prefix[row] = 0
        self.round_index = rng.integers(0, 6, size=len(self.prefix), dtype=np.int64)
        for row in range(len(self.prefix)):
            if self.prefix[row] == 0:
                self.round_index[row] = 0

    def inputs_with_round(self, group, device):
        inp = self.inputs(group, device)
        inp.round_index = torch.as_tensor(self.round_index[group.rows], device=device)
        return inp


def merged_decoder(step, policies, device, heads=None, *, slot_actors=None, include_extra: bool = True,
                    compact_kv: bool = False, **forward_opts):
    from train.history_decoder import extract_stream_pos

    groups = step.groups()
    heads = heads or SnapshotHeads()
    # Encoder actors live on the rollout device even when the slots came from CPU actors.
    if slot_actors is None:
        slot_actors = policies
    slots = [heads.slot(g.identity, slot_actors[g.identity]) for g in groups]
    layout = merged_layout(
        groups, slots, step.prefix, step.obs, step.seat, step.cand,
        step.offsets, step.counts, step.env_id, step.match_id,
    )
    fields = {name: torch.as_tensor(array, device=device)
              for name, array in zip(LAYOUT_FIELDS, layout.arrays)}
    if include_extra:
        round_rows, stream_pad = decoder_extra_arrays(layout, slots, step.round_index)
        fields["round_index"] = torch.as_tensor(round_rows, device=device)
        fields["stream_pad"] = torch.as_tensor(stream_pad, device=device)
    cfg = next(iter(policies.values())).config
    width = cfg.width
    memory = torch.zeros(layout.streams, layout.length, width, device=device)
    pos_seat = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
    pos_round = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
    with torch.no_grad():
        for group, (first, last) in zip(groups, layout.group_streams):
            sb = StreamBatch.from_streams(group.streams, device)
            encoded = policies[group.identity].encode_batch(sb)
            span = min(layout.length, encoded.shape[1])
            memory[first:last, :span] = encoded[:, :span]
            ps, pr = extract_stream_pos(sb, encoded.shape[1], cfg.max_rounds, memory.device)
            pos_seat[first:last, :span] = ps[:, :span].to(torch.uint8)
            pos_round[first:last, :span] = pr[:, :span].to(torch.uint8)
        log_probs = merged_log_probs(
            heads, layout, fields, memory,
            pos_seat=pos_seat, pos_round=pos_round,
            group_slots=(slots if include_extra else None),
            compact_kv=compact_kv,
            **forward_opts,
        )
    return groups, layout, fields, log_probs


def require_grouped_cuda():
    from train.history_candidate_router import router_triton_available
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or
            not router_triton_available(torch.device("cuda"), torch.float32, 4, 8)):
        pytest.skip("needs TF32 and CUDA Triton")


def check_compact_decoder(obs_mode, private_layers, monkeypatch, **features):
    import train.history_snapshot_batch as snapshot

    step = DecoderStep([(1, 8, 5), (3, 3, 1)], seed=37, longest=180, zero_prefix_rows=(0,))
    policies = decoder_players((1, 2, 3), "cpu", obs_mode=obs_mode, private_hidden=64,
                                private_layers=private_layers, **features)
    heads = SnapshotHeads()
    with torch.no_grad():
        for identity, actor in policies.items():
            # Exercise the trained history branch rather than the zero-initialized residual.
            actor.trunk[-1].weight.normal_(std=0.05)
            actor.fusion[-1].weight.mul_(100.0)
            heads.slot(identity, actor)
    groups, layout, fields, dense = merged_decoder(step, policies, "cpu", heads)
    assert layout.length >= 64 and layout.slots == 3
    original = snapshot._linear

    def no_padded_kv(x, tensors, name, slots):
        assert not name.endswith("_kv")
        return original(x, tensors, name, slots)

    monkeypatch.setattr(snapshot, "_linear", no_padded_kv)
    _, _, _, compact = merged_decoder(step, policies, "cpu", heads, compact_kv=True)

    def compare_actors(*results):
        inputs = [step.inputs_with_round(group, "cpu") for group in groups]
        actors = [policies[group.identity] for group in groups]
        ref_generator = torch.Generator().manual_seed(77)
        with torch.no_grad():
            reference = torch.cat([actor.candidate_log_probs(inp) for actor, inp in zip(actors, inputs)])
            choices = torch.cat([actor.act(inp, ref_generator, max_candidates=group.max_candidates)[0]
                                 for actor, inp, group in zip(actors, inputs, groups)])
        for result in results:
            diff = float((result - reference).abs().max())
            print(f"{obs_mode}, {private_layers} private layers, merged max |dlogp|={diff:.9g}")
            assert diff < ATOL
            generator = torch.Generator().manual_seed(77)
            actual, _ = merged_sample(result, layout, fields, generator)
            assert torch.equal(actual, choices)
            assert torch.equal(generator.get_state(), ref_generator.get_state())

    compare_actors(dense, compact)
    with torch.no_grad():
        actor = policies[1]
        actor.private[-2].weight.mul_(2)
        actor.query_proj.weight.mul_(1.5)
        actor.trunk_norm.weight.mul_(0.75)
        actor.trunk[-1].weight.mul_(0.5)
        actor.state_norm.bias.add_(0.5)
    _, _, _, refreshed = merged_decoder(step, policies, "cpu", heads, compact_kv=True)
    assert heads.writes == 4
    assert float((refreshed - compact).abs().max()) > 1e-4
    compare_actors(refreshed)


def check_rollout_speed_flags(tmp_path, device, **trunk):
    flags = ["rollout_decoder_kv_cache", "rollout_compact_snapshot_kv"]
    if device == "cuda":
        flags.append("rollout_triton_paged_attention")
    cli = ["--output", str(tmp_path), "--private-decoder-layers", "3", "--rollout-kv-cache",
           "--rollout-paged-cache", "--batch-snapshot-policies",
           *["--" + key.replace("_", "-") for key in flags]]
    parsed = config_from_args(build_parser().parse_args(cli))
    assert all(getattr(parsed, key) for key in flags)
    # ``trunk`` may override any of these (for example the observation mode).
    config = HistoryPPOConfig(**{**dict(
        width=32, heads=2, layers=1, private_decoder_layers=3,
        private_query_slots=4, private_obs_mode="card_counter",
        rollout_kv_cache=True, rollout_paged_cache=True, rollout_page_span=True,
        batch_snapshot_policies=True, batch_snapshot_encoder=True,
        rollout_batched_attention=True, rollout_wide_projection=True,
        rollout_prefill_learner_cache=True, num_envs=4, steps_per_update=96,
        epochs=1, minibatch_matches=2, snapshot_updates=1,
        snapshot_probability=1.0, seed=17), **trunk})
    trainer = HistoryTrainer(config, tmp_path / "origin", device=device)
    trainer._snapshot_population()
    ckpt = trainer.save()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    for key in ["rollout_decoder_kv_cache", "rollout_compact_snapshot_kv",
                "rollout_triton_paged_attention"]:
        del payload["config"][key]
    torch.save(payload, ckpt)
    overrides = parse_resume_overrides([key + "=true" for key in flags])
    resumed = HistoryTrainer(HistoryPPOConfig(updates=2), tmp_path / "resumed", device=device,
                             resume=ckpt, resume_overrides=overrides)
    resumed.collect()
    assert resumed.collector.learner_pool.decoder_layers == 3
    assert resumed.collector.kv_pool.decoder_layers == 0
    if device == "cuda":
        assert resumed.collector.cache_metrics()["paged_attention_kernel_calls"] > 0
    data = resumed.buffer.compact()
    rows = np.arange(0, len(data["logp"]), 7)
    with torch.no_grad():
        recomputed, _ = resumed.recompute_log_probs(rows)
    np.testing.assert_allclose(recomputed.cpu().numpy(), data["logp"][rows], rtol=0, atol=1e-4)
    line = resumed.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0
    assert resumed.collector.learner_pool.decoder_kv is None
    restored = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "restored", device=device,
                              resume=resumed.save())
    assert all(getattr(restored.config, key) for key in flags)
    assert restored.collector.learner_pool is None
    assert restored.update()["actor_grad_norm"] > 0
