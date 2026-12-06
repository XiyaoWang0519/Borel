"""Snapshot seats' private-decoder K/V in their shared rollout pages
(``rollout_snapshot_decoder_kv_cache``).

Off by default: the snapshot pool stores no decoder projections and every path is
unchanged. On, each new public position's ``kv_proj``/``k_norm`` output of every
decoder layer is written once, with the owning identity's weights, and the merged
(or per-identity) snapshot decoder reads it from the pages instead of projecting
the whole history again. Same function in FP32 (reduction order only, snapshot
seats); seat assignment, uniforms and learner rows are unchanged.
"""
import numpy as np
import pytest
import torch

from train import history_rollout as rollout
from train import history_snapshot_batch as snapshot_batch
from train.history_config import (HistoryPPOConfig, RESUME_OVERRIDES, build_parser,
                                  config_from_args, parse_resume_overrides)
from train.history_model import HistoryPolicyConfig, fresh_player
from train.history_paged_cache import KVPagePool, PagedDecoderKV
from train.history_ppo import HistoryTrainer
import tests.test_history_snapshot_batch as snapshot_tests

ATOL = snapshot_tests.ATOL


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA acceptance")
    return request.param


@pytest.fixture(autouse=True)
def strict_fp32():
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def router_players(device, rounds=4):
    """``PrivateCrossDecoder`` (3 layers) + ``CandidateBoardRouter`` actors, nontrivial."""
    cfg = HistoryPolicyConfig(
        width=32, layers=1, heads=4, max_rounds=8, action_width=16, fusion_width=24,
        critic_width=16, response_mode="auxiliary", private_decoder_layers=3,
        private_query_slots=4, private_hidden=64, private_layers=3, trunk_hidden=48,
        private_obs_mode="full", negative_slope=0.01, candidate_router_rounds=rounds,
        candidate_router_width=32, candidate_router_heads=4, candidate_router_slots=4)
    policies = {}
    with torch.no_grad():
        for ident in (0, 1, 2, 3):
            actor = fresh_player(cfg, 80 + ident)[0].to(device)
            actor.trunk[-1].weight.normal_(std=0.05)
            actor.private_decoder.reader_bias.normal_(std=0.2)
            actor.private_decoder.query_round.weight.normal_(std=0.2)
            for layer in actor.private_decoder.layers:
                layer.k_norm.weight.normal_(1.0, 0.2)
                layer.k_norm.bias.normal_(std=0.2)
            actor.candidate_router.score_head[-1].weight.mul_(50.0)
            policies[ident] = actor
    return policies


def legacy_players(device):
    """``PrivateCrossDecoder`` actors with the legacy fusion scorer."""
    return snapshot_tests._decoder_players((0, 1, 2, 3), device, decoder_layers=3,
                                           query_slots=4, obs_mode="private_only",
                                           mask_probs={0: 1.0, 1: 0.0, 2: 0.35, 3: 0.8})


PLAYERS = {"router4": router_players, "legacy": legacy_players}


def collect(device, policies, *, cached, merge=True, encoder=True, steps=48, **kwargs):
    return snapshot_tests.run_collector(
        device, merge, kv_cache=True, steps=steps, policies=policies, paged_cache=True,
        page_span=True, batch_snapshot_encoder=encoder and merge,
        snapshot_decoder_kv_cache=cached, profile=True, **kwargs)


def check_pages(collector):
    """Every live snapshot entry's cached projections equal its own identity's
    ``project_kv`` of the memory stored in the same pages."""
    pool = collector.kv_pool
    checked = 0
    for identity, cache in collector.caches.items():
        if identity == rollout.LEARNER:
            continue
        decoder = cache.actor.private_decoder
        for entry in cache.entries.values():
            if not entry.length:
                continue
            rows = cache._rows(torch.as_tensor(cache._page_table([entry], entry.length),
                                               device=pool.device),
                               torch.tensor([entry.length], device=pool.device),
                               torch.arange(entry.length, device=pool.device)).view(-1)
            memory = pool.memory.index_select(0, rows)[None]
            for index, layer in enumerate(decoder.layers):
                with torch.no_grad():
                    k, v = layer.project_kv(memory)
                stored = pool.decoder_kv.index_select(0, rows)[:, index]
                torch.testing.assert_close(stored[:, 0], k[0].transpose(0, 1), atol=ATOL, rtol=0)
                torch.testing.assert_close(stored[:, 1], v[0].transpose(0, 1), atol=ATOL, rtol=0)
            checked += 1
    return checked


@pytest.mark.parametrize("players", list(PLAYERS))
@pytest.mark.parametrize("encoder", [False, True])
def test_cached_snapshot_decoder_matches_projection(device, players, encoder, monkeypatch):
    policies = PLAYERS[players](device)
    compared = []
    original = snapshot_batch.merged_log_probs

    def both(*args, decoder_kv=None, **kwargs):
        result = original(*args, decoder_kv=decoder_kv, **kwargs)
        if decoder_kv is not None:
            # The same memory, decoder K/V projected afresh: the uncached path.
            projected = original(*args, decoder_kv=None, **kwargs)
            got = result[0] if isinstance(result, tuple) else result
            want = projected[0] if isinstance(projected, tuple) else projected
            torch.testing.assert_close(got, want, atol=ATOL, rtol=0)
            compared.append(len(got))
        return result

    monkeypatch.setattr(snapshot_batch, "merged_log_probs", both)
    fast, _ = collect(device, policies, cached=True, encoder=encoder)
    monkeypatch.setattr(snapshot_batch, "merged_log_probs", original)
    assert compared and sum(compared) > 100
    assert fast.kv_pool.decoder_layers == 3 and fast.kv_pool.decoder_kv is not None
    assert fast.learner_pool.decoder_layers == 0          # the learner flag is separate
    assert check_pages(fast) > 0
    plain, _ = collect(device, policies, cached=False, encoder=encoder)
    assert plain.kv_pool.decoder_layers == 0 and plain.kv_pool.decoder_kv is None
    # Tier 2 allows different snapshot choices; on these seeds the float noise
    # flips none, so the rollouts (learner rows, sampler state) are identical
    # (bitwise on CPU; 1-ULP CUDA paged-KV tolerance, as in test_history_paged_cache).
    snapshot_tests.assert_same_collection(
        plain, fast, float_atol=2e-6 if device == "cuda" else 0.0)


@pytest.mark.parametrize("players", list(PLAYERS))
def test_per_identity_snapshot_path_reads_cached_kv(device, players, monkeypatch):
    """Without merged snapshot inference each identity's actor gets the cached
    K/V through ``StreamBatch.decoder_kv``, as the learner does."""
    policies = PLAYERS[players](device)
    seen = []
    decoder_type = type(policies[1].private_decoder)
    forward = decoder_type.forward

    def spy(self, *args, cached_kv=None, **kwargs):
        if self is not policies[0].private_decoder:
            seen.append(cached_kv is not None)
        return forward(self, *args, cached_kv=cached_kv, **kwargs)

    monkeypatch.setattr(decoder_type, "forward", spy)
    fast, _ = collect(device, policies, cached=True, merge=False)
    assert seen and all(seen)
    seen.clear()
    plain, _ = collect(device, policies, cached=False, merge=False)
    assert seen and not any(seen)
    monkeypatch.setattr(decoder_type, "forward", forward)
    snapshot_tests.assert_same_collection(
        plain, fast, float_atol=2e-6 if device == "cuda" else 0.0)
    assert check_pages(fast) > 0


def test_pruning_reuses_pages_and_releases_memory(device):
    policies = router_players(device)
    # Matches end and restart within the run, so pages are released and reused.
    collector, _ = collect(device, policies, cached=True, steps=180)
    pool = collector.kv_pool
    assert pool.decoder_kv.shape == (pool.pages * pool.page_tokens, 3, 2, 4, 8)
    assert pool.page_bytes == pool.page_tokens * (2 * (1 + 3) + 1) * 32 * 4 + 2 * pool.page_tokens
    assert check_pages(collector) > 0       # reused pages were rewritten, never stale
    used = pool.used_pages
    assert used > 0
    # Drop one identity: its pages return to the pool.
    collector.assignments = {k: np.where(v == 1, 0, v) for k, v in collector.assignments.items()}
    collector._prune_caches()
    assert 1 not in collector.caches and pool.used_pages < used
    assert check_pages(collector) > 0
    collector.assignments = {}
    collector._prune_caches()
    assert pool.used_pages == 0 and not any(i != 0 for i in collector.caches)
    # The snapshot pool keeps its storage (high-water mark) for the next matches;
    # reset (as the learner pool gets before learning) returns all of it.
    pool.reset()
    assert pool.decoder_kv is None and pool.reserved_bytes == 0
    pool.allocate(2)
    assert pool.decoder_kv is not None and pool.decoder_kv.shape[1] == 3


def test_weight_change_invalidates_cached_projections(device):
    """A snapshot actor whose decoder weights change has its entries rebuilt."""
    policies = router_players(device)
    collector, _ = collect(device, policies, cached=True, steps=24)
    cache = collector.caches[1]
    assert cache.entries
    with torch.no_grad():
        policies[1].private_decoder.layers[0].kv_proj.weight.mul_(1.5)
    rebuilds = cache.rebuilds
    collector.collect(8)
    assert collector.caches[1].rebuilds > rebuilds
    assert check_pages(collector) > 0


def test_paged_decoder_kv_view_and_validation(device):
    pool = KVPagePool(1, 4, 32, device, track_pos=True, decoder_layers=2, page_tokens=4, pages=4)
    with torch.no_grad():
        pool.decoder_kv.copy_(torch.randn_like(pool.decoder_kv))
    rows = torch.tensor([4, 5, 0, 6, 7, 0], device=device)
    view = PagedDecoderKV(pool, rows, 2, 3)
    assert len(view) == 2
    k, v = view[1]
    assert k.shape == v.shape == (2, 3, 4, 8)
    assert torch.equal(k[0, 1], pool.decoder_kv[5, 1, 0])
    assert torch.equal(v[1, 2], pool.decoder_kv[0, 1, 1])
    with pytest.raises(IndexError):
        view[2]
    with pytest.raises(ValueError):
        PagedDecoderKV(pool, rows, 2, 2)
    with pytest.raises(ValueError):
        PagedDecoderKV(KVPagePool(1, 4, 32, device, track_pos=True), rows, 2, 3)


def test_config_cli_resume_and_validation(tmp_path):
    assert HistoryPPOConfig().rollout_snapshot_decoder_kv_cache is False
    assert "rollout_snapshot_decoder_kv_cache" in RESUME_OVERRIDES
    parsed = config_from_args(build_parser().parse_args(
        ["--output", "x", "--private-decoder-layers", "2", "--rollout-kv-cache",
         "--rollout-paged-cache", "--rollout-snapshot-decoder-kv-cache"]))
    assert parsed.rollout_snapshot_decoder_kv_cache is True
    with pytest.raises(ValueError, match="decoder K/V cache"):
        HistoryPPOConfig(rollout_snapshot_decoder_kv_cache=True, private_decoder_layers=2,
                         rollout_kv_cache=True)
    with pytest.raises(ValueError, match="decoder K/V cache"):
        HistoryPPOConfig(rollout_snapshot_decoder_kv_cache=True, rollout_kv_cache=True,
                         rollout_paged_cache=True)
    base = dict(width=32, heads=4, layers=1, private_decoder_layers=3, private_query_slots=2,
                candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
                candidate_router_slots=4, rollout_kv_cache=True, rollout_paged_cache=True,
                rollout_decoder_kv_cache=True, batch_snapshot_policies=True,
                batch_snapshot_encoder=True, num_envs=4, steps_per_update=96, epochs=1,
                minibatch_matches=2, snapshot_updates=1, snapshot_probability=1.0, seed=17,
                torch_threads=1)
    trainer = HistoryTrainer(HistoryPPOConfig(**base), tmp_path / "origin")
    trainer._snapshot_population()
    trainer.update()
    assert trainer.collector.kv_pool.decoder_layers == 0         # snapshot seats played
    ckpt = trainer.save()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    # A checkpoint written before the option existed resumes with it off.
    del payload["config"]["rollout_snapshot_decoder_kv_cache"]
    torch.save(payload, ckpt)
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "resumed", resume=ckpt,
                             resume_overrides=parse_resume_overrides(
                                 ["rollout_snapshot_decoder_kv_cache=true"]))
    assert resumed.config_changes[-1]["changes"]["rollout_snapshot_decoder_kv_cache"] == [False, True]
    import json
    manifest = json.loads((tmp_path / "resumed" / "manifest.json").read_text())
    assert manifest["inference"]["rollout_snapshot_decoder_kv_cache"] is True
    line = resumed.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0
    assert line["population"]["snapshot_decisions"] > 0
    assert resumed.collector.kv_pool.decoder_layers == 3
    assert resumed.collector.learner_pool.decoder_layers == 3
