"""The learner's own page pool and its reset."""
import pytest
import torch

from train.history_paged_cache import KVPagePool
from test_history_snapshot_batch import assert_same_collection, run_collector


def devices():
    return ["cpu", "cuda"]


def skip_without(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA learner pool acceptance")


def test_pool_reset_returns_storage_and_restores_its_size_in_one_step():
    pool = KVPagePool(layers=2, heads=4, width=32, device="cpu", page_tokens=8, pages=2)
    first = pool.allocate(5)
    assert pool.grows == 2 and 0 not in first
    with pytest.raises(RuntimeError):
        pool.reset()                                    # pages still in use
    pool.release(first)
    pool.reset()
    assert pool.pages == 0 and pool.reserved_bytes == 0 and pool.used_pages == 0
    assert pool.memory.numel() == 0 and not pool.kv
    grows = pool.grows
    pages = pool.allocate(1)                            # restores the earlier peak at once
    assert pool.grows == grows + 1 and pool.pages >= 6 and 0 not in pages
    assert len(set(pages + pool.allocate(4))) == 5 and pool.grows == grows + 1
    assert not pool.memory[:8].any() and not any(kv[:8].any() for kv in pool.kv)
    pool.reset.__self__.release(pool.allocate(0))       # allocating nothing is a no-op
    assert pool.grows == grows + 1


@pytest.mark.parametrize("device", devices())
def test_collector_gives_the_learner_its_own_pool_and_returns_it(device):
    skip_without(device)

    def invalidate(chunk, policies, collector):
        used = collector.learner_pool.used_pages
        assert used > 0 and collector.learner_pool is not collector.kv_pool
        snapshots = collector.kv_pool.used_pages
        collector.invalidate_learner_cache()
        assert collector.learner_pool.reserved_bytes == 0
        assert collector.kv_pool.used_pages == snapshots > 0    # snapshot pages untouched

    plain = run_collector(device, False, kv_cache=True,
                          between=lambda c, p, col: col.invalidate_learner_cache())[0]
    paged = run_collector(device, True, kv_cache=True, paged_cache=True,
                          batch_snapshot_encoder=True, between=invalidate)[0]
    assert_same_collection(plain, paged)
    metrics = paged.cache_metrics()
    assert metrics["pool_pages"] == paged.kv_pool.pages     # the learner pool is empty now
