"""Replay the existing four compiled DanLM fixture rounds from both CPU paths."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from eval.danlm import pure
from tests.test_danlm_pure import ROUNDS, dense, replay


def inspect(player, ref):
    model = player.model
    uses = []
    original = model.network.forward

    def record(tokens, hand, legal, **kwargs):
        result = original(tokens, hand, legal, **kwargs)
        past = kwargs.get("past")
        uses.append((len(tokens), past[0][0].shape[1] if past else 0, result.numpy()))
        return result

    with patch.object(model.network, "forward", record):
        for mine, expected in replay(ref, player):
            assert 0 < len(uses) <= 2 and len(uses[0][2]) == len(mine.q)
            n, k, raw = uses[0]
            repeated = len(uses) == 2
            if repeated:
                assert uses[1][:2] == (n, 0) and k
            uses.clear()
            yield mine, expected, n, k, raw, repeated


def summarize(model, ref):
    counts = Counter()
    raw_error = full_error = guard_error = mac_error = 0.0
    scores = hashlib.sha256()
    baseline = inspect(pure.DanLMPlayer(model), ref)
    cached = inspect(pure.DanLMPlayer(model, cache_play=True), ref)
    # Exhaust one generator before attaching the next forward hook.
    records = list(baseline)
    ours = list(cached)
    for (old, original, n, _, _, _), (new, source, length, old_len, raw, guarded) in zip(
        records, ours, strict=True
    ):
        assert n == length and original == source
        assert old.tokens == new.tokens == source["tokens"]
        assert np.array_equal(old.hand, new.hand) and np.array_equal(old.legal, new.legal)
        correct = {dense(row).tobytes(): q for row, q in zip(source["legal"], source["q"], strict=True)}
        ref_q = np.array([correct[row.tobytes()] for row in old.legal])
        scores.update(old.q.tobytes())
        best = (
            pure.break_ties(raw, new.legal, new.tokens[0] - pure.RANK)
            if new.phase == "play"
            else int(raw.argmax())
        )
        if old_len:
            x, y = np.partition(raw, -2)[-2:] if len(raw) > 1 else (0, 1)
            assert guarded == (y - x <= 2e-4 * (1 + abs(float(y))))
        assert np.array_equal(new.vector, dense(source["chosen"])) and new.choice == old.choice
        assert np.isfinite(raw).all()
        np.testing.assert_allclose(raw, old.q, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(new.q, ref_q, rtol=1e-4, atol=1e-4)
        raw_error = max(raw_error, float(abs(raw - old.q).max()))
        guard_error = max(guard_error, float(abs(new.q - old.q).max()))
        mac_error = max(mac_error, float(abs(new.q - ref_q).max()))
        full_error = max(full_error, float(abs(old.q - ref_q).max()))
        counts.update(
            decisions=1,
            cached=int(old_len > 0),
            tokens=n,
            reused=old_len,
            scores=len(raw),
            raw_unequal=int((raw != old.q).sum()),
            replayed=int(guarded),
            replay_tokens=n if guarded else 0,
            raw_changes=int(best != old.choice),
        )
    return dict(
        kind=ref["tribute"],
        counts=dict(counts),
        max_raw=raw_error,
        max_guarded=guard_error,
        max_mac=mac_error,
        max_full_mac=full_error,
        baseline_scores=scores.hexdigest(),
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = pure.PureDanLM(sys.argv[1])
    results, timing = [], []
    print(pure.__file__, torch.__version__, np.__version__, flush=True)
    for ref in ROUNDS:
        item = summarize(model, ref)
        print(json.dumps(item), flush=True)
        results.append(item)
    for order in ((False, True), (True, False)):
        for cache in order:
            player = pure.DanLMPlayer(model, cache_play=cache)
            start = time.process_time()
            for ref in ROUNDS:
                for decision, source in replay(ref, player):
                    assert np.array_equal(decision.vector, dense(source["chosen"]))
            seconds = time.process_time() - start
            print(cache, seconds, flush=True)
            timing.append(dict(cached=cache, cpu=seconds))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(dict(rows=results, timing=timing), f, indent=2)


if __name__ == "__main__":
    main()
