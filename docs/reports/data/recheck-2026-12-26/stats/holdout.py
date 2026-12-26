"""Replicate the three fixed Theorem u55428 vs u36456 cuts on 64 fresh deals.

Use the trusted historical kit's game runner, both slim weights and DanLM v1.
Only emit per-deal scores and counts. No hands, trajectories or file paths.
"""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sys

NEW, OLD = "u55428", "u36456"
SEED = 2026122608
CUTS = ("opponent_1_to_5", "smaller_cover", "shorter_lead")


def cuts(d: dict, level: int) -> tuple[bool, bool, bool]:
    """Historical comparison excludes suit-only changes and retains wild use."""
    def face(a):
        ranks = sorted(c // 4 if c < 52 else c - 39 for c in a[3])
        return a[:3], ranks, a[3].count(4 * level + 1), a[4]

    a, b = d["act"][NEW], d["act"][OLD]
    if face(a) == face(b):
        return False, False, False
    top = d["top"]
    special = ("Pass", "Bomb", "JokerBomb", "StraightFlush")
    return (
        any(1 <= d["left"][i] <= 5 for i in (1, 3)),
        top is not None and top[0] in (1, 3) and a[0] not in special
        and b[0] not in special and a[1] < b[1],
        top is None and a[0] != b[0] and len(a[3]) < len(b[3]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    kit = parser.parse_args().root / "theorem-progress-2026-12-16"
    sys.path.insert(0, str(kit))
    import lib
    from eval.duplicate import deal_set_sha256

    lib.torch.set_num_threads(1)
    paths = {m: str(kit / "models" / f"u0{m[1:]}.slim.pt") for m in (NEW, OLD)}
    models = lib.load_models(paths, "cpu")
    # The repacked files have new file hashes. Match the archived policy identities.
    assert models[OLD].checkpoint_id == "7c865b6550f4abeaae7d4efc24a9d59c74e33409d99508ca1c838b6fbccd0358"
    assert models[NEW].checkpoint_id == "e500f2309399a5b9a2a44382236c0c624248190745aa72f5c4a8438880d8e8dd"
    opponent = lib.PureDanLM(None)
    deals = lib.generate_deals(64, SEED, 0.5)
    rows = lib.np.zeros((len(deals), 2 * len(CUTS)), dtype=int)
    queue = deque(lib.Game(opponent, deal, side, "base", NEW, meta=(i, None))
                  for i, deal in enumerate(deals) for side in (0, 1))
    active = []
    finished = 0
    while queue or active:
        while queue and len(active) < 64:
            active.append(queue.popleft())
        pending = []
        for g in active:
            if g.advance():
                pending.append(g)
                continue
            finished += 1
            if finished % 64 == 0:
                print(f"Finished {finished} rounds, {len(queue)} queued", file=sys.stderr)
            i, mask = g.meta
            if mask is not None:
                rows[i, len(CUTS):] += mask * g.result["reward"]
        active = pending
        if not active:
            continue
        feats = [g.features() for g in active]
        picks = lib.forward(models[OLD], active, feats)[0]
        ix = [j for j, g in enumerate(active) if g.actor == NEW]
        if ix:
            choices, _ = lib.forward(models[NEW], [active[j] for j in ix], [feats[j] for j in ix])
            for j, c in zip(ix, choices):
                g = active[j]
                if c == picks[j]:
                    continue
                d = g.describe()
                d["act"] = {NEW: lib.act_rec(g.pending[c]), OLD: lib.act_rec(g.pending[picks[j]])}
                mask = lib.np.array(cuts(d, g.deal.level), dtype=int)
                if mask.any():
                    i = g.meta[0]
                    rows[i, :len(CUTS)] += mask
                    for sign, action in ((1, c), (-1, picks[j])):
                        prefix = g.steps + [g.pending[action]]
                        queue.append(lib.Game(opponent, g.deal, g.leg, "branch", OLD,
                                              script=prefix, meta=(i, sign * mask)))
                picks[j] = c
        for g, c in zip(active, picks):
            action = g.pending[c]
            g.pending = None
            g.apply(action)
    digests = {m: sha256(Path(p).read_bytes()).hexdigest()
               for m, p in {**paths, "danlm": opponent.path, "runner": lib.__file__}.items()}
    print(json.dumps(dict(seed=SEED, deals_sha256=deal_set_sha256(deals), sha256=digests,
                          counts_then_level_sums=CUTS, rows=rows.tolist())))


if __name__ == "__main__":
    main()
