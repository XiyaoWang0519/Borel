"""New matched self-play for 174/035. Run from repo root with --root PATH_TO_DOT_WORK.

All arms share each identical search root, worlds and scores. At a divergence
the differing policies play on to round end. An unsearched leg is kept to
compare the four selectors on exactly the same set of encountered positions.
"""
import argparse
import copy
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import gd
import numpy as np
import torch
from eval.duplicate import deal_set_sha256, generate_deals, play_duplicate
from eval.history_policy import HistoryPolicy, apply_and_observe, resolve_forced_passes
from eval.search import SearchConfig, SearchPolicy
from infra.model_identity import model_digest
from train.actor.checkpoint import load_history_checkpoint
from train.checkpoint_average import average_state_dicts

SEED = 20261020
DIGEST = "0ca9f30ba4717995991314ba3575c1128a10a28c6a7f74a3da71c37bec52c8e9"
# Finish every world. Use larger rollout batches than the historical batch of 8.
CONFIG = SearchConfig(max_worlds=32, min_worlds=8, time_ms=120000,
                      rollout_kv_cache=True, rollout_batch_size=128)
ARMS = ("prior_05", "mean_05", "mean_0")


def average(root: Path):
    paths = [root / "lineage/main" / f"u{suffix}.pt"
             for suffix in ("82460-5404M", "83948-5502M", "85560-5607M")]
    paths.append(root / "velocity-milestones/u86800.pt")
    loaded = [load_history_checkpoint(p, "cpu") for p in paths]
    state = average_state_dicts([payload["model"] for _, _, payload in loaded])
    if model_digest(state) != DIGEST:
        raise ValueError("avg4 actor digest mismatch")
    actor = loaded[0][0]
    actor.load_state_dict(state)
    return actor.eval()


def choices(policy, engine, state, legal, rng):
    """Replay the candidate shuffle, then compare rules without resampling."""
    search = SearchPolicy(policy, CONFIG)
    before = copy.copy(rng)
    actual = search.select(engine, state, legal, rng)
    rec, = search.decisions
    assert rec["worlds"] == CONFIG.max_worlds
    base = rec["baseline"]
    rest = [i for i in range(len(legal)) if i != base]
    candidates = [base] + before.sample(rest, min(len(rest), CONFIG.max_actions - 1))
    means = rec["means"]
    assert len(candidates) == len(means)
    best = int(np.argmax(means))
    gap = means[best] - means[0]
    prior_floor = math.log((len(means) - 1) * CONFIG.prior_blueprint /
                           (1 - CONFIG.prior_blueprint)) * CONFIG.kl_temperature
    # At temperature 1 the prior floor is above 0.5 even for two candidates.
    prior_0 = candidates[best] if gap > prior_floor else base
    assert prior_floor > 0.5 and actual == prior_0
    return base, {"prior_05": actual, "mean_05": candidates[best] if gap >= .5 else base,
                  "mean_0": candidates[best]}


def play(actor, deal, seed: int) -> dict:
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.set_deal(state, deal)
    policy = HistoryPolicy(actor)
    policy.start_match()
    rngs = [random.Random(seed + seat * 0x9E3779B9) for seat in range(4)]
    plain = ("plain", -1)
    tracks = [plain] + [(arm, team) for arm in ARMS for team in range(2)]
    pending = [(state, policy, rngs, tracks)]
    scores = {}
    common = {key: 0 for key in ("roots", *ARMS)}
    counts = {arm: [0, 0] for arm in ARMS}
    while pending:
        current, player, rngs, tracks = pending.pop()
        while True:
            resolve_forced_passes(engine, current, [player])
            if current.phase == gd.Phase.RoundEnd:
                score = int(engine.end_round(current).seat_return[0])
                for track in tracks:
                    scores[track] = score
                break
            seat = int(current.to_move)
            legal = engine.legal_actions(current)
            unseen = 108 - len(current.hand(seat)) - sum(len(current.played(i)) for i in range(4))
            active = [arm for arm, team in tracks if team == seat % 2]
            if len(legal) > 1 and unseen <= CONFIG.unseen_threshold and (active or plain in tracks):
                base, picks = choices(player, engine, current, legal, rngs[seat])
                if plain in tracks:
                    common["roots"] += 1
                    for arm in ARMS:
                        common[arm] += int(picks[arm] != base)
                for arm in active:
                    counts[arm][0] += 1
                    counts[arm][1] += int(picks[arm] != base)
            else:
                base = 0 if len(legal) == 1 else player.select(engine, current, legal, rngs[seat])
                picks = dict.fromkeys(ARMS, base)
            groups = {}
            for arm, team in tracks:
                choice = picks[arm] if team == seat % 2 else base
                groups.setdefault(choice, []).append((arm, team))
            for choice, group in list(groups.items())[1:]:
                fork = gd.MatchState.deserialize(current.serialize())
                sibling = copy.copy(player)
                sibling.stream = copy.deepcopy(player.stream)
                apply_and_observe(engine, fork, legal[choice], [sibling])
                pending.append((fork, sibling, copy.deepcopy(rngs), group))
            choice, tracks = next(iter(groups.items()))
            apply_and_observe(engine, current, legal[choice], [player])
    assert len(scores) == 1 + 2 * len(ARMS)
    return dict(common=common, triggers_overrides=counts,
                plain_team0=scores[plain],
                team0_by_leg={arm: [scores[arm, t] for t in range(2)] for arm in ARMS})


def check_deal(actor, index: int) -> None:
    """Compare the shared tree with three independent standard duplicate runs."""
    path = Path(__file__).with_name("prior.jsonl")
    record = json.loads(path.read_text().splitlines()[index + 1])
    assert record["index"] == index
    deal = generate_deals(index + 1, SEED)[index]
    for arm in ARMS:
        cfg = replace(CONFIG, selection=arm.split("_")[0],
                      value_margin=0. if arm == "mean_0" else .5)
        search = SearchPolicy(HistoryPolicy(actor), cfg)
        result = play_duplicate(deal, search, HistoryPolicy(actor), SEED + index)
        assert [result.first.net_gain(0), result.swapped.net_gain(0)] == record["team0_by_leg"][arm]
        assert [search.triggered, search.overrides] == record["triggers_overrides"][arm]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=32)
    parser.add_argument("--check-deal", type=int, help="check one archived zero-based index")
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = average(args.root)
    if args.check_deal is not None:
        with torch.inference_mode():
            check_deal(actor, args.check_deal)
        return
    deals = generate_deals(args.deals, SEED)
    print(json.dumps(dict(seed=SEED, config=asdict(CONFIG), model_digest=DIGEST,
                          deals_sha256=deal_set_sha256(deals))), flush=True)
    with torch.inference_mode():
        for i, deal in enumerate(deals):
            print(json.dumps(dict(index=i, **play(actor, deal, SEED + i))), flush=True)


if __name__ == "__main__":
    main()
