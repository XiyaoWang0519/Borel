"""Recount u16740. The trace saved physical cards but no declared ranks.

Run from the repo root with --work pointing at the local archives. Only
legs in which DanLM played pure wild singles/pairs need model inference.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from replay import DATA, SEED, bootstrap_interval, checked_rows, deal_set_sha256, models, play, read, rounds


def historical_counts() -> dict:
    """Earlier mirrors could lose a reading. Only aggregates survive here."""
    results = {}
    for name in ("duplicate", "v1t-calibration"):
        report = json.loads((DATA / f"stage-c-danlm-2026-09-23/stage-c-danlm-{name}.json").read_text())
        failed = report["deals"] - report["scored_deals"]
        samples = report["divergences"]["samples"]["their_choice_missing"]
        assert len(samples) == failed == report["excluded_deals_mirror_failed"]
        assert len({s.split("/")[0] for s in samples}) == failed
        # A hard range, not a confidence interval. Give every missing deal
        # the worst or best possible score, leaving the recorded scores fixed.
        total = report["levels_per_round"] * report["scored_deals"]
        results[name] = dict(excluded_deals=failed, deals=report["deals"],
                             pair_replies_missing=sum("type='Pair'" in s for s in samples),
                             all_deal_mean_bounds=[(total + failed * x) / report["deals"] for x in (-3, 3)])
    return results


def recount(work: Path) -> dict:
    src = work / "habit-reading-2026-12-03/u16740.jsonl"
    digest = sha256(src.read_bytes()).hexdigest()
    assert digest == read("sketch-straight-leads-u16740-2026-12-03/replays.json.gz")["manifest"]["record_sha256"]
    ref = read("sketch-u16740-2026-12-03/danlm-u16740-4000.json.gz")
    folder = DATA / "danlm-on-linux-2026-12-03"
    linux = json.loads((folder / "linux-github-4000-summary.json").read_text())
    verify = json.loads((folder / "verify-600.json").read_text())
    assert verify["choices_equal"] == verify["decisions"] and not verify["lockstep_divergences"]
    deals = rounds.generate_deals(4000, SEED)
    assert deal_set_sha256(deals) == ref["deal_set_sha256"] == linux["deal_set_sha256"]
    assert ref["checkpoint_id"] == linux["checkpoint_id"]
    policy, dan = models(work, 16740, linux)
    rows = checked_rows(ref)
    scores = [r["score"] for r in rows]
    interval = bootstrap_interval(scores, SEED)
    assert sum(scores) / len(scores) == linux["levels_per_round"]
    assert list(interval) == linux["levels_per_round_ci95"]
    physical, inferred, confirmed = Counter(), Counter(), []
    selected = 0
    by_leg = []
    with src.open() as stream:
        for line, raw in enumerate(stream):
            game = json.loads(raw)
            i, j = divmod(line, 2)
            assert game["status"] == "ok" and game["deal"] == i and game["seating"] == "ab"[j]
            leg = rows[i]["legs"][j]
            pair = (leg["reward"], leg["decisions"])
            assert pair == (game["rewards"][j], len(game["steps"]) + len(game["tribute"]))
            assert game["level"] == deals[i].level
            wild = 4 * game["level"] + 1
            left = [len(h) for h in game["hands"]]
            candidates = {}
            by_leg.append(0)
            for k, step in enumerate(game["steps"]):
                kind, cards = step["a"]
                left[step["s"]] -= len(cards)
                if step["w"] != "d" or cards not in ([wild], [wild, wild]):
                    continue
                key = kind + ("_remaining" if left[step["s"]] else "_out")
                physical[key] += 1
                candidates[k] = key
                for reply in game["steps"][k + 1:]:
                    if reply["lead"]:
                        break
                    typ, faces = reply["a"]
                    if typ == "Pass":
                        continue
                    # A natural reply below level proves the wild was declared low.
                    if typ == kind and all(c < 52 and c // 4 != game["level"] for c in faces):
                        confirmed.append([line + 1, k + 1])
                    break
            if not candidates:
                continue
            selected += 1
            result, trace, _, declared = play(deals[i], i, j, policy, dan, True, True)
            assert result == pair
            for (seat, kind, cards, _), step in zip(trace, game["tribute"] + game["steps"], strict=True):
                assert seat == step["s"] and kind == step["a"][0] and list(cards) == sorted(step["a"][1])
            for k, key in candidates.items():
                power = trace[len(game["tribute"]) + k][-1]
                if power < 12:
                    inferred[key] += 1
                    by_leg[-1] += 1
                else:
                    assert [line + 1, k + 1] not in confirmed
            assert by_leg[-1] == declared
    assert len(by_leg) == 2000
    counts = [x + y for x, y in zip(by_leg[::2], by_leg[1::2], strict=True)]
    return dict(september=historical_counts(),
                separate_600_round_verification_low=verify["counts"]["declared_wild_choice"],
                trace_sha256=digest, checkpoint_id=policy.checkpoint_id,
                danlm_sha256=linux["danlm_weights_sha256"], archived_full_set_deals=len(rows),
                archived_full_set_mean=sum(scores) / len(scores), archived_full_set_ci95=interval,
                archived_full_set_round_wins=sum(r["round_wins"] for r in rows),
                trace_legs_checked=len(by_leg), physical_plays=physical,
                proven_low_by_reply_one_based_line_step=confirmed,
                selected_legs_matching_all_seats_cards_types=selected,
                old_inputs_replay_low=inferred, total_low=sum(by_leg),
                low_per_1000_legs=sum(by_leg) * 1000 / len(by_leg),
                paired_bootstrap95_per_1000_legs=bootstrap_interval([500 * x for x in counts], SEED, 10000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(recount(parser.parse_args().work), indent=2))
