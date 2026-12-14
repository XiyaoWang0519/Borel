[中文](botzone-fallback-fix-2026-10-22.md) | **English**

# Botzone exception fallback fix (2026-10-22)

## Scope

The user authorized fixing the fallback and using the judge they provided to validate tribute, return tribute and play, and explicitly asked for no deployment. Only the local Botzone exception path and the protocol-compatibility handling it requires were changed. No weights were updated, no version was submitted, no ladder settings were changed, and no training was started.

This record follows on from the [same-day legality audit](botzone-legality-audit-2026-10-22.en.md): the fallback risk found there is now fixed locally, while the online bot still runs the original version. The historical observations and limitations of the original audit are unchanged.

## Implementation

- `_fallback` in `eval/botzone/bot.py` does not depend on a mirror rebuild, inference or search. For tribute it picks the largest non-wild card from the original deal. For return tribute it follows the cap of the judge the user provided (natural rank no higher than 9, no higher than 8 when the level is 9, and level cards excluded). The judge implementation differs from the Wiki's "10 may be returned" wording, and the judge the user provided is authoritative here. For tribute refusal it returns an empty array in both phases.
- During the tribute and return-tribute phases the collected cards are not added to the hand early. Once play begins, the public tribute/return dictionary is used to complete the entity-ID exchange, and then the player's own already-played cards are deducted. Double tribute with equal ranks follows the judge's clockwise rule.
- `RoundLog.leading` decides whether the player is leading from the history window in the current request, matching the user judge's reverse scan. When following, the fallback passes; when leading, it plays one real single card from the hand. This avoids treating old cards in the cumulative history as what must currently be followed.
- Level-card parsing gains a `"0"` → 10 compatibility case. The full judge tests found that its level-10 request triggers a parser exception before reaching Bot.respond, so this fix is also required for the full flow.

All inputs are the player's own deal and public requests; no dependency on opponents' private cards or a hidden world was introduced. Corrupted or self-contradictory logs, and states in which the judge itself has no legal action, are outside the scope of the legal-response guarantee.

## Verification

`tests/fixtures/botzone_guandan_judge.py` is a byte-for-byte copy of the file the user provided, with SHA-256 `49a7346ddc0a06ebd8922e582d535fbc6fb5418ddea16b023a5f3384fc9b6fd9`; the fixture fingerprint is pinned by a test. Neither the judge nor the independent rules oracle was modified.

`tests/test_botzone_fallback.py` forces `_respond` to raise an exception, then drives the fallback through the real `answer()` / request-response protocol:

- 91 full original-judge matches: all 13 level cards × no tribute, single tribute, double tribute, double tribute with equal rank in different suits, single tribute with refusal, double tribute with refusal by split big jokers, and double tribute with refusal by one player holding both big jokers. Fault injection was applied at all four seats; every match ended normally with no wrong-play penalty.
- 1,300 random 27-card hands, with tribute and return tribute each verified independently per hand, 2,600 checks in total, all accepted by the original judge's `isValidTribute` / `isValidReturn`.
- Targeted coverage of the old counterexample of tribute with a mismatched wild card, tribute refusal, return tribute using the original hand, leading via the partner's wind (借风), normal and positional history following, and entity cards collected under double tribute (equal/unequal ranks, all four seats).

In addition, each GuanZero response in the 60 saved old online matches was replaced in turn by the fault-fallback output and checked decision by decision against the original judge: 60 deal responses and 1,281 plays, 0 errors. Each counterfactual keeps the earlier real actions, and the replacement actions do not form a single trajectory; full-trajectory verification is provided by the 91 matches above. These logs contain no tribute; tribute and return-tribute verification comes from the independent full matches and random hands.

Command run:

```sh
PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python -m pytest -q \
  tests/test_botzone_fallback.py tests/test_botzone.py tests/test_botzone_engine.py
```

Local evidence: `.work/botzone/audit-20261022/fallback-pytest.txt`, `fallback_replay.py`, `fallback-replay.json`. This is a compatibility and legality check, not a performance or playing-strength experiment, and it does not claim to cover every possible state.

In the end the three test files above total **153 passed in 47.26s**, including the 20 existing Botzone
regression tests; both modified modules pass Python 3.6 syntax parsing, and `git diff --check` passes.

## Deployment status

Only the local source and tests were updated. No new online version was produced, nothing was uploaded or deployed; the old v7 still does not contain this fix. The historical submission package is left as it was, and any later deployment must be repackaged from the fixed source.
