[中文](behaviour-probe-2026-09-25.md) | **English**

# Offline behaviour probe: pipeline check and small-scale diagnosis (2026-09-25)

Status: done. Local CPU, no GPU, no RL updates, no strength claims. Within the boundary of
`docs/DESIGN.md` v0.6 and `docs/archive/STAGE_C_TODO.md`, this is an offline diagnostic tool,
not the entry point of a new training route and not a gate of any kind; the weights it trains
never enter any policy.

## What was done

- Log schema 3 (`train/logs.py`, `eval/collect_belief.py --candidates`):
  each decision records the canonical candidate set, each candidate's abstract id
  (`Action.abstract_id`, 393 of them) and the chosen one; each public token records its abstract id,
  a forced-pass flag and the phase. The old format and old loader are unchanged; the 77 related old tests pass.
- `train/behaviour_probe.py`: a public-event-stream Transformer with a private query (the DESIGN 7.2
  form), one sequence per whole match, with a deal-number embedding; a flat MLP control; three policy heads (candidate scoring,
  fixed vocabulary, structured vocabulary); a switchable auxiliary public-information head that predicts what the current decision will play
  (NTP); a `--window k` control that lets each decision see only the latest k tokens. All metrics are
  split by policy rows / bot rows and by lead / follow. 15 tests: causal mask, private information does not enter the public stream,
  the window sees exactly k tokens, the forced-pass flag cannot affect the model, vocabulary mask, batch and single-match agreement.
- Local data: 3,000 M1 self-play deals; 3,000 deals and 590 matches of M1 against style bots (`--styled --style-region mixed`),
  used for the table below.

## A finding about the information boundary

The engine's `PublicActionEvent.forced` is true only when passing is that seat's only legal action,
which means "he cannot beat this hand". This is engine-private legality information that an opponent cannot see in a real game.
The first version of the probe fed it in as a token; that has been fixed: it stays in the metadata only, the model input does not contain it,
and a test pins this down. The T2 event store must follow the same rule.

## Results (style-bot data, single seed, width 128, 4 layers, early stopping on the validation set)

Metrics are computed at the abstract-action level so the heads are comparable. "Policy rows" are M1's decisions, and "bot rows" are the style
bots' decisions. M1 is a deterministic argmax policy, so its choice is fully determined by the observation and the candidates; on the policy rows
flat is the ceiling and history cannot add anything. On the bot rows the style vector is not in the observation, which is the only cell
where history could help.

| Arm | Policy rows CE / accuracy | Bot rows CE / accuracy | Bot lead / follow accuracy | NTP accuracy policy / bot |
|---|---|---|---|---|
| flat + candidate scoring | 0.673 / 0.758 | 1.309 / 0.546 | 0.123 / 0.663 | none |
| flat + fixed vocabulary | 0.893 / 0.672 | 1.324 / 0.534 | 0.116 / 0.650 | none |
| flat + structured vocabulary | 0.913 / 0.670 | 1.320 / 0.536 | 0.110 / 0.654 | none |
| history + candidate scoring | 0.671 / 0.752 | 1.318 / 0.538 | 0.116 / 0.654 | none |
| history + candidate scoring + NTP | 0.822 / 0.763 | 1.436 / 0.532 | 0.121 / 0.646 | 0.312 / 0.332 |
| history (window 4) + candidate scoring + NTP | 0.623 / 0.772 | 1.317 / 0.544 | 0.126 / 0.660 | 0.330 / 0.336 |
| history + structured vocabulary + NTP | 0.952 / 0.685 | 1.388 / 0.536 | 0.105 / 0.655 | 0.310 / 0.334 |

Test set: 84 matches, 25,249 decisions (14,131 policy rows, 11,118 bot rows).

## How to read it

1. **The pipeline works.** The three heads, two towers, the window control and NTP can all be trained and evaluated, and the losses are finite;
   the masks and privacy are guaranteed by tests. This is the main deliverable of this report.
2. **The candidate-scoring head is clearly better than the two vocabulary heads** (policy-row CE 0.67 against 0.89 and above). The structured vocabulary
   did not recover the gap, so the difference is not only parameter sharing; it is more likely that a candidate's full card face (which exact cards,
   and what is left after playing) itself carries information the vocabulary lacks. This agrees with the v0.6 decision to
   "score all canonical concrete candidates in the first version".
3. **History shows no measurable gain at this scale.** On the bot rows history and flat are comparable
   (0.538 against 0.546); the control that sees only the latest 4 tokens is no worse than the whole-match
   history on either BC or NTP, and is even slightly better. This does not deny the value of history: 3,000 deals, a single seed, and a validation set
   that plateaus at 1,000 to 2,200 steps mean the model is far from fed; and the behaviour-cloning objective is not strength to begin with.
   Under v0.6, whether history is useful is decided by the strength curve of self-play RL, not by this probe.
4. As public-information prediction, NTP guesses about a third of next moves correctly, and almost never in lead positions
   (0.11 to 0.13 on bot leads). This shows that guessing what an opponent will play from public information is
   inherently hard when leading, and any auxiliary objective has a weak signal there.

## Artifacts

- Code: `train/behaviour_probe.py`, `tests/test_behaviour_probe.py`,
  `train/logs.py`, `eval/collect_belief.py`, `docs/PY_API.md` (schema 3).
- Data and reports (not in the repository): `.work/behaviour-probe/styled-m1-3000`,
  `.work/behaviour-probe/styled-arms-2026-09-25/*/report.json`.
- Environment: the main repository's `.venv` is missing, so this run used `.work/external/danlm-venv` (3.12).
  The full Python test suite gave 610 passed, 1 failed (that environment has no tensorboard).
