[中文](from-scratch-run-2026-11-27.md) | **English**

# A new training run from scratch: fix the unresponsive units, and include the changes that can only be verified by training (2026-11-27)

All times are Toronto time. Sections 1 to 6 are the plan and implementation record; section 7 is the launch record.

## In one sentence

In the last layer of the large model's scoring part, 96% of the units do not respond ([plateau-diagnostics](plateau-diagnostics-2026-11-27.en.md)), and the normalization that fixes this can only be added by training from scratch.
The user decided to train from scratch and to include in this one run the changes that "cannot be answered without training", rather than splitting them up to tell the credit apart.
There are six switches in total; the remaining configuration and random seeds are the same as the existing large model (`large-cc-fresh-2026-11-20`), and its checkpoints at the same amount of training serve as the control.

## 1. The user's decisions (November 27)

1. Fix it directly and train from scratch directly, without a short-run screening first.
2. Include all changes that need training to verify in this run.
3. The remaining configuration and random seeds are the same as the existing large model; the control is the existing large model's checkpoints at the same amount of training.
4. Stop only if the new model is clearly worse; an early tie is not a reason to stop.
5. Tribute information is public information and is also given back to the model.

## 2. The six switches included

| Switch | What it does | New parameters |
|---|---|---:|
| `--negative-slope 0.01` | All hidden units keep a 1% slope on the negative side, so a unit never shuts off completely | 0 |
| `--hidden-norm` | A LayerNorm after each linear layer in the scoring part's two layers and the critic's three layers | about 7,000 |
| `--candidate-afterstate` | Each candidate play is accompanied by "what cards remain in hand after playing it" | 31,104 |
| `--candidate-context` | Each candidate can also see the per-feature maximum of all candidate features in this decision | about 150,000 |
| `--critic-seat-identity` | The critic knows whether the other three seats are old checkpoints, and how old | 3,072 |
| `--private-obs-mode card_counter_tribute` | On top of the original masking, gives the model back this deal's tribute record and "who still holds the tribute card" | 0 |

The first two come from commit `eb9b499`; the background is in [plateau-diagnostics](plateau-diagnostics-2026-11-27.en.md). The last four are new in this run and are explained one by one below.
The play network has 6,763,750 parameters in total (originally 6,578,151), and the critic has 1,562,113 (originally 1,555,969).

### 2.1 Attach the remaining hand to each candidate (`candidate_afterstate`)

- **Reason.** When scoring, the model receives "the current position" and "the cards about to be played", and must work out in its head what is left after playing. The block that reads candidate plays has only 36,000 parameters.
  The October game reviews have concrete cases (leading three 2s with six cards in hand, missing `222+88`). In the three-way discussion this was the only item that all three models proposed independently.
- **Method.** Remaining hand = own hand − the cards the candidate plays, 243 0/1 features in total: whether one or two copies of each card remain (108), how many of each rank remain (13×8),
  how many remain in total (28), and how many wild cards remain (3). These are fed, together with the candidate's original 154 features, into the block that reads candidates.
- **Boundary.** It uses only the own hand and the candidate itself, both of which are already inputs to the play network; no opponent private information is added.
  In the test, flipping all other bits of the observation leaves the features unchanged.

### 2.2 Candidates can see each other (`candidate_context`)

- **Reason.** Currently each candidate is scored on its own and cannot see the other candidates. Comparing several ways of splitting a hand is inherently a comparison between candidates.
- **Method.** For all candidates of one decision, take the per-feature maximum of the output of "the block that reads candidates" and append it to each candidate before scoring.
  The input of the scoring part goes from width 640 to width 768. Only the maximum is taken, not the mean, because the result of a maximum on the GPU does not depend on summation order.

### 2.3 The critic knows who is in each seat (`critic_seat_identity`)

- **Reason.** In training, apart from one learner seat, each of the other three seats has a half chance of being an old checkpoint, so the partner is often an old checkpoint too.
  The critic does not know this and charges an old partner's mistakes to the learner.
- **Method.** For the next player, the partner and the previous player, two numbers each: whether it is an old checkpoint; how many updates the checkpoint is behind at sampling time (log, then scaled). Only into the critic.
- **Boundary.** The critic can already see the other three players' hands and is used only in training. The play network does not receive this information. In evaluation all four seats are the same model, treated as all zeros.

### 2.4 Give the tribute information back to the model (`card_counter_tribute`)

- **Reason.** Tribute and return tribute are public. The original `card_counter` masking also masked "who gave whom which card this deal" and "who still holds which tribute card".
  In the existing 20,000 deals, the stronger the old mainline, the better it plays the cards it received as tribute, while the large model is the opposite ([gap check](gap-diagnostics-2026-11-27.en.md) section 2); this can only count as a hint.
- **Method.** The new masking mode keeps, beyond `card_counter`, observation bits 1439 to 1848.
  What each player has played, and each player's last hand that is still masked, must be read from the history.

## 3. Configuration

Identical item by item to the launch parameters of `large-cc-fresh-2026-11-20` (seed `2026112001`, behavior probe seed `20261120`, 8 processes, 128 tables per process,
36,000 updates, about 2.36 billion decisions), with only the following differences:

```
--private-obs-mode card_counter_tribute      (was card_counter)
--negative-slope 0.01 --hidden-norm
--candidate-afterstate --candidate-context --critic-seat-identity
```

`--action-width` is still 128. Run name `large-fix-fresh-2026-11-27`.

The same random seed does not mean the same initial weights: the new inputs change the shapes of several layers, and the initial values of these layers and of the layers created after them all differ.

## 4. How to judge

The control is the existing large model's results on the same 20,000 deals (seed `2026111001`):

| Existing large-model checkpoint | Training amount | Level difference per deal against DanLM | Win rate |
|---|---:|---:|---:|
| u19840 | 1.30 billion | −1.009 | 30.0% |
| u26459 | 1.73 billion | −0.766 | 34.7% |
| u35588 | 2.33 billion | −0.476 | 39.3% |

- The new model is evaluated on checkpoints at the same update counts and on the same deals. **Stop only if it is clearly worse** (the whole interval of the difference is below zero, and the magnitude is of practical significance).
  An early tie or slightly lower is not a reason to stop: unresponsive units accumulate slowly, and their cost may only appear late.
- Each evaluation also counts the "never responds" units in the last scoring layer, to confirm that the fix is working.
- The used 20,000 deals are used only for comparison and not for picking checkpoints; the final conclusion must be verified again on a fresh set of deals.

**What cannot be told apart.** With all six switches on, whether the new model is better or worse cannot be attributed to any one of them. This is the user's informed choice.
`--negative-slope` can be changed back when resuming; the other five cannot.

## 5. Where the other ideas in the discussion went

**No need to train from scratch; test later by forking from a checkpoint:**

- Have some of the old-checkpoint opponents take the highest-scoring move. On November 27 it was measured that opponents who play by probability are weaker by 0.33 to 0.37 levels. It changes the game itself and can be turned on when resuming.
- Lower the entropy and learning rate late in training, turn off the "guess the next hand" head, average adjacent checkpoints.

**Not included this time:**

| Idea | Reason |
|---|---|
| Random level card in the first training deal too | The check did not show evaluation suffering from this |
| Put who holds the big joker during tribute refusal into the input | Upper bound about 0.006 levels, and the engine's input format would have to change |
| Open up wild-card usage | Candidates double, estimated gain under 0.02 levels |
| A single wild card can be reported as a low rank (align with the DanLM engine) | Affects less than 0.01 levels, needs a rule switch and tests |
| Extra endgame practice, exact endgame solving | The relay evaluation shows it is not a problem of one stage |
| Change hand encoding to 15 slots; choose the hand type first, then the split | Large change, cheap pre-checks not yet done |
| First finisher settles first, reward adds "won or not" | Downgraded in the mutual review: win/loss magnitudes are symmetric, may hurt the double-down finish |
| A head predicting "who leads the next round" | A similar response-prediction head already exists |
| (Added that evening) | On a second look, "similar" does not hold: the response-prediction head only predicts how the immediately following opponent will respond, and does not look at the partner or at who holds the lead after this round is played out. This head has been written and passes its tests (`lead` in `--aux-heads`) and can be added when resuming; **it is not turned on in this run**, and whether to add it is the user's decision. See [TRAINING.md](../TRAINING.md) |
| Let the model see the opponents' cards first, then wean it off | Needs an exception, no one supports it |
| Old mainline as teacher of the large model, widen the old mainline in place | Withdrawn by the proposer: the structures do not connect, and it would also pass on "does not read history" |

## 6. Code and tests

- New file `train/history_candidates.py` (the definitions of the three features); changed `train/history_model.py`, `train/history_snapshot_batch.py`,
  `train/history_ppo.py`, `train/history_rollout.py`, `train/history_decoder.py`, `train/history_config.py`,
  and several evaluation entry points (passing the observation to the scoring function). The four new options are off by default, and when off the model is the same as before.
- Botzone's NumPy player explicitly rejects these options; the online deployment must be implemented separately.
- New test `tests/test_history_candidate_features.py` (23 items, 21 pass on the Mac and 2 GPU cases are skipped), including:
  the remaining-hand features equal the result of counting cards directly; they depend only on the own hand and the candidate; merged old-checkpoint inference agrees with one-by-one inference;
  cached batch evaluation agrees with step-by-step evaluation; the probabilities stored at sampling agree with those recomputed at learning; the critic's seat information equals, row by row, the sampler's seat assignment.
- `tests/test_history_negative_slope.py` and `tests/test_history_snapshot_batch.py` pass again (69 pass, 50 GPU cases skipped).
- Local smoke test: the same parameters as on the server (minus the Triton item that can only run on a GPU), 2 processes, 4 tables per process, 4 updates, a checkpoint, and 2 resumed updates,
  all ended normally with finite values. Recorded in `.work/from-scratch-2026-11-27/smoke/`.

**Checks that must pass on the server GPUs before launch** (cannot be tested on the Mac):

```
tests/test_history_negative_slope.py -k cuda
tests/test_history_candidate_features.py -k cuda
tests/test_history_paged_cache.py tests/test_history_snapshot_batch.py
    -k "(match_the_plain_rollout or refreshes_when_snapshots_change or card_counter) and cuda"
```

## 7. Launch record

**Submitted at 08:36 on November 27 and started running immediately, with no queueing.**

- **Job:** `23254` (`gz-large-fix`), 2 L40S, 32 cores, 160 GB. Run directory `runs/large-fix-fresh-2026-11-27`,
  the suite directory on the server `large-fix-2026-11-27/`, local copy `.work/velocity-large-fix-2026-11-27/`.
- **Source:** `git archive` of commit `72f5c60` plus a `source-identity.json`; `source_sha256` is `c6cd0270…`, the same as on the Mac;
  the source package SHA-256 is `bff2ba80…`, checked after upload. Unpacking on the server, verifying file by file and compiling the engine took 52 seconds.
- **Script:** adapted from the existing large model's `train-auto.sbatch`: changed the run name and source package; added the GPU cases of two test files to the GPU check;
  added the switches listed in section 3 to the launch parameters. The script as submitted is saved as `submitted-23254.sbatch`.
- **GPU check (before training, on the two allocated L40S):** the original 10 items pass;
  `tests/test_history_negative_slope.py -k cuda` and `tests/test_history_candidate_features.py -k cuda` together 4 items pass.
  The health check of both cards passes and MPS started normally. Training started from random initialization at 08:39.
- **First 31 updates (about 8 minutes):** all values finite. Entropy fell from 1.56 to 1.07, the critic's explained variance rose to 0.5 to 0.6, KL about 0.006 to 0.011.
  The critic's seat-information lookup failures are 0, GPU memory allocation retries 0, and per-process GPU memory about 1.6 GiB.
  Median per update is 2.5 seconds for sampling and 5.4 seconds for learning. These are numbers while the history is still short; the stable speed has to be measured after a few hundred updates.
- **Each segment changed to 24 hours.** The server limits a single job to at most 24 hours, and each user's "GPUs × remaining minutes" is capped at 2,880,
  so 2 cards can request 24 hours; the earlier 12 hours was carried over from the 4-card period. `23254` is already running, and its time limit cannot be changed, so it is still 12 hours.
  The second segment `23255` has been queued ahead of time (24 hours, `afterok:23254`), and the script automatically resubmits later segments at 24 hours.
  The new script SHA-256 is `91580b32…`, and the old version is kept as `train-auto.sbatch.23254`.
- **Automatic stop at 36,000 updates** (about 2.36 billion decisions), pure running time estimated at 3 to 4 days. To stop midway, put a `STOP` file in the run directory.

## 8. Early results (November 27, about 1 to 3 hours into training)

**After one hour of training (update 496, 32.5 million decisions), the new model reached the level of the existing large model at 1.3 billion decisions.**

Against DanLM, on the first 4,000 deals of the standard deal set (seed `2026111001`), playing the highest-scoring move:

| Checkpoint | Training amount | Level difference per deal against DanLM | Win rate |
|---|---:|---:|---:|
| New model u496 | 0.325 billion decisions | −0.993 [−1.029, −0.955] | 32.3% |
| Existing large model u496 | 0.325 billion decisions | −2.294 [−2.322, −2.266] | 7.8% |
| Existing large model u3968 | 2.60 billion decisions | −1.923 [−1.955, −1.891] | 13.6% |
| Existing large model u19840 (existing record, 20,000 deals) | 13.0 billion decisions | −1.009 | 30.0% |

Internal head-to-head (`eval.lineage_eval`, the same 2,000 deals played once with each seating, seed `2026112704`), net level difference per deal of the new model u496:

| Opponent (existing large model) | Net level difference per deal | New model's 1st-finisher rate |
|---|---:|---:|
| u496 | +1.669 [+1.616, +1.720] | 82% |
| u1984 | +1.526 [+1.472, +1.579] | 79% |
| u3968 | +1.198 [+1.142, +1.251] | 73% |

- This is the starting speed, not the final level. The existing large model reached −0.476 at 2.33 billion decisions and is still rising; whether the new model passes it depends on later checkpoints.
- With all six switches on, where the lead comes from cannot be told apart. In the diagnosis, the existing large model's last scoring layer shut off about a third of its units in the first 124 updates,
  and this and "being able to see the remaining hand directly" are the two most likely sources.
- Training metrics compared (at the same update counts): the new model's entropy falls faster (0.54 vs 0.71 at update 600); the critic's explained variance is lower at first
  (0.53 vs 0.70 in updates 100 to 300), then catches up (0.63 at update 1,400). To investigate the latter an offline comparison was made:
  five critics were trained on 610,000 rows of self-play data from the existing large model u35588 (as is, negative-side slope only, with normalization, plus seat input, normalization only),
  with the same fitting speed early on and no separation late (the data has only 16,500 trajectories, all the networks overfit, and the resolving power is limited). No problem with the new critic structure itself was found.
- Speed: after stabilizing, each update takes about 2.8 seconds for sampling and about 4.7 seconds for learning, about 7.5 seconds in total, the same as the existing large model with MPS on.

Artifacts: `.work/from-scratch-2026-11-27/early-h2h/` (per-deal results of the head-to-head and against DanLM), `.work/from-scratch-2026-11-27/critic-fit/` (offline comparison).

### Additional test at 300 million decisions (November 27, 18:33, about 10 hours of training)

**The new model's update 4,588 (301 million decisions) scores −0.440 [−0.478, −0.404] against DanLM, win rate 42.4%,
indistinguishable from the existing large model's checkpoint at 2.33 billion decisions, with about one eighth of the training amount.**

Again the first 4,000 deals of the standard deal set (3,991 valid deals). Subtracted deal by deal against other checkpoints on the same deals (only deals valid on both sides, bootstrap over whole deals):

| Checkpoint compared | Training amount | Its score against DanLM | New model u4588 minus it |
|---|---:|---:|---|
| New model u496 | 0.33 billion | −0.992 | +0.552 [+0.502, +0.602] |
| Existing large model u19840 | 1.30 billion | −1.019 | +0.579 [+0.529, +0.626] |
| Existing large model u26459 | 1.73 billion | −0.735 | +0.296 [+0.243, +0.346] |
| Existing large model u35588 | 2.33 billion | −0.477 | +0.038 [−0.008, +0.087], indistinguishable |
| Old mainline u35588 | 2.33 billion | −0.852 | +0.413 [+0.364, +0.463] |
| Old mainline u44268 | 2.90 billion | −0.699 | +0.259 [+0.207, +0.311] |

- The new model averages +2.06 levels when it wins and −2.29 levels when it loses. By tribute type: no tribute −0.447, single tribute −0.447, double tribute −0.415, tribute refusal −0.397; no type is especially bad.
- From 33 million to 300 million decisions it gained 0.55 levels and is still rising. The old mainline's best checkpoint u195450 (12.8 billion decisions) is −0.131, which the new model has not reached.
- Training metrics at this point: entropy 0.54, critic explained variance 0.70, 7.4 seconds per update, no non-finite values.

Artifacts: `.work/from-scratch-2026-11-27/curve/` (`danlm-new-u4588.json`; the checkpoint SHA-256 begins with `1197f7a8`, the same as on the server).

### Additional test at the end of the first segment (u5404, evening of November 28)

**Update 5,404 (354 million decisions, the checkpoint at the end of the first segment) scores −0.331 [−0.368, −0.294] against DanLM, win rate 43.5%.**

The same first 4,000 deals of the standard deal set and the same setup (3,993 valid deals). Subtracted deal by deal:

| Checkpoint compared | Its score against DanLM | u5404 minus it |
|---|---:|---|
| New model u4588 (301 million decisions) | −0.440 | +0.108 [+0.060, +0.157] |
| Existing large model u35588 (2.33 billion decisions) | −0.477 | +0.146 [+0.098, +0.196] |
| Old mainline u195450 (12.8 billion decisions) | −0.120 | −0.211 [−0.260, −0.162] |

- By tribute type: no tribute −0.319, single tribute −0.372, double tribute −0.322, tribute refusal −0.251.
- The intervals reflect only deal-sampling error. The evaluation code has the commit of section 9 on top of the u4588 run (source hash `89d5b808`, previously `c6cd0270`).
- This segment has not yet used the prediction head of section 9.

Artifacts: `.work/from-scratch-2026-11-27/curve/` (`danlm-new-u5404.json`, `paired-u5404-u4588.json`; the checkpoint SHA-256 begins with
`07250a44`, the same as on the server).

## 9. From the second segment, add the "who leads the next round" prediction head (evening of November 27, user's decision)

The user decided to add this head to this run when the first segment ends and the second begins. The following is the record made when it was queued; measurements after the second segment starts will be added separately.

- **What changed.** The definition and tests of the prediction head are in [TRAINING.md](../TRAINING.md) (`lead` in `--aux-heads`).
  When resuming, it is added with `--resume-set aux_heads=next,belief,outcome,lead`: the original weights and optimizer state are all kept, the play probabilities do not change at the moment it is added,
  and afterwards its loss enters training together with the other three prediction heads at a weight of 0.1.
- **Source.** Commit `9579cd5`, `source_sha256` `89d5b808…`, source package `gz-large-fix-lead-2026-11-27.tar.gz`
  (SHA-256 `07782c31…`, checked identical after upload). Compared with `72f5c60`, only six files differ (five `train/history_*.py` and one new test),
  and the engine digest is the same. Because the source changed, the resume carries `--allow-source-change`, and the change is recorded in the checkpoint.
- **Job.** The originally queued second segment `23255` (old source) was cancelled and replaced by `23275` (24 hours, `afterok:23254`).
  The job script's new SHA-256 is `20ba0503…`, and the old version is kept as `train-auto.sbatch.pre-lead`. Later segments use the new script.
- **Check before launch.** Before this run's first resume, the new script runs `tests/test_history_lead_head.py` on the allocated node, and training does not start if it fails.
- **Local verification.** Using the checkpoint left from the morning smoke test of November 27 (the same launch parameters, 2 processes, 4 tables per process), resumed with the new source and this head added,
  3 updates ended normally: `lead_loss` fell from 1.57 to 1.50, and the checkpoint recorded the prediction head and the source change.
- **Not verified.** Not run on a GPU, the effect on speed was not measured; there is no playing-strength evidence at all.
- **Change in the comparison basis.** From the second segment, the differences between the new model and the existing large model are seven rather than six, again impossible to attribute separately.
  The checkpoint at the end of the first segment will be archived under `archive/`, and a control without this head can be forked from there when needed.

## 10. Two checks: unresponsive units, and splitting bombs and straight flushes (evening of November 27)

Both were done on the Mac with existing checkpoints and do not affect training. Artifacts are in `.work/from-scratch-2026-11-27/units-check/` and `split-check/`.

### 10.1 Unresponsive units: the fix worked

The basis is the same as [plateau-diagnostics](plateau-diagnostics-2026-11-27.en.md) (48 self-play deals; a unit that never output a positive number is counted as "never responds"),
and the script is a copy of that one with only a count for slope units added. The old and new models use the same script, at the same or similar update counts:

| Part (number of units) | Old large model u496 | New model u496 | Old large model u3968 | New model u4588 |
|---|---:|---:|---:|---:|
| Last scoring layer (1024) | 362 | 77 | 572 | 46 |
| First scoring layer (1024) | 37 | 5 | 62 | 14 |
| Critic's last layer (512) | 101 | 9 | 119 | 1 |
| Middle backbone (1024) | 980 | 585 | 881 | 92 |
| Layer after reading history (512) | 333 | 285 | 445 | 90 |
| Public-history reader layers 1 / 2 / 3 (512 each) | 37 / 14 / 19 | 25 / 23 / 23 | 165 / 265 / 286 | 181 / 235 / 248 |

- The two places with normalization added (the two scoring layers, the critic) essentially no longer have unresponsive units, and they decrease with training rather than increase.
  Size of the input received by the scoring output layer: old large model 146 → 179, new model 27 → 31, no longer growing all the way.
- The middle backbone and "the layer after reading history" have no normalization, only the 1% slope on the negative side, and are also recovering (585 → 92, 285 → 90). In the old large model these two places were still 881 and 445 at u3968.
- **The three public-history reader layers did not improve**, and shut off like the old large model (about 180 to 250). These places were not touched this time.
  With a slope, "never outputs a positive number" does not mean no gradient, so its meaning is weaker than in the old model, but whether this part has a problem has still not been investigated.

### 10.2 Splitting bombs and straight flushes: no improvement seen

Question: in the old large model's game cases there are cases of breaking up its own straight flush or bomb; do the remaining-hand features make the new model break up less.

Method: the first 1,000 deals of the standard deal set (both seatings played, 2,000 deals in total) against DanLM. One model actually plays, and another model gives the play it would make on the **exact same position**
(the same hand, table and public history) without moving; both sides are counted with the same card-counting rule; then the two models are swapped and it is run again.
The same rule is also applied to DanLM's own play as a reference. The comparison is between the new model u4588 (300 million decisions) and the old large model u35588 (2.33 billion decisions), whose scores against DanLM are comparable.

- **Splitting a straight flush**: holding a straight flush that does not rely on a wild card, playing a hand that is not a straight flush, and having none of that group left after playing.
- **Splitting a bomb**: a rank with four or more cards (not counting wild cards), playing a hand that is neither a bomb nor a straight flush, and having fewer than four of that rank after playing.
- The hand that plays out the last cards does not count. Only decisions with two or more legal plays are counted.

When each plays for itself (the fraction split among decisions where "the hand has this type of cards"):

| | Splitting a straight flush | Splitting a bomb |
|---|---:|---:|
| DanLM (two runs) | 16.8% / 17.7% | 0.47% / 0.58% |
| Old large model u35588 | 16.8% (811 / 4,817) | 0.95% (497 / 52,542) |
| New model u4588 | 22.1% (842 / 3,805) | 0.86% (373 / 43,284) |

Paired comparison on the same decisions (the broader "reduces the number of straight-flush groups" basis):

| Who is playing | Decisions with a straight flush | Old large model splits | New model splits | Decisions with a bomb | Old large model splits | New model splits |
|---|---:|---:|---:|---:|---:|---:|
| Old large model | 4,817 | 966 | 1,249 | 52,542 | 497 | 490 |
| New model | 3,805 | 802 | 979 | 43,284 | 453 | 373 |

- **Straight flush: the new model splits more.** Both directions agree: on the same decisions the new model splits about 20 to 30% more. The old large model's rate is the same as DanLM's.
- **Bomb: no clear difference.** In the positions the old model reaches the two are the same (497 vs 490); in the positions the new model reaches by itself the new model splits fewer (373 vs 453).
  Both models split bombs at 1.5 to 2 times the rate of DanLM.
- The two models choose the same hand in about 70% of decisions.

**What can and cannot be said.**
- The remaining-hand features did not make the model more "careful with cards" on these two matters. The reason the new model starts fast is not here, or at least does not show in these two habits.
- Splitting a straight flush is not necessarily wrong: DanLM also splits once in every six decisions with a straight flush. Whether the extra part in the new model is good or bad cannot be judged by this statistic.
- Splitting bombs twice as much as DanLM is a specific difference, shared by both models, from the stronger opponent, but how many levels it is worth has not been measured.
- The new model has been trained only to 300 million decisions, and its habits may still change. This is an observation at one point in time.
- The rule counts cards and does not look at the game: for example, splitting in order to go out or to keep another larger hand is also counted.

### 10.3 Supplement: by amount of training (the same evening; the user pointed out "the new model has just started")

10.2 compared two checkpoints with comparable results, whose training amounts differ by eight times. Here the comparison is along the amount of training, with each checkpoint playing against DanLM by itself, the same 1,000 deals and the same rule:

| Checkpoint | Training amount | Splits straight flush | Splits bomb |
|---|---:|---:|---:|
| Old large model u3968 | 0.26 billion | 14.2% | 3.24% |
| Old large model u12896 | 0.84 billion | 15.3% | 2.11% |
| Old large model u19840 | 1.30 billion | 16.5% | 1.91% |
| Old large model u35588 | 2.33 billion | 16.8% | 0.95% |
| New model u496 | 0.033 billion | 22.9% | 1.06% |
| New model u4588 | 0.30 billion | 22.1% | 0.86% |
| DanLM (six runs) | — | 16.8% to 18.1% | 0.47% to 0.58% |

- **Bomb: the "no improvement" of 10.2 needs correcting.** The old large model's bomb splitting came down slowly with training (3.24% → 0.95%, over 2 billion decisions).
  The new model is at 1.06% after one hour of training, and at the same 300 million decisions it is 0.86% against 3.24%, about a quarter. Compared at the same amount of training, the improvement is very clear;
  it was not visible in 10.2 because it was compared with an old checkpoint that had trained eight times as much. It is still some distance from DanLM's about 0.5%.
- **Straight flush: not a "just started" issue.** The old large model split fewer early on rather than more (14.2%, slowly rising to about 17%, the same as DanLM).
  The new model is at about 22% from the very start, with no change between the two checkpoints. This is the new model's own habit, and whether it is good or bad still cannot be judged.

Artifacts: `old-u003968-plays.json`, `old-u012896-plays.json`, `old-u019840-plays.json`, `new-u496-plays.json` under `split-check/`.


## 11. Second-segment storage failure and recovery submission (November 29)

All times are Toronto time. 23275 started at 04:19 and last synced successfully at 09:16; then the two rsync stages together timed out after 1201 seconds, the protection mechanism sent TERM at 09:41:37, the trainer exited normally (rc=0), the last two syncs still timed out, and the job exited with code 4 at 10:21:53. There was no automatic resubmission; at 16:20 the queue was empty. On NFS `latest.pt` and `update-007316.pt` are both 813764893 bytes, the latest listed checkpoint is u7316 (479,461,376 decisions), and the last synced metric is u7401 (485,031,936 decisions). The node's memory may hold a later checkpoint, not yet confirmed.

- Median of the last 100 updates: sampling 2.947 seconds, learning 5.659 seconds, entropy 0.49282, explained variance 0.70943, KL 0.00441; lead-prediction loss 0.809, accuracy 0.65023, baseline 0.29429. All the synced relevant metrics are finite, and the median of GPU memory allocation retries and seat lookup failures over the last 100 updates is 0. Prediction accuracy is not evidence of playing strength.
- At 16:25 an NFS check from the login node: reading the existing checkpoint, 64 MiB took 0.185 seconds, and writing a 64 MiB temporary file with fsync took 0.105 seconds; the temporary file was deleted. Sync recovery on the compute node has not yet been measured.
- After the user authorized recovery, **23376** was submitted at 16:27 (2 GPU, 32 CPU, 160G, 24 hours, target u36000), status `PENDING (Priority)`, start time unknown. The original resume recipe and source package are unchanged (source package SHA-256 `07782c3187768036791ed8098b0b0bedef2058ebf036628bcc233aee8df7ca4d`). The one-time recovery script `large-fix-2026-11-27/train-recover-23275.sbatch` (the same-named file in local `.work/velocity-large-fix-2026-11-27/`, SHA-256 `a72d23de957f56aaf0fc5b9e06726b6ea7579a77f52f903da2a147953551999e`) passes `bash -n`; before the initial sync it checks the checkpoint values and update count, and if the local copy and NFS disagree it accepts only a strictly newer local checkpoint, and starts training only after a successful sync and a byte-by-byte check. It refuses to start from scratch when there is no valid checkpoint; the original `train-auto.sbatch` is unchanged, and later resubmissions use the original script. It is not claimed that training has actually resumed. If recovery is only possible from u7316, the original logs are kept, and in analysis note that rerun records may appear for u7317–7401.



## 12. u7316 playing-strength test (November 29, 16:35)

Done on the Mac. The server's persisted `update-007316.pt` (SHA-256 `ab2f5d8d8acc65e11316bcd9447aa3818de389fafe0b56ea591c990d8dbf7854`, the local download hash is the same), 479,461,376 decisions; the existing `make_slim.py` was used only to strip the training population pool, and it was verified that the play-weights identity is unchanged. The evaluation uses the same source hash as u5404, `89d5b808ce4235e50774f8a6d3c8ddf3cf92875192406adfd0b0c1cd21751966`, DanLM v1, greedy play, the first 4,000 deals of the standard deal set (seed 2026111001, tribute_fraction 0.5, deal-set SHA-256 `c6ae10a04ae231ba51aaf181c453ebcd768cfe1b5644e99bdc544294bf30941e`), one deal for each seating of each hand. 12 CPU workers, finished in 350.9 seconds, 3997 valid deals, and 3 deals with `their_choice_missing` are kept in the raw data.

**u7316: −0.276 levels per deal [−0.313, −0.238], win rate 45.48%.** It has 125,304,832 more decisions than u5404 (+35.4%); on the 3990 commonly valid deals the difference is +0.056 [+0.010, +0.103] and the win-rate difference +1.99 pp [+0.88, +3.11]; even counting the 10 excluded deals at their worst level difference, the lower bound of the difference is still +0.041. The intervals are paired bootstrap by deal (5000 times); the progress cannot be attributed solely to the lead head added in the second segment, as the training amount also increased.

| Same-deal comparison | Opponent's level difference (commonly valid deals) | u7316 minus it (95% CI) |
|---|---:|---:|
| New model u5404 | −0.331 | +0.056 [+0.010, +0.103] |
| New model u4588 | −0.440 | +0.166 [+0.117, +0.214] |
| Previous-generation large model u35588 | −0.476 | +0.202 [+0.151, +0.252] |
| Old mainline u195450 | −0.120 | −0.156 [−0.203, −0.108] |

The last two rows take the first 4,000 deals of the original 20,000-deal evaluation (regenerated to verify the whole deal set and the prefix hash); as with u4588, the evaluation source version is not exactly the same as this one and is used only as a historical reference. By tribute type: no tribute −0.223, single tribute −0.350, double tribute −0.293, tribute refusal −0.292. The resubmission of training was not affected by the local evaluation.

Raw artifacts: `new-u7316.pt`, `new-u7316-slim.slim.json`, `danlm-new-u7316.json`, `danlm-new-u7316.log`, `compare-u7316.py` and `paired-u7316-*.json` under `.work/from-scratch-2026-11-27/curve/`. The training target has not been reached; the reused early deal set is still used, not an independent new deal set, and not full-match performance.


## Limitations

- The effects of the six switches cannot be separated.
- The four newly added items have no individual playing-strength evidence; the basis is code inspection, game reviews and the three-way discussion.
- The new model will be somewhat slower per update (candidates have 243 more inputs, plus one more maximum operation); how much slower depends on the measurement from the first segment.
- Document changes and the local smoke test cannot prove GPU speed or playing strength.
