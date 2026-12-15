[中文](STATUS_HISTORY.md) | **English**

# Status History

## 2026-12-14 Replaced project status

**First reach the Botzone top five, then hold first place for a long time, with a lead too large for short-term luck to explain.** It should also win with a new partner and, when playing humans, read their habits. Play is learned only from self-play starting from zero; external models and human games are used for evaluation only.

### Where the ladder, evaluation and training stand

As of December 13, 2026, Toronto time. The number after u is how many updates that line has completed. The score against DanLM is the average net levels won per deal; the 95% interval in brackets is computed over whole deals.

| Model | Botzone | Checkpoints tested against DanLM | Training progress as of 22:31 |
|---|---|---|---|
| Sketch | Was about 1167 points; taken down when Theorem went up | [u36000](../reports/greedy-fresh-u33728-2026-12-05.en.md) · +0.200 [0.184, 0.215] | Finished |
| Lemma | Not on the ladder | u33232 · +0.600 [0.565, 0.633] | u33752, running |
| Theorem | [u21700](../topics/action-set-and-botzone.en.md) · 22:54 rank 60 | u36456 · +0.661 [0.626, 0.694] | u37955, running |

Sketch's rank is from the project owner's recollection; it once reached the top ten. Only one version can stay on the ladder. Theorem has only just gone up, so a single rank cannot compare the two. DanLM starts every deal from scratch, so it cannot test reading a player across deals. Sketch used 20,000 deals; the other two lines used the same 4,000 deals. [Per-deal data and comparison](../reports/ladder-2026-12-13.en.md)

### How we will decide what comes next

1. **Which model goes on the ladder.** Fixed level 2, no tribute; the second deal [reverses the seating and redeals](../reports/botzone-pairs-2026-12-14.en.md). Each candidate is paired with Sketch, DanLM and guandan-rl. Different candidates get the same cards, with the other three seats fixed.
2. **Keep training in parallel.** Compare direct head-to-head play at the same number of decisions and the same training time. A short-term gap cannot show the ceiling. The school compute has been renewed. Theorem runs on the [current credit](../TRAINING.md#theorem-credit-and-recovery); the next decision is expected around December 17, and no extra spending is authorized.
3. **Humans and reading opponents.** A full match keeps the per-round summary (每局摘要), and tribute and return tribute use fixed rules. The [blind-test table](../reports/table-trial-2026-12-14.en.md) has passed the 8-table test on this machine and has no human samples yet.

### Entry points

Both lines continue from the December 12 training version `training/2026-12-12-3b83aea95caf`. When resuming, verify the checkpoint by provenance and avoid the withdrawn `9c77ebebf72c`. [Training and recovery](../TRAINING.md) · [Measured speed-up](../topics/speed.en.md) · [Research boundary](../DESIGN.md) · [Topics and reports](../README.md) · [Glossary](../GLOSSARY.en.md)

## 2026-12-13 Replaced project status

Training status is as of December 12, 2026 (Toronto time). The DanLM table keeps the December 8 figures, and the Botzone summary is updated to December 11. For unfamiliar terms see [GLOSSARY.md](../GLOSSARY.en.md). Earlier day-by-day records are in [archive/STATUS_HISTORY.md](STATUS_HISTORY.en.md).


### In one sentence

The model family is formally named **Borel** (three tiers by size: **Borel 1 Sketch** 6.88M / **Borel 1 Lemma** 43.26M / **Borel 1 Theorem** 92.16M).
On December 11, two released Botzone weights were played against each other on this machine at level 2, without tribute, 520 deals with seats swapped. **Theorem u21700 against Sketch u36000: win rate 57.40% [55.29%, 59.42%]**, net gain 0.422 levels per deal [0.335, 0.508]. When both can follow, their rates of following are close; Theorem more often follows with a single card and less often uses a bomb immediately against an opponent. [Same-deal comparison and replay review](../reports/theorem-sketch-2026-12-11.en.md)
On December 12, **Lemma and Theorem resumed training from their own full checkpoints**. Measured in decisions completed per second on the official task, Velocity's Lemma is +46.7% [+45.7%, +47.7%] and CloudRift's Theorem is +38.6% [+37.9%, +39.4%]. [Speed measurements and head-to-head records for both lines](../reports/speed-training-2026-12-12.en.md)
Both lines keep the per-round summary (每局摘要), the rank-based front end, all legal plays and the original compute precision. Training speed and match results are read separately. The DanLM results in the table below are from before the switch.
The per-round summary run (job 23860) was stopped smoothly at u2994 on December 7 at 02:59 to make way for Borel 1 Lemma (196M decisions, −0.553 against DanLM; at the same 130M decisions Borel 1 Lemma wins 0.233 more levels than it [0.187, 0.280]); the earlier "Advisor" (军师) line stopped at u7123 (u6448 against DanLM −0.266).

### 1. What is running now

Progress in the table is taken from the training records written at the time stated. Speed compares the last 1,984 updates before the switch with the 1,984 updates after the 16 warm-up updates of the new version, including periodic checkpoints. Square brackets are 95% intervals. Both lines were resumed once from a full checkpoint from before the switch. For identical update numbers, select by source fingerprint `3b83aea95caf` and avoid the withdrawn `9c77ebebf72c`. [Speed measurements and head-to-head records for both lines](../reports/speed-training-2026-12-12.en.md)

| Job | What it does | Status | How to check |
|---|---|---|---|
| Velocity job 24146 (`scale-bplus-2026-12-07`) | **Borel 1 Lemma**, two L40S | **Running**, resumed from u21221. At 12-12 15:03 it had completed update 23,502. 4,208 → 6,176 decisions/second | `bash .work/velocity-bplus-2026-12-07/poll.sh` or the `-refresh` records in W&B |
| CloudRift (`scale-c-2026-12-07`) | **Borel 1 Theorem**, two RTX PRO 6000 Blackwell | **Running**, resumed from u26892. At 12-12 15:06 it had completed update 29,231. 4,582 → 6,352 decisions/second | `bash .work/cloudrift-c-2026-12-07/poll.sh` or the `-refresh` records in W&B |

A "decision" is one play by the model and measures the amount of training. "u7316" means the model saved (the checkpoint) after update 7316.
**Lemma** continues under the school's rule of at most 24 hours per segment, and the next segment is submitted automatically when one expires normally. A full checkpoint is kept every 500M decisions, plus the latest two, and a slim checkpoint every 100M decisions. The slim version is uploaded every hour and one full backup every day. To stop training, put a `STOP` file in the run directory. [Launch record](../reports/bplus-run-2026-12-07.en.md)

**Theorem** computes its remaining training time dynamically from the existing CloudRift grant balance and the actual rate, reserving about 25 minutes for the last checkpoint, upload and shutdown. The slim version is uploaded every 2 hours and the resumable full version every 6 hours. [Launch record](../reports/c-tier-run-2026-12-07.en.md) · [Resuming and shutdown](../TRAINING.md#theorem-credit-and-recovery)

Training that has stopped (most recent first):

- **The per-round summary run (`routea-router4-2026-12-06`):** job 23860 ran from December 6 17:43 to December 7 02:59 and was stopped smoothly with `STOP` at u2994 to switch to Lemma (196M decisions, archive `archive/u2994.pt`, with comparison points u1612 / u2852 / u2994, not yet evaluated). [Launch record](../reports/routea-run-2026-12-06.en.md) · [Wrap-up and Lemma launch](../reports/bplus-run-2026-12-07.en.md)

- **The "Advisor" run (`router4-fresh-2026-12-05`):** 23810 ran from December 5 16:34 to u6718 on December 6; the second segment, 23854, switched to the decoder cache for old-checkpoint seats (12.3 seconds per update down to 11.0 seconds), and at 17:42 `STOP` was placed on your decision, stopping at u7123 (467M decisions). [Wrap-up record](../reports/routea-run-2026-12-06.en.md)
- **Unmasked control (HF and Modal credit):** stopped on your decision on December 6 at 01:32, at about u32157; the latest retained checkpoint u32116 (2.105B decisions) is on the Modal volume `gz-unmasked/run/keep/` and has not been evaluated. [Progress](../reports/greedy-fresh-u33728-2026-12-05.en.md)
- **The November 30 run:** finished normally on December 5 at 16:34 after 36,000 updates (job 23764); the final u36000 has been evaluated and put on Botzone. The checkpoints on the cluster were slimmed on December 6 and **have not yet been copied to the external drive**. [Launch record](../reports/greedy-fresh-run-2026-11-30.en.md)
- **Earlier:** the full-actions run stopped at u2334, the new recipe stopped at u7316, the widened model finished u36000, and the old mainline has been stopped at u234993 since November 17. For the course of events see [archive/STATUS_HISTORY.md](STATUS_HISTORY.en.md) and the respective reports.

### 2. How strong the model is now

Method: duplicate play against DanLM (the same deal played with seats swapped), each time playing the move the model scores highest, no search, tribute and return tribute under fixed rules.
Since December 3 this evaluation does not have to occupy the Mac: on GitHub's free Linux machines 4,000 deals take under 20 minutes, and the per-deal scores of the 8,000 deals of u16740 are identical to those on the Mac ([report](../reports/danlm-on-linux-2026-12-03.en.md)).
"Level difference per deal" is how many more levels are gained per deal on average; 0 is a tie and a positive number means we win. Square brackets are 95% intervals and reflect only the sampling error of the deals drawn. "Parameters" are the number of adjustable numbers in the model; more means a larger model.

| Training line | Parameters | Checkpoint | Training amount | Level difference per deal vs DanLM | Win rate | Deals | Report |
|---|---:|---|---:|---:|---:|---:|---|
| Old mainline (strongest) | about 1.51M | u195450 | 12.81B | **−0.131** (the report gives no separate interval) | 47.1% | 20,000 | [November 17](../reports/main-u234993-danlm-2026-11-17.en.md) |
| Old mainline (latest) | about 1.51M | u234993 | 15.40B | −0.154 (the report gives no separate interval) | 46.6% | 20,000 | same |
| Widened | 6.58M | u35588 | 2.33B | −0.476 [−0.492, −0.459] | 39.3% | 20,000 | [November 27](../reports/large-vs-old-2332M-2026-11-27.en.md) |
| New recipe | 6.76M (from the second segment a small "who leads the next trick" prediction part is added, not counted) | u7316 | 479M | −0.276 [−0.313, −0.238] | 45.5% | 4,000 | [Section 12](../reports/from-scratch-run-2026-11-27.en.md) |
| **Borel 1 Sketch** (November 30 line, finished) | 6.88M (including the "who leads the next trick" prediction part) | u36000 | 2.359B | **+0.200 [+0.184, +0.215]** | 52.03% | 20,000 | [December 5 evaluation and addendum](../reports/greedy-fresh-u33728-2026-12-05.en.md) |
| Unmasked control (stopped) | not counted separately | u21824 | 1.430B | +0.051 [+0.012, +0.088] | 50.38% | 4,000 | same |
| "Advisor" run (stopped) | 13.56M | u6448 | 423M | −0.266 [−0.303, −0.228] | 45.26% | 4,000 | [Wrap-up record](../reports/routea-run-2026-12-06.en.md) (on the same deals 0.083 higher than the November 30 u5332 [0.036, 0.129] and 0.046 lower than u8809 [−0.093, +0.001]; u2108 is −0.607) |
| Per-round summary run (stopped) | 14.09M | u2994 | 196M | −0.553 [−0.591, −0.515] | 40.56% | 4,000 | [Section 5 addendum](../reports/routea-run-2026-12-06.en.md) (u1984 is −0.556; on the same deals Borel 1 Lemma u1984 is 0.233 higher than it [0.187, 0.280]) |
| **Borel 1 Lemma** (running) | 33.07M (43.26M in total including the critic) | u7688 | 504M | **+0.117 [+0.080, +0.154]** | 48.99% | 4,000 | [u7688 and head-to-head](../reports/c-tier-run-2026-12-07.en.md) (u4836 is −0.017) · [Section 6](../reports/bplus-run-2026-12-07.en.md) (u1984 is −0.323, u4588 is −0.091, on the same deals u4588 is 0.232 higher than u1984 [0.184, 0.281]) · [u3844 −0.150 and u4836](../reports/c-tier-run-2026-12-07.en.md) (on the same deals u4836 is 0.074 higher than u4588 [0.026, 0.120]) · [Same-deal comparison with the per-round summary run](../reports/routea-run-2026-12-06.en.md) |
| **Borel 1 Theorem** (running) | 75.42M (92.16M in total including the critic) | u5828 | 382M | +0.007 [−0.030, +0.041] | 47.20% | 4,000 | [Sections 10 and 11](../reports/c-tier-run-2026-12-07.en.md) (u1984 is −0.318, u3844 is −0.079, u4588 is +0.041; on the same deals against Lemma at the same update number: u1984 +0.006 [−0.043, +0.054], u3844 +0.071 [0.024, 0.120], u4588 +0.132 [0.084, 0.181]) |

- **This November 30 run's own progress:** the latest three points (20,000 deals): u31124 +0.113, u33728 +0.198, final u36000 +0.200 (on the same deals +0.001 against u33728 [−0.018, +0.023]), see the [December 5 evaluation](../reports/greedy-fresh-u33728-2026-12-05.en.md). Earlier, u2232, u4588, u5208, u5332, u8809, u16740, u20212, u25792 and u27652 were −0.655, −0.411, −0.359, −0.348, −0.219, −0.056, +0.019, +0.093 and +0.124 levels respectively (the last two are 20,000 deals, the rest 4,000). On the same deals u16740 wins 0.163 levels more than u8809 [0.118, 0.212], u20212 wins 0.075 more than u16740 [0.027, 0.120], u25792 wins 0.077 more than u20212 [0.033, 0.121], and u27652 wins 0.031 more than u25792 [0.010, 0.052]; the win rate goes from 46.05% to 48.64%, 50.35%, 50.98% and 51.55%. In a direct match against the old mainline u195450 over 4,000 deals, u16740 wins 0.145 levels more per deal [0.109, 0.181] (without tribute, the old mainline using the plays it was trained with); by subtracting on the same deals via DanLM it is +0.064 [0.017, 0.111]. [Head-to-head record](../reports/h2h-u16740-u195450-2026-12-03.en.md) · [December 4 evaluation](../reports/greedy-fresh-u25792-2026-12-04.en.md) · [December 3 evening evaluation](../reports/greedy-fresh-u20212-2026-12-03.en.md) · [December 3 evaluation](../reports/greedy-fresh-u16740-2026-12-03.en.md) · [December 2 evaluation](../reports/greedy-fresh-u8809-2026-12-02.en.md)
- **Gap on the same deals:** the new recipe u7316 is 0.156 levels lower than the old mainline u195450 [0.108, 0.203] and 0.202 levels higher than the widened u35588 [0.151, 0.252]; the widened u35588 is 0.391 levels higher than the old mainline at the same training amount of u35588 [0.370, 0.413]. Three comparisons were made between November 23 and 27, and at 1.30B, 1.73B and 2.33B decisions the widened model clearly led the old mainline at the same decision count, and also led by 0.17 to 0.24 levels when converted to the same GPU time. [New recipe](../reports/from-scratch-run-2026-11-27.en.md) · [Widened](../reports/large-vs-old-2332M-2026-11-27.en.md)
- **"Ten times less training or more":** the new recipe u5404 (354M) and the old mainline's fixed checkpoint m7 (u73780, 4.84B) are both about −0.33 levels per deal. The two did not play the same deals; the comparison is of training amount, not GPU time. [Summary](../reports/strength-summary-2026-11-29.en.md)
- **The new recipe was still getting stronger when it stopped:** from u5404 to u7316 it wins 0.056 levels more on the same deals [0.010, 0.103]. The old mainline is the opposite: from u195450 to u234993, after 2.6B more decisions, it is 0.023 levels lower [−0.044, −0.003].
- **Playing with search on (a few moves of temporary lookahead before playing):** the early old mainline won about 0.3 levels more, and the stronger the model the less it gains; at the old mainline m7 (the one above, 4.8B) it is +0.083 [−0.006, +0.173], which cannot tell whether it helps. Later old mainline checkpoints and the new recipe were not measured against DanLM; no measurement was found for the widened model either. [Search figures](../reports/strength-summary-2026-10-04.md) · [Scope not measured](../reports/strength-summary-2026-11-29.en.md)
- **Note that the rules were changed:** on November 29 the set of plays the model can choose from was changed. Except for the last row, everything in the table above was measured under the rules from before the change and cannot be compared directly with the new numbers after it. To re-evaluate an old checkpoint it must be run under the rules it was trained with (turn off "wild-card declare-small" (配子报小), i.e. `pure_wild_declarations`, and use the old play settings); when the code was checked on the evening of November 29, the existing evaluation command did not yet have these switches. Measured on November 30: evaluating directly with today's plays, over the same 2,000 deals the old mainline u195450 drops from −0.186 to −0.346, the widened u35588 from −0.486 to −0.752, and the new recipe u7316 is unchanged; the reason is that they choose new plays they never learned (the old mainline declares the wild card small, the widened model changes suit at random and wastes the wild card in bombs), and restoring the play settings of the time returns the original numbers. [The change](../reports/play-support-review-2026-11-29.en.md) · [Cause and how to restore](../reports/endgame-coverage-2026-11-30.en.md)

### 3. Changes in the last week

- **Evening of December 8, direct matches between the latest checkpoints of the three tiers (4,000 deals each):** Lemma u7688 against Sketch u36000 −0.043 [−0.076, −0.010]; Theorem u5828 against Sketch −0.174 [−0.208, −0.139], against Lemma u7688 −0.119 [−0.152, −0.087], against Lemma at the same training amount u5828 −0.041 [−0.074, −0.007]. The order of strength agrees with that against DanLM: Sketch, Lemma, Theorem. [Section 11](../reports/c-tier-run-2026-12-07.en.md)
- **December 8, the first three evaluation points of Theorem:** at 130M decisions it cannot be told apart from Lemma; at 252M and 301M decisions it leads on the same deals by 0.071 and 0.132 levels, and at 301M decisions it already crosses zero against DanLM (+0.041). Two adjacent Lemma checkpoints (u4588, u4836) also differ by 0.074 levels, so how far ahead it is depends on which checkpoint is used for comparison; each of the two lines was trained only once. [Evaluation](../reports/c-tier-run-2026-12-07.en.md)
- **Evening of December 7, the CloudRift grant arrived and Theorem started training:** a $1,000 compute grant was received; speed tests on four kinds of machine (costing $7.28) found that fast or slow mainly depends on single-core CPU speed, and on the machine with two RTX PRO 6000 and a Ryzen 9950X, Lemma takes 8.55 seconds per update and Theorem 12.75 seconds, while the other three machines were slower than the cluster. At 19:36 Theorem started training on this machine. [Launch record](../reports/c-tier-run-2026-12-07.en.md) · [Speed topic](../topics/speed.en.md)
- **December 7, Lemma (43.26M parameters + 15-rank front end) started training:** fixed the duplicated GPU storage of old snapshots (saving ~15 GiB of GPU memory) and merged the 15-rank structured front end and direct candidate reading (commit `cf3b254`); on Modal 2× L40S it passed all 11 CUDA unit tests and a 75-step full-pool + cold-resume stress test (`mb=4` peak 32.0 GiB, 11.46 seconds); at 02:58 job 23860 (u2994) was stopped and job 23881, with no upper limit, was switched in seamlessly, and the live W&B dashboard was connected at the same time. [Launch record](../reports/bplus-run-2026-12-07.en.md) · [Front end finalized](../reports/rank-field-frontend-plan-2026-12-06.en.md)
- **December 6, the per-round summary run started training:** the code (PR #17) was merged at 16:03, the "Advisor" line stopped at 17:42, and the per-round summary run took over at 17:43; that night the cache arrangement was sped up again (`6279ce2`) and went online together with Lemma. [Launch record](../reports/routea-run-2026-12-06.en.md) · [Speed topic](../topics/speed.en.md)
- **December 6, teaching the model by "playing it out" with the true hidden cards during training (stage 0) did not help, stop-loss:** on the "Advisor" u6448, 35,000 positions and 4.22M inferences were run offline; the best version, when played for real with search off, was in fact 0.134 levels lower than the original model [0.099, 0.169], so it does not go into training. [Record](../reports/counterfactual-rollout-plan-2026-12-06.en.md)
- **December 6, Botzone switched to v9 (u36000, no search):** 100 deals on the local referee with 0 illegal, slowest step 57 milliseconds; the online matches have not been looked at yet. [Plays and Botzone](../topics/action-set-and-botzone.en.md)
- **December 6, the table web page gained an "AI view" and a card counter:** the default opponent is now u36000; with the AI view open you can see the three hands the model guesses from your seat, the win rate of the deal (calibrated for u36000), who leads the next trick, and the probability of each play. [Description](../../play/README.md)
- **December 6, cluster home directory slimmed:** the November 30 run and the "Advisor" line were kept at one checkpoint per 100M decisions and 313 files (285.7 GiB) were deleted, free space 512 → about 796 GB; from now on syncing slims automatically.
- **December 6, three speed-ups of PR #16 merged:** a TF32 switch, the decoder cache for old-checkpoint seats, and faster input packing; on two L40S each update goes from 11.08 → 8.52 seconds, with play choices and gradients rechecked unchanged on u2108. [Speed topic](../topics/speed.en.md)
- **December 5, the November 30 run finished:** u36000 is +0.200 against DanLM and no different from u33728 on the same deals; the "Advisor" line started in the same minute. [Evaluation](../reports/greedy-fresh-u33728-2026-12-05.en.md)
- **December 6, two new plans:** a front end that reads the hand in 15 rank groups (implemented with Lemma and started training on December 7, [plan](../reports/rank-field-frontend-plan-2026-12-06.en.md)); the per-round summary (executed).

### 4. Known problems and open questions

1. **Why the old mainline stalled has no conclusion.** The four checkpoints from 8.5B to 15.4B decisions, played against one another, fluctuate in strength within about 0.03 levels. Neither the "got stuck" explanation nor the "going in circles" explanation received support, and the real cause was not found. [Plateau check](../reports/plateau-diagnostics-2026-11-27.en.md)
2. **Where it loses:** one thing common to the old mainline u195450, the widened u35588 and the new recipe u7316 is that after step 51 (about the midpoint of a deal) they choose the wrong type of play when leading (the first play of a trick); replacing each with DanLM's lead wins on average 0.107 levels more [0.061, 0.152], about 0.77 times per deal. Bombing more in imitation of DanLM does not help. [Reading and replaying the plays](../reports/decision-replay-review-2026-11-29.en.md)
3. **Whether it uses information from earlier deals:** the old mainline hardly does; for the widened u19840, replacing the earlier deals changes the play probabilities by 7.7% on average, but there is no evidence that it plays better this way; the new recipe was not measured. [Topic](../topics/history-use.en.md)
4. **Unresponsive units (units that never output anything and just occupy a slot):** 982 of the 1,024 in the last scoring layer of the widened u35588; only 46 remain in the new recipe u4588. In the new recipe the three layers that read the public history still have 181, 235 and 248 (of 512 per layer) unresponsive, and the cause was not investigated. [Widened](../reports/plateau-diagnostics-2026-11-27.en.md) · [New recipe](../reports/from-scratch-run-2026-11-27.en.md)
5. **Why the new recipe is strong cannot be separated out:** six or seven changes were put in together and trained only once. [Record](../reports/from-scratch-run-2026-11-27.en.md)
6. **The cause of the home-directory sync stalls (two of them) was found, but we cannot solve the root ourselves:** when other users' jobs on the same node open and close files heavily, anyone on that node who "opens a file in the home directory" waits about 0.44 seconds (a few thousandths of a second on the login node), and in severe cases it hangs completely; writing data is not slow. The first slowdown of syncing was on November 26; in the month before it had never been slow. Why it slows down like this is an inference and needs confirmation from the administrator. Our countermeasures were fixed on November 30: sync stops only after 4 hours of continuous failure, opens fewer files each time, and at the end of each segment queues the next one first (all five segments of the November 30 run chained automatically). In addition, the speed of the full action set has been measured: 10.3 seconds per update, against 7.5 seconds for the same stage of the new recipe run, about 37% slower (more candidates and the prediction head carried from the start, which cannot be separated). [Course of events and measurement](../reports/full-actions-run-2026-11-29.en.md) · [Speed topic](../topics/speed.en.md)

### 5. Tried but did not work

Each has a report on its own; only the conclusions are listed here, to avoid repeating them later.

| What was done | Result | Report |
|---|---|---|
| Larger batch (4 times the deals per update) | Final level moved only 0.1 to 0.3 levels and is still weak; cannot be told apart at the same training amount | [September 26](../reports/history-batch-2026-09-26.md) |
| Enlarging the part that reads history, enlarging the opponent pool (old versions of itself used as sparring partners in training, about 4M decisions each) | Neither became stronger, intervals span zero | [September 27](../reports/history-factorial-2026-09-27.en.md) |
| QK-norm. Part of the model is responsible for "which segment of history to look at", called attention, and it gets stuck on one position; this change scales the quantities it uses to about the same size so that it does not get stuck | Attention no longer gets stuck; compared with the model without the change the strength is +0.006 [−0.046, +0.058], cannot be told apart | [October 17](../reports/history-utilization-investigation-summary-2026-10-17.en.md) |
| In search, using the hands the model guesses instead of random guesses | 120 deals cannot tell the difference, the interval is wide, so it cannot be said to be entirely useless | [October 4](../reports/experiment-review-2026-10-04.en.md) |
| Lowering the learning rate (making the step size of each update smaller) | Playing against the previous version +0.052 [0.000, 0.109], no visible difference against DanLM | [October 4](../reports/lr-decay-weight-avg-2026-10-04.md) |
| Averaging four adjacent checkpoints | Useful, but only for evaluation and cannot be used to continue training: near the old mainline u86800, on a new batch of deals it is 0.096 levels higher than u86800 [0.051, 0.140]. No measurement was found for later checkpoints and the new recipe | [October 20](../reports/eval-baseline-avg4-2026-10-20.md) |
| Using rollouts to choose the return-tribute card (new recipe u7316) | Returning to the partner +0.011 levels, returning to an opponent −0.050 levels, both intervals span zero, threshold not reached | [November 29](../reports/back-return-trial-2026-11-29.en.md) |
| Several speed-up changes (for example remembering positions in the cache instead of looking them up again, using a different kind of memory to aggregate the results of the processes, reducing the processes per GPU from 4 to 2 or 1) | Not faster (reducing processes was in fact 16%–41% slower), not adopted | [Speed topic](../topics/speed.en.md) · [December 5 survey](../reports/speed-diag-router4-2026-12-05.en.md) |

### 6. What to do next

**Continue under the existing authorization:**

- Keep checking that Lemma resumes from the latest full checkpoint after each segment handover, and confirm Theorem's backup progress and balance protection.
- For later head-to-head matches of the two lines, keep distinguishing the same number of decisions from the same training time, and judge strength together with the seat-swapped results on independently dealt cards.
- When the external drive is plugged in, copy over the about 43 checkpoints (about 31 GiB) kept after the December 6 slimming and verify them.
- Done on December 9: deleted two settings in the rules engine that nobody ever read (`pass_a_requires_owner`, `shuffle_limit`), and along the way deleted the hand-written style bot; the two play-reduction switches withdrawn on November 29 were deliberately kept, as they are still needed when evaluating the old mainline u195450. Not one playing rule or optional play changed: the engine self-tests all pass, and the random-deal check walks exactly the same number of decisions as before the change. Continuing training from this code requires `--allow-engine-change`, although engine changes before December 9 already required it.

**Actions awaiting a decision**

Your current instructions take precedence. Only the actions that need your decision are listed below; investigation and preparation can proceed first.

- Whether to change how Lemma's evaluation is triggered, or keep the assistant triggering it manually. `danlm-eval-bplus-auto` has only two manual-trigger records since it was scheduled on December 7 at 03:52, and the cause has not been found; the scheduling configuration can be investigated first.
- Whether to tell the cluster administrators about the "opening home-directory files stalls" problem: the root is in other people's jobs and we can only work around it. [Course of events and measurement](../reports/full-actions-run-2026-11-29.en.md)
- Whether to clear the old files in the memory of the training nodes. The last record was 170 GB in total (139 GB for the old mainline); the files and backups can be checked first.
- Whether to evaluate the widened model's final checkpoint u36000 and the unmasked control's u32116 (neither has been evaluated).
- The plan to teach the gain from search to the model (search distillation), written on October 6, has been waiting for you since; later measurements show that the gain from search shrinks as the model gets stronger (see Section 2). [Plan](../reports/search-distillation-plan-2026-10-06.md)
- Whether the model should learn tribute and return tribute: it has always followed fixed rules, and two attempts to learn or change them did not beat it. On December 8, splitting the 20,000-deal evaluation of u36000 showed that deals with a card exchange win 0.041 levels less per deal than deals without one [0.009, 0.074], most clearly in deals where tribute goes between partners. The suggested approach is, the next time training starts from scratch, to learn tribute and return tribute together as ordinary decisions, without interrupting the two running lines. [Topic](../topics/action-set-and-botzone.en.md)

### 7. Where to find details

| To find out | Where to look |
|---|---|
| What a term means | [GLOSSARY.md](../GLOSSARY.en.md) |
| Whether the model uses earlier deals | [topics/history-use.md](../topics/history-use.en.md) |
| Training speed | [topics/speed.md](../topics/speed.en.md) |
| Playing rules, optional plays, Botzone (online match platform) | [topics/action-set-and-botzone.md](../topics/action-set-and-botzone.en.md) |
| How to train and evaluate | [TRAINING.md](../TRAINING.md) |
| System design | [DESIGN.md](../DESIGN.md) |
| Data of a specific experiment | [Report index](../reports/README.en.md) |
| Earlier progress | [archive/STATUS_HISTORY.md](STATUS_HISTORY.en.md) |

## 2026-12-12 Replaced training progress readings

| Job | What it does | Status | How to check |
|---|---|---|---|
| Velocity job 24146 (`scale-bplus-2026-12-07`) | **Borel 1 Lemma**, two L40S | **Running**, resumed from u21221. At 12-12 14:38 it had completed update 23,358. 4,208 → 6,176 decisions/second | `bash .work/velocity-bplus-2026-12-07/poll.sh` or the `-refresh` records in W&B |
| CloudRift (`scale-c-2026-12-07`) | **Borel 1 Theorem**, two RTX PRO 6000 Blackwell | **Running**, resumed from u26892. At 12-12 14:24 it had completed update 28,992. 4,582 → 6,352 decisions/second | `bash .work/cloudrift-c-2026-12-07/poll.sh` or the `-refresh` records in W&B |

## 2026-12-12 Replaced original launch notes, old status and to-do

What is running on the cluster now is the **Borel 1 Lemma large-scale long run** (job 23881, which took over and started training on December 7 at 02:58): **43.26M parameters** (33.07M policy network + 10.20M value network), which on top of the per-round summary + 4-round Advisor + unmasked + TF32 merges the **15-rank structured front end + direct candidate reading** and CPU offload of old snapshots; it has no upper limit and runs indefinitely, and is connected to the live W&B dashboard. The latest evaluation u7688 (504M decisions) against DanLM is **+0.117 [+0.080, +0.154]**, already beating DanLM; in a direct match against Sketch u36000 it is only 0.043 levels lower [0.010, 0.076]. [Launch record and evaluation](../reports/bplus-run-2026-12-07.en.md)
Since December 7 at 19:36 another line has been running on a rented machine: **Borel 1 Theorem (92.16M parameters**, same recipe as Lemma, only the model enlarged), using the $1,000 grant from CloudRift, two RTX PRO 6000, running until December 17 at the latest, connected to W&B. The latest evaluation u5828 (382M decisions) against DanLM is +0.007 [−0.030, +0.041]; in a direct match against Lemma at the same training amount it is −0.041 [−0.074, −0.007]. At the earlier points of 252M and 301M decisions, compared via DanLM, Theorem leads, so up to now there is no evidence that it learns faster than Lemma. [Launch record and evaluation](../reports/c-tier-run-2026-12-07.en.md)

| First launch job | What it does | Status as of December 8 | How to check |
|---|---|---|---|
| 23881 (`scale-bplus-2026-12-07`) | **Borel 1 Lemma (43.26M parameters)** long run from scratch: 15-rank front end (`D=192, L=4, H=8`) + direct candidate reading + 4-round 384-wide Advisor + 2048-decision trunk + per-round summary + critic `1536×4` + unmasked + TF32 + `mb=4` + CPU offload of old snapshots; 2 L40S, no upper limit, trains until `STOP` is put, connected to the live W&B dashboard | **Running (first segment), normal.** Node GPU gate all 395 items passed; at 03:32 it had reached u71 (4.65M decisions), median step over the last 50 updates 14.8 seconds (sampling 4.7 + learning 10.6), explained variance 0.62, entropy 1.13, 0 retries, 0 non-finite values. The first segment ends about December 8 at 02:30 and is automatically resubmitted | `bash .work/velocity-bplus-2026-12-07/poll.sh` or the W&B dashboard |
| CloudRift (`scale-c-2026-12-07`) | **Borel 1 Theorem (92.16M parameters)** long run from scratch: same recipe as Lemma, history encoder `256×6`, 15-rank front end `256×6`, Advisor `512×6`, play encoder 384, critic `2048×4`, a different seed; 2 RTX PRO 6000 ($3.98 per hour), deadline December 17 19:26, connected to W&B | **Running, normal.** Pre-training GPU test 395 items all passed; at 20:07 it reached u149, 12.2 seconds per update (about 440M decisions a day), explained variance 0.58, 0 retries, 0 non-finite values. A slim version is uploaded every 2 hours and a full checkpoint every 6 hours to the same repository as Lemma; the first one was uploaded and verified at 20:07. 10 minutes after training exits and the last upload is done, the machine shuts itself down (from December 7 at 21:02; to stop and change something and then continue, first put `NO_AUTO_TERMINATE` in the run directory) | `bash .work/cloudrift-c-2026-12-07/poll.sh` or the W&B dashboard |

Each segment runs at most 24 hours and hands over to the next automatically when done; after a successful sync it automatically keeps a full checkpoint every 500M decisions (plus the latest 2) and a slim checkpoint every 100M decisions (~496 MiB), uploads the slim version every hour and one full resumable backup every day to the remote. To make it stop, put a `STOP` file in the run directory on the server. [Launch record](../reports/bplus-run-2026-12-07.en.md)

- Watch the Lemma (job 23881) first segment and the automatic resubmission and resumption at about December 8 02:30; evaluation against DanLM is 4,000 deals each time (u1984 −0.323, u3844 −0.150, u4588 −0.091, u4836 −0.017 measured; the GitHub scheduled task has never fired in this repository, so it relies on pushing to the `eval-request` branch or evaluating by hand on the Mac), results go into W&B and are compared with 23860 and the November 30 line.
- Watch Theorem (CloudRift): at the three points 130M, 252M and 301M decisions, compared via DanLM, Theorem is not lower than Lemma at the same training amount; at 382M decisions in a direct match Theorem is slightly lower (−0.041). **The stop-loss rule was changed on the evening of December 8 (your decision): by default run out the grant until December 17, to find out whether scaling up to about 100M parameters helps.** The 500M-decision point (u7688, about December 9 01:00) is evaluated as usual, recorded only and without stopping the machine; at 1B decisions (about early morning December 10) it is compared again with Lemma at the same training amount, and you are asked only if it is clearly worse. [Launch record and evaluation](../reports/c-tier-run-2026-12-07.en.md)

## 2026-12-12 Progress snapshot before the switch

On December 8 at 19:20 the Theorem heartbeat was read: running, at u6209 (407M decisions), 13.75 seconds per update. This time the cluster queue was not checked for Lemma (the previous time was December 7 at 19:01, with only 23881 running); on December 8 at 18:29 it uploaded the slim checkpoint of u7688 (504M decisions), and it was still running then. The "Status" column in the table below is the record from the launch day.

## 2026-12-11 Lemma resume queue record

On December 11 at 13:36 (Toronto time) Velocity was checked, and Lemma resume job 24140 was queued. The previous segment 24105 exited on December 10 at 19:57 because of a checkpoint sync timeout. The full checkpoint Lemma u16244 (1.065B decisions) passed verification. At the time the training node was draining because of a failed task cleanup, and there was no estimated start time yet.

## 2026-12-11 Summary excerpt before updating the Botzone match results

The strongest one fully measured so far is the final **u36000** of **Borel 1 Sketch** (November 30 line, 2.359B decisions): against DanLM over 20,000 deals it is **+0.200 levels per deal [+0.184, +0.215], win rate 52.03%**, steadily beating DanLM; it is also v9 on Botzone and the default opponent of the table web page. [December 5 evaluation](../reports/greedy-fresh-u33728-2026-12-05.en.md)

> Archived on 2026-11-29. The historical record is kept below verbatim; paths, commands and "to-do" items may no longer exist (see the [code cleanup record](../reports/code-cleanup-2026-11-29.en.md)). For the current status see [STATUS.md](../STATUS.en.md).

This is the full text of `STATUS.md` from before it was rewritten on November 19, 2026, kept as it was, recording in reverse date order the progress up to that day.
For the current status see [STATUS.md](../STATUS.en.md), and for terms see [GLOSSARY.md](../GLOSSARY.en.md). The relative links below are still valid.

---

# 2026-11-29 to 12-06: Paragraphs moved out when STATUS.md was rewritten

The opening, the "Changes in the last week" and the "Next steps" moved out of `STATUS.md` in the consolidation of December 7, 2026, written in the early morning of December 6 and kept as they were. Statements in them such as "23810 is running" and "Route A awaiting merge, not yet started" are out of date, see the [Route A launch record](../reports/routea-run-2026-12-06.en.md).

Updated December 6, 2026 (Toronto time). For unfamiliar terms see [GLOSSARY.md](../GLOSSARY.en.md). Earlier day-by-day records are in [archive/STATUS_HISTORY.md](STATUS_HISTORY.en.md).

<!-- Maintenance rules (for AI): each update rewrites the corresponding section; do not append paragraphs at the top; "What is running now" must match the facts; move out-of-date content as a whole section to archive/STATUS_HISTORY.md; every number needs a report link; always state which training line a checkpoint number belongs to; keep the whole text within 140 lines. -->

### In one sentence

The old mainline's u195450 loses 0.13 levels per deal against the external strong opponent DanLM, with a single-deal win rate of 47.1%; u16740 of the November 30 run below (−0.056) is already better: the two played directly over 4,000 deals (the old mainline using the plays it was trained with), and u16740 wins 0.145 levels more per deal [0.109, 0.181]. [Head-to-head record](../reports/h2h-u16740-u195450-2026-12-03.en.md)
The new recipe (trained from scratch on November 27) reached −0.28 levels per deal with less than a tenth of the old mainline's training amount, stopped midway, and has not yet surpassed the old mainline.
The November 30 run is finished, and the final u36000 (2.359B decisions) over 20,000 deals against DanLM is **+0.200 levels per deal [+0.184, +0.215], win rate 52.03%**, and no different from u33728 (+0.198) on the same deals (+0.001 [−0.018, +0.023]). Botzone has been u36000 (v9, no search) since December 6. [December 5 evaluation](../reports/greedy-fresh-u33728-2026-12-05.en.md) · [Botzone](../reports/greedy-fresh-u27652-2026-12-04.en.md)
This run finished normally on December 5 at 16:34 after 36,000 updates (job 23764), and the final checkpoint u36000 has not yet been evaluated. The new architecture ("Advisor" scorer, 4 rounds, unmasked, no training target), job 23810, took over these 2 cards in the same minute, the opening GPU tests all passed, and it trains from zero. Another "unmasked" control is running on paid credit (see Section 1).

### 1. What is running now

| Job | What it does | Status | How to check |
|---|---|---|---|
| 23764 (`full-actions-greedy-fresh-2026-11-30`) | The last segment of the same training run: full actions, next-trick lead prediction, old-checkpoint seats taking the highest score, the new scoring method; 2 GPUs, target 36,000 updates | **Finished.** The five segments ended at u8809, u17489, u25807, u34309 and u36000; 23764 exited normally on December 5 at 16:34, checkpoint u36000 is archived, and no further segment was submitted | `bash .work/velocity-greedy-fresh-2026-11-30/poll.sh` |
| 23810 (`router4-fresh-2026-12-05`) | New architecture trained from scratch: "Advisor" scorer with 4 rounds (each round with its own parameters, width 256), critic widened to 1024×3, unmasked, Gemini's GPU acceleration on; 2 GPUs, no target, trains until `STOP` is put | **Running (first segment).** Started December 5 at 16:34, GPU tests 135 passed; before 00:00 on December 6 it was checked at u2119 (139M decisions), measured on the cluster at 12.0 seconds per update, u2108 was pulled back and measured at −0.607 levels against DanLM | `bash .work/velocity-router4-2026-12-05/poll.sh` |
| Unmasked control (since December 4) | Same recipe and seed, but all the public play-type summaries are shown to the model; using HF and Modal credit | **Stopped manually.** On December 6 at 01:32, Modal `gz-unmasked` was stopped on the owner's decision (the unmasked route was settled, saving the margin for architecture validation), having run to about u32157, the latest retained checkpoint `u32116` (2.105B decisions) | Modal volume `gz-unmasked/run/keep/`; [Progress](../reports/greedy-fresh-u33728-2026-12-05.en.md) |
A "decision" is one play by the model and measures the amount of training. "u7316" means the model saved (the checkpoint) after update 7316.
Each segment runs at most 24 hours and hands over to the next automatically when done. Sync stops only after 4 hours of continuous failure (the time limit is checked only at the end of a failed sync, so it actually stops after about 4 hours 26 minutes at the latest); one stopped that way is not resubmitted automatically and must be resubmitted by hand. To make it stop, put a `STOP` file in the run directory on the server. [Launch record](../reports/greedy-fresh-run-2026-11-30.en.md)

Training that has stopped:

- **The full-actions run (November 29):** job 23393 started on November 30 at 01:21 and stopped at 08:04 because the sync to the home directory hung, preserving 2,334 updates (153M decisions). On December 4 the later-measured u2232 was rechecked: over 4,000 deals against DanLM it is −0.614 levels per deal [−0.651, −0.577]. The resume job 23440 was queued and, on the evening of November 30 on your decision, cancelled in favor of retraining from scratch; the checkpoints and scripts are kept. [Launch record](../reports/full-actions-run-2026-11-29.en.md) · [Evaluation review](../reports/recent-training-runs-2026-12-04.en.md)
- **The new recipe (November 27 run):** the second segment (job 23275) stopped on November 29 at 09:41 because syncing files to the server's home directory hung; the latest usable checkpoint is u7316 (479M decisions). The resume job 23376 was queued and cancelled on the evening of November 29 on your decision, the checkpoints kept. [How it stopped](../reports/from-scratch-run-2026-11-27.en.md) · [Cancellation](../reports/full-actions-run-2026-11-29.en.md)
- **The widened model (called the "large model" in old reports):** ran all 36,000 updates by November 26, final checkpoint u36000 (2.359B decisions), and was not trained further. [Record](../reports/large-decision-trunk-plan-2026-11-18.en.md)
- **The old mainline:** paused since November 17, stopped at u234993 (15.4B decisions). [Record at the time](STATUS_HISTORY.en.md)


### 3. Changes in the last week

- **November 30, retraining from scratch:** that day two things were added to training: the seats taken by old checkpoints (on average 1.5 per table, counting both opponents and partners) now play the move they score highest, where before they played by probability and were weaker by 0.33 to 0.37 levels; and when scoring, the position information of one play is computed only once (affects speed only). The seat of the model being trained still plays by probability, because that is the training data. You decided to train from scratch with these changes, job 23470 started that night at 23:31 and 23440 was cancelled. The effect on playing strength waits for this run's evaluation. [Launch record](../reports/greedy-fresh-run-2026-11-30.en.md)
- **November 30, cleaning the cluster home directory:** old checkpoints were kept at one per 100M decisions, 285 were kept (53 GiB), another copy was saved on the external drive and verified one by one; 2,845 (554 GiB) were deleted. Free space in the home directory went from 326 GB to 723 GB. The directory of the current job was not touched. [Record, Section 11](../reports/repo-reorg-2026-11-29.en.md)
- **November 29, full actions:** training by default lets the model choose all legal plays, a heart level card (wild card) played as a single or a pair can be declared as a small card, and during tribute refusal everyone can see who showed the big joker. No model has been trained with it yet and the effect on playing strength has not been measured. Job 23390 was then submitted; in the early morning of November 30 it was replaced by 23393, which carries the prediction head from the first step (see Section 1). [The change](../reports/play-support-review-2026-11-29.en.md) · [Launch record](../reports/full-actions-run-2026-11-29.en.md)
- **November 29, code cleanup:** deleted 182 files nobody used, 37.6% less code, with training, evaluation and old-model loading unaffected; they can be retrieved from commit `767f7f9` when needed. [Record](../reports/code-cleanup-2026-11-29.en.md)
- **November 29, organizing documents and code:** history records moved to `archive/`, `topics/` summaries added, the report index redone; evaluation commands no longer overwrite old results when no output location is given, seven small defects fixed, with no renaming and no change to the rules engine. Before and after the cleanup, scores and play choices on the same deals are identical bit for bit. During the cleanup six places were found where the rules document and the engine did not match, and that night you settled them one by one: four fixed in the document, one with a Python interface added, and two settings nobody reads to be deleted once the jobs finish. [Record](../reports/repo-reorg-2026-11-29.en.md) · [Document map](../README.md)
- **November 29, reading deals and replaying:** replacing one of our moves and replaying about 47,000 times found a weakness common to the three lines: in the second half of a deal, when it is their turn to lead, they choose the wrong type of play. [Record](../reports/decision-replay-review-2026-11-29.en.md)
- **November 29, trying to pick the return card:** choosing the return-tribute card with rollouts did not beat the fixed rule, so it is not wired into training. [Record](../reports/back-return-trial-2026-11-29.en.md)
- **November 27, new recipe trained from scratch:** six changes put in together, aimed at most units in the scoring part being unresponsive (never outputting, just occupying a slot); from the second segment a seventh was added, predicting who leads the next trick. At about 300M decisions it was −0.440 levels per deal. [Record](../reports/from-scratch-run-2026-11-27.en.md)
- **November 27, two checks:** no evidence was found that the old mainline stalled because it "got stuck" (learned nothing more after long training) or because of "checkpoints countering each other and going in circles" (smaller cycles cannot be ruled out); the bias caused by the evaluation method totals within 0.06 levels. [Stall](../reports/plateau-diagnostics-2026-11-27.en.md) · [Gap](../reports/gap-diagnostics-2026-11-27.en.md)


### 6. Next steps and what awaits your decision

**To be continued without needing your decision:**

- The November 30 run finished its 36,000 updates on December 5 at 16:34. Next, as usual, slim and back up the checkpoints; the final u36000 has been evaluated (see above).
- **The new architecture (the "Advisor" scorer) was submitted on December 5 on your decision (job 23810):** 4 rounds, unmasked, no training target, trained until you call a stop. The source is commit 6a78bd8, containing Gemini's GPU acceleration: two attention places in the scorer replaced with hand-written GPU programs (still 32-bit precision, weights and checkpoint format unchanged), and an auxiliary prediction computing only the move actually played (loss unchanged). Gemini ran a trial of 45 updates from scratch on 2 L40S: each update from 14.5 seconds down to 11.0 seconds, peak GPU memory from 32.6 GB down to 23.2 GB, no non-finite values; on the same card the current recipe takes 7.05 seconds per update, so the new architecture is about 1.6 times slower (2.07 times before the acceleration); on the cluster the current recipe takes about 9.6 seconds per update, so by proportion the new architecture takes about 15 seconds per update (extrapolated, not yet measured on the cluster). At the start, all the scorer's tests are run on the GPUs allocated. [Plan](../reports/loop-transformer-plan-2026-12-04.en.md)
- **Speed-up work and the next-generation Route A plan (updated December 6):** the three speed-ups of PR #16 (commit `33ace95`) completed the full verification on Modal 2× L40S: CUDA gate 134 passed 0 failed; on 23810's real checkpoint `u2108`, `--tf32` was rechecked and the values and gradients passed (0 non-tied flips among 8,453 multi-candidate decisions, gradient cosine >0.99997); the whole-step time went from 11.08 seconds down to **`8.52` seconds (23.2% faster / 1.30×, peak GPU memory 25.1 GiB, 0 non-finite values)**. A steady-state breakdown of `u2108` at long history (`prefix≈617`) shows that with TF32 on, `candidate_router` takes 47.8%, `private_decoder` 31.9% and `stream_encoder` 13.0%. The owner decided to start the next-generation **Route A (full original stream of this deal + high-dimensional per-seat summaries of past deals)** early, and to stop the Modal unmasked control to leave speed-test credit; Route A has been written as code and passed unit tests (branch `route-a-round-summary`, awaiting your merge; GPU-path tests have not been run, and training has not started). [Route A plan](../reports/route-a-round-summary-plan-2026-12-06.en.md) · [Speed topic](../topics/speed.en.md) · [Survey and decision](../reports/speed-diag-router4-2026-12-05.en.md)
- When no job needs resuming any more, delete the two settings in the rules engine that nobody ever reads (`pass_a_requires_owner`, `shuffle_limit`). It cannot be done now: touching an engine file means the running training can no longer be resumed.

**Awaiting your decision:**

- Whether to tell the cluster administrators about the "opening home-directory files stalls" problem: the root is in other people's jobs and we can only work around it; the evidence has been put in order. [Course of events and measurement](../reports/full-actions-run-2026-11-29.en.md)
- 170 GB of old files remain under our account in the training nodes' memory (139 GB for the old mainline); whether to check them and clear them.
- Whether to evaluate the widened model's final checkpoint u36000 (never evaluated).
- Whether to redo the "replace the earlier deals" check for the widened model (the external drive has to be connected); it has not been done for the new recipe either.
- Whether to keep training the widened model (no decision was found); the resume of the new recipe u7316 was cancelled on your decision, and it can be resubmitted if you want to restore it later.
- The plan to teach the gain from search to the model (search distillation) has been waiting for you since it was written on October 6. It relied at the time on "the benefit of search has not shrunk as the model gets stronger", and later measurements show it is shrinking (see Section 2). [Plan](../reports/search-distillation-plan-2026-10-06.md)
- Whether the model should learn tribute and return tribute: it has always followed fixed rules, and two attempts to learn or change them did not beat it. [Topic](../topics/action-set-and-botzone.en.md)

---

# 2026-11-19 to 11-29: Original STATUS.md before the rewrite

Updated November 29, 2026. For unfamiliar terms see the [glossary](../GLOSSARY.en.md).
Day-by-day records before November 19 are kept as they were in [STATUS_HISTORY.md](STATUS_HISTORY.en.md).

## In one sentence

The mainline model has been trained for 15.4B decisions and still loses slightly to DanLM (about −0.13 to −0.15 levels per deal),
and in the last few billion decisions it has not become stronger. Our judgment is that the bottleneck may be that the model's "decision part" is too small,
so from November 20 a larger new model has been trained from scratch: the first three segments ran normally to u12981 (about 851M decisions),
the fourth segment (22947) ended normally on November 23 at 06:19 at u17465; the fifth segment (22976) ended normally on November 23 at 17:56 at u21979 (1.440B decisions); the sixth segment (23009), after about 32 hours in the queue, started on November 25 at 01:45 and ended normally at 13:21 at u26459 (1.734B decisions, 73.5% of the target); the seventh segment (23150) started on November 25 at 19:28 and ended on November 26 at 07:04 at u31928; the eighth segment (23175) followed immediately, **and on November 26 at 15:40 finished all 36,000 updates (2.359B decisions); training is over, and no job of ours is running or queued on the server.**
On November 23 the first comparison evaluation was done: at the same 1.3B decisions, the new model is −1.01 levels per deal against DanLM, 0.36 to 0.38 levels higher than the old mainline's checkpoints at the same decision count,
and also 0.22 levels higher when converted to the same GPU time. It is still far from DanLM, and training continues.
The improved version of the old structure has been abandoned.

On November 29 a fix was made locally for under-declaring the same cards among the default training candidates. In an audited endgame, training, human play-choice and the original Botzone referee can all choose the same five cards declared as three 5s or three 9s; the former lets the partner go out directly. The average strength is yet to be measured. [Recheck through the actual entry point](../reports/play-support-fixes-2026-11-29.en.md)

On the same day, looking back from the original referee, it was also found that Botzone accepts a pure wild card declared down as a single or a pair, and before the fix the Botzone candidates reused house's level-card rank. In the same endgame, ♥7 declared as 5 lets the partner follow with a single 8. The default suit reduction in training also merges natural pairs whose public play records differ. [Reverse check and coverage](../reports/play-support-followup-2026-11-29.en.md)

A follow-up fix the same day passed the original-referee recheck locally. Training by default keeps all house card-face combinations and legal declarations; Botzone also keeps the pure-wild-card declared rank, the secondary rank of a full house, and the numbers of the physical cards actually played, and a single wild card with the same rank but different declared suits is treated as one declaration. The training candidates for 650 hands match Full item by item, and 39 whole deals on the original referee settle normally. The previous training weights have not yet been retrained with the new action set. [Candidates, public information and endgame recheck](../reports/play-information-2026-11-29.en.md)

A recheck the same day led to four more changes, two of which replace the previous paragraph's description of Botzone: the house rules now allow a wild card played as a single or a pair to be declared as a small card (before, only the Botzone entry allowed it and training could not choose it); who showed the big joker during tribute refusal entered the model's observation, with the input dimension unchanged; the Botzone entry no longer splits candidates by the numbers of the two decks, so the model input is consistent with training; and a full house using two wild cards as the pair counts as one play, with no secondary rank kept. Old weights were trained under the old rules and cannot be compared directly with evaluations under the new house rules. [Recheck record](../reports/play-support-review-2026-11-29.en.md)

On November 29 at 19:48 (Toronto time), job 23390, training from scratch with the new play set, was queued on Velocity, with the same configuration as the November 27 run and an expected start on November 30 at 03:05; when this was written it had not started and had no results. The resume job 23376 of the November 27 run was cancelled and the checkpoints kept. [Launch record](../reports/full-actions-run-2026-11-29.en.md)

On November 29 the code was also cleaned once: 182 files no longer referenced by any entry point in use were deleted (finished one-off diagnostic scripts, the old MLP PPO training, the old RunPod orchestration, and so on), and the code shrank by about 38%. Training, evaluation, the play side and old-model loading were all unaffected; scripts mentioned in old reports can be retrieved from commit `767f7f9`. [Cleanup record](../reports/code-cleanup-2026-11-29.en.md)

## 1. How strong the model is now

Mainly look at the level difference per deal in duplicate play against DanLM; a positive number means we win.

| Model | Training amount | Level difference per deal vs DanLM | Deals | Source |
|---|---:|---:|---:|---|
| m7 (u73780) | — | −0.334 | 4,000 | [October summary](../reports/strength-summary-2026-10-04.md) |
| u86800 | — | −0.312 | 4,000 | [October 15 record](../reports/main-gradient-blowup-2026-10-15.en.md) |
| **u195450 (strongest at present)** | about 12.8B decisions | **−0.131** | 20,000 | [November 17 report](../reports/main-u234993-danlm-2026-11-17.en.md) |
| u234993 (latest mainline) | 15.4B decisions | −0.154 | 20,000 | same |

- u234993 is 0.023 levels lower than u195450, with the interval [−0.044, −0.003] not containing 0. That is, the 2.6B decisions of extra training
  brought no progress, and even a slight regression.
- The single-deal win rate is about 47%. When winning and when losing, the average levels gained or lost are about the same, so the gap is mainly in **winning fewer deals**,
  not in tribute and not in the size of wins and losses.
- Adding search when playing (a few moves of temporary lookahead before playing) can raise strength by a further 0.08 to 0.3 levels, how much depending on the model.
  What runs on Botzone is the version with search.

The first two rows use 4,000 deals and the last two use another batch of 20,000 deals; different batches can only be compared roughly.

The new large model (trained from scratch, still early) against the old mainline's checkpoints at the same training amount, on the same batch of 20,000 deals, replayed on November 23:

| Model | Training amount | Level difference per deal vs DanLM | Single-deal win rate |
|---|---:|---:|---:|
| **Large model u19840** | 1.300B decisions | **−1.009** | 30.0% |
| Old mainline u19840 | 1.300B decisions | −1.388 | 23.4% |
| Old mainline u20264 | 1.328B decisions | −1.374 | 23.6% |
| Old mainline u26040 (the conversion point for the same GPU time) | 1.707B decisions | −1.226 | 26.2% |

- At the same 1.3B decisions, the large model is higher by 0.380 levels [+0.358, +0.401] (against u19840) and 0.365 levels [+0.344, +0.386] (against u20264).
- The large model trains more slowly. For the same GPU time, the old model could reach about 1.7B decisions; compared with that checkpoint, the large model is still higher by 0.216 levels [+0.195, +0.239].
- This run both enlarged the decision part and masked the card-counting information, and the early recipe of the old mainline also differs from today's, so this is a rough reference and cannot separate which of them took effect.
- For details see the [November 23 report](../reports/large-vs-old-1300M-2026-11-23.en.md).
- **Added test on November 25 (1.734B decisions, u26459):** the large model reached −0.766, win rate 34.7%, 0.244 levels higher than at 1.3B [+0.222, +0.266].
  It is higher than the old mainline's checkpoints at 1.707B and 1.804B by 0.460 [+0.438, +0.483] and 0.426 [+0.403, +0.448];
  converted to the same GPU time (the old mainline at about 2.3B decisions, −0.932) it is higher by 0.166 [+0.145, +0.189]. For details see the [November 25 report](../reports/large-vs-old-1734M-2026-11-25.en.md).
- **Second agreed comparison on November 27 (2.332B decisions, u35588):** the large model reached −0.476, win rate 39.3%, 0.290 levels higher than at 1.7B [+0.268, +0.313].
  It is higher than the old mainline's u35588 at the same decision count (−0.867) by 0.391 [+0.370, +0.413];
  converted to the same GPU time (the old mainline at about 2.9B decisions, −0.715) it is higher by 0.239 [+0.217, +0.261].
  The lead at all three checkpoints is clearly greater than zero, but it cannot be seen whether it is growing or shrinking. For details see the [November 27 report](../reports/large-vs-old-2332M-2026-11-27.en.md).

## 2. What is running now

As of November 25 at 17:37 (Toronto time).

| Job | What it does | Status |
|---|---|---|
| 23175 | New large model eighth segment (last segment, from u31928), 2 L40S, MPS on | **Completed**, November 26 07:04 → 15:40, reached u36000 (2,359,296,000 decisions), exited normally, no further segment submitted. Archived `archive/u36000.pt` |
| 23150 | New large model seventh segment (from u26459), 2 L40S, the first segment with MPS on | **Completed**, November 25 19:28 → November 26 07:04, reached u31928, exited normally |

- **Checked on November 27 at 04:19: training has all finished.** The logs of the seventh and eighth segments show no errors, MPS was started and shut down normally in both segments, and there was no queueing between segments.
  Median of the last 500 updates: sampling 2.93 seconds, learning 4.50 seconds; entropy 0.43, EV 0.76, KL 0.006.
  With MPS on, each update (median of sampling plus learning) went from 9.10 seconds down to 7.42 seconds, about 1.23 times faster; counted in wall-clock per segment, 9.32 seconds down to 7.63 seconds, about 1.22 times.
  This is a before-and-after comparison of two segments, not a simultaneous control, but the two segments' configurations differ only in MPS.
- The sixth segment `23009` ran to completion normally (November 25 01:45 → 13:21, after about 32 hours of queueing before it), from u21979 to **u26459**, archived `archive/u26459.pt`, the log has no errors, 0 GPU memory allocation retries, and it automatically resubmitted `23150`.
  Median of the last 300 updates: sampling 3.77 seconds, learning 5.38 seconds; entropy 0.44, EV 0.74, KL 0.009.
- The fifth segment `22976` ran to completion normally (November 23 06:21 → 17:56), from u17465 to **u21979**, archived `archive/u21979.pt`, the log has no errors, and it automatically resubmitted `23009`.
- Reason for queueing (checked November 24 at 10:20): all 3 GPUs were free, but we had used a lot recently and our fair share was lowest (0.024) among those queueing;
  another user's high-priority CPU job occupied 160 of the 216 CPUs. Asking the scheduler with `sbatch --test-only`, reducing the CPU request from 32 to 24 or 16 would not start any earlier either. No job was changed.
- November 24 at 13:00 checked again: the 3 GPUs were occupied by jobs of two other users (one with 2, one with 1), and the one with 2 reaches its time limit at 20:34 at the latest, after which it is our turn.
- November 24 at 23:27 checked again: it was not our turn at 20:34. Now all 3 GPUs are free, and what is blocking is the CPUs: of the 216, 194 are occupied by jobs that do not use GPUs
  (one user on a priority account holds 162, another holds 32), leaving only 22, and we need 32.
  Ahead of us there is also a 2-hour job of another user (2 GPUs, 109 CPUs), expected to start on November 25 at 10:34, and we are behind it at 12:35.
  In our priority, the fair-share term is only 2,381 points (that priority-account user has 80,952); the queue-time term is rising, now 12,272, with a maximum of 20,000.
  We also tried `sbatch --test-only` with fewer CPUs (22 or 16) and a shorter time limit, and the scheduler gave no earlier start time, but this trial is not very accurate for new jobs and cannot be taken as conclusive. No job was changed.
- November 25 at 01:15 checked again: 23009 was still queued, the reason changed to "waiting for resources", and the scheduler estimated a start at November 25 08:51 (this estimate changed again and is only a reference).
- November 25 at 01:15: MPS was added back to the resume script (MPS lets multiple processes on the same card use the card simultaneously rather than taking turns; the old mainline had it on in October, measured 9% to 13% faster then,
  and it was left out when the launch script was changed in November). Only the launch script was changed, not the training code. 23009 uses the old script saved at submission and is unaffected; **it takes effect from the next segment after 23009**.
  If MPS cannot start or errors out during training because of it, the script automatically falls back to continuing without MPS. How much faster it is on the large model has not been measured, and has to wait for that segment to run.
  Recorded at the end of the [large-model plan](../reports/large-decision-trunk-plan-2026-11-18.en.md).
- The previous segment (22976): 0 GPU memory allocation retries. Median of the last 300 updates: sampling 3.90 seconds, learning 5.62 seconds, about 9.5 seconds per update, 6,900 decisions/second;
  entropy about 0.47, EV about 0.73, KL about 0.007.
- The third segment `22929` ran to completion normally (November 22 07:08 → 18:44), from u8667 to **u12981** (about 851M decisions),
  archived `archive/u12981.pt`, and automatically resubmitted `22947`. `22947` ended on November 23 at 06:19 at u17465,
  archived `archive/u17465.pt`, and automatically resubmitted `22976` (started 06:21).
- The second segment `22912` ran to completion normally (November 21 19:32 → November 22 07:08), from u4327 to **u8667**
  (about 568M decisions), archived `archive/u8667.pt`, and automatically resubmitted `22929`.
- The first segment `22320` ran a full 12-hour segment normally (Toronto time November 21 03:52 → 15:27), advancing to **u4327**
  (about 284M decisions, 12.0% of the target), archived `archive/u4327.pt`. 0 non-finite values throughout,
  average wall-clock speed about **6,809 decisions/second**, per-rank peak GPU memory 4.36 GiB allocated / 4.93 GiB reserved
  (0 allocation retries), `obs_mask_prob` 1.0 throughout, entropy down from 1.56 to 0.57, EV up to 0.71.
- The automatically resubmitted `22906` exited 32 seconds after starting: the script's segment-start check reused the strict greater-than check from the segment end (`update <= min_update`),
  and falsely fired on `4327 <= 4327`. The local and remote `train-auto.sbatch` have been fixed (SHA-256 `65a80621…`,
  the segment start changed to `>=`, the segment end kept at `>`) and `22912` was submitted.
- The server currently has 3 L40S (it used to be 4), 1 of which is occupied long-term by someone else, so only 2 are used.
  22151 (the check of the new structure on GPU) passed on November 19: values agree, speed is 0.85 times that of the old structure, GPU memory 11.5 GiB.

Mainline training has been paused since November 17, stopped at u234993, with a `STOP` file placed in the run directory.

## 3. Two things in progress

### 3.1 A larger new model (trained from scratch, jobs 22320 → 22912 → 22929 → 22947 → 22976)

- **Why:** the current model has about 1.51M parameters, but the part that really decides which cards to play has only about 470K.
  Most of the rest is in the part that reads history, and diagnosis shows it barely influences play.
  DanLM has about 4M parameters, most of them in play scoring.
- **The new model:** the decision part is enlarged, the actor has 6.58M parameters in total (the critic has another 1.56M), and the part that reads history is unchanged.
  Randomly initialized, with no old weights loaded.
- **Difference from the draft:** the user decided to mask the card-counting information (`card_counter`) from the first step, on the grounds that these ready-made
  statistics spare the model from reading the history. So this run changed two things at once (enlarging the decision part, masking the card counter), and whether the result is good or bad cannot be separated into which of them took effect.
- **How to judge success or failure:** at about 1.3B and 2.3B decisions, compare with the old mainline's checkpoints at the same decision count on the same batch of 20,000 deals.
  If at 2.3B the whole interval of the difference is below zero, stop and review.
- **Result at 1.3B decisions (November 23):** the large model leads clearly, see Section 1 and the [November 23 report](../reports/large-vs-old-1300M-2026-11-23.en.md).
  Also measured whether it looks at earlier deals: with the earlier deals replaced by those of another match, the large model's play probabilities change by 7.7% on average, the old model's by less than 1%.
- **Added test at 1.73B decisions (November 25):** the lead has not shrunk, see Section 1. The check of replacing earlier deals was not done this time (the data is on the external drive, which was not connected then).
  This only shows that its play varies with earlier deals, not that this makes it play better.
- Plan, configuration and commit records are in the [large-model plan](../reports/large-decision-trunk-plan-2026-11-18.en.md).

### 3.2 Improved version of the old structure (`seq-cc-trick-np`): abandoned

- The original plan was to start from u234993, changing the part that reads history, masking the card counter, and changing the opponent pool. The short run 22156 exited 4 seconds after starting because the source package could not be found on the server,
  and was never trained. On November 20 the user decided to switch straight to the large model and no longer test this version.
- Recorded in the [November 17 report](../reports/sequence-decoder-nearest-pair-2026-11-17.en.md).

### 3.3 A new training from scratch (`large-fix-fresh-2026-11-27`)

**Update of November 29 at 16:27 (Toronto time):** the first segment 23254 completed normally at u5404; the second segment 23275 started at 04:19 today, stopped training at 09:41 because of an NFS sync timeout, and ended at 10:21 with exit code 4. The last sync log was u7401, and the latest checkpoint on NFS is u7316 (479M decisions, 20.3% of the target). Median of the last 100 updates: sampling 2.95 seconds, learning 5.66 seconds, entropy 0.493, EV 0.709, KL 0.0044; lead-prediction accuracy 65.0% (baseline 29.4%), no non-finite values seen in the synced metrics. The 64 MiB read/write check on the login node is back to normal. The user authorized resuming training, and **23376** has been submitted (2 L40S, 24 hours, waiting for Priority); at start it first verifies that the checkpoint left in the node's memory is not older than u7316, syncs and checks it first if it is newer, then resumes training with the original recipe; afterwards the original automatic-resubmission script is used. It has not started running yet, and the sync recovery on the compute node and the actual resume point are still to be verified. **Added test at 16:35: u7316 against DanLM −0.276, win rate 45.5% (3,997/4,000 deals valid); on the same deals +0.056 levels over u5404 [+0.010, +0.103], win rate +1.99 percentage points.** See [this training's report](../reports/from-scratch-run-2026-11-27.en.md).

Recorded November 27. **Training started at 08:36** (job `23254`, 2 L40S; the second segment `23255` is queued). The pre-training GPU checks all passed. It stops automatically at 36,000 updates (about 2.36B decisions), pure running time estimated at 3 to 4 days.

- **Why:** about 96% of the units in the last layer of the large model's scoring part are unresponsive (see the [November 27 diagnosis](../reports/plateau-diagnostics-2026-11-27.en.md)),
  and the normalization that fixes it can only be added by training from scratch. The user decided to train from scratch and to put in together the changes that can only be verified by training.
- **What was put in:** six switches: a 1% slope kept on the negative side of hidden units; normalization added to the scoring part and the critic; each candidate play annotated with "which cards remain after playing it";
  candidates visible to one another; the critic knowing whether the other three seats are old checkpoints; and the tribute information returned to the model. The remaining configuration and the random seed are the same as the existing large model.
- **How to judge:** compare checkpoints at the same training amount as the existing large model on the same batch of 20,000 deals. Stop only if clearly worse; a tie early on is no reason to stop.
  The effects of the six switches cannot be separated.
- **Five checks the same day:** clearing the history at evaluation costs the large model at most 0.06 levels; playing A did not lose anything; the 49 voided deals are small differences in the rules on the two sides;
  both the first half of a deal and the closing stage are losing points; opponents playing by probability in training are 0.33 to 0.37 levels weaker than when taking the highest score.
  For details see the [gap check](../reports/gap-diagnostics-2026-11-27.en.md).
- **Early result (one hour into training):** the new model at update 496 (32.5M decisions) is −0.993 against DanLM, win rate 32.3% (4,000 deals);
  the existing large model at the same number of updates is −2.294 and only reaches −1.009 at 1.3B decisions. In internal head-to-head the new model is 1.67 levels higher.
  This is the starting speed, not the final level; the contribution of the six switches cannot be separated.
- **At 300M decisions (about 10 hours of training):** update 4,588 is −0.440 against DanLM, win rate 42.4% (4,000 deals),
  indistinguishable from the existing large model's checkpoint at 2.33B decisions (−0.477 on the same deals), and still rising. The old mainline's best of −0.131 has not yet been reached.
- Plan, configuration, code and test records are in the [from-scratch plan](../reports/from-scratch-run-2026-11-27.en.md).

<!-- 3.3 end -->

## 4. Known problems and open questions

1. **The model hardly uses history.** Many diagnostics were done from October to November: replace the earlier deals' history and the model's play hardly changes.
   The attention of the history-reading part has long been "stuck". There are several guesses about the specific cause, none confirmed, and several fixes had no visible effect.
   For a summary see the [October 17 investigation](../reports/history-utilization-investigation-summary-2026-10-17.en.md)
   and the [November 12 diagnosis](../reports/history-root-cause-2026-11-12.en.md).
2. **The mainline no longer gets stronger.** No conclusion on the cause. Candidate explanations: the decision part is too small; the learning rate and entropy were never lowered;
   the old versions in the opponent pool are too similar. The current bet is on the first, that is, the large model of Section 3.1.
   On November 27 two other explanations were ruled out: the model did not "get stuck" (during the stall the unresponsive units hardly increased and the weights were still changing),
   and self-play did not "go in circles" (6 checkpoints, 15 pairs of matches, one strength number explains all the results; cycles of about 0.06 levels or more could be detected).
   Internal head-to-head and the match against DanLM show the same curve: after 8.5B decisions it fluctuates within about 0.03 levels.
   See the [November 27 diagnosis](../reports/plateau-diagnostics-2026-11-27.en.md).
3. **The last layer of the large model's scoring part hardly works (found November 27).** About 980 of the 1024 units never respond on 48 deals;
   a third were already shut off in the first 124 updates, and the number kept growing throughout training. Whether it drags down strength has not been measured, and the cause has not been verified. See Section 3 of the same report.
   The whole-model checkup (Section 4) found the same situation in the critic's last layer (362 of 512 unresponsive, still growing), and the first scoring layer and the middle two layers reading the public history are also closing.
4. **A larger model has never been tested for strength.** Previously sizes were only compared at very small training amounts such as 4M decisions.
5. **Tribute and return tribute still use fixed rules.** On November 29 u7316 was frozen, rollouts over sampled hidden cards alone were used to pick the return, and the score was then verified on the original deals. Returning to the partner, 55 deals, averages +0.011 levels over the rule; returning to an opponent, 64 deals, averages −0.050 levels. Both intervals span zero and do not reach the preset threshold for wiring into training. [Return-card trial and the straight connection point](../reports/back-return-trial-2026-11-29.en.md)

## 5. Tried but did not work

Each has a report on its own; only the conclusions are listed here, to avoid repeating them later.

| What was done | Result |
|---|---|
| Larger batch (4 times) | Does not get stronger |
| Enlarging the public-history part, enlarging the opponent pool (at 4M decisions) | Does not get stronger |
| QK-norm and other ways of fixing attention | Attention no longer gets stuck, but no stronger, and no better at using history |
| In search, using the hands the model guesses instead of random guesses | Cannot be told apart from random guesses |
| Lowering the learning rate | Slightly better internally, no visible difference against DanLM |
| Averaging several checkpoints | +0.097 near u86800, not tried again afterwards |
| Several speed-up changes (cache row-index reuse, pinned reduction, etc.) | Not faster, not adopted |

## 6. Next steps

- Large-model training finished on November 26 at 15:40 (u36000). Whether to keep training it, and which line to use, has not been decided.
- Both agreed comparison evaluations (1.3B and 2.33B decisions) are done, and the large model led in both. Not yet done: the check of replacing history (the external drive has to be connected), and the evaluation of the final checkpoint u36000.
- Training speed-up: the one-time timing was done at the start of segment `22929` (728 seconds, and then the formal training started normally). The biggest cost of the learning stage is synchronizing gradients across processes,
  2.10 seconds per update, 37% of the learning time; next is backpropagation at 1.80 seconds and the forward pass at 1.18 seconds. This only shows where the time goes; no speed-up change has been tried.
  The per-operation record shows that the lookups of the history-reading module are under a tenth of the learning-stage GPU time and are not the big part; a small CPU test on the evening of November 22 (job 22946) split the synchronization apart: summing across 8 processes takes about 1.45 seconds, the GPU copy about 0.33 seconds, and waiting for the slowest process about 0.3 seconds.
  Summing a different way in host memory is no faster on this server; to save this part the only ways are to have processes on the same card sum on the GPU, or to synchronize less often.
  On November 23 the user decided: these two changes are large and expected to be only a little over a tenth faster, so they are not done. The speed-up investigation stops here, and no training code was changed. Recorded at the end of the [large-model plan](../reports/large-decision-trunk-plan-2026-11-18.en.md).
- Looked again on November 25: no more place of the "small change, big speed-up" kind was found in the code. One thing was done: MPS was added back to Velocity's resume script (see Section 2), with the effect to be measured in the next segment.
  There is also an idea that has not been done or tested: gradient synchronization stays in host memory, but each process adds only 1/8 of a slice, estimated to save 1.3 to 1.5 seconds per update, awaiting the user's decision.
  After the next segment starts, two things should be checked: whether the log has `mps: on for 2 GPU(s)`, and whether each update is clearly below the current about 9.5 seconds.

## 7. Where to find details

| To find out | Where to look |
|---|---|
| What a term means | [GLOSSARY.md](../GLOSSARY.en.md) |
| How to train and evaluate, commands and parameters | [TRAINING.md](../TRAINING.md) |
| System design and research boundary | [DESIGN.md](../DESIGN.md) |
| Specific data of an experiment | [Report index](../reports/README.en.md) |
| Day-by-day progress before November 19 | [STATUS_HISTORY.md](STATUS_HISTORY.en.md) |

---

# Project orientation for agents

November 19: Velocity job 22095 passed 16 CUDA checks on each L40S, then
stopped at the legacy cold frozen replay. The largest candidate logp delta
was `1.2207e-4` against a `1e-4` limit. Choices and sampler RNG matched.
The eight-rank check, PPO throughput, card memory peak and fallback run were
not reached. Job 22092 separately exited before training with `KeyError: 'R'`
after passing its 10 parity tests. See the
[gate result](../reports/large-decision-trunk-plan-2026-11-18.md#11-velocity-门禁结果2026-11-19).

November 18 (implemented, local CPU checks passed): the opt-in wider decision
path keeps the public stream at width 128, adds a 512-wide private encoder and
a residual `640->1024->512` state trunk, and scores candidates through
`640->1024->1024->1`. The target actor has 6,578,150 parameters with the
auxiliary heads and the critic has 1,555,969. Legacy fingerprints, CPU cache
and PPO checks, save/resume, CPU DDP and evaluation smoke checks passed. See
the [implementation record](../reports/large-decision-trunk-plan-2026-11-18.md#9-实现记录2026-11-18).
CUDA numerics, throughput, memory and playing strength are unmeasured.
The authorized two-L40S gate is queued as job 22095 in an isolated directory.
Its [submission record](../reports/large-decision-trunk-plan-2026-11-18.md#10-velocity-门禁提交记录2026-11-18)
records the benchmark and fallback settings. The queue receipt contains no results.

November 18: Velocity job 22092 replaced 22087 before it ran. The scheduler
released the new two-L40S job to the queue for the 40,000-update
`seq-cc-trick-np-u234993` run. It enables all three rollout options for the
first production update if CUDA replay and two eight-rank PPO updates pass.
If the optimization checks fail, the segment uses its baseline configuration.
The [submission record](../reports/velocity-rollout-optimizations-2026-11-18.md#作业-22092-替换-22087)
identifies the source and launch script.

November 18: Three rollout optimizations are available as opt-in training and
resume flags. On frozen 22087 weights, the learner decoder K/V cache and compact
snapshot projections together improved local CPU collection throughput by 19.0%
over four trials per arm. Velocity CPU job 22090 passed the frozen replay and
resume checks. Velocity full PPO throughput and GPU memory for the new
combination remain unmeasured. See the
[implementation and validation record](../reports/velocity-rollout-optimizations-2026-11-18.en.md).

November 18: The experimental `card_counter` mask now retains the current
trick and the remaining-card counter. It retains 545 observation dimensions
and masks 1,304. Velocity job 22087 replaced 22048 before it started and
queues the revised mask in `runs/seq-cc-trick-np-u234993`. The November 17
entry below describes the original submission. See the
[training guide](../TRAINING.md) for the current configuration and the
[deployment record](../reports/sequence-decoder-nearest-pair-2026-11-17.en.md)
for the replacement's source identity and validation scope.

November 17: [multi-layer sequence decoder, card-counter masking and nearest-pair archive](../reports/sequence-decoder-nearest-pair-2026-11-17.en.md)
implemented opt-in `PrivateCrossDecoder` (per-head QK-norm, multi-slot queries,
relative seat/round/step biases), `card_counter`/`private_only` observation
masking with PPO-consistent warmup, offline checkpoint migration
(`train.history_sequence_migrate` + `--init-checkpoint`), merged snapshot
inference/encoding support, and `nearest_pair` population archiving with a
persistent stratified multi-round behavior probe. Local suites (87 C++, 1,764+
Python, snapshot revision verification), Velocity CPU preflight/migration job
22039 (`u234993` -> `u234993-seq-cc-np.pt`, heldout TV 0.00262, 0% one-hot
saturation), and L40S CUDA parity/DDP smoke checks (22040, 22049) passed after
allowing Tier-2 1-ULP float tolerance on CUDA strided paged KV; 2xL40S training
job 22048 is queued (`runs/seq-cc-np-u234993`). Full 2-GPU throughput and
playing-strength gains remain unmeasured; paused `runs/main` is unchanged.

November 17: Main training paused on Velocity at the user's request. The
queued continuation 22000 was cancelled before starting, and the main run's
`STOP` marker was set. The durable u234993 checkpoint from job 21968 was
verified by SHA-256. See the [paired DanLM evaluation](../reports/main-u234993-danlm-2026-11-17.en.md).

November 15: [public-history identification and layer diagnostics](../reports/history-identification-2026-11-15.en.md)
completed 8,000 frozen rounds, 48 diagnostic fits, three fit audits and a fresh
160-history conditional-opportunity test. Public policy likelihoods recover
79% of known-identity prediction benefit after three rounds; a reference using
only publicly determined opponent hands recovers 67% without hidden-hand Monte
Carlo. Raw-token and all tested frozen-layer/readout probes fail to generalize,
so no single encoder/attention layer is uniquely implicated. Publicly reconstructed
choice opportunities plus a frozen u195450 reference recover a small 4.56% after
ten rounds on new histories. Some posterior Monte Carlo remains unstable; no
playing-strength or unique reward/capacity cause is established. Main unchanged.

November 15: [frozen filtered-pool identity oracle](../reports/filtered-identity-oracle-2026-11-15.en.md)
completed 192 independent roots and two sets of 128 hidden worlds per root.
Same-hand policies differ: weighted pair top-action disagreement is 7.80%.
After uniform hidden-hand averaging, known identity still improves independent
prediction by Brier 0.000869 for full actions / 0.001415 for 11 action types;
both paired 95% intervals exclude zero. Only 6.2% / 11.9% of same-world
full-information identity benefit remains. This is a neutral-prefix, node-assigned
identity diagnostic, not natural-history identification or playing-strength
evidence. All models remained frozen; no main training changes.

November 14: [u195450 next-opponent prediction: reader structure x capacity](../reports/history-next-prediction-2026-11-14.en.md)
completed 54 offline fits and 320 fresh test matches (957 prediction points).
Matched reader budgets of about 68k/134k parameters did not establish a benefit
from correct history. Original small/large and improved small select zero-history
residuals; improved large scores Brier 0.480992 versus current-only 0.479400,
with paired intervals crossing zero. The identity reference is also inconclusive.
All four fit training data but generalize poorly; this does not establish history
uselessness or rule out whole-model capacity limits. No main training changes.

November 14: [u195450 reader head, query and aggregation controls](../reports/history-reader-mechanism-2026-11-14.en.md)
completed 78 isolated CPU runs and 320 fresh test matches. Removing diagnostic
head death restores normalized-reader gradients but does not fix full-history
retrieval; query variants score about 51–52%. Explicit public seat/round masks
raise attention retrieval to 67.48%. With matched parameters and only match-level
fact supervision, nonlinear-before-mean scores 82.07% versus 64.23% after-mean;
nonlinear-before-max reaches 94.74%, falling to 49.74% on mismatched history.
This supports addressing and aggregation bottlenecks for public fact retrieval,
not improved strategy or playing strength. No main training changes.

November 14: [u195450 public-history fact decoding and reader learning](../reports/history-answer-learnability-2026-11-14.en.md)
reuses the filtered trajectories in isolated CPU diagnostics. Token-wise decoding
recovers previous-round facts from the final encoder at 95.31% balanced accuracy;
native reader/state probes remain near 50%. Frozen-encoder/query reader training
scores 50.05% for native and 51.67% for Q/K-normalized copies, without a reliable
paired gain. Normalization improves gradient availability but a diagnostic-head
optimization issue limits negative learning claims. No main training changes.

November 13: [u195450 / pinned current filtered-pool history diagnostics](../reports/filtered-history-diagnosis-2026-11-13.en.md)
completed 1,280 four-round matches and 82,560 frozen score-round branches on
20 snapshots from u196664. Known identity improves same-deal behavior prediction,
but tested public-history probes do not recover that benefit; independent
decision-return gains remain unresolved and selection estimates are unstable.
A fixed reader vector changes 2/960 heldout greedy actions. One rare CPU
cache/recompute numerical discrepancy qualifies the earlier small-sample parity
result; native cached activations were used. No main training changes.

November 12: [u184140 / u195450 history-use root-cause audit](../reports/history-root-cause-2026-11-12.en.md)
found saturated private Q/K selection and nearly constant history readout on
48 freshly collected match trajectories. Q/K gradients were zero on all six
audited minibatches; diagnostic normalization restored nonzero gradients.
Replacing the readout with one mean vector changed 4/1,953 cross-round greedy
actions. Current-weight CPU cache checks passed. This establishes sampled
mechanisms, not a trained remedy or improved history-based strength; main unchanged.

Documentation review: October 6, 2026. This is an index of recorded status,
not a live-job dashboard or authorization to run experiments. Verify current
code, checkpoint identity and external state for the task at hand.

October 25–26 Velocity operations: [node-local staging and GPU allocation](../reports/velocity-nfs-staging-2026-10-25.md).
Jobs on `max-compute-11` run from a `/dev/shm` env built from the internet. A guard
fails a job that would import Python, torch or native libraries from NFS `/home`,
or that sees GPUs outside its SLURM allocation. League and next-coef arms moved
mid-run from two GPUs (own card plus an unscheduled shared card) to one card each;
compare segments across that switch only with annotation. Implemented and measured;
no strength claim.

October 17 synthesis: [complete history-utilization investigation report](../reports/history-utilization-investigation-summary-2026-10-17.en.md)
connects the QK-norm audit, bounded short PPO, full-match and public-only prediction
studies, content swaps, fusion diagnostics, and training/fault evidence. It records
the u77500 resume correction and separates measured findings from unresolved
capacity/training hypotheses. Documentation only; no new experiment or adoption.

October 17 decision-value pilot: [bounded CPU result](../reports/history-decision-value-2026-10-17.en.md)
completed 8 fresh own-hand information sets and 2,880 frozen score-round branches,
averaging compatible hidden deals before action selection and using independent
evaluation deals. Identity-informed Q selection gains −0.00521 PPO round return
(exploratory root-bootstrap 95% interval −0.14844 to +0.10417); the near-uniform
public-history posterior selects the same action as the prior in all 32 cases.
Native greedy FULL/ROUND choices also match, despite nonzero probability changes.
Six selection worlds per action leave substantial Q selection noise; this does
not establish that identity has no decision value. Prioritize a reproducible
positive-value task before PPO adaptation; no native/history4 or norm16 training.
With a fixed calibration mean, history4 is absorbable into out_proj and tests
learnability/optimization rather than increased policy expressivity. Main unchanged.

October 17 expanded Q check: [CPU stability and independent value replication](../reports/history-decision-stability-2026-10-17.en.md)
completed 40,960 rounds on the same eight roots/candidate sets. Independent
64-world replicas agree on identity top actions in 46.88% of contexts and pairwise
rankings in 66.09%, below the descriptive stability gate despite reduced Q noise.
Choices pooled over 128 worlds were sealed before another 128 evaluation worlds:
identity gain +0.03467 (fixed-root paired-world 95% interval −0.02246 to +0.09106),
public posterior +0.01099 (−0.00244 to +0.02466; only one changed action).
Neither establishes positive decision value or stable optimal selection; these
are reused opening roots, not unseen-context confirmation. Source/checkpoint and
choice seals verified, 19 related tests pass. No PPO or main model changes.

October 17 larger fixed-root check: [512/512/1024-world CPU result](../reports/history-decision-precision-2026-10-17.en.md)
completed 327,680 score-round branches with at most four single-threaded local
CPU workers. Identity top1/ranking agreement is 46.88%/78.75%; 84.38% of
contexts have both cross-choice gaps within 0.1 round return. Q noise decreased,
but strict ranking remains below the descriptive gate. After sealing pooled1024
choices, independent evaluation gives identity −0.00076 (fixed-root 95% interval
−0.01227 to +0.01102); public posterior never changes the prior action.
Retain the post-hoc recheck: previous pooled128 identity choices still gain
+0.02356 over their weaker old prior on the new evaluation worlds, but their
absolute return remains below the new type-blind prior. Type-matching controls
remain inconclusive. Thus no established identity benefit beyond the stronger
new prior, not a claim that identity is valueless. All raw returns/seals/source
identities verified, 23 related tests pass. No PPO, extra budget or main change.

October 17 new midgame task search: [opponent-sensitive task screening](../reports/history-opponent-sensitive-tasks-2026-10-17.en.md)
completed 64 generated rounds and 144,000 local CPU score branches within the
preregistered 327,680 ceiling. Public-policy disagreement prefiltered 32 distinct
source-round nodes; crossfit screening selected six, then sealed pooled512-world
choices before independent512-world confirmation. Identity win gain is −0.6755pp
(fixed-root paired-world 97.5% interval [−1.2288, −0.1302]pp); type alignment
against the same action mixture is −0.0529pp with an interval crossing zero.
Identity gate failed, so the separate history evaluation was not run; the sealed
posterior also never changes the prior action. This controlled midgame hand-redraw
and type-assignment task is not natural-match conditional inference. No established
positive-value acceptance task, extra sampling, PPO, GPU or main-model change;
22 related tests and raw-array/source/checkpoint/choice-seal audits pass.

October 17 identity-loss diagnosis: [Q noise versus opponent response](../reports/history-identity-diagnosis-2026-10-17.en.md)
completed a fixed 368,640 new local CPU branches on the same six roots: fresh1024
estimates, pooled2048 choices sealed before fresh2048 evaluation. The legacy512
identity policy still loses −0.3316pp on new worlds; several originally positive
Q gaps reverse. The refined identity policy improves absolute win probability by
+0.5778pp over legacy (descriptive paired 95% interval [+0.3621,+0.7894]pp).
Its gain over its stronger blind prior is +0.1648pp (paired-world 97.5% interval
[−0.0773,+0.4008]pp), while correct type matching versus the same marginal action
mixture gains +0.2991pp ([+0.1490,+0.4491]pp). Thus wrong finite-sample action
choices explain the loss; opponents are not wholly response-equivalent, but a
reliable advantage beyond the blind prior remains unestablished. The conservative
95% candidate-limited oracle upper bound is 3.627pp, so practical identity value
above 2pp is not ruled out. All chunks, reused-data/source/checkpoint hashes,
choice seals and summaries verified; 29 related tests pass. No budget extension,
PPO, historical-input experiment, GPU or main-model change.

October 17 planted-habit oracle value: [one-step value of knowing z](../reports/history-habit-value-2026-10-17.en.md)
gave the true style of the Sept 30 habit pack (u2623 + z*b*f logit tilt) to a
rollout planner on 23 fresh nodes, 759,808 local CPU branches. For the phase-1a
pack (lead_single b=1) the upward-biased plug-in value is +0.02pp round win; even
pass b=4 is +0.27pp, with cross-fitted gains crossing zero for every style.
Opponent types do change relative action values (pass b=4 interaction RMS 3.25pp)
but rarely the best action. The 1a ORACLE null is therefore most simply explained
by near-zero one-step value; whole-round cumulative value is not measured.

October 17 planted-habit whole-round value: [late-round oracle vs type-blind search](../reports/history-habit-round-2026-10-17.en.md)
searched every observer-team decision once some seat holds <= 10 cards, with paired
oracle-z and 50/50-blind planners on the same deals. Over 201 complete deals per
style (prefix 0-200; plan was 800, cut by the $2 Vast budget and local load),
pass b=4 gains +8.96pp round win [+1.99, +15.92], while the phase-1a pack
(lead_single b=1) gives +1.49pp [-3.48, +6.47]. Multi-step targeting is valuable
for a strong habit even though one-step value was +0.27pp; the 1a pack remains
inconclusive. Spent $1.76 on Vast CPU instance 56445523, destroyed. No training.

October 17 habit identifiability (stage 0a of the [habit attention plan](../reports/habit-attention-ab-plan-2026-10-17.en.md)):
[ideal-observer posterior](../reports/habit-identifiability-2026-10-17.en.md) over 64 matches per
style. pass b=4 is identified within the current round (ROUND posterior 0.948 in the
first half of rounds 2+), so FULL vs ROUND cannot test cross-round reading with it.
The preregistered rule selects pass b=1 (ROUND 0.691 / FULL 0.983) and bomb b=2
(0.747 / 0.975); their cross-round decision value (stage 0b) is unmeasured.
No training, local CPU only.

October 18 stage 0b: [cross-round decision value](../reports/habit-crossround-value-2026-10-18.en.md),
700 matches per style (CPU 0-198, RTX 4090 199-699 with the batched engine, $0.50).
Late-round full-history minus current-round-posterior planner: pass b=1 -0.57pp
[-2.71, +1.57], bomb b=2 0.00pp [-1.43, +1.29]. Weak habits need memory but are
worth ~nothing; strong habits are worth targeting but visible within one round, so
stage 1 should not start on single-axis tilt opponents. The batched VecEnv /
shared-prefix rollout engine ([design](../reports/batched-rollout-design-2026-10-18.en.md))
reproduces team_rollout bit for bit on CPU and CUDA; ~1,900 vs ~68 matches/hour.

October 18 Stage 1 design correction: [revised diagnostic plan](../reports/habit-attention-ab-plan-2026-10-17.en.md)
splits a two-arm pass b=4 exploitation check from a conditional-habit screen, then
permits ORACLE/FULL/ROUND only after independent public-information and decision-value
gates. The proposed first habit caps strong endgame-response tilts at one opportunity
per opponent seat per round; it has not been implemented or measured. The historical
+8.96pp compares oracle with a fixed 50/50-blind planner, not ROUND, so equal learned
ORACLE/ROUND strength alone cannot diagnose PPO/fusion failure. Source inspection also
shows the old likelihood diagnostic conditions on the opponent's actual hand/legal set;
its posterior is privileged, not an implemented public-history estimator. Existing 0a/0b
numbers remain historical instrument results. Matched-context oracle input, conditional
rollouts and public posteriors remain implementation gates; no new training or compute.

October 18 fusion arm: [split private fusion and habit A/B plan](../reports/fusion-split-habit-2026-10-18.md).
Opt-in `private_fusion=split` (q_proj reads `attention_norm(q)`; `state = LN(q) +
reader_norm(r)`), default `sum` bitwise unchanged; with `private_qk_norm=qk` it is
the tested arm. u2623 converts with a calibrated reader gain (c = 0.140; starting
policy TV mean 0.0073 vs 0.030 for a zeroed reader; no one-hot heads). The protocol
and Vast kit are sealed for FULL-legacy / FULL-split / ORACLE on pass b=4, 2 shared
seeds × 40M decisions each. Pass b=4 is visible within a round, so this tests reader
use, not cross-round memory. Not launched (credit $2.19 vs ~$21.6 worst case); no
training result; main lineage unchanged. October 19: moved to Velocity (1 L40S/run,
dated protocol amendment); gate 8040 + jobs 8041-8046 queued, main job 7973 held
until they finish. October 20: four FULL runs finished cleanly at 611 updates; ORACLE
runs training; CPU-only evaluation on Velocity (amendment 2026-10-20) and the automatic
7973 release are armed in an on-cluster coordinator; no evaluation result yet.

## Baseline and documented readiness

- Main route: randomly initialized public-history Transformer, self-play PPO,
  current/past Transformer population. Existing MLPs and DanLM are evaluation
  baselines. See [DESIGN.md](../DESIGN.md) and [agent rules](../../AGENTS.md).
- Sequence training, resume/population, history-aware evaluation and cache
  paths have implementation receipts. See [TRAINING.md](../TRAINING.md) for
  operations and [TRAINING_EVIDENCE.md](TRAINING_EVIDENCE.md) for limits.
  T0--T8 in [STAGE_C_TODO.md](STAGE_C_TODO.md) are original milestone IDs.
- The [strength summary](../reports/strength-summary-2026-10-04.md) includes the
  u20264 curve, October 5 search measurements and the October 6 m1/m2
  milestones (m2 u35588: -0.869 plain, -0.77 with search), and on October 8 m3
  u43276 (-0.665; search gain +0.13 on 800 deals) and m4 u50840 (-0.546), and on October 12 m5 u58528 (-0.497), m6 u66092
  (-0.425) and m7 u73780 (-0.334; -0.224 with search, gain +0.08 [-0.01, +0.17] on 800 deals). It is a dated summary, not
  a statement of today's latest checkpoint. The October 6
  [distillation plan](../reports/search-distillation-plan-2026-10-06.md) also
  references m1/u27900; verify its artifacts before selecting that model.
- [Botzone search deployment](../reports/botzone-search-2026-10-04.md) records a
  separate platform package and deadline-limited search. Its ladder sample
  and budget cannot be substituted for offline search evidence.
- October 18, 2026 [training throughput refactor](../reports/training-throughput-refactor-2026-10-18.md):
  public-event batching, batch KV reservation and shared gradient reductions
  have local CPU component measurements and exact original-revision PPO/resume
  fingerprints. The private CUDA math-SDPA safeguard now covers every private
  route. Full Python/native/oracle suites passed; complete CPU update gains are
  small and variable. Target CUDA acceptance/throughput and production adoption
  remain unrecorded. See the report's committed evidence and limitations.

## Research directions and unresolved work

| Direction | Recorded state / next evidence needed |
|---|---|
| Continued training and auxiliary heads | [Experiment review](../reports/experiment-review-2026-10-04.en.md), [auxiliary heads](../reports/aux-heads-2026-10-02.md): distinguish lineage progress from multi-seed causal evidence |
| Evaluation reliability | The October 4 review identifies external-adapter exclusions and paired-record gaps. October 18 ([receipt](../reports/paired-eval-checkpoint-average-2026-10-18.md)): per-deal arena records, `eval.paired` and `train.checkpoint_average` implemented and tested on synthetic checkpoints only; no real checkpoint or DanLM measured. The cause of the mini-ladder `their_choice_missing` exclusions is a static hypothesis (wild cards declared below the level rank), not yet checked against data |
| History use and opponent diversity | [History ablation](../reports/history-ablation-2026-09-29.en.md), [diversity proposal](../reports/opponent-diversity-plan-2026-10-03.md); earlier-checkpoint findings do not establish current history dependence |
| Planted-habit diagnostic | [Stage 1 revision, October 18](../reports/habit-attention-ab-plan-2026-10-17.en.md): two-arm exploitation check, then sparse conditional-habit/public-information/value gates before three-arm training; design only. [September 30 phase 1a](../reports/history-habit-phase1a-2026-09-30.en.md) remains historical, separate-lineage evidence |
| Cheaper search | [Fused search design](../reports/fused-search-design-2026-10-05.md): explicitly design only, no implementation or measured gain claimed |
| Search distillation | [October 6 plan](../reports/search-distillation-plan-2026-10-06.md): proposed; distinguishes offline Stage 1 from a Stage 2 design-boundary amendment |
| Learned tribute / back-tribute | Exchanges still use the fixed `tribute_bot` heuristic (DESIGN 1.3). [October 6 brief](../reports/tribute-learning-brief-2026-10-06.en.md): open question for outside advice; paired DanLM data show different back-tribute choices but no measurable loss on tribute deals; the September 21 [A2 attempt](../reports/M2-A2.md) was negative |
| Variance reduction / Q-boost | [VRPO design](../reports/vrpo-design-2026-10-04.md), [experiment review](../reports/experiment-review-2026-10-04.en.md): proposals/exploratory evidence, not demonstrated main-lineage gains |
| Runtime optimization | [PERF_TODO.md](PERF_TODO.md): implemented paths, measured scopes and remaining verification |

October 13 runtime evidence: [isolated stack A/B](../reports/training-stack-ab-2026-10-13.en.md)
measured page-span complete-PPO throughput +10.28% on 2 L40S / 8 ranks,
with real-rollout parity passing. Production's 4 GPU layout remains unverified;
the main configuration is unchanged. Learner rollout projection failed its
numerical gate, so its performance measurement is diagnostic only.

October 13 startup incident: the next main slice stopped after repeated CUDA
initialization failures, including uncorrectable ECC errors with MPS off.
Current source identity passes. The bounded health check confirmed 3 of 4 allocated GPUs usable; page-span
complete-PPO throughput improved 8.50% on those 3 L40S / 8 ranks, with rollout
parity passing. Four healthy GPUs remain unverified and main training is not
restarted; its configuration remains unchanged. See the dated
[incident and validation record](../reports/training-startup-ecc-2026-10-13.en.md)
for evidence and pending work; this is not a live queue status.

## Contract versus dated proposals

`DESIGN.md` is the September 25 baseline design; later test-time search and
multi-rank engineering have dated receipts. Its deferred-work list describes
that baseline, not a claim that those components are absent today. This
organization pass does not approve a new training signal or rewrite the
research contract. Use the distillation plan's explicit boundary discussion
for that proposed extension; do not infer approval from this index.

## Navigation and maintenance

[Documentation map](../README.md) · [All reports](../reports/README.en.md).
Update this page when recorded readiness or direction changes, linking the
owning source and its limits. Keep checkpoint and job claims dated; do not
copy a historical budget or an old session's authorization into a new launch.

October 13 follow-up [projection experiment](../reports/training-stack-next-2026-10-13.en.md):
packed valid-token projection passed CUDA parity, but PPO stopped at update index 97
on a non-finite gradient norm. The completed subset showed no speed gain; this
candidate is not ready for adoption. Main configuration remains unchanged.

October 14 gradient diagnosis: [7220 results](../reports/training-gradient-diagnosis-2026-10-13.en.md)
confirmed finite actor gradients overflowing the FP32 norm on the page-span base arm
(3 healthy GPUs, 8 ranks, 94 completed updates). Rank 1 already had a huge local
backward gradient; outcome-loss replay showed the largest component gradient.
The operator-level cause remains unresolved; this is not a successful repair or
throughput result. Main source/manifest unchanged; no new experiment submitted.

October 14 follow-up: [rank 1 fixture replay](../reports/training-fixture-backward-2026-10-14.en.md)
reproduced the outcome loss on CPU with normal gradients, but device/version differ.
Isolated job 7323 compares CUDA default/math SDPA and repeatability before any repair
or cache/reduction benchmark. Main configuration remains unchanged.

October 14 update: [7323/7324 fixture evidence](../reports/training-fixture-backward-2026-10-14.en.md)
localized erroneous gradient amplification to masked efficient SDPA backward on
PyTorch 2.11.0+cu128 / L40S. A grad-enabled private-attention math fallback passed
fixture finite-gradient and 1e-4 candidate/chosen-logp gates. Job 7325 now tests
120 full PPO updates on the isolated repaired baseline before cache/reduction
optimization; production remains unchanged and no new speedup is claimed.

October 14 stability result (supersedes the pending 7325 status above):
[7325](../reports/training-fixture-backward-2026-10-14.en.md) completed 120 full PPO
updates on every one of 8 ranks / 3 healthy L40S; gradient metrics were finite
and per-update parameter checksums passed. This is bounded stability evidence.
[7366 cache/reduction comparison](../reports/training-cache-reduce-2026-10-14.en.md)
is submitted and pending resources. It gates real-rollout/cache parity and
reduction equivalence before two separate full-PPO A/B tests against the repaired
page-span baseline. No new speedup measured; production remains unchanged.

October 14 final 7366 result (supersedes pending status above):
[cache/reduction evidence](../reports/training-cache-reduce-2026-10-14.en.md) passed
rollout and reduction parity; both stages completed 8 ranks × 120 updates on
3 healthy L40S. Against repaired page-span baselines, cache throughput +1.23%
(paired block 95% interval +0.18% to +2.19%); pinned host reduction −1.02%
(interval −2.68% to +0.68%), no demonstrated gain. 114 files verified and local
analysis matches remote. No combined test or main-lineage adoption; production
source and manifest unchanged. This round is closed, with no new job submitted.

October 14 user-directed follow-up: retain cache optimization only in the
isolated baseline; do not adopt pinned host reduction. [7392 encoding/wait
diagnosis](reports/training-encode-wait-2026-10-14.md) is submitted to the existing
cluster, with passive arrival traces and a separate synchronized diagnostic.
No new speedup claim and no main-lineage changes.

October 14 evening: [7392 diagnosis](../reports/training-encode-wait-2026-10-14.en.md)
completed on 3 healthy L40S; all 8 ranks finished passive 40 / sync 32 updates,
119 files SHA-verified. Synchronized rollout cache/collation averages 0.997s,
learner public forward 0.250s with 22.41% token-slot padding. Passive reduction
arrival spread averages 16.64ms (p95 48.57ms); this does not establish a causal
rank/GPU imbalance or a speedup. Next target is incremental cache internals;
keep cache optimization, reject pinned reduction. Main identity/manifest unchanged;
no new job, diagnostic monitor paused on closeout.

October 14 follow-up: [7452 cache internals/reuse](../reports/training-cache-reuse-2026-10-14.en.md)
is submitted under user authorization. It profiles append/gather/metadata and
then gates exact append-row-index reuse within one encode call before full PPO
ABBA. Local CPU coverage passed; CUDA parity and speed remain unmeasured.
Main unchanged; rejected pinned reduction stays disabled.

October 14 final [7452 result](../reports/training-cache-reuse-2026-10-14.en.md):
CUDA parity passed; all 8 ranks completed 120 PPO updates on 3 healthy L40S.
Index reuse throughput −0.435% (paired 95% interval −1.301% to +0.369%), no
proven gain despite 50.79% candidate gather hits. Do not adopt this candidate;
retain previous index_select. Profile points to append (ordinary 0.626s,
merged 0.408s inclusive) over final memory gather (0.086s), with nested timing
and synchronization caveats. 113 files verified; local analysis matches remote;
main identity/manifest unchanged. No new job; monitor paused on closeout.

October 14 user-directed [append detail diagnosis](../reports/training-append-detail-2026-10-14.en.md):
7457 submitted; retain index_select, reject row-index reuse and pinned reduction.
Event and synchronized probes split event preparation/KV/attention/FFN. No new
candidate yet. Stop if no clear actionable bottleneck; do not keep profiling.
Main unchanged, existing cluster only.

October 15 closeout: [7457 append detail](../reports/training-append-detail-2026-10-14.en.md)
completed both 8×32 stages on 3 healthy L40S; 103 files verified. Attention is
the largest measured leaf (~0.367s/rank/update in event and sync diagnostics),
but no clear removable/reusable work supports a new optimization. Per user stop
condition, stop exploration: no new candidate/job/profile. Keep prior isolated
index_select only; main identity/manifest unchanged. Monitor paused on closeout.

October 15 main-lineage incident and restart: [gradient blow-up report](../reports/main-gradient-blowup-2026-10-15.en.md).
The main run's actor gradient norm exploded during u74484–77584 (masked efficient
SDPA backward on L40S), degrading the auxiliary heads; it caused the u77585 stop.
Main training resumed October 15 (job 7464) with the math-SDPA fix, index_select
cache gathers, page-span and a per-GPU health probe that skips the ECC-faulty card;
source identity rebuilt with `--allow-source-change`. Measured vs DanLM (4,000 deals):
m8 u81344 −0.376 [−0.414, −0.340], u86800 −0.312 [−0.350, −0.277] (m7 −0.334);
the model recovered, no rollback, and u86800 versus m7 is within error. This
supersedes the "production unchanged / not restarted" statements above for the main run.

October 16 bounded diagnostic: [QK-norm three-arm 500M mechanism audit](../reports/qknorm-mechanism-2026-10-16.en.md) verified all arms at u94488 / +503,840,768 decisions with matching checkpoint, evaluation and runtime-source hashes. CPU math probes on the original fixture plus 576 fresh frozen-policy decisions show qk-both avoids extreme one-hot saturation and restores Q/K outcome gradients, while queries remain highly aligned and replacing the reader output with an independently calibrated mean changes policy little. Existing internal strength comparisons remain inconclusive; cross-round adaptation is unmeasured. Next proposed work is an offline reader-plasticity candidate check, not an adopted repair. No new training submitted or existing queue state changed by this audit.

October 16 offline follow-up: [Q/K rescaling and Adam plasticity audit](../reports/qknorm-plasticity-2026-10-16.en.md) passed CPU forward gates for per-head joint weight/bias target norms 16, 8, 4 and 2.309401 on the existing 904 decision rows across three private-attention paths. Intrinsic direction gradients were preserved; disposable one-step outcome-loss counterfactuals favor the conservative norm-16 candidate with gradient-coordinate moment transport (m/a, v/a²), unchanged shared step/lr/eps, over resets. This changes optimizer dynamics and does not establish learning or strength gains; CUDA/full-loss/population migration remain unverified. Six numerical tests passed. No training or migrated checkpoint was created.

October 16 CUDA gate follow-up: [norm-16 complete actor-loss validation](../reports/qknorm-cuda-gate-2026-10-16.en.md) passes CPU prechecks including PPO/entropy/response/next/belief/outcome, native and active clipping, disposable Adam steps, and all 13 stored snapshots. Isolated CUDA job 7936 failed at the GPU health check with uncorrectable ECC before model execution. Health-selecting retry 7937 is pending resources (scheduler estimate 20:29 America/Toronto); CUDA remains unverified. A bounded two-hour collector will preserve outputs and append the actual result. No training or production checkpoint/source mutation.

October 16 CUDA diagnostic completion: [norm-16 full-actor-loss gate](../reports/qknorm-cuda-gate-2026-10-16.en.md) passed on one health-selected L40S in isolated job 7937: forward, nine complete actor-loss/gradient/clipping cases, disposable Adam state checks, all 13 stored snapshots and private CUDA graph capture/replay. Original checkpoint unchanged. No training, migrated checkpoint or main-lineage adoption; DDP/full PPO/strength remain unverified.

October 16 user-authorized next step: [isolated norm-16 short PPO A/B](../reports/qknorm-short-ppo-2026-10-16.en.md) compares the same qk-both u94488 parent against learner-only norm-16/moment transport for at most 120 full updates per arm, one rank on the same health-selected L40S, same initial frozen population/RNG. Fixed-sample history-output sensitivity is checked at 0/30/60/120; no strength claim or production adoption. Main source/jobs/checkpoints unchanged; no long-run or resubmission configured. Results pending.

October 16 short PPO A/B completion: [isolated norm-16 continuation](../reports/qknorm-short-ppo-2026-10-16.en.md), job 7939, completed 120 full updates / 983,040 decisions per arm on one L40S with matched initial pool/RNG/config. Both endpoints and Adam states are finite; all 7,076 actor clipping observations passed (maximum norm 8.752 control / 5.650 norm16, no clipping). Norm16 increased median relative net Q/K direction updates about 7.18×/4.76×, but held-out history-mean-replacement TV changed 1.178%→1.161% versus control 1.178%→1.295%, with queries still highly aligned. No demonstrated history-use or strength gain; single seed/rank only. Keep isolated, do not adopt or extend to long training from these results. Main source/checkpoint/jobs unchanged; no successor.

October 16 user-authorized evaluation: [frozen endpoint FULL/ROUND match ablation](../reports/qknorm-match-ablation-2026-10-16.en.md) runs 512 complete matches per condition against four common frozen parent snapshots, with explicit match seeds, team swaps and paired seed-cluster uncertainty. Both teammates receive the selected view; opponents retain FULL. CPU execution only; cluster evaluation 7966 was canceled before starting because of node reservations. No new training or production changes; results pending.

October 16 match-ablation completion: [FULL/ROUND endpoint evaluation](../reports/qknorm-match-ablation-2026-10-16.en.md) finished all 2,048 matches / 23,196 rounds on local CPU, no exclusions. All 1,024 within-arm first-round action hashes match; identical-policy team-swap sanity gives complementary outcomes and exactly 4/8 wins. FULL-minus-ROUND win-rate gain is control +3.32 pp (paired 95% CI −1.56 to +8.01), norm16 +1.37 pp (−3.52 to +6.25); multiplicity-adjusted intervals also cross zero. Norm16's history-gain interaction is −1.95 pp (−8.98 to +5.27). No established cross-round benefit, equivalence, or norm16 improvement; four closely spaced parent snapshots and one training seed limit generalization. Fixed budget closed; no new training, production adoption or successor.

October 16 public-history prediction check: [public-only predictability report](../reports/public-history-predictability-2026-10-16.en.md) exactly replayed 1,024 prior FULL matches to record public events. Count-table calibration used 512 matches; 512 held-out matches / 128 seed clusters provided 178,737 fourth-and-later-round opponent actions. Adding the first three rounds did not improve categorical Brier score (gain −1.09e−6, 95% CI −3.95e−6 to +1.85e−6). A 256-question identical-deal first-lead control also showed no gain (−1.79e−7, CI −2.90e−6 to +2.40e−6); this controls actual cards at openings only. Identity guessing was 26.95% versus 25% chance (CI 23.24–30.86%). An explicitly exploratory direct residual carryover worsened prediction. These limited statistical probes do not prove history contains no information or isolate a Transformer learning failure; real-game contexts remain public summaries and the four snapshots are closely related. Ten instrumentation tests passed, no private probe fields or forced flags, no neural training/production changes, no successor.

October 16 diverse frozen-opponent replication: [public-history diverse-pool check](../reports/public-history-diverse-2026-10-16.en.md) selected u2623/u20264/u35588/u86800 from eight existing Transformers using 64 independent public-only opening questions. Separate formal questions confirm categorical disagreement 54.82% versus the close pool's 6.40%. All 1,024 full matches and 256 identical-deal questions completed; unchanged count-table analysis on 512 held-out matches finds a small additional-history Brier gain +0.00010981 (95% CI +0.00008467 to +0.00013534; relative error reduction 0.024%). Identical-deal opening gain +0.00212414 (+0.00157719 to +0.00272376), identity accuracy 41.02% (36.91–45.12%, chance 25%). Correct history beats shuffled history; the fixed direct residual rule still worsens prediction. This establishes limited public-history predictability in a more diverse known roster, not current-actor history use or playing-strength benefit. No private probe inputs, neural training, production adoption or automatic successor; eleven instrument tests passed.

October 16 diverse-pool FULL/ROUND match ablation: [frozen endpoint result](../reports/qknorm-diverse-match-2026-10-16.en.md) completed 2,048 matches / 20,593 rounds, 256 paired seed clusters. All 1,024 FULL trajectories reproduce the prior prediction-study matches, all within-arm first-round hashes match, and all 512 paired full-match public paths per endpoint differ under FULL versus ROUND. Control wins 73.05% FULL versus 69.14% ROUND (+3.91 pp; single 95% CI +0.20 to +7.62, but prespecified two-comparison 97.5% CI −0.20 to +8.01). Norm16 wins 71.48% versus 72.66% (−1.17 pp; 95% CI −5.27 to +2.93). Thus context affects behavior and control has a weak positive strength signal, but the prespecified joint positive-benefit gate is unmet; norm16 shows no enhanced history benefit. Fourteen instrument tests passed; no hidden-count reads, neural training, main-lineage change or automatic successor.

October 16 same-state content follow-up: [equal-length public-history replacement](../reports/qknorm-history-swap-2026-10-16.en.md) completed 707 frozen decisions from 256 exactly replayed FULL matches (64 seed clusters per endpoint). Old-history length, current-round events/positions, own observation and candidates stayed fixed. Replacing prior public tokens while also retaining original round/phase metadata gives mean TV 0.401% control / 0.446% norm16, with only 2/357 and 2/350 argmax changes. Original duplicates are exact; fresh-original vs cached logp max errors <3.82e-5. Thus there is weak content sensitivity, not merely a FULL/ROUND length effect, but no established useful opponent adaptation, architecture repair or win gain. Donor length protocol was expanded after explicit failures without dropping target rows; synthetic splicing and opening-of-round sampling limit interpretation. Fourteen tests passed; no training, mainline behavior change or successor.

October 16 frozen stage diagnosis: [encoding/reader/fusion readouts](../reports/qknorm-history-stages-2026-10-16.en.md) exactly replayed 1,024 prior FULL matches and captured each first selectable fourth-round learner decision. Actor weights stayed frozen; only closed-form ridge statistics were calibrated on256 matches and tested on256 per endpoint, with independent identical-card public answers. Old opponent-token memory predicts the known four-opponent roster at48.83%/45.70% (chance25%) and improves same-card Brier; actual FULL readers also outperform ROUND readers (+0.009649/+0.008167 Brier gain). Final states show no established extra gain (−0.000116/−0.000131, intervals cross0). An explicitly post-hoc frozen reconstruction finds the linear signal becomes less readable after query addition and attention_norm. This favors a downstream fusion/use bottleneck over complete encoder failure, but does not prove information destruction, a LayerNorm bug, optimal-action dependence or win benefit. Eighteen tests pass; no neural training, production behavior change or successor.

October 16 offline fusion isolation: [query/LayerNorm factorial and same-state geometry](../reports/qknorm-fusion-isolation-2026-10-16.en.md) reused1,024 saved stage contexts and707 equal-length history swaps, no new matches. Removing query variation restores reader-level public-question predictability; with actual query, row centering reduces the remaining linear-readout gain, whereas additional row scaling/learned affine shows no established major effect. Keeping native LayerNorm with fixed calibration-mean query retains useful signal, especially under the prespecified readout-scaling sensitivity check. Direct content-swap geometry preserves about92%/91% of squared perturbation energy after accounting for units; this is not a percentage of useful information and argues against wholesale history erasure. Evidence favors interaction between query masking and fusion/centering, not a proven LayerNorm implementation bug or adopted repair. Twelve tests passed, checkpoint/source/native identities unchanged; no neural training, mainline changes or successor.

October 17 frozen fusion alternatives: [same-width seven-condition comparison](../reports/qknorm-fusion-variants-2026-10-17.en.md) reused1,024 saved state contexts and707 equal-length content swaps. All original states/decisions reproduce. History-content gain4 increases average policy TV under history swaps from0.401%/0.446% to1.576%/1.802%, with8/357 and9/350 argmax changes versus2 each; original-history policy drift stays0.662%/0.828% on average. Postnorm residual gain4 behaves similarly. Mean restoration and postnorm gain1 give small changes; halving query variation causes about50% policy TV drift and is unsuitable as a low-disruption diagnostic candidate. No condition shows replicated positive FULL−ROUND public-question readout gain in final states, so higher sensitivity is not proven better history use or strength. All weights/widths remain frozen,15 tests pass, no training/mainline change/adoption/successor.

October17 backward-only history/training audit: [training exposure,signal,and11-checkpoint timeline](../reports/history-training-audit-2026-10-17.en.md) confirms full raw-history recomputation and nonzero PPO gradients into prior-round tokens in a saved328-row isolated-PPO minibatch (296 rows contain definitely older rounds); no parameter steps. Current endpoint checks are explicitly reanchored connectivity checks,not real on-policy updates. Recent4 snapshots every2 updates,no archive,and round-terminal GAE limit diverse-opponent practice/direct cross-round exploration credit without disconnecting history features. User-authorized read-only velocity downloads of u75516/u77500/u77748 pass SHA checks. Same-input public next-type accuracy drops74.20%→52.74% from u74028→u77500 and recovers74.09% at u86800; encoded usefulness also drops,but weak final-state history use predates the fault. New remote logs correct the resume boundary: file order goes77584→77501,with source-change anchor77500; duplicate update IDs must be split by run order. Original incident report has an explicit dated correction. Four no-step tests pass,no training/mainline behavior/job changes or successor.

October 18: [private-attention audit tooling](../reports/private-attention-audit-2026-10-18.md)
implemented (`eval/private_attention_audit.py`, CPU, multi-minibatch) together with
an opt-in `private_qk_norm` architecture arm (default `none`, main lineage
unchanged, fresh lineages only). Measured only on random-init and synthetic
actors: m7/u86800/latest were not on that VM, so whether their saturation is
global remains unresolved. Next: run the audit where the checkpoints are; any
`qk` A/B lineage needs separate authorization.

---

## 2026-12-01: Status while the first segment of training had not yet ended

## In one sentence

The strongest model is still the old mainline's u195450: against the external strong opponent DanLM it loses 0.13 levels per deal, single-deal win rate 47.1%.
The new recipe (trained from scratch on November 27) reached −0.28 levels per deal with less than a tenth of the old mainline's training amount, stopped midway, and has not yet surpassed the old mainline.
One job is running now: job 23470, started on November 30 at 23:31, retraining from scratch with all of that day's changes (full actions, the "who leads the next trick" prediction, old-checkpoint seats playing their highest-scored move, and the new scoring method, all on from the first step). On December 1 at 13:45 it had reached update 5,327 (349M decisions). First evaluation: u5208 (341M decisions) loses 0.36 levels per deal to DanLM, win rate 43.1%. The previous run (full actions, November 29) stopped after reaching 2,334 updates (153M decisions) because syncing hung; the cause was found to be the jobs of other users on the same node, and the sync has been changed; that night you decided not to continue it and to start from scratch instead.
The new run is likewise a fresh start and is not compared point by point with earlier checkpoints. The biggest question is how strong it can get by itself, and for now there is only this one point.

## 1. What is running now

| Job | What it does | Status | How to check |
|---|---|---|---|
| 23470 (`full-actions-greedy-fresh-2026-11-30`) | Trained from scratch. Uses full actions (all legal plays are left to the model, merging only those that cannot be told apart by the rules); the "who leads the next trick" prediction is carried from the first step; old-checkpoint seats play their own highest-scored move (before, by probability); the new scoring method (affects speed only); the other settings are the same as the new-recipe run; 2 GPUs; target 36,000 updates, about 2.36B decisions | **Running.** Started November 30 at 23:31. December 1 at 13:45: update 5,327 (349M decisions), 9.6 seconds per update (10.3 seconds in the previous run), no non-finite values. From 13:10 to 13:30 the sync to the home directory hung and failed once, the next one succeeded, and the job did not stop (under the old settings this would have stopped it). The first segment ends about December 1 at 23:05, after which the next segment should be chained automatically; this step has not been verified yet | `bash .work/velocity-greedy-fresh-2026-11-30/poll.sh` |

A "decision" is one play by the model and measures the amount of training. "u7316" means the model saved (the checkpoint) after update 7316.
Each segment runs at most 24 hours and hands over to the next automatically when done. Sync stops only after 4 hours of continuous failure (the time limit is checked only at the end of a failed sync, so it actually stops after about 4 hours 26 minutes at the latest); one stopped that way is not resubmitted automatically and must be resubmitted by hand. To make it stop, put a `STOP` file in the run directory on the server. [Launch record](../reports/greedy-fresh-run-2026-11-30.en.md)


Original strength-table row:

| Training line | Parameters | Checkpoint | Training amount | Level difference per deal vs DanLM | Win rate | Deals | Report |
|---|---|---|---|---|---|---|---|
| This November 30 run (running) | 6.88M (including the "who leads the next trick" prediction part) | u5208 | 341M | −0.359 [−0.396, −0.321] | 43.1% | 4,000 | [Launch record](../reports/greedy-fresh-run-2026-11-30.en.md) |

- Checks after 23470 started (December 1 at 05:37 and 13:49): both switches are on, no non-finite values, 9.6 seconds per update; the sync hung once for about 20 minutes, and the job ran as usual. Next, see whether the next segment is queued automatically when the first segment ends (about December 1 at 23:05). At the current speed, all 36,000 updates would finish about the early morning of December 5 (extrapolated, if there is no queueing between segments).
