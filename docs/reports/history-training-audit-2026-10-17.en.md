[中文](history-training-audit-2026-10-17.md) | **English**

# Audit of history training experience, payoff signals and fault-period checkpoints (2026-10-17)

Status: **Offline checks complete. Both the history path and the PPO gradient path are connected; direct credit for opponent diversity and cross-deal exploration is limited. The fault period shows clear degradation and later recovery, but weak history use already existed before the fault, so the current problem cannot be attributed entirely to this fault.** The user then explicitly authorized querying and downloading velocity's fault-period files; three read-only downloads and SHA256 verifications are done. No training, parameter updates, mainline behavior changes or remote job changes.

## Question and limits of the evidence

This round continues from the [fusion comparison](qknorm-fusion-variants-2026-10-17.en.md) to examine three things: whether history really enters training,
whether play payoff can teach the history part, and whether the old problem caused a degradation of history ability.

The evidence includes the owning source, each checkpoint's configuration/population pool, the logs of two completed 120-update
short PPO jobs, a 328-row minibatch from a real isolated full PPO, a frozen comparison of 11 old/new weights
on the same 256 positions, and a read-only extraction of the rank0 scalars already on the server.

It is not a full recording of all the billions of training decisions, nor a new training control or match-strength experiment.
`protocol.json` is an exploratory audit scope recorded as the investigation progressed, not a pre-registered causal experiment.

## 1. Whether history fully enters training

### Source and configuration

Checked the mainline and the matching qknorm branch:

- In `train/history_rollout.py`, MatchEventStore keeps the whole match's public
  tokens by `(env,match)`; a new deal does not clear that match's old history. An old match is pruned only when it is no longer referenced.
- Collected rows store their own prefix. `training_batch` rebuilds the batch from the raw stream,
  truncating the **future suffix** beyond each match's largest referenced prefix, not truncating the past deals.
- `HistoryTrainer.minibatch_loss` re-encodes these raw tokens rather than using the rollout's
  detached KV as the trainable history representation; the learning path can backpropagate through the encoder.
- All 11 checkpoints have `window=0` and `habit_view=full`; no current-deal-only mode was found.
  max_rounds=16 is the upper limit of the deal-index embedding, not "keep tokens of only 16 deals"; this round's
  fixed comparison takes only deal 4 and does not test the consequences of later deal indices aliasing.
- Resume reopens the environments and discards unfinished trajectories and assignments; this is not quietly removing the old prefix
  within a deal already in progress, but a new rollout session. Different sessions were not checked as one continuous match.

### Saved real training samples and run logs

Real isolated PPO fixture SHA:
`9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8`.
328 decisions, 8 match streams, prefix 0–852. **296/328 rows can be confirmed to contain tokens of earlier
deals**, up to 781; the conservative old-token share of each row's visible prefix averages 80.64%.

The fixture did not save each row's current round_index, so the deal index of the last seen event is used as a lower bound, and an old deal
is judged only by events earlier than this lower bound; no future events are read to infer labels. This count underestimates rather than
inflates the old history that can be confirmed.

The two short PPO jobs each have 120 actual log entries, with a mean prefix at learning time averaging **524.40 /
542.34** and learn_max_prefix up to **2,049 / 1,973**. The length scalar alone cannot prove the content is correct, but together with the raw fixture and the owning code it does not support the explanation "the system systematically sends only the current deal into
training". Four new tests cover cross-deal prefix retention and actual batch construction that excludes the future suffix.

## 2. Whether the practice experience favors cross-deal exploitation

All checkpoints examined have snapshot cadence=2, recent=4, snapshot probability=.5,
archive_every=0. New matches sample only from the latest four snapshots; older resident snapshots may be pinned by matches
in progress, which does not mean those old models are still eligible to be drawn by new matches.

Actual assignment logs of the two most recent short jobs:

| Condition | New-match assignments | All four seats are the current learner | Known snapshot's distance from the current update at assignment |
|---|---:|---:|---:|
| control | 1,334 | 147, 11.02% | 0–7, mean 3.49 |
| norm16 | 1,262 | 140, 11.09% | 0–7, mean 3.50 |

Each session/env/match assigns identities only once; snapshots are pinned within a match and their weights are frozen.
The current learner with identity 0 keeps updating during training, so it cannot be called a strictly frozen opponent for the whole match.
The diversity of actual play still needs behavior measurement, and one cannot assert it is fully identical from update distance alone; the earlier
[near-snapshot vs diverse-pool public-prediction comparison](public-history-diverse-2026-10-16.en.md) has shown that the current
near pool is indeed one limit on detecting the value of history, but this is not a per-match statistic over the whole-history training population.

The reward is the per-deal seat_return, written on that team's last row of the deal; GAE sets terminal at the end of the deal,
and does not link the next deal's value/reward back to the previous deal. **Later deals can learn to read old history through the current PPO loss;
but actions in early deals that "probe first to profit later" get no direct credit from later deals' rewards.**
The two must not be confused: this is not "history has no gradient", but that the training objective for cross-deal exploration is indirect.

This evidence supports that the practice opportunity and direct reward for "telling different opponents apart over the long run, probing first and exploiting later" are limited.
Configuration alone cannot be used to assert that this is the only cause of weak history use.

## 3. Whether play payoff teaches the history path

Only `torch.autograd.grad` was executed, with no optimizer and no step; parameter values were checked bit by bit
to be unchanged, and `.grad` was not accumulated. The inputs are the own obs, the public stream, and training labels such as the recorded advantages;
belief's hidden labels are not read, the critic is not called, and no opponent private information is given to the actor.

### Original fixture: the real PPO objective on the correct math path

The fixture's actor, stored chosen/logp/behaviour_logp/advantage and advantage
moments are loaded as is; clip fraction 4.88%. The owning PPO's clipping, advantage normalization and behavior
weight formulas are used strictly, looking separately at the pure play-payoff objective and the public next/outcome/response terms already weighted according to the configuration.

| Item | Encoder parameter gradient norm | Private-branch norm | Reader norm |
|---|---:|---:|---:|
| Pure PPO play payoff | 0.004615 | 0.545698 | 0.405124 |
| next ×0.1 | 0.246111 | 0 | 0 |
| outcome ×0.1 | 0.007266 | 0.616927 | 0.462822 |
| response ×0.1 | 0.000191 | 0.030588 | 0.023465 |

Pure PPO does enter the encoder. Selecting 7 late rows confirmed to have old deals, and examining the gradient positions further:
the old-deal encoded-token gradient norm is **0.02151** and the public-projection gradient norm **0.000366**;
the corresponding old-deal squared gradient takes 76.98% / 83.90% of the visible part, and the future-suffix gradient is **0**. This is
a positional squared-gradient share, not a share of cross-deal reward, nor the share of history's contribution to win rate.

So no sign was found that "play payoff is completely disconnected from the history path". But in this batch, the weighted next term's gradient norm on the
**same set of encoder parameters** is about **53.3 times** that of pure PPO. It supports that the learning signal here is clearly tilted toward the public prediction tasks;
it is only one batch and omits the belief terms, so it cannot be taken as the total-loss ratio over the whole run or the final optimizer update direction.

The original fixture's Q/K weight-coordinate gradients are about 4.14e−9 / 2.16e−8, and V about 0.0275; together with the
old weights' extremely sharp attention, this shows that learning "where to look" is also limited by numerical/saturation state.
Different coordinates have different parameter scales, so a small gradient norm alone cannot declare something absolutely unlearnable.

**Important boundary:** the fixture comes from a previously saved isolated full-PPO diagnosis, not the original minibatch of the u74155 mainline's
first fault. This is a CPU correct-math backward, not a reproduction of the faulty efficient
CUDA backward of that time; the actual wrong gradient still rests on the completed CUDA same-input VJP.

### Two current endpoints: path check only

On the same real rows and recorded advantage values, old/behaviour logp is re-anchored to each endpoint's current value,
to avoid lots of PPO clipping caused by different weights and so test only whether the gradient can pass through; this is not an actual
on-policy update or a check of payoff direction, and cannot be compared quantitatively with the original fixture for learning progress.

- The encoder PPO gradient norms of control / norm16 are **0.02031 / 0.03318**; the old-deal public
  projection gradient is nonzero, the future-suffix gradient is 0, and Q/K are nonzero too.
- Both endpoints' parameters are unchanged bit by bit, with no accumulated `.grad`. These results only confirm the path is still open.

## 4. velocity downloads and history timeline

After explicit user authorization, three existing files of about 318.5 MB were queried and downloaded read-only:

- u75516: SHA `42398f7a7486d067385e11909f118df63f3e64aae88177799eb07257cb679782`.
- u77500: SHA `58ae0ef03ec7fcc6395a15fe856b869fd4be3e1184868d6e01341093b997dab9`.
- u77748: SHA `d607a68e3698958e232d257aadba055e4da0a4979200f3e8c8510f470f47bea5`.

The local full-file SHAs match the remote ones, and the embedded updates agree. No GPU was started and no
remote model/configuration or job was modified. In addition, 8,285 compact scalars of rank0 u73800–82000 were extracted read-only.

### Explicit correction on 2026-10-17 of the old recovery record

The newly extracted log, in file order, runs **from u77584 back to u77501**, repeating 84 update
numbers in between. The u77748 checkpoint's source_changes also records the source-change anchor **u77500**.
So recovery started from the most recently saved **u77500** checkpoint; the earlier report's loose "after the fix"
as starting at u77585 was inaccurate, and the in-memory shutdown state u77584 cannot be called a saved recovery point.

This time the old and new runs were separated at this order boundary before computing statistics, and the repeated updates were never mixed into one series.
This does not mean returning to an earlier milestone such as m7, but "not rolled back" must carry the recovery-point qualification above.
A same-day correction has been appended to the [original fault report](main-gradient-blowup-2026-10-15.en.md), with the original text kept.

### Same-position, same-public-question checkpoint check

All 11 checkpoints use the same batch of **256 deal-4 decisions**, taken from the existing two-endpoint trajectories.
For each weight, 128 are for calibration (waves 08–09) and 128 for verification (10–11); verification has only **32 independent seed
clusters**, keeping the two team seat swaps and the two endpoint sources. The raw donor and the equal-length fixed-metadata replacement are also exactly the same.
No new matches were generated; the old models face positions generated by later policies, so there is distribution shift.

The next metric is computed from the strictly causal next-head output over the same first three deals' public tokens, without looking at future private cards.
The memory/readout "question gain" uses the same fixed ridge and 256 independent same-card opening-lead questions.
These questions test the predictability of public behavior and are **not match win rates**. The full paired intervals and all transitions are kept.

| checkpoint | next card type / seat accuracy | Equal-length replacement TV | memory question gain | reader FULL−ROUND gain | state FULL−ROUND gain |
|---|---:|---:|---:|---:|---:|
| m6 | 74.22% / 99.58% | 0.598% | +0.012909 | -0.002654 | -0.000037 |
| m7 | 74.18% / 99.57% | 0.586% | +0.013985 | -0.003624 | -0.000467 |
| pre74028 | 74.20% / 99.60% | 0.556% | +0.013614 | -0.002420 | -0.000629 |
| fault74648 | 73.74% / 99.57% | 0.637% | +0.011259 | -0.004463 | +0.000235 |
| fault75516 | 68.87% / 96.59% | 0.593% | +0.008600 | -0.000631 | -0.000756 |
| fault77500 | 52.74% / 90.82% | 0.097% | +0.005954 | -0.005470 | +0.000786 |
| early77748 | 58.41% / 91.57% | 0.187% | +0.008562 | -0.004634 | +0.000710 |
| post81344 | 72.83% / 99.52% | 0.357% | +0.013315 | +0.001809 | +0.000133 |
| recover86800 | 74.09% / 99.58% | 0.370% | +0.010109 | +0.000085 | +0.000307 |
| control | 75.28% / 99.57% | 0.345% | +0.016803 | +0.010442 | -0.000098 |
| norm16 | 75.01% / 99.61% | 0.374% | +0.015646 | +0.007880 | +0.000121 |

### Degradation and recovery that can be established

u74028 → u77500, on the same inputs:

- next card-type accuracy **74.20% → 52.74%**, a paired drop of 21.46 pp, 95% CI
  [−21.86, −21.06] pp; seat **99.60% → 90.82%**.
- Equal-length old-content replacement TV **0.556% → 0.097%**, a paired change of −0.458 pp
  [−0.559, −0.364] pp.
- The old-encoding memory's public-question gain **0.013614 → 0.005954**, a paired drop of
  −0.007660 [−0.012303, −0.003200].

After the fix, u77748 has started to recover; by u86800, next card type/seat is back to **74.09% /
99.58%**, and the old-content TV has risen to 0.370%. The point estimate of the memory gain's recovery is +0.004156,
but the paired interval [−0.000291, +0.008744] crosses zero, so it cannot be declared that every kind of history ability has
fully recovered. The real remote training logs agree too: the median actor norm at the end of the fault is about 2.01e9,
back to 0.586 early after the fix; next card type recovers from about 49.5% at the end of the fault to about 73–74% afterward.

This is very clear evidence of "extra degradation in the fault period", consistent with the earlier localization to a CUDA operator error;
the continued training and the timeline comparison are not randomized, so each difference cannot be interpreted as the fault's independent causal effect.

### Why all weak history use cannot be attributed to the fault

The encoders of m6, m7 and u74028 could already read out stable style cues, but their reader/state
showed no reliable positive gain in this fixed test. An FP64 diagnostic recomputation from Q/K also shows that
the old models' attention was very sharp, earlier than the first recorded large-gradient anomaly at u74155; it is not a bit-by-bit replay of the historical
CUDA kernel trajectory.

So there is no evidence for "history was already used very well before the fault, and the fault knocked all of that ability out".
What better fits the evidence is: weak use existed from the start, the fault additionally damaged public prediction, encoding readability and
content sensitivity; later some abilities recovered, and the current endpoint's late-stage use is still not strong.

One result that does not fit a simple monotonic story must be kept: the final state at u77500/77748 showed small positive FULL−ROUND gains of about +0.00079/+0.00071 on the public
questions, while some earlier/later
points did not. This does not mean it wins more, and it cannot be deleted because it does not fit "everything degraded". The fault was not
a single process in which all metrics fell together.

The current normalized endpoint's reader reads opponent cues more easily than u86800, but training
and population migration also intervened in between, so this timeline alone cannot attribute the gain entirely to any one fix. The final state
did not go on to form a stable extra gain, consistent with the earlier fusion diagnosis.

## Plain-words conclusion

**It is not that "history was never fed in at all" or that "play payoff cannot teach it at all". It looks more like the practice conditions did not
sufficiently target cross-deal exploitation, there was weak use to begin with, and the numerical fault additionally caused a clear stretch of degradation.**

The training opponents are mainly a few very recent versions; each deal's reward also does not give early cross-deal probing credit for later gains.
In the saved samples, play payoff can reach the history part, but the history encoder receives a very strong
auxiliary prediction signal. These make "can track cards and predict, yet does not much use history for play" a reasonable explanation;
this is still not enough to name the training objective, model capacity or some fusion module as the single root cause.

## Code, checks and artifacts

- `bench/history_training_signal.py`: configuration/actual log/real batch verification and backward-only.
- `bench/history_checkpoint_timeline.py`: fixed positions, 11 weights and paired public-question checks.
- `tests/test_history_training_signal.py`: 4 pass; it only builds data and computes gradients, and does not run
  trainer.update, the optimizer or a parameter step.
- `.work/history-training-audit-2026-10-17/`: raw files and SHAs of checkpoints, audit, gradient-summary,
  each model's timeline, timeline-summary, historical-summary and remote-checkpoints, the read-only extracted scalars, scope record, source/artifact
  digests and verification.
- `.work/` is ignored local evidence. No credentials, host accounts or access-granting links were saved to the report.
- Original model/source/native identities were verified, and parameters stayed unchanged bit by bit in all backward passes. This run had no training,
  parameter updates, mainline behavior changes or automatic follow-up experiments.
