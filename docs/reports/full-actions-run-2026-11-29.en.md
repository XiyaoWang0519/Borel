[中文](full-actions-run-2026-11-29.md) | **English**

# Training from scratch with the full move set (2026-11-29 launch record)

This is a launch record, not a result. The job was queued and had not started running when this record was written; there are no playing-strength numbers.

## Why train from scratch

On November 29 we changed what the model can choose and what it can see: training now keeps all legal plays by default (low declarations of the same cards, natural cards of different suits, wild cards substituting for cards the player holds), a wild card played alone or in a pair can be declared small, and who showed a big joker on tribute refusal enters the observation. [Change record](play-support-review-2026-11-29.en.md) · [Earlier re-check](play-information-2026-11-29.en.md)

The input dimensions did not change, so old weights can be loaded. We chose to train from scratch for three reasons: the new plays are cooperative (the player must dare to declare small and the partner must understand it), and a model that has already settled rarely tries new candidates; the November 27 run reached −0.440 from zero in about 10 hours; and training from scratch with the same configuration lets us compare directly with that run at 300 million decisions. The first reason is a judgment and was not tested.

## Configuration

Identical item by item to the November 27 run (`large-fix-fresh-2026-11-27`): the same seed, the same network size and all training switches, the same 8 processes on 2 L40S cards, automatic resubmission every 24 hours, target 36,000 updates. The first segment does not carry the "who leads the next trick" auxiliary head; it is added from the first resume, the same order as that run. [Record of that run](from-scratch-run-2026-11-27.en.md)

Only the source differs: commit `20d516c`, `source_sha256` `cbef887f…`, source package SHA-256 `2ced903c…`, checked to match on the server after upload. The job script differs from that run's only in the name, the source package and the resume line, compared line by line.

| Item | Value |
|---|---|
| Run name | `full-actions-fresh-2026-11-29` |
| Job | 23390 (`gz-full-actions`), submitted November 29 at 19:48 |
| Expected start | November 30 at 03:05 (Toronto time), waiting for another user's job to release 2 cards |
| Server directories | Run `~/guanzero/runs/full-actions-fresh-2026-11-29/`, script `~/guanzero/full-actions-2026-11-29/` |
| Check | `bash .work/velocity-full-actions-2026-11-29/poll.sh` |
| Stop | Put a `STOP` file in the run directory |

## What we knew before launch

- **There are more candidates.** With random play over 38,400 decisions on this machine, the average number of candidates per decision rose from 10.3 to 24.8 (2.4 times), and a single decision has at most 3,456. Random play keeps hands for a long time, which does not represent the distribution during training. Training will be slower; by how much is known only once it runs. That run's speed was about 21,900 decisions/second, with collect 2.9 seconds and learn 5.7 seconds per update.
- **GPU memory.** That run used about 2.4 GiB per process, 4 processes per card, and the cards have 48 GiB, so there is plenty of headroom.
- **The server now has only 3 cards available**, 1 of which is occupied long-term by another user, so only one 2-card job can run at a time.
- **The resume of the old run was shelved.** The November 27 run was interrupted at about 485 million decisions because the sync to home hung, and its resume job 23376 was in the queue at the time. It competes with the new run for the same 2 cards, so it was first put on hold with `scontrol hold` and then cancelled on the owner's decision (evening of November 29). Its checkpoint in home (u7316) was not touched and it can be resubmitted with the same script when needed.
- **The reason for the sync hang was not found**, and the new run uses the same sync script, so the same thing may happen again.
- Before launch we wanted a short 60-update check on 1 card, but cancelled it because there was no free card. The real job brings its own GPU health check and CUDA consistency tests.

## How to compare

- When the new model reaches 300 million decisions, evaluate it against DanLM on 4,000 deals and compare with that run's u4588 (−0.440).
- Each side is evaluated under the rules it was trained with. That run's checkpoint never saw candidates such as "wild card declared small", so evaluating it under the new rules would be unfair to it; when evaluating it, turn off `pure_wild_declarations` and use the old move-set settings.
- By the established principle, stop only if clearly worse; a tie early on is not a reason to stop.

## November 30 update: the prediction head is carried from the first step, job replaced by 23393

The above is the arrangement as of the November 29 submission, kept as is. In the early hours of November 30 the owner decided that the "who leads the next trick" prediction head should not wait for the second segment but be carried from the first step.

- Job 23390 was still queued and had not started. A job's script is fixed once submitted and cannot be changed, so at 00:20 we submitted **23393** with the modified script and then cancelled 23390.
  The new job has the same priority and expected start as the original (November 30 at 03:05), and the queue position was not lost. The run directory was still empty, and the original name is kept.
- The script changed in only two places: the list of prediction heads in the training arguments now includes `lead`; and the prediction head's own group of tests moved from "before the first resume" to "before the first segment starts". Everything else is identical line by line.
  The source package was not replaced; it is still the one at commit `20d516c`. A copy of the original script was kept on both the server and this machine (`train-auto.sbatch.23390`).
- Before submission we verified, on this machine with the same source package, that training from scratch with this prediction head runs normally (small scale, CPU, 3 updates), and its own 21 tests pass.
  With it, the model has 6,879,339 parameters (6,763,750 without).
- **Effect on "how to compare":** that run's u4588 (−0.440) was saved before the prediction head was added (it was added at u5404). So at 300 million decisions
  there are two differences between the new model and u4588: the full move set, and the prediction head being carried from the start. The measured difference cannot tell which of the two deserves the credit.

## November 30 further update: this run is a brand-new start and is no longer compared with earlier ones

The owner then decided: no more comparison with past checkpoints; this run counts as a brand-new start. So the "How to compare" section above and the arrangement of "compare with u4588" in the previous paragraph are void:

- No more comparison with that November 27 run's u4588 at 300 million decisions, and no more "stop only if clearly worse" rule. The job runs until 36,000 updates.
- It is still evaluated periodically against DanLM on 4,000 deals (the standard deal set), used only to watch how this run's own result changes.
- The numbers of earlier training lines were measured before the November 29 change of move rules, and are kept as historical record.

## Measurements after launch

**November 30, 03:48 (Toronto time), about two and a half hours after starting.** Job 23393 got 2 cards and started at 01:21, earlier than the expected 03:05.

- All startup checks passed: 443 source files verified one by one, the engine compiled on the node, both cards healthy, CUDA consistency tests 10 + 4 items and prediction-head tests 21 items passed, MPS on.
- 861 updates and 56.4 million decisions completed. No non-finite values, and 0 GPU memory allocation retries.
- Median of the latest 50 updates: entropy 0.65, value-head explained variance 0.60, approx_kl 0.008. The "who leads the next trick" prediction head's accuracy is 0.64 (0.31 for guessing only the most common class).
- Sync to home every 5 minutes, all successful up to the time of checking, each taking 0 to 26 seconds.

Speed compared with the same stage of the November 27 run:

| | November 27 run (u1000 to u1100) | This run (u812 to u861) |
|---|---:|---:|
| Collecting data once | 2.85 seconds | 3.88 seconds |
| Learning once | 4.63 seconds | 6.37 seconds |
| Total per update | 7.5 seconds | 10.3 seconds |
| GPU memory per process | 2.3 GiB | 2.4 GiB |

Each update is about 37% slower. This includes both the effect of more candidates and the effect of carrying the prediction head from the start, and they cannot be separated. At this speed, 300 million decisions comes about 13 hours after starting (around 14:00 on November 30), and a full 36,000 updates needs about 100 hours of run time, that is about 5 segments. This is extrapolated from the first 861 updates, and the speed may change later.

**Same day 04:35, GPU and CPU usage (sampled once a second on the node for 20 seconds, about two updates).**

- Learning phase: both cards at 95% to 100% utilization, power about 330 W; the cards are fully loaded.
- Collection phase: utilization jumps between 15% and 87%, power about 200 W; each of the 8 training processes uses 78% to 94% of one CPU core. This phase is limited by each process's single Python thread, not by the GPU.
- GPU memory: 12.6 to 23.5 GB per card (46 GB in all), highest in the learning phase. The 2.4 GiB in the table above is the tensor footprint of a single process as counted by the training program itself, excluding each process's fixed CUDA overhead and peak, so it is smaller than the number here.
- Conclusion: the unused GPU memory is not the speed limit. The learning phase is limited by GPU compute, and the collection phase by a single CPU thread.

## November 30 morning: the first segment stopped at 08:04 because the sync hung

**Checked on November 30 at 09:13 (Toronto time), read-only.** Job 23393 is no longer in the queue, no job is running now, and nothing has been resubmitted.

What happened (all Toronto time):

- Started at 01:21. Until 07:39, every 5-minute sync to the home directory succeeded, each taking 19 to 26 seconds.
- The sync starting at 07:44 hung and timed out after the full 20 minutes. At 08:04 the sync script decided "the checkpoint cannot reach the home directory" and made training stop; the training program exited normally.
- On exit it tried to sync twice more, each waiting 20 minutes and timing out. The job ended at 08:44, and the scheduler recorded it as failed (exit code 4). A stop of this kind, by design, is not automatically resubmitted.
- This is the same cause as the stop of the second segment (job 23275) of the November 27 run, on the same node. That one was about 6 hours after starting, and this one about 6 hours 20 minutes.

What was saved:

- The metrics in the home directory reach update 2,187 and 143.3 million decisions; the latest per-update checkpoint is u2108. We did not check at which update `latest.pt` stopped.
- After 07:39 training ran for about 25 more minutes, which by speed is about 145 updates and about 9.5 million decisions. This part exists only on the node's RAM disk (`/dev/shm`), and whether it is still there is unknown.

Before stopping, training itself was normal (median of the latest 50 updates):

- Entropy 0.635, value-head explained variance 0.635, approx_kl 0.008; the "who leads the next trick" prediction head's accuracy is about 0.66 (about 0.30 for guessing only the most common class).
- No non-finite values throughout, and 0 GPU memory allocation retries.
- Speed: collect 3.85 seconds, learn 6.24 seconds, about 10.1 seconds per update; by total time from start to 07:39 (including startup checks) it is 10.4 seconds, about 6,300 decisions per second.
  The `global_decisions_per_sec` in the metrics (median about 16,000; about 21,900 for the November 27 run) counts only collection-phase time and is not the actual speed.
- 156.7 million short of 300 million, about 2,390 updates, about 6.8 hours after restarting. (The arrangement of comparing with u4588 at 300 million was voided by the decision above; this is only a conversion.)

On the cause, what was measured and what was inferred are written separately:

- Measured: during the hour of the hang (07:44 to 08:44), the job log that the scheduler itself writes into the home directory kept being written normally; reading the home directory from the login node at 09:13 was normal; the home directory has ample space (723 GB available after the cleanup of November 30).
- Inferred (not verified): the home directory is not wholly unavailable; it looks more like operations that create or rename files from this node hang.
- Fact from reading the script: the sync script says "stop after 3 consecutive failures, or 20 minutes without success". But a single hung sync itself waits the full 20 minutes (two steps with 10-minute timeouts each),
  so in practice one hang stops it, and the margin of 3 is never used. These three time limits can be relaxed with environment variables when submitting the job
  (`GZ_SHM_SYNC_TIMEOUT`, `GZ_SHM_SYNC_MAX_FAILS`, `GZ_SHM_SYNC_MAX_AGE`), without changing the source package. The risk after relaxing: if the node also fails during a home-directory hang, the training in that period is lost.

What was not done:

- Not resubmitted; waiting for the owner to decide (whether to resume now, and whether to relax the sync limits).
- We wanted to use a CPU-only job of a few minutes to look at what was left on the RAM disk on the node and whether the home directory is reachable from the node now; this action was blocked by the permission check on this machine and was not run.
- One thing to watch on resume (from reading the script, not measured): if the node's RAM disk still holds a `latest.pt` newer than the one in the home directory, the new job at startup will keep that newer local file,
  and the step "the local and home `latest.pt` must match" will then fail and the job will exit at once; on exit it syncs the newer local file back to the home directory, and submitting once more will pass.

### Was it caused by recent changes (November 30 morning, read-only check of the sync records of all jobs on the cluster)

Conclusion: it is not the change of play rules, and no cause on the training-recipe side was found; what can be seen is that the home directory itself has become slower in the last few days. The first half is measured and the second half is inferred.

Measured:

- The sync script and the rule "stop after how long without success" have not been changed since October 25. From then to now there were 46 jobs and 3,896 syncs, and only 6 failed, which is 3 for each of these two incidents.
- The first hang (November 29, job 23275) used the November 27 source, when the play rules had not yet been changed.
- The size and frequency of checkpoints did not change: the widened-model run (finished November 26, no incidents) saved one every 124 updates at 810 to 890 million bytes each; these two runs also save every 124 updates, at 660 to 870 million bytes each.
- It is not insufficient memory: the two jobs that had incidents had memory peaks of 42 and 43 GiB, the earlier incident-free jobs 69 to 87 GiB, and the limit is 160 GiB.
- The sync itself has been slower since November 27, with similar scripts and files:

| Job | Time | Duration per sync |
|---|---|---|
| 44 jobs from October 25 to November 26 | | Mostly 0 to 1 seconds, 3 to 5 seconds when there is a new checkpoint, at most 8 seconds; only one 62-second case on November 26 |
| 23254 (first segment of the new recipe) | November 27 | Median 10 seconds, at most 41 seconds |
| 23275 (second segment of the new recipe) | November 29 | 0 to 16 seconds, then hung |
| 23393 (this run) | November 30 | First 14: 0 to 9 seconds; from 02:37 each 18 to 33 seconds, two of them 156 and 161 seconds; then hung |

Inferred and not excluded:

- Even the syncs with no new files to copy took 20-odd seconds, which suggests the slowness is in the home directory's response to operations like "look up a file, create a file", and looks like a problem on the storage server's side. We cannot prove this from our side; the cluster administrators have to be asked.
- One point not excluded: around 00:20 on November 30, 554 GiB of old checkpoints had just been deleted from the home directory, and this run's syncs began to slow down over two hours later (02:37). It may be related or a coincidence; the first hang happened before the deletion.
- Both incidents appeared only in jobs after November 27, two in all, too few samples to rule out a relation to the new recipe completely, but no mechanism that fits was found.

### The cause was found: another user's job on the same node slowed down "opening files in the home directory" (measured around 13:30 on November 30)

After the owner approved, three CPU-only jobs of a few minutes each were used to measure on the training node. Conclusion: it is not our change. The scripts and raw numbers are on this machine in `.work/velocity-full-actions-2026-11-29/nfs-probe-2026-11-30/`.

Measured:

| What was measured | Login node | Training node (max-compute-11) |
|---|---:|---:|
| 20 consecutive rounds of "create file, rename, inspect, delete" in the home directory | 0.2 to 0.4 seconds | 7.3 to 11.8 seconds |
| Write 256 MB to the home directory and flush to disk | 0.3 to 0.4 seconds | 0.7 to 1.3 seconds |

- Timing each step separately on the training node: **opening a file in the home directory** takes about 0.44 seconds (up to 1 second), whether creating, read-only or appending; writing, closing, renaming, inspecting and deleting are all between a few thousandths of a second and two hundredths of a second. The same operations on the node's RAM disk take 0. So only the step "open the file" is slow, and writing data is not slow.
- All users' home directories on this node share one connection to the storage server. During the 65 seconds measured, this connection carried about 10,000 requests per second, almost all of them "check file state" (TEST_STATEID) issued by two other users' home directories: one 280,000 times and one 370,000 times; ours was 0. One of the home directories accumulated 63.69 million after being mounted for 2.9 hours. At that time the node showed those two users' processes: one with 48 processes reading data, one with 16 processes computing file checksums at the same time.
- We actually performed the last sync that the failed job had not finished (with the same commands the job uses): the first step, appending 17 log files, took 26.8 seconds, and the second step, copying two checkpoints (1.7 billion bytes in all), took only 5.5 seconds; syncing again with nothing new took 0.1 seconds. This matches last night's "each sync takes 20-odd seconds": every sync has to open those 17 log files, and that is where it is slow.
- The timing matches (the cluster's job records, converted below to Toronto time): at 02:33 on November 30 another user's 16-core job started on this node, and our syncs went from a few seconds to 20-odd seconds from the one at 02:37; at 07:40 his next long job started, and our sync at 07:44 hung. On November 29, the same user's 64-core job was on the node from 06:42 to 12:17, our last success was at 09:16 and from 09:21 it hung; at the same time a job of a third user also hung (its sibling jobs finished in 20 minutes, and that one ran the full 2 hours and was killed).
- This user has had large jobs on this node since November 23, and in the first few days our syncs were still normal; from 13:06 on November 26 he switched to a batch of jobs (96 cores, 640 GB memory), and our first slow sync (62 seconds) was also on November 26, what time exactly was not checked; on November 27 he himself submitted several jobs named "nfs test" and "nfs probe". From October 25 to November 25 our syncs were never slow; what others were running on the node in that period was not checked. So what slows things down is not "a large job" but a certain class of job that opens and closes files in great numbers.

Inferred (no direct evidence; only the administrators can confirm):

- Opening and closing files in great numbers makes this node and the storage server repeatedly reconcile "which files are open". While the reconciliation is in progress, anyone on this node who opens a file in the home directory has to queue; when it is severe, they cannot get through at all, and our sync hangs.
- The scheduler's log could still be written normally during the hour of the hang because that file had been open all along and did not need to be "opened" again.

Corrections to the two preceding subsections (November 30, 13:40):

- Earlier we wrote "looks more like operations that create or rename files hang"; the measurement shows "opening files" is slow and renaming is not.
- Earlier we wrote "looks like a problem on the storage server's side"; the measurement shows the login node accesses the same storage normally, so the problem is on the training node's side, caused by other people's jobs on the same node. The item about deleting 554 GiB of old checkpoints last night has no evidence supporting it.

Other things done and found along the way:

- **The progress in node memory was rescued.** The real sync above delivered to the home directory the files the failed job had left on the node's RAM disk: the metrics now reach update 2,334 (about 153 million decisions), `latest.pt` is the copy saved when the training program exited, identical byte for byte on both sides, and there is also checkpoint u2232. The problem mentioned earlier of "the first resume will exit because the two sides are inconsistent" no longer exists.
- Our account still has 170 GB of old files on the node's RAM disk (139 GB for the old main line, 11 GB for the widened model, and so on), left by earlier jobs, untouched. They may contain checkpoints that have already been cleared from the home directory, so check before deleting.
- At the time of the check all 3 cards on the node were occupied by others, so a resubmission now would also have to queue.

Not yet done: training has not been resubmitted; the administrators have not been contacted.

## November 30 afternoon: sync changed, resubmitted (job 23440)

The owner decided: change the sync and keep running. At 13:56 (Toronto time) job **23440** was submitted, continuing from `latest.pt` in the home directory (metrics up to update 2,334). At submission all 3 cards on the node were occupied by others, so the job is queued, and the scheduler estimates it will start by December 1 at 05:01 at the latest. The source package was not replaced.

Three things changed, all aimed at letting training survive the periods when "opening files in the home directory hangs":

| Change | Before | Now |
|---|---|---|
| How long without success before stopping | The text said "3 consecutive failures or 20 minutes", in practice one hang (20 minutes) stopped it | Stop only after 4 hours of consecutive non-success. The default of the shared script was also changed (90 minutes), so "one hang stops it" no longer happens |
| How many log files each sync opens | 17 (3 main logs, 14 for the 8 processes' own logs) | Normally only the 3 main logs are synced; the processes' own logs are synced every 30 minutes, and all of them at the end of the job |
| How the next segment is chained at the end of a segment | Sync and verify first, and queue the next segment only if both succeed; once the sync hangs the chain breaks | Verify the checkpoint on the node and queue the next segment at once, then sync; when the next segment starts it first verifies the checkpoint on the node and then waits for the home directory to match it (up to 2 hours) before training |

Unchanged: checkpoints and main logs are still synced every 5 minutes; the rule for when to queue the next segment is unchanged (stopped at the time limit, target not reached, no STOP file); not one training parameter was touched.

The cost must be stated plainly: during a home-directory hang the checkpoints exist only in node memory, and if the node also fails then, what is lost is this stretch, at most 4 hours. Before, at most 20-odd minutes were lost, but training would stop and wait for a person.

Correction (November 30, after code review): "at most 4 hours" undercounted by one round. The time limit is checked only when a failed sync ends, and a hung round waits 300 seconds plus two timeouts of about 630 seconds each, so the actual stop comes at about 4 hours 26 minutes at the latest, during which the checkpoints exist only in node memory. The "4 consecutive hours" in the table above should be read the same way.

How it was verified:

- Every branch of the change was tested on the cluster login node with a fake scheduler command and temporary directories, and all 24 items passed (normally not syncing the processes' logs, every Nth sync, a full sync at the last one, a sync that keeps failing still stops, no stop after relaxing, 6 cases of "queue the next segment or not", 3 cases of waiting for the home directory to catch up at start).
- Two tests were added to the repository for the sync script. These tests run only on Linux and are skipped on this machine (Mac), so they have not actually run yet and wait for CI.
- **Not verified:** the whole job script has not been walked through from start to end in a real job. The step of attaching the checkpoint will be visible only when 23440 starts; the step of "queue the next segment first at the end of a segment" will be visible only when the first segment ends (about 24 hours after starting).

Both replaced files on the cluster kept their originals: the job script `train-auto.sbatch.23393`, and the shared sync script `gz_job_lib.sh.bak-20261130-pre-ranklogs`.

### November 30, 20:17: from 23440, the formal resume enables the scoring optimization

By the owner's decision, 23440, when restoring from the checkpoint, directly turns on `factor_scorer_input=true`, and later automatic resumes keep it. When one play has multiple candidates, the scorer computes the position information they share only once. The original two cards and eight training processes are kept. At 20:17, when checked on the cluster, the job was still queued, so there is no GPU training record under the new configuration yet.

The changes to five Python files involving scoring and configuration were moved onto the original training package. The new package `gz-full-actions-scorer-625861fbbcef.tar.gz` has SHA256 `d9a8405919ca803af5ebbcc7f8672cbb514eda8ab160c460b10a4918de191f75`, and the rules-engine digest is the same as the original package. Slurm saved the old script; 23440 selects the new package and resume parameters through the `mps-step.sh` that this round's training reads before starting, and later jobs directly use the updated `train-auto.sbatch`. The two scripts and the source package were verified on the cluster, and locally, using a small checkpoint from the old package, we verified that the new package can continue updating and writes the switch into the checkpoint. After the job starts, `inference.factor_scorer_input` can be seen in `manifest.json` in the training directory.

### November 30, 20:55: old-checkpoint seats now play the highest-scoring play (owner's decision)

The owner decided: old checkpoints in training should not play by probability but by their strongest way of playing. The basis is the November 27 measurement: when an old checkpoint plays by probability, it is 0.33 to 0.37 levels weaker than when it plays the highest-scoring play ([gap check](gap-diagnostics-2026-11-27.en.md) section 5).

What changed:

- A new switch `--snapshot-greedy` (on resume use `--resume-set snapshot_greedy=true`), off by default. When on, every seat occupied by an old checkpoint (opponents and partners alike) plays its own highest-scoring play, the same way as in evaluation.
- The seats the model being trained occupies itself are unchanged and still play by probability: every play they make is the training data, and this training method needs them to try other ways of playing. One seat per table is always it, and each of the other three has a one-half chance of being an old checkpoint, so on average each table has 1.5 old-checkpoint seats and 2.5 seats of itself.
- Only the move-selection step was changed; the model, the inputs and the rules engine were not touched, and checkpoints still load.

How it was attached to this run:

- New source package `gz-full-actions-greedy-6f699aee6a44.tar.gz` (SHA-256 `619f6c59b40945e4eeedd8a924618655d5198060151fdafc0bef3f14e0fd951f`, `source_sha256` `6f699aee…`). It was built on the package the cluster is using: four training files plus one new test file, everything else byte-for-byte identical, and the rules-engine digest unchanged.
- Job 23440 was still queued at the time (the scheduler estimates it starts on December 1 at 13:04). The `mps-step.sh` it reads before training and the `train-auto.sbatch` used by later segments have both been replaced with the new package and carry this switch; the old scripts were kept on the cluster and on this machine (`*.before-greedy-23440`). After upload, the SHA-256 of the three files was verified on the cluster.
- Training continues from update 2,334, not from scratch.

Verification:

- `tests/test_history_snapshot_greedy.py` was added to the repository: the two move-selection paths (computing per checkpoint, and computing merged together) choose the same play; old checkpoints really play their own highest-scoring play; the seats being trained still play by probability; resume can turn it on and write it into the checkpoint. 13 pass on this machine and 12 GPU cases are skipped. The full check `./scripts/check.sh` passes.
- The same tests and the five adjacent test files were run in the new package: 128 pass and 63 GPU cases are skipped.
- On this machine we walked through the same resume as the job: using the cluster's original source version and the job's training parameters (2 processes, 4 tables per process, CPU, dropping the one item that can only run on a GPU) we trained 4 updates and saved a checkpoint, then used the new package with `factor_scorer_input=true` and `snapshot_greedy=true` to continue to update 8. It ended normally, the numbers were finite, and `population.snapshot_play` in `manifest.json` is `greedy`.

Not done: the new package has not run on a GPU; the effect of this change on playing strength must wait for this run's evaluation. After it starts, see `population.snapshot_play` in `manifest.json` in the training directory, and the job log will have a line `formal resume u2334: factor_scorer_input=true snapshot_greedy=true`. After the switch, the value network has to readapt, and its explained variance will be lower for the first few hundred updates.

### November 30, 21:00: this run ends here, retrain from scratch

The owner decided that evening: the day had many changes and this run had been trained for only about 6.7 hours, so just train from scratch with these changes. At 21:00 the new run's job 23470 was submitted and the still-queued 23440 was cancelled. So the "continue from update 2,334" in the two subsections above did not happen: this run stopped at update 2,334 (153 million decisions) and was not evaluated. Its checkpoints, logs and scripts in the cluster home directory are kept and were not deleted. For the new run see the [launch record](greedy-fresh-run-2026-11-30.en.md).
