[中文](speed-training-2026-12-12.md) | **English**

# Training speed-up for Lemma and Theorem

Speed measured on December 11–12, 2026. The last check of the resumed training was at 15:06 on December 12. All times below are Toronto time.

**How much the number of decisions completed per second in production training increased**　Lemma +46.7% [+45.7%, +47.7%], Theorem +38.6% [+37.9%, +39.4%]. Brackets are 95% intervals.

Both lines have deployed the fixed version `3b83aea95caf`. Both sides batch several matches together, swap whole matches according to the number of candidate moves, merge inference, rebuild the learner's history cache ahead of time, and enable fused Adam. Theorem also lets sampling and learning reuse idle GPU memory. All legal moves, FP32 weights and the existing TF32 compute setting are kept.

After the first switch, the inference weights turned out not to be refreshed in time, and both lines were retrained from the full checkpoints taken before the switch. The table below compares the original and fixed versions; the time spent during the withdrawal is counted in the [actual progress counted from the first switch](#actual-progress-counted-from-the-first-switch).

[Same-machine comparison](#same-machine-comparison) · [Head-to-head at equal time](#how-strength-changes-with-more-training-in-the-same-time) · [Blackwell-specific tests](#separate-test-on-rtx-pro-6000-blackwell) · [Parameters and recomputation](#scope-and-reproduction)

## Measured results for the two production training lines

Both sides continue from their own full checkpoint with the same accelerated code. After the switch, 16 updates were run first so the caches and kernels were ready, and then compared with the last stretch of continuous training before the switch. Each side has 1,984 updates, 130,023,424 decisions in total. A periodic save happens every 124 updates. Switching, compilation and queueing time are looked at separately.

![Decision throughput of production training before and after the switch](assets/speed-training-2026-12-12-production.png)

| Model and platform | Decisions/second | Decision throughput gain | Learning samples/second gain | Time saved per 100 million decisions |
| --- | ---: | ---: | ---: | ---: |
| Lemma · Velocity · 2 × L40S | 4,208 → 6,176 | **+46.7% [+45.7%, +47.7%]** | +46.9% [+45.9%, +47.8%] | 2.10 hours |
| Theorem · CloudRift · 2 × RTX PRO 6000 | 4,582 → 6,352 | **+38.6% [+37.9%, +39.4%]** | +38.7% [+37.9%, +39.4%] | 1.69 hours |

**Lemma** compares updates 19,238–21,221 with 21,238–23,221. The average round time fell from 15.57 s to 10.61 s, and optimizer steps/second rose +46.1% [+45.0%, +47.3%]. Splitting each of the two stretches in order into 16 save periods and comparing them one by one, the new version has higher throughput in all 16 periods. Training continuously for 24 hours at this speed is expected to do 170 million more decisions [167, 173] million. [Per-round data](data/speed-training-2026-12-12/window-lemma.csv) · [Configuration and intervals](data/speed-training-2026-12-12/window-lemma.json)

**Theorem** compares updates 24,909–26,892 with 26,909–28,892. The average round time fell from 14.30 s to 10.32 s, and optimizer steps/second rose +38.3% [+37.5%, +39.2%]. Splitting each of the two stretches in order into 16 save periods and comparing them one by one, the new version has higher throughput in all 16 periods. Training continuously for 24 hours at this speed is expected to do 153 million more decisions [150, 155] million. [Per-round data](data/speed-training-2026-12-12/window-theorem.csv) · [Configuration and intervals](data/speed-training-2026-12-12/window-theorem.json)

**Theorem's training cost** is computed at CloudRift's production dual-GPU machine price of 3.98 USD per hour. Per 100 million decisions it falls from about 24.13 to 17.41 USD, saving 6.72 USD [6.61, 6.83]. The saved credit continues to go to self-play, with about 25 minutes reserved before shutdown for the full checkpoint and the upload. The independent speed tests below use a different machine with a different hourly price.

Each of the two stretches is cut into blocks of 31 consecutive updates, resampled cyclically by block 10,000 times, and the brackets take the middle 95%. Speed is total quantity divided by total time. The gains per 100 million and per day are extrapolated from the observed speed. In production, the opponents, deal lengths and node load vary, and the intervals reflect only the fluctuation within the observation window. The independent comparisons below run the old and new versions on the same machine.

### Per-round time and GPU memory in production

| Model | Self-play seconds | Learning seconds | New version, highest reserved per GPU | New version, maximum allocation retries |
| --- | ---: | ---: | ---: | ---: |
| Lemma | 5.54 → 3.18 | 10.10 → 7.10 | 38.5 GiB | 0 |
| Theorem | 4.99 → 2.87 | 9.02 → 7.27 | 84.8 GiB | 0 |

Self-play and learning each take the time of the slowest process in the round, then are averaged over the whole window. When the two come from different processes they cannot be added directly. The per-GPU reservation adds up the peaks that the four processes on the same GPU recorded in the same round, and may be higher than the actual use at any one moment. On both sides the decision counts, optimizer steps and training sample counts of all 8 processes were checked, and the losses and gradient norms are finite.

### Timing from the fixed version's takeover

This table starts timing only from the request to switch to the fixed version, and includes handover, loading and warm-up. The next section accounts separately for the total since the first switch. Only decisions after the handover breakpoint are counted, with the end point at the moment the progress was read, including even the log synchronization delay. The table below takes conservative values; the read time is in whole seconds and timing is rounded up by one second. The saved time is converted using the measured speed before the switch.

| Model | Confirmed completed updates | Time counted from handover | Decisions/second at least | Versus old speed | Estimated time saved so far |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lemma | 2,137 | 392.9 minutes | 5,940 | +41.2% | 161.7 minutes |
| Theorem | 2,339 | 410.1 minutes | 6,228 | +35.9% | 147.4 minutes |

**Why keep whole-match swapping (`balance_candidates`)**　A run from scratch or a short resume sees only one self-play trajectory. Comparing this switch alone, the two Lemma versions each ran 124 updates from the same breakpoint and played 1,024 seat-swapped deals directly. The side with it on had a win rate of 50.49% [48.73%, 52.25%]. Turning only this switch off, Theorem in a 20-round short test gained 2.3% [0.7%, 3.5%] in decision throughput, and the effective learning-sample throughput changed by −0.5% [−2.3%, +1.4%], with no clear benefit. Both production lines keep this switch. Long-term strength depends on later evaluation.

## Withdrawing the first version and retraining from clean checkpoints

The source used in the first switch was `9c77ebebf72c`. Fused Adam updated the weights, but PyTorch's parameter version counter could stay unchanged. Merged inference previously relied on this version counter to decide whether to copy the weights again. At play time it kept using the old model, while learning read the new model. This problem can be reproduced directly and has nothing to do with the win-rate fluctuation of short-fork matches.

Both lines kept the affected checkpoints and logs, and retrained from the last full breakpoint before the switch. **For the same number, check the source fingerprint in the checkpoint**. Within the ranges below only `3b83aea95caf` is used, and the new monitor names end in `-refresh`. The engine did not change, and both `balance_candidates` and fused Adam were kept.

| Model | Recovery point | Withdrawn updates | Missed writes, lower bound / comparable count | Unwritten after the fix / comparable count |
| --- | ---: | ---: | ---: | ---: |
| Lemma | u21221 | u21222–21417, 196 updates | 803 / 1,560 | 0 / 17,088 |
| Theorem | u26892 | u26893–28019, 1,127 updates | 4,563 / 9,008 | 0 / 18,704 |

Comparable counts are taken per process over two adjacent rounds. Every process received learning samples in every round. If the weight-write counter did not increase, it can be determined that the round missed a refresh. The counter also includes the added sparring partners, so it gives only a lower bound on missed refreshes. After the fix, the learner's weight copy is actively cleared at the end of each round and reloaded in the next. The weights and caches of historical opponents continue to be reused. The move-selection regression on identical inputs is described below.

![Comparison of the mean policy difference from the original version, for the first version and after the fix, on both lines](assets/speed-training-2026-12-12-refresh.png)

The approximate KL measures the difference between the policy at sampling time and the policy at learning time. For each line, three records of equal length are taken, the length being the number of withdrawn updates. Each round first averages over 8 processes, then averages over updates. The difference is after the fix minus the original version, and the brackets are 95% intervals resampled in blocks of 31 updates.

| Model | Before the switch | First version, withdrawn | After the fix | After the fix minus before the switch |
| --- | ---: | ---: | ---: | ---: |
| Lemma | 0.00878 | 0.02379 | 0.00894 | +0.00015 [−0.00075, +0.00110] |
| Theorem | 0.00901 | 0.02881 | 0.00875 | −0.00025 [−0.00092, +0.00038] |

**GPU memory and numerical checks recorded from the first round to the last round after the restore**

This includes warm-up. Every process reported in every round that TF32 was in effect and merged inference was on. When scoring positions, the number of times a seat identity could not be found is zero. The policy and value losses, gradient norms, policy entropy and clip fraction are all finite. Per-GPU memory is the sum of the four-process peaks in the previous table, and does not include the driver, the CUDA context and other processes.

| Model | Updates checked | Allocated peak per GPU | Reserved peak per GPU | Allocation retries | Clear GPU cache each round |
| --- | ---: | ---: | ---: | ---: | --- |
| Lemma | 2,137 | 38.0 GiB | 38.5 GiB | 0 | Yes |
| Theorem | 2,339 | 81.2 GiB | 84.9 GiB | 0 | No |

Looking back at the independent speed-test machines, Theorem's ct10 and ct11 showed 107 and 105 unwritten cases respectively among 200 comparable records each, and the related timings and head-to-head matches were withdrawn. The long from-scratch comparisons on both sides, the Lemma same-breakpoint long comparison and the comparison that switched only whole-match swapping did not use fused Adam, and the merged-inference side did not show this stalled counter. [Trial re-check](data/speed-training-2026-12-12/refresh-controls.json) · [Per-round records](data/speed-training-2026-12-12/recovery.csv) · [Check statistics](data/speed-training-2026-12-12/recovery.json)

### Actual progress counted from the first switch

Counted from the moment the first switch request was issued, with the withdrawn branch, queueing, recovery, compilation, saves and log synchronization all kept in. Progress counts only updates after the retraining that all 8 processes can verify. The net saved time is estimated as the time originally needed to complete these decisions minus the whole stretch of time actually occupied. The original speed is taken from the production training window above. The 95% interval of the net saved time resamples only the original speed, holding the elapsed time and the confirmed completed work fixed.

| Model | Toronto time | Effective decisions | Actual elapsed | Decisions/second lower bound after counting the rollback | Versus original speed | Estimated net time saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lemma | 12-12 07:33 to 12-12 14:43 | 140,050,432 | 7.16 hours | 5,435 | +29.2% | +2.09 [+2.04, +2.13] hours |
| Theorem | 12-12 04:58 to 12-12 15:06 | 153,288,704 | 10.14 hours | 4,199 | −8.4% | −0.85 [−0.88, −0.81] hours |

From the first switch request to the last training record of the withdrawn branch, Lemma took 37.1 minutes and Theorem 198.5 minutes. For Theorem this stretch consumed about 13.17 USD of production training credit. The table above has already deducted this period, and it should not be deducted again. [Timing points](data/speed-training-2026-12-12/recovery-clocks.csv) · [Recomputation program](data/speed-training-2026-12-12/recovery.py)

**Whether the speed holds after the main speed-test window ended**

The table below uses only the updates the new version completed after the main window ended, still including periodic saves. The comparison baseline keeps the original speed from before the switch. The two stretches are sampled independently, 31 updates per block, taking the middle 95%.

| Model | Update range under continued observation | Decisions/second | Decision throughput gain | Learning samples/second gain |
| --- | --- | ---: | ---: | ---: |
| Lemma | u23222–23358, 137 updates | 6,146 | +46.0% [+43.2%, +48.1%] | +47.2% [+43.6%, +49.7%] |
| Theorem | u28893–29231, 339 updates | 6,200 | +35.3% [+33.1%, +37.1%] | +36.7% [+34.4%, +38.6%] |

**Counting the temporary speed tests in the same CloudRift account too.** If all 20.66 USD of speed testing were converted into Theorem production training at the same whole-machine price, about 5.19 more hours could have run. Calculated up to the cutoff in the table above, the estimated net gain after deducting this part is −6.04 [−6.07, −6.01] original-speed training hours. RunPod is accounted separately. This conversion assumes the original training could have kept its original speed.

## Same-machine comparison

The two long from-scratch comparisons below use the general acceleration package, without fused Adam yet, and Theorem still clears GPU memory between sampling and learning. The final production settings and measured rates are above.

**Lemma on dual L40S completed 16.78 million decisions, cut from 92 min 56 s to 57 min 21 s.** Given the same roughly 93 minutes to both versions, the new version did 9.83 million more decisions, got 5.85 million more learning samples, and finished 13,341 more matches. In seat-swapped play between the two, the new version won 56.18% [55.31%, 57.04%].

**Theorem on dual RTX PRO 6000 Blackwell completed 21.63 million decisions, cut from 65 min 49 s to 54 min 02 s.** Given roughly 66 minutes to each version, the new version finished 397 updates and the original 330. The new version did 4.39 million more decisions, got 2.61 million more learning samples, and finished 4,342 more matches.

The main gains come from two things. First, before each weight update, the moves of eight matches are computed together as much as possible, cutting repeated forward and backward computation. Second, during play the current model and past versions go into the same inference pass, cutting the empty computation spent on aligning lengths. Multi-GPU keeps using NCCL. The extra shared-memory copy setting depends on the actual transfer path and whole-round timing.

## Completing the same amount of training

Each update has 8 processes make 65,536 decisions in total. Timing runs from starting the training processes to the end of the target update, including initialization, warm-up, saves along the way and waiting between processes. The final disk write after the target update ends, machine setup and evaluation are counted separately. The table gives cumulative values from one run per group.

| Model and machine | Updates each | Decisions per group | Original | New | Saved | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 256 | 16,777,216 | 92 min 56 s | 57 min 21 s | 35 min 35 s | +62.1% |
| Theorem · 2 × RTX PRO 6000 | 330 | 21,626,880 | 65 min 49 s | 54 min 02 s | 11 min 46 s | +21.8% |

![Lemma cumulative training time and decision count on 2 × L40S](assets/speed-training-2026-12-12-cumulative.png)

![Theorem cumulative training time and decision count on 2 × RTX PRO 6000](assets/speed-training-2026-12-12-cumulative-c.png)

## Training completed in the same time

In self-play, even when two groups make the same number of decisions, the number of samples available for learning differs. For example, the cards played by sparring partners also count toward total decisions, but the samples used to update the weights come only from the learner's seat. It also depends on how many times the weights were adjusted during training, that is, the optimizer steps.

First run the original to the target update count in the table. When the new version passes the same update count, a checkpoint is kept, and it then runs on to the complete update closest to the original's total elapsed time. Each cell below is the measured total, original → new, keeping the time difference of the unfinished round.

![Change in decisions, samples, optimizer steps, deals and complete matches in the same elapsed time](assets/speed-training-2026-12-12-completed.png)

| Model and machine | Seconds | Updates | Decisions | Effective samples | Optimizer steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 5576.4 → 5575.2 | 256 → 406 | 16,777,216 → 26,607,616 | 10,289,298 → 16,136,300 | 8,606 → 13,326 |
| Theorem · 2 × RTX PRO 6000 | 3948.5 → 3952.0 | 330 → 397 | 21,626,880 → 26,017,792 | 13,190,316 → 15,795,704 | 10,816 → 12,838 |

The number of deals and whole matches is also worth a separate look. After switching to another training trajectory, the number of decisions needed for one deal changes. [Speed by deal and by match](data/speed-training-2026-12-12/completed.json)

| Training environment | Deals completed at equal decisions | Matches completed at equal decisions | Deals completed at equal time | Matches completed at equal time |
| --- | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 304,162 → 292,261 | 27,056 → 26,256 | 304,162 → 448,282 | 27,056 → 40,397 |
| Theorem · 2 × RTX PRO 6000 | 367,487 → 348,790 | 33,139 → 31,083 | 367,487 → 419,724 | 33,139 → 37,481 |

## How strength changes with more training in the same time

The same set of deals is played twice with the two sides swapping seats. Both sides use the same evaluation code and each chooses its own highest-scoring move. In every row, the new version plays the original's final checkpoint on the same machine. The deal group is the sampling unit, the two tables are counted together, and brackets are 95% intervals. The net levels won per deal count both winning and losing and the margin of winning and losing.

| New vs. original | Deal groups | New version win rate (%) | New version net levels per deal |
| --- | ---: | ---: | ---: |
| Lemma · 2 × L40S · equal decisions | 4,096 | 52.93 [52.05, 53.80] | 0.157 [0.120, 0.193] |
| Lemma · 2 × L40S · equal time | 4,096 | 56.18 [55.31, 57.04] | 0.295 [0.259, 0.333] |
| Theorem · 2 × RTX PRO 6000 · equal decisions | 4,096 | 48.71 [47.83, 49.61] | -0.079 [-0.119, -0.038] |
| Theorem · 2 × RTX PRO 6000 · equal time | 4,096 | 50.02 [49.15, 50.92] | 0.069 [0.032, 0.107] |

![Equal-training and equal-time versions each playing the same original](assets/speed-training-2026-12-12-quality.png)

On the Lemma line, the new version is already ahead when both sides have trained 256 updates. Using the saved time to train to 406 updates raises the win rate against the same original by another 3.25 percentage points [2.06, 4.43]. Both rounds are played against the original's 256th checkpoint, which directly answers whether this extra training is useful. It cannot be concluded from this that the batch swapping itself raises strength.

On the Theorem line, after 330 updates the accelerated version's win rate is 48.71%, 1.29 percentage points below even. Letting it continue to 397 updates brings the win rate back to 50.02%, with the interval including 50%. Paired by deal, the extra 67 updates raise its win rate against the same original by 1.32 percentage points [0.10, 2.51], and the average net levels per deal go from −0.079 to +0.069. This shows the value of more training in equal time, and the record of the regression at equal training amount should also be kept.

The change in the new version's results against the same original after this extra training is as follows. The difference is computed per deal group, and the two matches share the deals and the original model.

| New version at equal time minus at equal decisions | Win rate difference (percentage points) | Difference in net levels per deal |
| --- | ---: | ---: |
| Lemma · 2 × L40S | 3.25 [2.06, 4.43] | 0.138 [0.088, 0.188] |
| Theorem · 2 × RTX PRO 6000 | 1.32 [0.10, 2.51] | 0.148 [0.097, 0.198] |

At the same update count, the two sides have already seen different training deals. These intervals reflect only the error of the evaluation card draw. The randomness of each independent training run, the long-term ceiling and later changes in opponents are not within the intervals. [Per-group scores](data/speed-training-2026-12-12/per-deal.csv) · [Evaluation summary](data/speed-training-2026-12-12/strength.json)

## Sustained training speed in the same-machine comparison

This compares the cumulative work of the two groups over the same update range divided by elapsed time. Time is taken as the difference between two consecutive reports of the trainer, keeping the overhead of saves in between. The intervals here are resampled in blocks of several consecutive updates, with the original and the new version drawing the same update indices. Repeated 10,000 times, taking the middle 95%. This preserves short-term speed fluctuation, but cannot replace re-running on another machine. The exact range of each stretch and the results for different block lengths are in the [segment data](data/speed-training-2026-12-12/matched.json).

| Model and machine | Update range | Decisions/second | Decision throughput change | Samples/second | Sample throughput change | Optimizer steps/second change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 33–256 | 2,972 → 4,847 | +63.1% [+60.6%, +65.2%] | 1,779 → 2,892 | +62.5% [+60.1%, +64.6%] | +61.6% [+58.9%, +64.0%] |
| Theorem · 2 × RTX PRO 6000 | 33–330 | 5,469 → 6,664 | +21.9% [+19.3%, +24.4%] | 3,268 → 3,992 | +22.2% [+19.5%, +24.8%] | +19.6% [+16.9%, +22.4%] |

On dual L40S, Lemma's average sampling time per round fell from 6.52 s to 4.06 s, and learning from 15.70 s to 9.39 s. Both stages contribute. Looking only at the second half, updates 129–256, decision throughput rose 61.0% [58.0%, 63.6%] and effective sample throughput rose 61.0% [57.9%, 63.7%].

On dual RTX PRO 6000, Theorem's average sampling time per round fell from 3.32 s to 1.90 s, and learning from 8.26 s to 7.32 s. Looking only at the second half, updates 166–330, decision throughput rose 17.9% [14.9%, 21.0%] and effective sample throughput rose 18.0% [14.9%, 21.1%]. The breakdown takes the slowest process in each stage, which may come from different processes, so the parts cannot simply be added.

![Change in decision throughput of each model on the GPUs measured](assets/speed-training-2026-12-12-platforms.png)

### Converted to a whole day

Assuming the throughput of the stretch in the table above is sustained, how much more training an original 12 or 24 hours could do, or how many hours earlier the original task could be finished. This counts only the time the machine is actually training; queueing, restarts and changes in deals over long training will change the result.

| Model and machine | Original duration | Extra decisions (millions) | Extra effective samples (millions) | Hours saved to complete the original decision count |
| --- | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 12h | 81.0 [77.5, 83.8] | 48.1 [46.0, 49.6] | 4.64 [4.53, 4.74] |
| Lemma · 2 × L40S | 24h | 162.0 [155.1, 167.7] | 96.1 [92.0, 99.2] | 9.29 [9.06, 9.47] |
| Theorem · 2 × RTX PRO 6000 | 12h | 51.6 [45.6, 57.7] | 31.3 [27.5, 35.2] | 2.15 [1.94, 2.35] |
| Theorem · 2 × RTX PRO 6000 | 24h | 103.3 [91.2, 115.4] | 62.6 [54.9, 70.3] | 4.30 [3.89, 4.70] |

At the whole-machine hourly price of the speed tests, the cost per million decisions and per million effective samples of the two groups is estimated as follows. The school's machines are not billed at the prices here.

| Model and machine | USD/hour | USD/million decisions | USD/million effective samples |
| --- | ---: | ---: | ---: |
| Lemma · 2 × L40S | 1.30 | 0.1215 → 0.0745 | 0.2029 → 0.1249 |
| Theorem · 2 × RTX PRO 6000 | 5.58 | 0.2834 → 0.2326 | 0.4742 → 0.3882 |

### Can this ratio be multiplied onto the production task's speed

Not directly. Two production training windows kept from December 10, 300 updates each, include the time of disk writes in the middle. On Velocity's dual L40S, Lemma updates 16,313–16,612 ran at 4,219 [4,173, 4,261] decisions/second. On dual RTX PRO 6000, Theorem updates 17,315–17,614 ran at 4,597 [4,555, 4,631] decisions/second. The two models, the two machines and the opponent pools all differ. These two stretches only give the order of magnitude of the old training; conclusions rest on the same-machine, same-task comparison. [Historical production windows](data/speed-training-2026-12-12/previous.json)

## Where the time was saved

**During learning, compute the same batch in one go as far as possible.** Before, each process got 8 matches and computed 4 per pass in two passes. Now they are computed together as far as possible. Each time the same number of matches still updates the weights, and every sample is still learned twice. The number of legal moves can differ a lot between deals. A single batch targets 22,000 moves, and if it is too large it is split by whole match. When a single match exceeds the target by itself, all its moves are still kept, so this number cannot guarantee never exceeding GPU memory.

Shuffle first the way it was done before. Only when the heaviest batch does not fit, try swapping whole matches with the lightest batch. The receiving batch must fit, the gap between the two batches must shrink, and the last incomplete batch is left as it was. This may change which samples jointly affect one weight update. A few auxiliary tasks average over cards or events, and changing the batching also slightly changes their weights. Measured on 6 dense inputs of the old model, comparing the 4-matches-at-a-time approach with the up-to-8, target-22,000 approach, the relative difference of the policy gradient was 0.056%–0.277% (local CPU, fixed samples, no weight update). Both approaches keep the legal moves, the model structure and the training objective.

**During play, merge repeated work.** The model being learned and the old versions are inferred together, each reading its own weights. The model being learned still chooses moves by probability, and the old versions choose cards as originally set. The information each seat can see is unchanged. History with the per-round summary (每局摘要) can also be computed together in advance, reading only public events that have already happened, and rebuilt after the weights change. When some version has many moves to process, the other versions need not all be padded to the same length.

**Reduce transfer and waiting.** Data is uploaded with pinned memory. The advantage statistics of the same learning pass are communicated in one merged call, processes on the same GPU write directly into a shared gradient buffer, and one process per GPU takes part in the cross-GPU sum. A shared-memory handle is created separately for each receiver and released collectively before exit. The CUDA IPC resource warning that the original repeatedly produced on exit on dual L40S fell from 8 to 0 in a short test on the main repository.

### Filling the history opponents from the same breakpoint

From the same breakpoint saved at the original's 256th update, 16 different old versions taken from this line's 128th and 256th checkpoints were loaded, with 4 recent versions kept in addition. Both groups continued training for 30 updates on dual L40S, each completing 1,966,080 decisions. What is measured is the time from loading complete to the end of the 30th update. The original took 657.30 s and the new version 406.98 s, 250.32 s less. This set covers the overhead when there are many opponents, while the model itself is still very young.

![Whole-round, sampling and learning time on two L40S when the history opponents are full](assets/speed-training-2026-12-12-phases.png)

In the last 20 updates, throughput rose from 2,950 to 4,773 decisions/second, an increase of **61.8% [58.6%, 64.9%]**. Effective samples/second rose 64.8% [61.6%, 68.3%], and optimizer steps/second rose 59.4% [55.4%, 62.9%]. See [per-update records from the same starting point](data/speed-training-2026-12-12/aged-bt2.json).

### Theorem with a CPU count close to the production machine

On RunPod's dual RTX PRO 6000, both versions of training were limited to 14 logical CPUs, taking 7 distinct cores from each of two sockets. The CloudRift production machine was allocated 14 logical CPUs, but the processor and the GPU interconnect still differ. Both versions continue from the full checkpoint at the 330th update of Theorem's speed-test original, with 16 old versions of this line fixed in the history opponent pool and 4 rolling-updated recent versions kept in addition.

After loading, each continued for 26 updates; the original took 314.24 s and the new version 252.22 s. In the last 20 updates, throughput rose from 5,315 to 6,640 decisions/second, an increase of **+24.9% [+23.2%, +26.5%]**, effective sample throughput changed by +25.6% [+23.6%, +27.4%], and optimizer steps/second changed by +23.0% [+20.0%, +26.0%]. Sampling shortened from 3.89 s to 2.32 s, and learning went from 8.10 s to 7.00 s. The intervals use paired sampling with 4 updates per block. [Per-update records](data/speed-training-2026-12-12/aged-ct2.json)

With the same 14 logical CPUs and starting point, keeping the other acceleration settings and changing only one item: turn off whole-match swapping while still processing all eight matches in one pass as far as possible. In the last 20 updates the decision throughput changed by +2.3% [+0.7%, +3.5%], and the sample throughput changed by −0.5% [−2.3%, +1.4%]. [Per-round results](data/speed-training-2026-12-12/aged-ct9.json)

In the last 20 updates, with whole-match swapping on, the eight processes made 45 swaps in total. Both sides made 1,310,720 decisions each, and with it on there were 778,110 learning samples, with it off 757,359. With it off the decision throughput is slightly higher, but the interval of effective sample throughput crosses zero. The deals differ, and so does the number of cards the learner actually plays. The production recipe keeps whole-match swapping.

Each of the groups above continues for 26 updates from the same breakpoint, then plays seat-swapped matches against the original continued for the same number of updates. The general acceleration version, 2,048 deal groups, win rate 50.05% [48.83%, 51.27%], net +0.038 levels per deal [−0.012, +0.088]. The general version with whole-match swapping off, 1,536 deal groups, win rate 50.39% [48.96%, 51.79%], net +0.004 levels per deal [−0.059, +0.063]. This stretch is very short and was used mainly to check whether any obvious regression appears immediately after the switch.

### The new rule engine in the main repository

The old training line must keep the rule engine of that time. Separately, 55 updates were run from scratch on the new engine, and the trainer timings of two runs of the original and the final candidate were 1,168.53, 1,139.40 and 705.79 s. Computed from the average time of the two original runs, completing the same 3,604,480 decisions gives a throughput increase of **63.5%**. The figure below takes only updates 36–55, so the early individual trials can be told apart. The last row is likewise compared with the original. The original re-run against itself already differs by 2.44% [0.80%, 4.05%], so a change of around one percent cannot be treated as a reliable gain.

![Comparison on the same dual-L40S machine of the original, early batching, compute graph, shared-memory copy and the recommended configuration](assets/speed-training-2026-12-12-early.png)

### NCCL and GPU model

When training on two or more GPUs, the existing `ipc` backend already uses NVIDIA's multi-GPU communication library NCCL. Within one machine, when devices cannot access each other directly, NCCL can transfer through host shared memory. Whether NCCL can be used and whether one copy path is faster are two separate questions. See [NVIDIA's shared-memory documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-shm-disable) and [the copy options of this version, 2.28.9](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/transport/shm.cc#L61-L62).

On dual L40S, the processes actually took `SHM/direct/direct`. Testing the cross-GPU sum alone, setting `NCCL_SHM_USE_CUDA_MEMCPY=1` took `SHM/CE/direct`. Starting once each in the order default, on, on, default, with 5 warm-ups for each size and then 30 measurements. For two arrays of sizes close to the two models' gradient scale, the single-call median fell from 12.02 to 10.67 ms and from 25.59 to 22.58 ms. In the whole-round trial in the figure above, the decision-throughput change with the copy on, relative to compute graph only, was **−1.45% [−3.21%, +0.53%]**. Then with the final candidate from the same breakpoint, keeping the full opponent pool, 30 updates were measured each. In the last 20, with the copy on, the decision throughput change was **+0.37% [−1.59%, +2.63%]** and the learning-sample throughput change was −0.97% [−3.10%, +1.24%]. On dual L40S the default NCCL routing is kept; when changing machines, look at the whole round. [Comparison for the final version](data/speed-training-2026-12-12/aged-bt3.json)[Routes and per-call latency](data/speed-training-2026-12-12/collective.json)

Why is it fast when measured alone but shows no change in training? In the development version on dual L40S, with inputs fixed and after warm-up, the learning step was timed three times. One process on each of the two GPUs handles the cross-GPU sum, 6 records in total. The 34 cross-GPU sums in each learning pass add up to a median of 419 ms, the learning stage is 8,090 ms, and the sum accounts for 5.19% (quartiles 5.17%–5.24%). Even if all these sums were shortened by 11%, converting by the share would save only about 0.6% of learning time. A complete update also has sampling and other overhead. [Sum timing breakdown](data/speed-training-2026-12-12/leader-time.json)

RunPod's two RTX PRO 6000 Blackwell Workstation Edition cards went through the direct GPU-to-GPU `P2P/CUMEM` all four times. The median Theorem-size gradient sum was 17.054 ms by default [quartiles 17.028, 17.130] and 17.040 ms with the copy option on [17.011, 17.116]. This path does not go through host shared memory at all. How the two cards are connected also varies by machine: the same card model on RunPod is connected across two CPU sockets (`SYS`), and on the CloudRift production machine through the same PCIe host bridge (`PHB`). Both sides let NCCL choose the transfer path itself. [Four measured records](data/speed-training-2026-12-12/collective.json)

The new code picks a path by GPU capability and the current data shape. The grouped computation requires NVIDIA Ampere or newer, Triton and TF32 enabled. The compute capability of L40S and RTX PRO 6000 Blackwell is 8.9 and 12.0 respectively; see the [NVIDIA model table](https://developer.nvidia.com/cuda/gpus). Both lines keep FP32 storage and the originally permitted TF32 matrix multiplication. The grouped computation explicitly rounds inputs to TF32; see [Triton's note on dot-product precision](https://triton-lang.org/main/python-api/generated/triton.language.dot.html) and [NVIDIA's PTX conversion instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt). It did not switch to BF16, FP16 or FP8, and no branch was written by the model string of 5090, L40S or PRO 6000.

### Why the earliest highest number was not carried forward

On December 11, screening was first done on dual RTX 5090. In updates 19–38, one setting that turned on several changes at once (`portable-f`) was **82.9% [74.6%, 92.3%]** faster than the original. But the model at update 38 played the original over 1,024 seat-swapped deal groups with net levels per deal of **−0.158 [−0.239, −0.076]**. Another group (`joint-f`) was 61.1% [56.3%, 66.3%] faster and scored −0.019 [−0.100, +0.060] on the same deals. Later trials moved to the main training hardware, and no dedicated path was written for the 5090.

On dual L40S, adding a partial learning compute graph to the early batching scheme (`b2` relative to `b1`) made the whole round only 1.13% [−0.11%, +2.53%] faster. After training 55 updates, each played 1,024 deal groups against the same original: the group with the compute graph scored −0.165 [−0.240, −0.086], and the group without scored +0.079 [+0.006, +0.160]. The original trained a second time and then played against the original also differs by −0.035 [−0.114, +0.042]. One short training run cannot separate the effect of the implementation from the difference in random trajectories. Weighing speed, GPU memory and the early matches, the main comparison did not turn on the learning compute graph. [Switches and speed of each group](data/speed-training-2026-12-12/measurements.json) · [Early match results](data/speed-training-2026-12-12/strength.json)

### Lemma trained once more from the same full checkpoint

A short resume once gave the opposite result. After filling the history opponents, each version trained 30 updates and played seat-swapped over 1,024 deal groups; the new version's win rate was 48.83% [47.07%, 50.49%], net −0.089 levels per deal [−0.160, −0.016]. In this evaluation the temporary checkpoint read the first time lacked a version marker; after completing the format, the same weights were re-evaluated. Another group, each trained from a random start to the 128th update, gave win rate 50.00% [48.24%, 51.76%] and net +0.079 levels per deal [+0.007, +0.151].

So, on another dual-L40S machine, with seed 2026120701 running from scratch to update 248, the same weights, optimizer and sparring-partner checkpoint were used for two independent continuations. A save was made every 124 updates. This group uses the general acceleration package, without fused Adam yet. Each side continued for 248 updates, including startup and saves along the way, and the cumulative time fell from 90.9 minutes to 56.6 minutes, with decision throughput up **+60.8% [+55.8%, +66.1%]**. The interval is likewise sampled in blocks, 31 updates per block.

The old version took 5456.7 s. The new version took 5461.9 s, continued for 398 updates, and completed 9,830,400 additional decisions. Each was played seat-swapped against the original's 496th checkpoint on the same 4,096 deal groups.

| New version checkpoint | Against the original |
| --- | --- |
| Equal training amount, update 496 | Win rate 49.93% [49.04%, 50.82%], net −0.068 levels per deal [−0.105, −0.031] |
| Equal time, update 646 | Win rate 52.36% [51.48%, 53.25%], net +0.092 levels per deal [+0.055, +0.131] |

After this equal-amount training, the win rates of both sides are close, and the original wins about 0.07 more levels per deal on average. After training 150 more updates in equal time, the new version's win rate against the same original rose by 2.43 percentage points [1.25, 3.61], and net levels per deal rose by 0.160 [0.112, 0.210]. The two evaluations are paired by deal. The two new-version checkpoints come from the same training line, and the win-rate intervals describe only the uncertainty brought by the deals.

[Per-round data from the common starting point](data/speed-training-2026-12-12/window-e.csv) · [Cumulative results](data/speed-training-2026-12-12/window-e.json)

In addition, restarting from update 248, both runs used the acceleration package and trained 124 updates each, changing only whether whole matches may be swapped after shuffling. Without swapping it took 1743.1 s, with swapping allowed 1701.3 s. With swapping allowed, decision throughput changed by +2.5% [−0.1%, +5.3%] and effective sample throughput by +1.7% [−0.7%, +4.2%]. Both intervals include zero. This group could not confirm the speed-up from swapping on its own. Neither setting retried GPU memory allocation. [Comparison changing only whether whole matches are swapped](data/speed-training-2026-12-12/window-swap.json)

Each of the two versions played the same 2,048 deal groups against the original's 372nd checkpoint. The version without swapping had win rate 48.02% [46.78%, 49.24%] and net −0.110 levels per deal [−0.160, −0.060]. The version with swapping allowed had win rate 48.41% [47.22%, 49.63%] and net −0.130 levels per deal [−0.183, −0.081].

Swapping allowed relative to not swapping differs by +0.39 percentage points in win rate [−1.29, +2.08] and by −0.019 in net levels per deal [−0.091, +0.052]. The win rates of both short-trained checkpoints against the original are below 50%. Turning off swapping did not remove this deficit. Neither set of differences has a clear direction.

The two 372nd checkpoints, with swapping allowed and with it forbidden, played each other directly; computed for the side with swapping allowed, over 1,024 deal groups, win rate 50.49% [48.73%, 52.25%], net −0.008 levels per deal [−0.084, +0.065]. The last checkpoint of the same accelerated training line played the 496th checkpoint directly, 1,024 deal groups, win rate 53.96% [52.20%, 55.71%], net +0.181 levels per deal [+0.107, +0.254].

**Both lines keep `balance_candidates`.** This setting swaps whole matches, keeping all samples and legal moves. Batching changes which samples are updated together, and the training trajectory changes too. In the comparisons no obvious regression repeatably attributable to the swapping appeared. Move selection and gradients on fixed inputs, the GPU-memory stress tests on both card types and the equal-time matches all support keeping it. Later strength still has to be seen in the production training's matches.

## Separate test on RTX PRO 6000 Blackwell

Both physical cards are RTX PRO 6000 Blackwell Workstation Edition. Its [compute capability is 12.0](https://developer.nvidia.com/cuda/gpus). Though also Blackwell, the B200 has compute capability 10.0, and the number of warps that can be resident per compute unit and the available shared memory differ; see the [NVIDIA architecture guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html). This time the parameters were chosen directly on 12.0 using the input sizes Theorem encounters.

**Attention computation.** With 64 values per head fixed, the number of moves each thread block handles and the number of warps assigned to it were tuned together. The original setting is 64×4. The two learning batches tested have 10,343 and 12,887 moves, and one inference-only shape was tested separately. Using random inputs and real lengths, each shape was timed 9 rounds interleaved. Only options whose maximum absolute error in outputs and gradients over the three shapes was at most 0.0001 were considered. Among the other options that passed, 32×2 had the shortest learning time; the relative time of the two shapes, by geometric mean, was 119.2% of the original, with maximum absolute difference 1.4e-06.

**Matrix multiplication.** For the two input sizes above, the forward and backward of four groups of linear layers were each measured. Weights and inputs remain FP32, keeping the TF32 multiplication permission. Changing [PyTorch's library selection preference](https://docs.pytorch.org/docs/2.11/backends.html#torch.backends.cuda.preferred_blas_library) to prefer cuBLASLt, the throughput change converted from the 9-round median time of each group ranged from -11.2% to +0.8%. The maximum relative error of outputs and gradients was 1.3e-05. After setting the preference, the framework can still choose an implementation per operator.

**Grouped computation in self-play.** Two moments were taken from the measured number of moves, the median and the 90th percentile. For each moment, for the old versions and the learner, their respective row counts and move counts were kept. Random numbers filled the corresponding shapes, 7 interleaved rounds were measured, and results were weighted by the number of calls of each linear layer type in one round. Only configurations that are bit-identical to the original's grouped computation results and save more than 2% at both moments were considered. The shared-state tiling changed to 32×128, 4 warps and a 3-stage pipeline, taking 90.7% and 90.8% of the earlier time respectively. Then, fixing 22 rounds of self-play positions across eight processes on two GPUs and keeping the other acceleration settings, full sampling time went 2.183 → 2.182 s, a throughput change of +0.1% [-0.3%, +0.4%].

**Put back into the complete learning stage.** Eight processes on two GPUs, the same self-play samples, restoring the same weights and optimizer state each round, repeated 5 times. Relative to the general acceleration scheme, changing only the tiling gives +0.56% [-0.77%, +1.60%], changing only the library preference gives -1.22% [-1.96%, -0.63%], and changing both gives +0.37% [+0.10%, +0.79%]. The table below also shows the fluctuation when exactly the same code is re-run.

**Using the 96 GB of GPU memory.** Letting the allocator keep free memory that has been used saves the clean-up after sampling and after learning. With the history-version storage capacity raised to 36 and eight processes running backward at the same time, the minimum free space was 7,748 MiB with clean-up kept and 7,708 MiB with it off. Whole-round training was measured with the same history opponent pool and 14 logical CPUs. In the reference group the clean-up took 0.443 s per round on average, counted as the per-process maximum. With the clean-up off, in updates 337–356 the decision throughput changed by +7.6% [+6.6%, +8.5%] and the effective sample throughput by +6.1% [+4.9%, +7.3%]. The minimum free space after each update fell from 46,444 to 17,356 MiB. [Complete update records](data/speed-training-2026-12-12/aged-ct7.json) Both of these GPU-memory stress tests did 8 consecutive backward passes after 22 rounds of sampling, without clearing the cache in between. They can only answer whether the same load fits.

A heavier test was also done specially for Theorem without cache clearing. Each process enlarged the history-version storage to 40 slots, kept the sampling allocations, and then did 96 consecutive backward passes and gradient sums of different sizes, up to 30,000 moves. The minimum free GPU memory recorded across all processes was 3,302 MiB, and allocation retries peaked at 0. This only increased the reserved space and the amount of computation; it did not put 40 distinct opponents into real play at the same time.

**Withdrawing two short forks.** [ct10](data/speed-training-2026-12-12/aged-ct10.json) and [ct11](data/speed-training-2026-12-12/aged-ct11.json) used the first-version fused Adam. Both missed refreshes of the inference weights, and together with their own matches cs4-1 and cs3-1 they are excluded. The raw records are kept for diagnosis. For the single-item speed of fused Adam, refer only to the learning test on fixed samples; for the whole set's speed, look at production training after the fix.

**Choice.** Theorem on this 96 GB machine enables fused Adam and GPU memory reuse. The former can run on both kinds of GPU, and the latter is decided by the free memory margin. No GPU model is hard-coded, and there is no switch to FP8, FP16 or BF16. The dedicated trials of attention and matrix tiling did not show that they reliably save whole-round time, so the general settings are kept. The 20 updates above did not include periodic saves, and long-term gains are according to the production records.

[Item tests and screening data](data/speed-training-2026-12-12/blackwell.json) · [Recomputation program](data/speed-training-2026-12-12/sm120_check.py) · [Same-position and stress tests](data/speed-training-2026-12-12/pressure.json)

## Other learning-stage changes that were tried

These trials fix one self-play record and restore the model and optimizer before each test. One trial takes the slowest time among the 8 processes. Different formulations within the same repeat share the shuffle order. The intervals in the table resample the paired repeats 10,000 times and reflect only the variation across these trials. Only the learning stage is timed; a whole round also includes sampling, disk writes and other overhead.

**Run Adam only once per GPU.** On dual L40S, an early trial first checked 3 steps of fixed gradients, with identical parameters. Actually running one learning pass, each process updating on its own needed 7.92 s. Having only one process per GPU update and then distributing the weights to the processes on the same GPU needed 8.37 s, a throughput change of -5.36% [-7.93%, -3.56%]. Distributing the weights by reusing the gradient buffer needed 8.50 s, a change of -6.85% [-7.50%, -6.32%].

**Merge the point-count vectors of candidate moves.** Using PyTorch's `embedding_bag` to merge the weighted sum, forward and backward on about 17,000 candidate moves alone, the average of the slowest process went from 5.331 ms to 1.576 ms (dual L40S, 10 runs). Whether this small speed-up makes the complete learning faster has to count the other computation and waiting.

Then, with the general acceleration scheme above as reference, point-count summation, computing the gated interpolation in one step with `lerp`, fused Adam, and having the processes on the same GPU read one shared copy of the weights were tried separately. The rightmost column compares the weights after the whole learning round in an independent warm-up; the denominator is the distance the reference scheme actually moved in this round. Both use the Euclidean distance over all parameters, including the fluctuation of GPU summation.

| Model | Method tried | Runs | Learning time (seconds) | Learning throughput change | Weight difference as share of update size |
| --- | --- | ---: | ---: | ---: | ---: |
| Lemma | Merge point-count sum | 5 | 8.285 → 8.182 | +1.25% [+0.82%, +1.68%] | 10.0449% |
| Lemma | Interpolate with lerp | 5 | 8.285 → 8.229 | +0.68% [-0.33%, +1.81%] | 5.9631% |
| Lemma | Merge point-count sum and interpolate with lerp | 5 | 8.285 → 8.122 | +2.01% [+1.63%, +2.31%] | 3.6873% |
| Lemma | Fused Adam | 5 | 8.285 → 8.032 | +3.15% [+2.64%, +3.66%] | 8.2614% |
| Lemma | Share updated weights on the same GPU | 5 | 8.285 → 8.794 | -5.79% [-6.32%, -5.25%] | 6.2849% |
| Lemma | Shared weights and fused Adam | 5 | 8.285 → 8.462 | -2.10% [-2.65%, -1.47%] | 7.2970% |
| Lemma | Original method run once more | 5 | 8.248 → 8.259 | -0.13% [-0.52%, +0.24%] | 9.3333% |
| Lemma | Merged point counts, interpolation and fused Adam | 5 | 8.248 → 7.821 | +5.46% [+5.09%, +5.83%] | 6.1677% |
| Theorem | PRO 6000 tuned attention tiling | 5 | 6.259 → 6.224 | +0.56% [-0.77%, +1.60%] | 9.4551% |
| Theorem | Prefer cuBLASLt | 5 | 6.259 → 6.337 | -1.22% [-1.96%, -0.63%] | 9.0470% |
| Theorem | Tuned tiling and prefer cuBLASLt | 5 | 6.259 → 6.236 | +0.37% [+0.10%, +0.79%] | 9.4956% |
| Theorem | Original method run once more | 5 | 6.259 → 6.277 | -0.27% [-1.62%, +0.67%] | 10.1667% |
| Theorem | Merge point-count sum and interpolate with lerp | 5 | 6.259 → 6.178 | +1.31% [+0.57%, +2.01%] | 9.0235% |
| Theorem | Fused Adam | 5 | 6.259 → 5.888 | +6.31% [+5.66%, +7.00%] | 8.2929% |
| Theorem | Merged point counts, interpolation and fused Adam | 5 | 6.259 → 5.804 | +7.85% [+7.32%, +8.48%] | 9.5244% |

Both production lines adopted fused Adam. The numbers in the table reflect only learning on fixed samples, and the optimizer's contribution cannot be separated from the production speed-up. When point-count summation and gated interpolation are added as well, the gains in the table already include the contribution of fused Adam. The additional two items were measured only in the learning stage on fixed samples, with no whole-round self-play or resumed-training results yet, and are kept as later candidates.

Even the same learning code, re-run by itself, ends with different final weights. In another development test on dual L40S, the reference method was run twice each from the same starting point and shuffle order, 34 steps per run. Across 4 repeats, the parameter gap of the move-selection network was about 9.0%–11.4% of the update size of that round. This comparison looks only at the move-selection network and uses different samples, so it cannot be deducted directly from the percentages in the table above. [Repeat test of the original method](data/speed-training-2026-12-12/kernels.json)

**Keep the gradient when computing log probabilities stably.** Two early implementations cut the gradient of each decision's maximum score to save one step. Summing the log probabilities of all legal moves of the same set of deals and backpropagating, two rounds of tests on dual L40S failed 1 item and 2 items respectively. The final version keeps this gradient, and the normalization term of each decision takes the log only once. With deterministic computation enabled on identical inputs, 16 backward passes in total over the two paths were all bit-identical to the reference. With normal settings, the same PyTorch code re-run by itself still has small fluctuations. The final version did not loosen the test tolerance.

[Per-run timing and numerical differences](data/speed-training-2026-12-12/diagnostics.json) · [Backward computation and test results](data/speed-training-2026-12-12/verification.json)

## Effect of batching on a more mature model

Two already-trained models were loaded locally, each with weights fixed. Each model independently ran 8 self-play sequences, each warmed up for two rounds first, then six rounds taken. Each model recorded 393,216 decisions. The sparring partner used a fixed copy of the same model. The sample count and legal-move count of each match were kept, and 32 shuffles of two passes each were replayed with the training code. This only observes batching; no new model was trained.

**Lemma**'s 241,532 samples contain 11,827,617 legal moves. With the target of 22,000, 3.12% of the samples were moved. The share of optimizer steps in which at least one of the eight processes needs to split a batch fell from 57.4% to 0.34%.

**Theorem**'s 241,078 samples contain 12,002,010 legal moves. With the target of 22,000, 3.18% of the samples were moved. The share of optimizer steps in which at least one of the eight processes needs to split a batch fell from 58.8% to 0.22%.

![Simulating whole-batch computation and batched computation by the number of moves in actual play](assets/speed-training-2026-12-12-occupancy.png)

Dividing the weight of each optimizer step equally among its samples, and looking at how much the total weight was redistributed by batch swapping, Lemma gives 0.89% and Theorem 0.92%. This only describes the weight change when samples are averaged. The effects of advantage normalization, auxiliary tasks and the optimizer need to be looked at separately.

Then the first two rounds after warm-up of each model were taken to check how batching changes the learning signal. The advantage is how much better a move's outcome was than the model expected. The mean and standard deviation of the advantage are recomputed for each batch. The table below fixes the policy before the update and compares the gradient that each sample produces on the log probability of the chosen move. The numbers are the relative change (%) of the whole group's gradient, the length of the difference vector divided by the length of the original vector. Random swapping makes the same number of swaps as the new version. Reshuffling only shuffles the filled batches. Each column gives the mean over 32 simulations and the 5th and 95th percentiles, reflecting the shuffle differences. How the actual weights change also depends on the network and the optimizer. [Batching simulation](data/speed-training-2026-12-12/advantage.json)

| Model | Samples | New version swap | Random swap | Reshuffle whole batches |
| --- | ---: | ---: | ---: | ---: |
| Lemma | 83,978 | 2.57 [1.74, 3.88] | 2.36 [1.36, 3.95] | 10.02 [7.39, 12.70] |
| Theorem | 82,634 | 3.87 [2.98, 5.55] | 3.79 [2.72, 5.82] | 17.10 [14.90, 19.53] |

[Batching results](data/speed-training-2026-12-12/occupancy.json) · [Input counts](data/speed-training-2026-12-12/match-counts.json) · [Independent recomputation](data/speed-training-2026-12-12/packing_check.py)

## Training quality and GPU memory checks

Each number is the average over the update range in the table, original → new. Processes are weighted equally, and the final step averages over updates. [Statistics per update](data/speed-training-2026-12-12/health.csv) · [Difference intervals and second-half re-check](data/speed-training-2026-12-12/health.json)

| Model and machine | Update range | Policy entropy | Approximate KL | Probability-ratio clip fraction | Value explained variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S · equal decisions | 209–256 → 209–256 | 0.8271 → 0.7616 | 0.0218 → 0.0183 | 0.1546 → 0.1333 | 0.5706 → 0.5667 |
| Lemma · 2 × L40S · equal time | 209–256 → 359–406 | 0.8271 → 0.8344 | 0.0218 → 0.0196 | 0.1546 → 0.1410 | 0.5706 → 0.5994 |
| Theorem · 2 × RTX PRO 6000 · equal decisions | 283–330 → 283–330 | 0.8098 → 0.7827 | 0.0206 → 0.0187 | 0.1519 → 0.1349 | 0.6137 → 0.5990 |
| Theorem · 2 × RTX PRO 6000 · equal time | 283–330 → 350–397 | 0.8098 → 0.7707 | 0.0206 → 0.0173 | 0.1519 → 0.1192 | 0.6137 → 0.6201 |

Policy entropy reflects how spread out the move probabilities are, approximate KL reflects the policy gap before and after learning, the clip fraction reflects how many moves in one learning pass have a probability ratio beyond the set range, and value explained variance measures the prediction of changes in return. They are used to check whether training is abnormal; strength is judged from the seat-swapped matches above.

On dual L40S, Lemma's policy entropy in updates 209–256 was 0.0655 lower [0.0444, 0.0865]. Widening to updates 129–256, the difference is −0.0096 [−0.0374, +0.0206]. Comparing the last 48 updates of both sides at equal time, the difference is +0.0073 [−0.0316, +0.0479]. The concentrated-play phenomenon in the short window is not confirmed in the other two windows.

### Re-checking implementation differences on fixed positions

Already-trained models were loaded locally, with weights and random numbers fixed, and positions, legal moves and plays were re-checked step by step on CPU. Lemma had 17,872 decisions and Theorem 17,865. In both groups the actual choices and the highest-scoring moves all agreed. This step covers the ordinary FP32 path.

In the cloud, the checkpoints trained in this round of speed tests were additionally replayed. At each step the card the new version wanted to play is recorded first, then both sides are forced to take the original's move, so the same positions can continue to be compared afterward. The last two columns count only the absolute difference in log probability when the learner picks the same move on both sides.

| Model and machine | Learner plays differently | Sparring partner plays differently | Mean absolute difference | Count of differences above 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 13/242,879 (0.005%) | 19/150,337 (0.013%) | 0.000078 | 0/242,866 |
| Theorem · 2 × RTX PRO 6000 | 9/239,725 (0.004%) | 17/153,491 (0.011%) | 0.000068 | 0/239,716 |

Then, from the same breakpoint, both sides made one complete update on the same training samples of the last round, and were re-tested on positions held out from the previous round. The distribution difference is expressed as half the sum of absolute differences between the two sets of move probabilities, then averaged over positions. For example 1% means 1% of move probability was redistributed on average. The last column compares the highest-scoring move after the update.

| Model and machine | Learning samples this time | Optimizer steps | Difference between the two versions before the update | Difference between the two versions after the update | Original's own change | New version's own change | Different highest-scoring move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 38,951 | 34 | below 0.001% | 1.038% | 7.104% | 7.032% | 94/8,785 (1.070%) |
| Theorem · 2 × RTX PRO 6000 | 38,595 | 32 | below 0.001% | 1.064% | 4.652% | 4.730% | 124/8,988 (1.380%) |

Among Lemma's 8,785 held-out positions, both sides' first choices were identical before the update. After the update, 94 differ, and in 53 of these positions, scored by the original, the new first choice was more than 1 probability percentage point lower than the original first choice. In training, cards are played by probability, so one difference changes the positions seen afterward.

Forced replay is used only to locate differences. The timings and matches earlier all let the model choose its own plays. [Same-position check](data/speed-training-2026-12-12/replay.json)

### Letting the models answer the same questions

Self-play changes the difficulty of the samples. For example, in the last 48 updates at equal time on dual L40S, Lemma's mean squared error in predicting the result of the current deal rose by 0.233 [0.194, 0.271]. Over the same period the variance of the result itself also rose by 0.234 [0.189, 0.281].

A set of positions and answers freshly generated from the original's breakpoint was fixed separately, and the three models were scored with the same evaluation code. These positions were not used to train the models under evaluation, and their distribution is closer to the original's. Lower error and loss are better, higher accuracy is better. First averaged in groups of at most four matches, then the per-process averages were pooled with equal weight. Brackets are 95% intervals resampled paired over the eight sampling processes; with so few processes, they are only for checking obvious anomalies.

**Lemma · 2 × L40S**. 38,951 positions, 257 groups. Accuracy is in %, and differences are in percentage points.

| Item | Original | New, equal decisions | Difference from original | New, equal time | Difference from original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean squared error of this deal's result | 3.0397 | 3.1365 | +0.0967 [+0.0194, +0.1851] | 3.1299 | +0.0902 [-0.0017, +0.1906] |
| Card-guessing loss | 0.8911 | 0.8936 | +0.0025 [+0.0010, +0.0037] | 0.8868 | -0.0043 [-0.0056, -0.0031] |
| Next-play type accuracy | 71.65 | 71.29 | -0.36 [-0.48, -0.26] | 71.20 | -0.46 [-0.51, -0.39] |
| Next play fully correct | 51.40 | 51.36 | -0.04 [-0.06, -0.03] | 51.35 | -0.05 [-0.06, -0.04] |
| Next leader accuracy | 64.61 | 63.01 | -1.59 [-2.04, -1.12] | 63.56 | -1.04 [-1.48, -0.55] |
| Opponent response accuracy | 74.86 | 72.49 | -2.36 [-2.62, -2.11] | 73.69 | -1.17 [-1.57, -0.78] |

**Theorem · 2 × RTX PRO 6000**. 38,595 positions, 248 groups. Accuracy is in %, and differences are in percentage points.

| Item | Original | New, equal decisions | Difference from original | New, equal time | Difference from original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean squared error of this deal's result | 3.3269 | 3.4425 | +0.1157 [+0.0423, +0.2002] | 3.3353 | +0.0084 [-0.0851, +0.0919] |
| Card-guessing loss | 0.8849 | 0.8922 | +0.0073 [+0.0060, +0.0085] | 0.8859 | +0.0010 [-0.0002, +0.0023] |
| Next-play type accuracy | 71.37 | 68.73 | -2.64 [-2.76, -2.52] | 71.85 | +0.48 [+0.42, +0.54] |
| Next play fully correct | 51.96 | 51.99 | +0.03 [+0.02, +0.03] | 51.96 | +0.00 [-0.00, +0.01] |
| Next leader accuracy | 63.06 | 61.69 | -1.37 [-1.73, -1.01] | 62.35 | -0.71 [-1.07, -0.37] |
| Opponent response accuracy | 74.89 | 73.85 | -1.04 [-1.30, -0.82] | 74.26 | -0.63 [-0.80, -0.47] |

The two versions each have strengths. At equal time, the accuracy of predicting the next leader and the opponent response is lower by 1.04 and 1.17 percentage points for Lemma, and by 0.71 and 0.63 percentage points for Theorem. Theorem's accuracy in guessing the next play type rose by 0.48 percentage points. These results describe only this fixed set of questions, and the final judgment must be made together with the seat-swapped win rate and the net levels.

[Per-group numbers](data/speed-training-2026-12-12/fixed-inputs.csv) · [Summary](data/speed-training-2026-12-12/fixed-inputs.json) · [Independent recomputation](data/speed-training-2026-12-12/aux_check.py)

| Model and machine | Original peak MiB | New version peak MiB | New version remaining MiB | Allocation retries (old / new) |
| --- | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 27,985 | 36,061 | 10007 | 0 / 0 |
| Theorem · 2 × RTX PRO 6000 | 62,540 | 73,192 | 24695 | 0 / 0 |

GPU memory is counted per card, taking the highest of the peaks observed on each card. The free space is the total minus this peak. Sampling may miss short spikes, and the peaks of the processes may occur at different times. Allocation retries are recorded cumulatively by each process's allocator. [Per-card records](data/speed-training-2026-12-12/devices.csv)

### Whether more speed-up remains with many opponents and many moves

First, 16 checkpoint slots are filled with copies of history models, with 4 recent versions kept in addition. Every step plays as the original would, so that both sides go through the same positions. Only sampling is measured here. The whole-round comparison retrained from the same breakpoint earlier used real history versions.

| Model and machine | Fixed decisions | Times a different move would originally have been chosen | Throughput change in sampling over all 22 rounds | Sampling time per round over the last 12 rounds (seconds) | Sampling throughput change over the last 12 rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S | 1,441,792 | 107 | +63.5% [+55.8%, +70.9%] | 6.672 → 3.873 | +72.3% [+68.8%, +76.5%] |
| Theorem · 2 × RTX PRO 6000 | 1,441,792 | 76 | +66.3% [+58.9%, +71.5%] | 3.704 → 2.170 | +70.7% [+69.4%, +72.1%] |

On dual L40S, this single test used the version under development (`bp11`). In it, rebuilding the learner's history cache together in advance contributed a lot. Over the last 12 rounds, this step cut the sampling per round from 4.892 s to 3.873 s and raised sampling throughput by 26.3% [22.4%, 30.2%]. [Sampling details of machine b](data/speed-training-2026-12-12/collection-b.json) · [Sampling details of machine c](data/speed-training-2026-12-12/collection-c.json)

Then candidate inputs were repeatedly added to the samples of the real breakpoint to check GPU memory under extreme load. Eight processes ran forward, backward and the gradient sum at the same time, skipping the parameter update. The last group picks, in each process, the eight matches with the most samples. The free GPU memory in the table is the minimum seen by all processes at the time of recording, and does not guarantee that all future deals will fit.

| Model and machine | Model slots allocated | Free MiB in the ordinary group at target 22,000 | High-load group, most samples / most moves | High-load group free MiB | Maximum allocation retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lemma · 2 × L40S · `b-memory` | 36 | 5,473 | 787 / 40,266 | 4,895 | 0 |
| Theorem · 2 × RTX PRO 6000 · `cp1` | 36 | 13,852 | 751 / 28,226 | 7,748 | 0 |

Lemma keeps the cache clean-up between sampling and learning. In an earlier dual-L40S trial, turning off the clean-up raised decision throughput by 3.3% [1.3%, 5.0%], but the minimum free GPU memory after each update fell from 22,993 to 7,709 MiB. [Stress test](data/speed-training-2026-12-12/reserve.json) · [Early cache trials](data/speed-training-2026-12-12/pilots.json)

## Scope and reproduction

The main comparisons keep the December 7 rule engine `83392eeff526`. Between the two launch packages, the files needed for training were compared one by one. The identical files were packed into the smaller original package `28dec012c0b8`, and the acceleration package `cbdaf97505a6` also keeps this engine. The main repository is based on `d51411e`, whose rule engine is already `aeb2f1563084`. The candidate version used in the main-repository short test is `3255374f35c4`. The two lines are compared within each group. The export fingerprint of the independent speed-up patch on a clean main repository is `3753413fa1f3`. The patch excludes the independent model-export changes of the same period. Its rule engine differs from that of the production resume package, so it cannot directly replace the running source package.

Both main comparisons of the independent speed tests start from random weights and train by self-play. The seed of the Lemma main comparison is `2026121102`, saved every 128 updates. The seed of the main-repository short test is `2026120701`. The seed of the Theorem main comparison is `2026120702`, saved every 55. The old-training-line comparison keeps the 4,000-update checkpoint age cap. Both sides use 128 environments per process, 64 steps per round, and two learning passes each time. The learning rate, reward, opponent-sampling rule, action set, model structure and global training batch are kept. A change in speed can alter the card draw, the plays and the batching, so the training trajectories diverge.

The independent long comparisons first test the following general settings. The existing CUDA MPS is kept, letting several processes share the same GPU. Multi-GPU communication keeps NCCL's default routing. First confirm the prerequisites such as the history cache, per-round summary (每局摘要), candidate attention and TF32 required by the [training guide](../TRAINING.md#optional-training-speed-settings).

```sh
export GUANZERO_PINNED_UPLOAD=1
speed_flags=(
  --microbatch-matches 8 --microbatch-candidates 22000 --balance-candidates
  --rollout-joint-learner --rollout-grouped-router --rollout-prefill-learner-cache
)
```

For a new job, append these parameters to the end of the original launch command. An existing breakpoint resumes from its saved configuration, and `--resume-set` must be passed explicitly. After modifying the source, check the fingerprint first, keeping the original engine and the full breakpoint. Do not force through a rule change for the sake of this speed-up. If the GPU memory margin is not enough, first switch back to 4 matches at a time and turn off whole-match swapping. The production resume package `3b83aea95caf` keeps the compatible engine above. On top of the general acceleration package, `history_config.py` and `history_ppo.py` add fused Adam, and `history_rollout.py` makes the new weights learned in this round take effect before the next round's inference. Both lines add `--resume-set fused_adam=true`. Theorem's 96 GB machine also adds `--resume-set rollout_trim_cuda_cache=false`. The corresponding new-job parameters are `--fused-adam` and `--rollout-trim-cuda-cache false`. The production speeds at the start are computed from the configurations the two lines actually ran.

### Can training continue from the original breakpoint

Weights, optimizer state and engine fingerprints were checked locally with Lemma's full checkpoint and Theorem's slim checkpoint. A slim checkpoint does not contain the opponent pool and cannot replace the full checkpoint for production resume.

Before fused Adam was added, the speed-test machine first switched from the original full breakpoint to the general acceleration package, then resumed from the acceleration package's new breakpoint without passing any override parameters. The update numbers of the eight processes were continuous and the settings stayed consistent.

| Model and machine | First switch | Resume again | Cross-process shared GPU memory warnings |
| --- | ---: | ---: | ---: |
| Lemma · 2 × L40S | 257–259 | 260–262 | 0 |
| Theorem · 2 × RTX PRO 6000 | 331–333 | 334–336 | 0 |

The patch was applied separately to the clean `d51411e` source and checked for reversibility. 85 C++ tests, 14 groups of independent rule cross-checks and 40,000 random and greedy stress-test deals passed. 1,167 Python tests passed and 265 were skipped. The current working tree passes 1,192 and skips 248, including other development of the same period.

Tests related to the changes were also run on real machines, with repeats in each group. b-gate passed 107, bg15 passed 12, and c-gate passed 107.

The withdrawn first-version fused Adam package `9c77ebebf72c` passed 3 tests each on RTX PRO 6000 and L40S, including device and state checks on CPU and breakpoint switching on GPU. With a small model, it first trained and saved the original way, switched to the fused way and saved, resumed in the fused way, and finally switched back to the original way. When switching back, the case with an added auxiliary head was also tested. At each resume, the momentum and step counts of the two networks were checked item by item and the weights were actually updated. In addition, the parameter correspondence and the original step counts were checked using the local historical checkpoints of the two production training lines. [Checkpoint and test records](data/speed-training-2026-12-12/verification.json)

The breakpoint tests check only the state at resume. The fixed version `3b83aea95caf` also checked play after the parameters are updated. On the same table, three stretches were sampled consecutively, with the learner's weights changed twice in between, and the moves and probabilities selected by merged inference and separate inference were compared item by item. The first version had 2 fused-update cases fail locally, and after the fix 4 cases on CPU passed. On RTX PRO 6000, the move-selection regression on CPU and GPU, the device and state checks and the GPU breakpoint switching passed 11 items in total. The fixed version also re-read the same local historical checkpoints with the launch parameters of each production line, and the parameter, step count and optimizer state checks passed.

After the fix on the production machines, the source, optimizer and history opponents recorded in the new breakpoints were first checked on each training machine. Then the full and slim checkpoints of Lemma u21328 and Theorem u26908 in the upload service were checked. The file sizes and SHA-256 of both kinds of backup matched their respective receipts, and the source recorded in the slim checkpoint also matched the corresponding full checkpoint. Theorem later also had the milestone u29016 and the full backup u29016, uploaded after the fix, verified.

96 kernel and shape combinations were also compiled offline for compute capabilities 8.0, 8.9, 9.0 and 12.0, to check that machine code is generated. Actual throughput refers only to the combinations run on real machines above.

Estimated from the time of each speed-test machine from request to verified shutdown and the whole-machine hourly price, CloudRift cost about **20.66 USD**, with a credit cap of 30 USD. RunPod's dual-GPU compute cost about 18.31 USD. Re-checking after reclamation, the account balance actually decreased by **18.37 USD** relative to before power-on, with a credit cap of 21.76 USD. These estimates include machine setup, failed trials and reclamation verification. The two sides are billed separately. Production training is billed separately. CloudRift speed testing and Theorem share the existing balance. After the switch, the trainable time is recomputed periodically from the balance and the actual rate, reserving time for the last checkpoint, the upload and releasing the machine.

[Data notes and recomputation method](data/speed-training-2026-12-12/README.md) · [Hardware](data/speed-training-2026-12-12/hardware.json) · [Code fingerprints](data/speed-training-2026-12-12/provenance.json) · [Whole-round records](data/speed-training-2026-12-12/updates.csv) · [Cumulative timing](data/speed-training-2026-12-12/cumulative.csv) · [Check records](data/speed-training-2026-12-12/verification.json) · [Speed-test usage](data/speed-training-2026-12-12/cost.json)
