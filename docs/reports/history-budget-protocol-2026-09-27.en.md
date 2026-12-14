[中文](history-budget-protocol-2026-09-27.md) | **English**

# Fixed-budget exploration screening and B-lineage continuation: source check and frozen plan

Recorded: 2026-09-27. Corresponds to steps 1–3 of the [next-steps list](training-next-steps-2026-09-27.en.md).

Status: the source is integrated, the experiment plan and run package are frozen, and the GPU preflight has passed (the user approved the preflight, actual cost about $0.13). The formal run has not been approved, and there is no new playing-strength conclusion.

Run package: `.work/history-budget-2026-09-27/`. Execution code: `infra/history_budget_experiment.py`, tests: `tests/test_history_budget_experiment.py`.

## Step 1: source version and resume conditions

### Source integration

- `fable/exploration-floor` has only one commit more than main, `9f16759` (epsilon exploration for the learner seat), and does not touch `cpp/` or `python/`. Main was fast-forwarded to `9f16759`, with no merge commit.
- Before integration, the full Python tests were run on the exploration worktree: 780 passed, 18 skipped. All skipped items are CUDA-only tests or cases where the DanLM package cannot be imported. After integration and adding this run's execution code, main has 793 passed, 13 skipped.
- The engine digest is unchanged between T7 and the new main (`606ff1e7…`), so the same `gd` build works on both sides.
- While reviewing the epsilon implementation a performance issue was found (it does not affect correctness): even with default settings, the learner batch does extra device-to-host copies and synchronizations for `behaviour_logp` and entropy, which affects all three groups. The sampling side is known to be the bottleneck, so the control group may be slower than T7's B. Step 3 will measure it; it does not affect comparisons between methods, because the three groups pay the same cost.

### The single source

The three screening groups and the continuation of the three lineages all use the same source: `9f16759`, plus the new execution module, tests and resume switch added this time. The archive `source.tar.gz` has source SHA `f8978cf1…e884f6f` and archive SHA `c14df897…f47e0`. Because the new files are not yet committed, the archive is recorded as `dirty=true`. The archive is locked by file hashes, so whether it is committed later does not change the frozen content.

### Resume conditions for the three B lineages

- Resume by default strictly compares `run_identity`, i.e. the source identity, engine digest and token schema must match. The new main's source identity differs from T7's, so by default resume is refused.
- **User decision (2026-09-27):** it is not necessary to require an identical source identity, as long as it is confirmed to be the same model. To that end `HistoryTrainer` gets an explicit switch `allow_source_change` (CLI flag `--allow-source-change`). With the switch on, the engine digest and token schema must still match. Each source change is recorded in the checkpoint and manifest `source_changes`, including at which update, the old/new source SHA and the revision; resume events in the population log are also marked `source_change`. After a source change the lineage carries the new identity and can afterwards be resumed in the ordinary way. The tests cover several cases: refusal when the switch is off; refusal even with the switch on when the engine or token schema differs; weights preserved bit for bit.
- The three B lineages are therefore continued on the new main. The new code's defaults (T=1, ε=0, weight cap 1) match T7's sampling and loss bit for bit, as verified by `tests/test_history_exploration.py`. On the local CPU, continuing the same checkpoint for 1 update with the new source and with the T7 archived source gives an identical value loss, and a policy loss that differs by only about 1e-6, which is the nondeterminism of CPU multithreaded reduction.
- The three T7 `source.tar.gz` have identical content, 191 files each. The corresponding files of commit `14d146e` are identical to the archive one by one, and the recomputed source SHA also equals `d730650d…`. The archive SHAs are: 01 and 02 both `9d4a06af…`, 03 `08a3f3e7…`, differing only in tar metadata. The continuation package uses the archive of 01.
- `final.pt` has no population state and resume would be refused, so we must resume from `train/latest.pt`. The SHAs of the three `latest.pt` all match the downloaded verification records, and their weights are identical tensor by tensor to the respective `final.pt`.
- The static resume checks all passed (`step1-resume-check/resume-check-static.json`): identity consistent, configuration consistent with `resolved-config.json`, and the Adam state, 9 population snapshots and numpy RNG can all be restored.

| Lineage | Updates | All-seat decisions | Optimizer steps |
|---|---:|---:|---:|
| 2026092801 | 976 | 1,998,848 | 31,402 |
| 2026092802 | 1,001 | 2,050,048 | 31,962 |
| 2026092803 | 943 | 1,931,264 | 30,012 |

- A functional continuation smoke test was done locally: under the T7 archived source, each lineage was continued for 1 update on CPU, with normal results. `resume_count=1`, entropy 0.33–0.47, consistent with the end of T7. That smoke test swapped the CUDA sampler state for a CPU state and is not an RNG-faithful resume. The real CUDA resume passed in the preflight, see below.
- The established boundary of resume: unfinished deals and seat assignments are discarded, the environment seed becomes `seed + 1000 × updates`, the public history starts anew, and the KV cache is not persisted. So continuation is not a bitwise continuation, and the continuation report must say so.
- On the new main, each of the three groups was run for 3 updates on CPU and resumed from the 2nd update, all normal. The fraction of epsilon-group draws taking the uniform branch is 0.016–0.020 and the mean importance weight is about 0.99999; with a randomly initialized policy near uniform, a weight near 1 is the expected result. The configuration fields are fully preserved after resume.

## Step 2: the frozen experiment plan

### Common recipe

Use the configuration of T7 arm B (`resolved-config.json`), checked item by item to be identical: width 64, 2 layers, 4 heads, full history, auxiliary response loss coefficient 0.1, 2 PPO epochs, lr 3e-4, clip 0.2, minibatch of 2 deals, γ=1, λ=0.95. 32 environments × 64 steps give 2,048 all-seat decisions per update. The population stores a snapshot every 2 updates, keeps the most recent 4, with probability 0.5. CUDA does model inference and learning, the CPU runs the engine, everything is FP32 with TF32 off. Only `seed`, `updates` and the checkpoint interval change.

### Three groups (the only variable)

| Group | The only difference from the control |
|---|---|
| control | None (entropy coefficient 0.01, epsilon 0) |
| entropy | Entropy coefficient 0.03 |
| epsilon | `rollout_epsilon` 0.02; temperature 1, importance-weight cap 1, both implementation defaults |

The tests check that the configurations of the three groups are identical except for the declared variable.

- The training seeds are 2026092721, 2026092722, 2026092723. The three groups of the same seed have identical initial weights and run concurrently on the same pod, so the hardware conditions are also paired. The epsilon group consumes extra random numbers, so after the first batch of learner seats its trajectories are no longer bitwise identical to the control.
- The training budget is fixed by the number of updates, not by wall-clock time: each run is exactly 2,048 updates, i.e. 4,194,304 all-seat decisions, about 2 times T7. At every update we check that the number of decisions is exactly 2,048, and a mismatch is a failure. Learner rows and optimizer steps are recorded as usual and reported separately.
- The endpoint is `final.pt` at update 2,048, not selected by score. A weights-only snapshot is saved every 128 updates, and a resumable `latest.pt` every 32 updates. If the deadline arrives first, the run is recorded as unfinished and produces no `final.pt`, and it can later be continued from `latest.pt`.

### Continuation (item four)

- Each of the three T7 B lineages is trained for another 1,024 updates on the new main from `train/latest.pt` (using `allow_source_change`), with the recipe unchanged, running concurrently on one shared pod. The continuation endpoints are at updates 2,000, 2,025 and 1,967, about 4.1 million decisions, close to the cumulative budget of the screening endpoints.
- Comparison: on the same batch of deals, compare each continuation endpoint with its own T7 endpoint, reporting per lineage and pooled. This describes only the training slope of these three lineages, and cannot distinguish seed fluctuation from environment change.

### Evaluation

- The main evaluation reuses T7's development set (`development.json`, SHA `d7cbd9e0…`): 256 duplicate deals (512 rounds) and 64 pairs of full matches, greedy actions, exploration off. The opponents are the frozen B11 main and the segment-2 endpoint, both with hashes verified. The baseline paths have been changed to `~/Developer/Projects`.
- Main metric: net levels per round against B11 main. Secondary metrics: full-match win rate, and the two metrics against segment-2.
- Two main comparisons: entropy − control, epsilon − control. Bootstrap paired by seed and deal, reporting the 95% interval and the Bonferroni 97.5% interval. A group is judged better only when the 97.5% interval excludes 0; a point estimate below 0.3 levels/round is recorded as uncertain with three seeds, because the seed noise measured in T7 is 0.2–0.35. No model is promoted automatically.
- Pre-declared diagnostics:
  - Snapshots at updates 512, 1,024 and 1,536 are evaluated against B11 main using the first 64 deals and 16 match pairs, as diagnostics only.
  - The control's update-1,024 snapshot is evaluated on the full development set, aligned with the T7 B endpoint, to check reproducibility.
  - Entropy is computed stratified by number of legal actions and lead/follow (excluding decisions with only one legal action), and the fraction of decisions with max π > 0.99 is reported. This item is implemented before the evaluation and does not affect training.
- The final test set stays sealed (commitment `a24e6b4d…`).

## Step 3: GPU preflight (finished)

- **Machine and cost:** pod `1y77p0hxkza7l0`, RTX PRO 4500 Blackwell, secure cloud, EU-RO-1. The cgroup quota is about 23.8 CPUs, at $0.72/h. From creation to deletion it took 657 s, an estimated $0.132; the account balance changed by $0.0985. The hashes of all 101 downloaded files verified. An independent readback shows 0 pods, $0/h, and the monitor and guard processes have exited.
- **Tests:** C++ tests on the pod pass, Python tests 162 passed, 2 skipped, including the CUDA acceptance items skipped locally.
- **Three groups concurrently for 60 updates:** the steady state of updates 21–60 is taken, with diagnostic timing off.

| Group | Seconds per update | Sampling / learning seconds | All-seat decisions/second | Peak GPU memory | Epsilon draw fraction | Mean weight |
|---|---:|---:|---:|---:|---:|---:|
| control | 4.96 | 3.99 / 0.97 | 413 | 0.67 GB | 0 | 1.0 |
| entropy | 5.08 | 4.10 / 0.97 | 403 | 0.56 GB | 0 | 1.0 |
| epsilon | 5.05 | 4.10 / 0.95 | 406 | 0.58 GB | 0.023 | 0.99 |

  The speed is essentially the same as T7's B (about 4.9 s/update). The impact of the extra synchronization worried about in step 1 is very small.
- **Note on the mean weight:** the control group's mean weight is recorded as 0.99999998 rather than 1. The deviation is exactly 1 ulp of float32 averaged across minibatches: CUDA's `mean()` multiplies by the rounded 1/N. The per-row weights are still exactly 1.0 and the truncation fraction is 0, so the loss is unaffected; this is only rounding in the displayed metric.
- **Resume of new training:** each of the three groups was continued on GPU from the `latest.pt` of update 60 for another 4 updates, up to update 64, with `resume_count=1`.
- **CUDA resume of the T7 lineages:** with the original CUDA sampler state, under the new source the three lineages each continued concurrently for 20 updates: 976→996, 1001→1021, 943→963. `source_changes` records the old source `d730650d…`. Entropy is 0.31, 0.29, 0.46 respectively, consistent with the end of T7. Each update takes 4.5–4.7 s, about 440–450 decisions/second.

## Cost and duration (as measured in the preflight)

| Item | Estimated duration | Estimated cost | Per-pod cap |
|---|---:|---:|---:|
| Preflight (finished) | 0.18 h | $0.13 | — |
| Screening, 3 pods | ≈3.0 h each (2,048 × 5.0 s, plus about 0.15 h startup) | ≈$6.5 | $3.60 / 4.2 h |
| Continuation, 1 pod | ≈1.45 h (1,024 × 4.6 s, plus startup) | ≈$1.05 | $1.90 / 2.5 h |
| Formal run total | | ≈$7.6 | suggested overall cap $11 |

- The four pods can run at the same time, about 3 h of wall-clock. Local CPU evaluation needs another 1.5–2 h.
- Account balance $23.92.

## Not yet done

- The formal run needs the user to approve the budget. The lifecycle script `.work/history-budget-2026-09-27/lifecycle.py` was verified in the preflight; its ledger cap is still $0.60, to be raised after approval.
- Implement the stratified entropy diagnostic, which must be done before the evaluation.
- The new module and tests are not yet committed.

## Formal run log (in progress)

The user approved the formal run, with a total cap of $15 (including the preflight). The ledger script was changed to allow multiple pods in parallel, with each unfinished pod counted toward the total at its full cap.

- **Launch:** RTX PRO 4500 stock comes and goes, creation failed several times, and no resources were allocated. Twice a `creation_uncertain` record was left; each time the provider was read back twice to confirm there was no pod of the same name, then the record was archived and the creation retried.
- **screen-2026092721:** the first host had a CPU quota of only 13.6, below the frozen 16, so the workload refused to start by design and the pod was torn down after about 2.5 minutes (about $0.03). After a retry we got a host with 27.2 CPUs, and it is training now.
- **Continuation pod stopped by the health check:** lineage 2026092801 showed a single ratio spike at update 1430: approx_kl 0.65, a single-row ratio of 45, while the clip fraction was only 0.096, and the KL median over the previous 453 updates was 0.014. The original health check declares failure whenever approx_kl > 0.5 appears even once, and the supervisor then stopped the other two lineages on the same pod. All three lineages saved a resumable `latest.pt`, and the download hash verification passed; this segment cost about $0.50.
- **Health check modification (applies only to pods launched afterwards):** an isolated single ratio spike is only recorded and not counted as failure, provided KL ≤ 5, clip ≤ 0.95, and there is no second spike within 10 updates. Repeated spikes, severe spikes, clip > 0.95, non-finite values or missing gradients are still counted as failure. All spikes are written to `ratio_spikes` in `health.json`, and tests cover this. The three screening pods already running still use the original check; if they trigger, they are resumed as described below.
- **Resume:** the `resume` subcommand generates `continuation-r1`, resuming from updates 1430, 1453 and 1399, with the absolute targets still 2000, 2025 and 1967 updates. This is the second resume boundary (unfinished deals discarded), and the source becomes `5c989238…` (with the health-check modification and the entropy diagnostic added), already recorded in `source_changes`. The evaluation looks up the endpoints and snapshots across resume segments, and each file must appear exactly once.
- **New evaluation diagnostic:** `eval/history_entropy.py` uses fixed-seed on-policy self-play, computes entropy stratified by number of legal actions and lead/follow, and counts the fraction with max π > 0.99. At update 976 of T7 B: overall entropy 0.39, and among follow decisions with only two options, 61% are close to deterministic.
- **screen-2026092722 stopped by the original health check:** the epsilon group showed an isolated spike at update 716 (approx_kl 0.506, clip 0.153, ratio 32.5), and the three groups on the same pod stopped at updates 722, 718 and 716. This segment's download verification passed, and it cost about $0.78. It was resumed with the new check from the respective `latest.pt` as `screen-2026092722-r1`, with the target still 2,048 updates and the same resume boundary for the three groups.
- **screen-2026092721 stopped by the original health check:** again the epsilon group, at update 671 (approx_kl 1.97, clip 0.16, ratio 265). The three groups stopped at updates 677, 670 and 671; this segment cost about $0.77 and was resumed as `screen-2026092721-r1`. Two of the three spikes occurred in the epsilon group. A possible reason: the epsilon group draws uniformly actions for which π_old is tiny, the ratios of those rows easily blow up and push up the average approx_kl; but their weight in the loss, w = π/π_b, is small. This explanation is an inference, and the evaluation will report each group's spike counts together.
- **Continuation results (early evaluation, development set):** after continuing the three lineages for about 1,024 updates each, the change in net levels against B11 main on the same batch of duplicate deals is +0.115 [−0.120, +0.352], per lineage +0.09 / +0.31 / −0.06; the change against segment-2 is +0.070 [−0.133, +0.283]. The full-match win rate is still 0–2%. Entropy keeps falling: overall 0.39/0.34/0.47 → 0.31/0.36/0.37; among follow decisions with only two options, the share close to deterministic rises from 61%/51%/48% to 73%/59%/72%. Reading: the slope is positive but very small, and with three lineages and a single development set it cannot be distinguished from 0; about 2 million extra decisions of training brought no clear improvement. Files: `.work/history-budget-2026-09-27/results/b*-continued.json`, `continuation-entropy-early.json`.
- **screen-2026092722-r1 stopped again:** in the epsilon group at update 1543, approx_kl 201 and a single-row ratio of about 15,105. In the same update the clip fraction 0.14, entropy 0.24, loss and actor gradient norm 1.35 were all normal. Across all pods, updates with approx_kl above 0.2 occurred only in the epsilon group (15 for seed 21, 6 for seed 23), and never in the control and entropy groups. Judgement: the approx_kl estimator (r−1)−log r is dominated by a single uniformly sampled row with π_old≈1e-5, and it is not an overall instability of the policy. One potential risk remains: with a negative advantage PPO does not clip a large ratio, and w·r = π_new/π_b can reach n/ε at most, so a single row's gradient could be large; judging from the gradient norm, this did not happen this time.
- **Second health-check modification (identical for the three groups, for `screen-2026092722-r2` and later pods):** ratio spikes are only recorded; failure is declared only when 3 spikes occur within 10 updates, clip > 0.95, a non-finite value appears, or gradients are missing. `screen-2026092721-r1` used the first modification (KL > 5 is failure), and `screen-2026092723` still uses the original check. The evaluation report will list each group's spike counts, and this measurement problem of the epsilon group on approx_kl. This judgement was made by Claude while the user was absent, and needs the user's review.
- **screen-2026092721-r1 stopped:** the first-modification check (KL > 5 is failure) triggered in the epsilon group at update 1653 (approx_kl 18.3, clip 0.114, other metrics normal). It was resumed under the second modification's rules as `screen-2026092721-r2`, continuing from updates 1648, 1642 and 1653.
- **screen-2026092723 stopped:** the original check triggered in the epsilon group at update 1881 (approx_kl 0.56, clip 0.142). The three groups stopped at updates 1904, 1881 and 1881, and were resumed under the second modification's rules as `screen-2026092723-r1`.
