[中文](training-stack-ab-2026-10-13.md) | **English**

# Training stack: profile, learner rollout projection and page-span (2026-10-13)

Status: the profile, the full PPO comparison of page-span and the diagnostic timing of the projection are all complete;
the projection's numerical gate did not pass. The main-line training configuration was not modified. The user authorized running in the order profile →
projection comparison → page-span comparison; after the projection was blocked at the gate, page-span was completed first,
and the projection's diagnostic timing is listed separately and must not be read as having passed the adoption threshold.

## Scope and provenance

- 256 source files and the native engine extension were frozen from Max-Velocity's actual production directory `train-src`,
  independent inputs were copied from the main line's `latest.pt`, and the experiment wrote only to `experiments/stack-ab-2026-10-13/`.
- The production source's recorded revision is `fc00e2ecbe34b99cbf0fdb74bf1cae25857f7841`,
  and the full source SHA256 is `ea07296baf000b83a0b0d4a858f07be8be0799280c122b6dbd14e27f0b70e438`.
- Input checkpoint SHA256:
  `72837de605ce1a49aeaee0ebf55ab7b12ee22d2fa5862edcd456820ac93fae26`.
- 2 L40S GPUs, 8 ranks, 128 tables per rank, 64 steps/update, 8 matches/minibatch,
  keeping the global 1,024 tables and 65,536 environment decisions/update; a separate MPS daemon is used.
  This hardware layout cannot stand in for the exact speed of the 4-GPU production layout.
- Model width 128, 4 layers, 8 heads, FP32, TF32 off, full public history, full legal-action support.
  The original PPO, auxiliary heads, recent snapshot pool and snapshot frequency are unchanged.
- Slurm job 6896 failed at the gate after completing the profile; 6900 and 6901 keep the later gate
  failure records. 6909 completed the independent page-span gate and timing; 6910 is the projection diagnostic timing.
  Measurement jobs were capped at 35 minutes / internal timeout 1,980 seconds; the diagnostic job at 15 minutes / 780 seconds.
  No paid instances were rented, and the main-line job was not restarted, canceled or rewritten.

## Experiment method

1. A separate trainer is restored from the fixed checkpoint; after 24 full PPO updates fill the history,
   the existing synchronized phase timers are turned on for 8 updates, excluding the first two after the switch.
   Each rank records the breakdown of collect, learn, gradient reduce, host upload and so on.
   Profile data is not counted in the throughput comparison.
2. A CUDA numerical gate is run on the trained checkpoint: comparing the original path with the folded projection on
   candidate log-prob, choices under the same random numbers, and sampler state; verifying that the path with gradients is not affected by the switch;
   comparing cached sampling with full-history recomputation on truly sampled public histories, and verifying the valid positions of page-span.
3. Projection and page-span are each compared against the original configuration. Each starts afresh from the same checkpoint,
   with 24 warmup updates, 6 pairs of AB/BA blocks, 8 updates per block, and the first two excluded.
   Each arm is expected to have 36 timed updates. Every block clears transient caches while keeping the in-progress environments and PPO parameters.
4. The full update time wraps `trainer.update()`, including sampling, the real PPO optimization, gradient sync,
   cache trim, metrics writing and the rank parameter-consistency check; the maximum wall clock across ranks for the same update is taken.
   The denominator does not use `global_decisions_per_sec`, which counts only collect.
5. A bootstrap is run over whole AB/BA block pairs, keeping the limitations of time drift and same-process sampling.
   This is not a playing-strength experiment with multiple independent training seeds, and changes in FP32 computation order may also make later trajectories diverge.
6. The original plan was to consider a combined arm after both candidates pass and each improves timing on its own. The projection gate failed,
   so no combined arm was run, and the gains of the two cannot be added.

`trainer.update()` does not include checkpoint saving. The experiment does not save a resumable model, so the results cannot be stated as
a full-day production throughput improvement that includes saving, sync, queueing and job switching.

## Projection implementation

The experiment code installs an instance-level wrapper on the learner rollout actor in a separate script only, without modifying the production modules.
The folded computation is used only in `no_grad` sampling calls with one query per public stream:
the key projection is moved to the query side, and the value projection to the side of the attention-weighted result;
the key bias cancels within the softmax of the same query, and the value bias is kept as normal.
The PPO forward/backward with gradients always uses the original implementation, and the snapshot policy path is unchanged.

## Local script verification

- Full-update checks of the single-process projection, profile and combined switch, and a two-process page-span update check, passed.
  These small-scale CPU checks verify the scripts and the sync flow and are not used to estimate GPU speedup.
- FP32 synthetic inputs covering 1-64 rows, 1-2,049 tokens, variable-length candidate sets and different visible prefixes:
  under the same random numbers, choices and sampler state agree.
- In real sampling on a randomly initialized fixture, the maximum candidate log-prob error is about `9.54e-7`;
  the error of 256 rows of behavior log-prob against full-history recomputation is about `4.77e-7`.
- Verified that the log-prob and the `kv_proj.weight` gradient of the path with gradients are bitwise unchanged;
  this does not claim the new sampling path is bitwise identical on all devices and all parameters.
- The resume fixture's page-span gate does reduce padding: 256 → 192 positions,
  and the valid encodings compared are bitwise identical. CUDA results on the trained checkpoint are below.

## GPU profile

Timings are averages of the breakdowns over 8 ranks × 6 retained updates; turning on synchronized timers perturbs speed,
so they are not used as the throughput denominator of the A/B.

| Stage | Mean seconds | Interpretation |
|---|---:|---|
| public cache / collation | 1.852 | the main cost of sampling |
| learner prefill | 0.165 | together with the previous item, about 66% of the sampling breakdown |
| actor / sampling | 0.496 | already includes policy computation and sampling |
| learner backward | 0.732 | one component of the learner breakdown |
| gradient reduce | 0.676 | about 28% of the learner breakdown, including waiting; it cannot be called network communication in full |
| learner forward | 0.517 | one component of the learner breakdown |

## Page-span: passes this gate, speeds up full PPO

| Metric | Original configuration | page-span |
|---|---:|---:|
| Mean seconds per full update | 5.2474 | 4.7584 |
| Environment decisions/second (including PPO learn) | 12,489 | 13,773 |
| Mean seconds of the slowest rank's collect per update | 2.8819 | 2.4093 |
| Mean seconds of the slowest rank's learn per update | 2.4574 | 2.4215 |
| Rank 0 mean history prefix | 581.1 | 597.4 |
| Recorded peak prefix | 2,140 | 2,375 |
| Per-rank max allocated GiB | 2.195 | 1.809 |

36 retained updates per arm, 6 pairs of AB/BA blocks. Throughput **+10.28%**, update time **−9.32%**;
the 95% interval of the throughput improvement from a bootstrap over block pairs is **+7.50% to +13.03%**.
This interval reflects only block fluctuation within this single alternating run, and is not a reproduction interval across independent seeds or different jobs.
Collect and learn each take the slowest rank, which may come from different ranks, so the two cannot be added directly as the whole wall time.
Memory is the single-process PyTorch allocated peak, not the whole GPU occupancy.

CUDA gate:

- Public-history cache comparison on the trained checkpoint: padding 512 → 384, real prefix maximum 333,
  maximum error of the valid encoding 0. This fixture deliberately truncates the public prefix to cover the padding reduction.
- The existing CUDA page-span parity test passed.
- Two real rollouts on the same checkpoint (page-span off and on respectively, 4 × 64 steps each)
  compared 19,656 compact-buffer records: the hashes of all non-log-prob fields agree,
  the sampler RNG agrees, and the maximum differences of log-prob / behaviour log-prob are both 0.
- 256 rows were drawn from each arm and recomputed with the full public history, with a maximum error of `2.8610e-5` in both,
  below this run's `1e-4` behavior-recomputation threshold. The public-information boundary was not changed.

## Learner rollout projection: numerical gate not passed

Passing the synthetic and CPU fixtures does not mean a mature checkpoint passes. The following negative results are kept,
and the failed real CUDA gate is not hidden:

1. The initial `2e-5` absolute log-prob threshold showed an error of about `3.05e-5`.
2. An FP64 attention reference was introduced for diagnosis; real data also crossed the initial threshold.
3. After the threshold for comparing the actual paths was calibrated to `1e-4`, an additional check that "the projection must be within
   `1e-4` of FP64" failed (about `5.70e-4`). The original FP32 path itself also has error,
   so this check cannot alone be used to judge whether the new path is worse.
4. The final check records the errors of both the original path and the projection against FP64, and continues to require that the absolute difference
   between the two actual paths not exceed `1e-4`. The 31st real sampling comparison still failed: of 1,127 candidates,
   2 were out of bounds, with a maximum difference of `1.373291e-4`. In the same case the original path's maximum error against FP64 was
   `9.155273e-5` and the projection's against FP64 was `4.577637e-5`. The projection is closer to the reference in that case,
   yet still does not meet the agreed actual-path parity threshold.

The final gate did not complete the full set of sampling/RNG/behavior-recomputation checks on the mature checkpoint.
The projection timing is an isolated performance diagnostic and **cannot serve as main-line adoption eligibility or evidence of training quality**.
The threshold was not relaxed further, and the production model implementation was not changed.

Full PPO results of the projection diagnostic:

| Metric | Original configuration | learner rollout projection |
|---|---:|---:|
| Mean seconds per full update | 5.2237 | 4.7938 |
| Environment decisions/second (including PPO learn) | 12,546 | 13,671 |
| Mean seconds of the slowest rank's collect per update | 2.9296 | 2.4716 |
| Mean seconds of the slowest rank's learn per update | 2.4324 | 2.3971 |
| Rank 0 mean history prefix | 570.9 | 580.3 |
| Per-rank max allocated GiB | 2.092 | 2.054 |

36 retained updates per arm. Throughput **+8.97%**, update time **−8.23%**;
the 95% interval of the throughput improvement from the paired block bootstrap is **+7.48% to +10.47%**.
The retained rank 0 projection arm called the folded path 2,304 times in total (36 updates × 64 steps).
This speed result says only that the candidate is worth working further on the numerical verification problem; the PPO gradient path was not replaced,
but FP32 order differences in sampling may change later trajectories, so the whole training process cannot be claimed fully equivalent.

## Scope and next steps

page-span now has this run's full PPO and real-rollout parity evidence; the next item should be reproducing it in the isolated 4 GPU / 8 rank layout of the same type as production,
rather than directly extrapolating the 2-GPU 10.3% to the main line.
The projection should first resolve the numerical threshold and the full behavior-recomputation verification. No playing-strength evaluation was done, and no strength improvement can be claimed.
Neither trial lowered precision, shortened the training history, trimmed legal actions, or changed the PPO objective.

## Artifacts

Local `.work/stack-ab-2026-10-13/`: the experiment scripts, the CPU gate/full-update logs,
and the freeze and submission receipts. The remote experiment directory of the same name keeps the frozen source, the input checkpoint, the failed gate logs,
the per-stage per-rank `timings.jsonl`, the completion/exit receipts and the analysis results.
GPU results were retrieved to the local `remote-results/`: 201 files were verified one by one for size and SHA256;
`artifact-manifest.json` is the manifest and `summary.json` is the full summary.
Recomputed with the local analysis script, the results match the remote; both comparisons were verified as 8 ranks × 120 updates,
with 36 timed updates retained per arm per rank. `span-replay-gate/gates.json` keeps the full rollout gate,
and `gates-relative.log` keeps the final failed projection gate.

`measurement-job-exit.json` and `projection-diagnostic-job-exit.json` both record exit 0;
the exit 1 receipts of the gate failures of 6896, 6900 and 6901 are also kept, and all experiment jobs have exited.
`final-verification.json` re-verified that the 256 production source files match the frozen hashes
and that the production manifest is the same as before the experiment. No main-line checkpoint was saved or replaced.
The script hash at submission and the final script hash are both kept; the page-span full rollout replay check added while the projection diagnostic job was queued
was uploaded before it started, and did not change the timing runner or the experiment's projection implementation.

`.work/` is ignored local evidence, not a portable runtime dependency.
