[中文](speed-arms-2026-12-02.md) | **English**

# Speed A/B tests: TF32, fusing small steps, split gradient summation (2026-12-02, plan)

**This page is currently a plan, with no results yet.** The test steps have been put into the training kit on the server and will run once automatically at the start of segment three of the November 30 run. Results will be added at the end of this page when they are in. For terms you do not understand, see [GLOSSARY.md](../GLOSSARY.en.md).

## Why test

On December 2 the owner dropped the November 23 threshold of "do not make big changes for a speedup under 20%" ([speed topic](../topics/speed.en.md)). Three directions that had not been touched were then discussed; all are tested first, and only then is it decided whether to write them into training:

1. **TF32**: in matrix multiplication, each number's significant digits are cut to about 3 before multiplying, while the products are still summed and output in FP32. It affects only matrix multiplication. On the L40S the theoretical upper bound for matrix multiplication is about 2 times faster; matrix multiplication is only part of the GPU time, and our matrices are all small, so the whole update is estimated to be 5-10% faster (not measured). The owner's rule of "no loss of precision" stays in force until results are in, and formal training is not affected by this test.
2. **Fusing small steps** (`torch.compile`): one learning step launches about 63,000 very small GPU programs. Fuse the linear layers, layer norms and activations into fewer steps. This round's Transformer training has never tried it, so the gain is unknown.
3. **Split gradient summation**: 8 processes add their gradients together, currently about 2.1 seconds per update. On November 22, job 22946 tested two shared-memory summations, and neither was faster than the current one ([end of the widened-version plan](large-decision-trunk-plan-2026-11-18.en.md)). This time a third is added: each process sums only its own 1/8 and then each reads back the whole result, so less host memory is moved. Only the summation itself is tested, without the GPU.

## How to test

- At the start of segment three, after MPS starts and before formal training, copy a few checkpoints from the just-resumed one to outside the run directory and run four arms in turn, each resuming for 45 updates: **control (FP32, same as formal training) -> TF32 -> fused small steps -> control**. The last control run is there to see whether the node's own speed drifted during the test.
- For each arm, drop the first 25 updates (after a restart the history has to grow back, and speed only stabilizes after about 22 updates), and take the median of the sampling seconds and learning seconds over the last 20. Staged timing is not turned on, because the timing itself makes the GPU stop and wait and would affect the comparison.
- The two speed switches take effect only in the test processes: the kit's `profile-hooks/sitecustomize.py` turns on TF32 according to the environment variable `GZ_PROFILE_ARM`, or replaces the forward of every `nn.Sequential` (each fully connected block) with `torch.compile(dynamic=True)`. The training code is unchanged. Our own attention GPU kernel is still set not to use TF32, so the TF32 arm may be missing some of the possible gain from that part.
- The gradient-summation test is the 22946 script plus one more method (`shared_split`), run on the same node before formal training starts, taking about 1 minute.
- The checkpoint copy of each arm is deleted when the arm finishes, and no formal checkpoint, metrics or run directory is written. If any step fails or times out (1,200 seconds per arm, 4,200 seconds for the whole test), only one line is recorded and formal training starts as usual. The whole thing is attempted only once per run (marker file `profile-speed/attempted`).
- It is expected to take about 40-50 minutes at the start of segment three, about 3% of a 24-hour segment.

## Local checks before going live

- On the Mac, the whole test procedure ran through with a very small model, 2 processes, on CPU: all four arms ended normally, the hooks took effect only in the TF32 arm and the fused arm, and the summary file was correct.
- The fused arm compiled about 18 versions in total over 12 local updates (different layers, training and play modes), all finished in the first few updates and not recompiled afterwards. The loss was almost the same as the control (−7.30e−6 against −7.31e−6).
- The split summation took 5.5 milliseconds on the Mac, against 36.6 milliseconds for the current method. The experience of November 22 is that a method that is fast on the Mac is not necessarily fast on the server, so this number does not count and only shows that the script runs.
- Not tried on a GPU. The fused arm may compile for longer on the L40S, or may fail; if it fails, only that arm has no result.

## Files

- Server kit `~/guanzero/full-actions-greedy-2026-11-30/`: `train-auto.sbatch` (SHA-256 `d0a91d35…`; the version before the change is kept as `train-auto.sbatch.23525`, `23fbc364…`), `profile-step.sh` (`3ecd3815…`), `profile-hooks/sitecustomize.py` (`50f115a7…`), `profile-hooks/gloo_reduce_bench.py` (`6c608600…`). `SHA256SUMS` has been updated, and after upload each was checked on the server to match. Local copies are in `.work/velocity-greedy-fresh-2026-11-30/`.
- The launch script changed in only one place: the one-time timing section was moved from before MPS startup to after it, and replaced with the new test step and a new marker directory. Not one training parameter changed.
- Results are written to `profile-speed/<job id>/` in the run directory: `summary.json` (each arm's median and the gradient-summation milliseconds), each arm's `metrics.jsonl` and log tail, and `reduce-bench.json`.
- To cancel: delete `profile-step.sh` from the server kit, and the launch script will skip this step.

## Results (added December 4)

Job 23598 ran all four arms at the start of segment three, and all ended normally. Per update: control 9.56 seconds, TF32 9.07 seconds, `torch.compile` 9.80 seconds, control rerun 9.42 seconds; TF32 is about 4.4% faster (lowers precision, not used), and compile is about 3.3% slower. For detailed numbers and the later test of summing gradients on the GPU, see the [December 4 speed test](speed-hf-rtx6000-2026-12-04.en.md).
