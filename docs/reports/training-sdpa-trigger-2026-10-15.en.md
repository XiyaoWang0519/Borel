[中文](training-sdpa-trigger-2026-10-15.md) | **English**

# Investigation of what triggered the main-line SDPA anomaly (2026-10-15)

Status: read-only server forensics and a local CPU tensor comparison are complete. No training code, configuration or job was modified,
and no GPU experiment was submitted. The user asked for an investigation of changes near u74484 and the specific trigger.

Conclusion: no deployment, training restart or configuration switch was found in that window. The new numerical evidence supports
the trigger hypothesis that "Q/K scale grows with training, which makes the efficient backward extremely sensitive to floating-point error when it rebuilds the attention probabilities".
It is more specific than a mere guess about shapes, but it is not yet a causal proof inside the CUDA kernel.
The established operator error is still as given in the [7323/7324 same-input VJP](training-fixture-backward-2026-10-14.en.md);
this investigation did not retrieve the original minibatch of u74155 and cannot replay its first failure.

## Timing and change check

- From the remote metrics of ranks 0-7, u73500-75200 were read, 1,701 entries per rank.
  In this window, the first update on rank 0 with mean actor norm >10 is u74152 (10.7685),
  the first >100 is u74155 (283.2152), and the first >1,000 is u74616 (11,602.3249).
  These are post-reduction update summaries, and cannot locate the rank or minibatch that first produced the error.
- The watcher's update-epochs place u74155 at Toronto October 12 19:07:23;
  the watcher polls about every 10 seconds, so the time is not an exact optimizer-step time.
- u74484 is the start of a 250-update group in an earlier report, not the exact location of the first anomaly.
  u74150-74233 already contain 8 entries with norm >10, and then u74234-74483 are mostly normal again,
  with median 0.5227. u74484-74733 has median 24.3902, with 136/250 entries >10;
  u74734-74983 has median 874.7382, with 250/250 entries >10.
- Job 6419 started training at Toronto October 12 10:52:26 and exited at 22:32:57;
  u74155 and u74484 are both within this same attempt, with no boundary restart or fallback.
  The train_start settings of the previous job and this job are identical.
- The last source_changes records of the two existing checkpoints u74028 and u74648 are both
  u53810, with the same source SHA before and after that entry; the last config_changes entry of both is u20264.
  This conclusion is the checkpoints' audit record, and does not independently prove that no file was ever modified in its history.
- The file digests of the old remote manifest of October 8 and the pre-patch manifest of October 15 differ only in
  `train/ckpt.py` and `train/history_population.py`, corresponding to RNG restoration and trimming of metrics.
  The pre-patch backup mtime of `history_model.py` is October 4, the current mtime of the population file
  is October 7, and the current mtime of the ckpt file is October 8; there is no evidence of new changes corresponding to the failure window.
- torch/version.py records 2.11.0+cu128, CUDA 12.8, git
  `70d99e998b4955e0049d13a98d77ae1b14db1f45`, with mtime October 5.
  No full forensics of the dependency installation history was done, and mtime is not a tamper-proof environment history.
- In the extracted window the population wrote a snapshot normally every 2 updates; no new population
  policy switch was observed. The grouped median of the largest prefix of the rank 0 learner is about 1,550-1,640, with no obvious jump in aggregate length
  matching the norm blow-up; a single unrecorded rare mask/shape trigger condition cannot be excluded.

## Same-input CPU numerical scale comparison

This uses the saved isolated rank 1 fixture, SHA256
`9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8`.
Only the actor weights are replaced, with the same batch of obs, history, mask and layout kept; the engine, sampling,
optimizer and training are not run. CPU PyTorch 2.14.1, 2 threads.
The maximum absolute value of the fixture obs is 1, so no huge raw input values appear.

The table below gives the larger of the maximum absolute visible scores in the two masked private attention calls,
with score defined as QKᵀ / sqrt(head_dim). The FP32 dot-product error is relative to an FP64 reference on the same Q/K.
This compares a later diagnostic input across historical models, and is not an observation of the actual minibatch at each historical moment.

| Weights | Max absolute score | Max absolute FP32 dot-product error |
|---|---:|---:|
| m5 / u58528 | 422,904 | 0.10 |
| m6 / u66092 | 889,640 | 0.14 |
| m7 / u73780 | 91,209,703 | 16.55 |
| u74028 | 97,698,004 | 15.47 |
| u74648 | 144,458,433 | 20.86 |
| m8 / u81344 | 217,562,260 | 42.98 |
| u86800 | 135,668,875 | 22.61 |
| Original failing fixture weights | 427,864,870 | 99.96 |

From m6 to m7 the score scale has already grown by about two orders of magnitude. The normal update norm of m7 at the time
cannot prove that its attention numerics had no risk; nor can this comparison alone establish that m7 was actually
hit by equally severe erroneous updates. u86800 still has large scores after the math fix, which shows that the fallback
bypasses the erroneous backward, but does not automatically remove the model state with large scores.

## Specific mechanism hypothesis and the limits of validation

The [PyTorch backward source](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h#L1475)
matching the version installed on the cluster
recomputes QKᵀ, subtracts the logsumexp saved in the forward pass, and then takes exp to rebuild the attention probabilities.
That source uses a float accumulator and a float logsumexp.

When scores are around 1e8-4e8, an originally small relative dot-product error already corresponds to an absolute error of a dozen to a hundred.
If the recomputed score is higher than the saved logsumexp, exp amplifies this error exponentially,
producing erroneous "probabilities" far greater than 1, and the V gradient can also be amplified; this is consistent with the earlier same-input VJP,
where the forward pass is close while the V gradient is severely distorted.

A supplementary CPU arithmetic demonstration: the forward pass computes scores with an FP32 matmul and saves an FP32 logsumexp;
then it accumulates sequentially over head dimensions, recomputes the mathematically equivalent dot product, and subtracts the saved logsumexp.
The rebuilt log-probabilities of the two calls in the failing fixture reach at most +48 and +64, meaning
the erroneous probabilities can reach exp(48) and exp(64). The same demonstration on m6 reaches only +0.125.
This demonstration only shows the floating-point accumulation-order sensitivity of these actual tensors; it **does not simulate or measure the CUDA kernel's
actual accumulation order, the actually saved LSE or the actual rebuilt probabilities, and it does not prove that CUDA suffers exactly the above error**.

Two unresolved questions still need to be kept apart:

1. The specific internal mechanism of the erroneous CUDA VJP: confirming this hypothesis requires capturing the saved LSE /
   recomputed scores for the failing call in the same CUDA environment, or a bounded same-input VJP comparison with a Q/K scale intervention.
2. Why Q/K grew during m6-m7: this investigation only measured the change in checkpoint state, without attributing it to
   any one loss, optimizer state or early erroneous-gradient feedback. Both a normal growth in magnitude and a feedback loop with the numerical error
   remain possible; neither may be written up as the confirmed cause.

No follow-up GPU job is submitted this time, and QK normalization, the model architecture, hyperparameters and the main-line weights are unchanged.

## Artifacts and rechecking

Local ignored directory `.work/m8-trigger-2026-10-15/`:

- `read_remote.py`, `remote-evidence.json`: the read-only server extraction script, the scalar records of each rank,
  epochs, orchestrator, manifest and file metadata.
- `cpu_scale.py`, `cpu-scale.json`: the CPU comparison script and per-call measurements; the script states the limits of the demonstration explicitly.
- `update-074028.pt`, `update-074648.pt` and `checkpoint-sha256.txt`: downloaded read-only from the existing
  remote checkpoints; the local and remote SHA256 have both been verified.
  The digests are `e626130df9e724e09442e35146390aa72b45900167023be7bff00ec9ea2f1fec`
  and `9272b2129603ec499454dddcfa3cd2f57f3b2d76be9ebdce30be91acafce9b26` respectively.

The scripts were actually run; no CUDA comparison, full PPO or new playing-strength evaluation was run this time.
