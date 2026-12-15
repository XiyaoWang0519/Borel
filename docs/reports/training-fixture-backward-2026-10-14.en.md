[中文](training-fixture-backward-2026-10-14.md) | **English**

# Layer-by-layer backward localization on the rank 1 failing fixture (2026-10-14)

Status (updated October 14): the operator-level fault has been reproduced, and the minimal fix passes the fixture gates; the full 120-update PPO stability validation in 7325 passed.
The user authorized continuing the localization, and optimizing the public history cache and the reduction wait only after the fix is validated; existing cluster only,
no extra payment, and no modification or restart of the mainline.

## Evidence and limits

The [7220 diagnosis](training-gradient-diagnosis-2026-10-13.en.md) already confirmed that rank 1's huge finite
actor gradient existed before the reduction and overflowed the FP32 norm. In the outcome_loss recomputation, the
kv_proj.weight norm was about 2.20e25; that is not proof that a specific operator has been located.

Only rank 1's failing fixture was downloaded (11,389,931 bytes), with SHA256 verified as
`9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8`.
The file stays in the ignored directory `.work/stack-fixture-2026-10-14/rank1-fixture.pt` and is not shared externally.
It contains the isolated diagnostic weights and minibatch, and is not a checkpoint from which the mainline can resume.

Replaying outcome_loss locally on CPU / PyTorch 2.14.1 gave 3.1693379879, close to the cluster's
3.1693382263; the largest parameter gradient norm was about 12.9242 (outcome head), and the anomaly did not reproduce.
The local replay covers only the model tensors; with the native engine missing, it uses an import shim built from the fixture dimensions and the schema constant Play=3,
and runs no game, sampling, optimizer or training. The CPU differs from the cluster's
PyTorch 2.11.0+cu128 in both device and version, so this cannot be used to claim the CUDA backend is the root cause.

## CUDA isolation control

7323 (gz-fixture-trace), normal / 4 GPUs / 96 CPUs / 35-minute limit,
workload timeout 1,980 seconds. After a per-card health check, at least two passing cards are used with a job-private MPS.
The single-fixture, single-device replay runs in turn default SDPA, math SDPA, and default SDPA again;
it records, for each layer and for SDPA q/k/v/output, forward and gradient finiteness, FP64 norm, maximum absolute value
and grad_fn, without printing the raw input content. Math SDPA is a diagnostic control, not a recommended fix.
No optimizer step and no mainline checkpoint writes.

The remote `experiments/stack-fixture-2026-10-14` references the original frozen source and reads the
7220 rank 1 fixture directly; the local script SHA, job ID and scope are in `submission.json`.
The source is unchanged. All new scripts are in `.work/`; local Python compilation and shell syntax checks pass.
Local dependencies are installed in a separate venv and do not change the production environment.

Next step: compare, in the same CUDA environment, where the gradient is first amplified, the repeatability of the default replay, and the math control.
Only after a specific fix has been validated against the fixture and the numerical gates do we continue with the stability and
diagnostic-overhead-free full-PPO performance tests; per-layer hook timing must not be taken as production throughput or communication share.

## 7323 finished: CUDA operator localization

7323 exited 0, with three healthy L40S cards; default / all-math / default-repeat all completed.
19 text files were collected, and their sizes and SHA256 all verified; the full production source and manifest are unchanged.
All three outcome losses are 3.1693382263183594; the kv_proj.weight gradient in both default runs
is 2.2017281676e25, and the largest parameter gradient in the math control is 12.924197545.

The per-layer records narrow the first anomalous amplification down to the masked SDPA of two groups of private queries against the public history.
In the first group, sdpa4, the output gradient norm is 0.00318782, but the default
ScaledDotProductEfficientAttentionBackward0 returns a V gradient of 9.444739e23;
the all-math control gives a V gradient of about 0.00796285. The second group, sdpa9, is anomalous in the same way.
The encoder gradient anomaly is the result of propagation from upstream of that call. This localization is based on the grad_fn actually invoked,
not on guessing the backend from the library defaults. The specific line of code inside the CUDA kernel has not yet been located.

A further job, 7324 (gz-fixture-repair), validated on the same frozen source and fixture:
1. Capture the q/k/v and the same output gradient of that masked attention, and recompute the VJP with the efficient and
   math backends separately, to rule out differences in the upstream gradient and the encoder forward.
2. Select math only in the masked attention that needs gradients, leaving the other attention, rollout, weights,
   inputs and targets unchanged; check that gradients are finite, that the fixture's largest parameter gradient norm is below 100,
   and that the absolute error of the full candidate and chosen log-probs is at most 1e-4.

This is a fixture-level fix gate; the norm of 100 is only a diagnostic acceptance value and does not change the training grad_clip.
The minimal-fix replay on local CPU passes, but the CUDA gates, full PPO stability and performance are still to be validated.
7324 has the same 35-minute hard limit, per-card health check and private MPS, and runs no optimizer.
The script SHA and status are saved in `.work/stack-repair-2026-10-14/`; the mainline is unchanged.

## 7324 finished: same-input VJP and minimal fix pass

7324 exited 0; the sizes/SHA256 of the 18 text files were verified locally, and the production source and manifest
were again verified to be consistent. An independent VJP recomputation on the same q/k/v, mask and output gradient reproduces the anomaly stably:
the sdpa4 efficient V gradient norm is 9.444739e23, while math gives 0.00796285348;
the maximum forward difference between the two is 7.6294e-6. sdpa9 also reproduces, with a maximum forward difference of 1.5259e-5.
So the direct numerical root cause for the failing fixture is that the masked efficient SDPA backward
returns gradients of the wrong magnitude, not a large loss, reduction contamination, or the FP32 norm itself creating a huge gradient.
This conclusion is limited to PyTorch 2.11.0+cu128 / L40S / this fixture; the reason inside the kernel implementation is not established.

After switching only the grad-enabled masked attention to math, all fixture gates pass:
all gradients are finite and the largest parameter norm is below 100; the full-candidate logp maximum absolute difference is
3.2424927e-5 and the chosen logp maximum difference is 1.4424324e-5, both below the original 1e-4 gate.
This is forward parity after the fix; it does not require the gradient to match the wrong backward.

7325 (gz-fixed-stable) was submitted to validate the full PPO stability of the isolated fix:
8 ranks × 120 updates, all page_span=true, no packed, no profile/hooks.
fix.py only makes HistoryActor._attend_by_match choose math when on CUDA with gradients enabled;
other attention, the no-grad rollout and the training hyperparameters are kept. 35-minute limit, per-card health check,
private MPS. The code/commit SHA is in `.work/stack-stable-2026-10-14/`.
This round has no speed-comparison arm, so no speed-up can be claimed from it; the cache/reduction optimization continues once it is stable.

## 7325 finished: stability of the fixed baseline

7325 exited 0 with 3 healthy L40S cards / 8 ranks; every rank completed index 0–119 in full,
and the per-rank and top-level completion receipts are all present. The sizes and SHA256 of the 57 text files were verified locally.
The actor/encoder/critic norm statistics of every update are finite; the largest rank 0 actor update
norm is about 1.1372 and the critic about 17.1018. The cross-rank parameter
checksum check built into each update reported no error. The per-rank summary norms can differ because the actual minibatch counts differ,
so this cannot be used to claim that parameters are inconsistent.

The full production source_identity matches the frozen source, and the main manifest is byte-identical.
The analysis is in `.work/stack-stable-2026-10-14/stability-analysis.json`, and the raw output is in
`remote-results`. This is bounded 120-update stability evidence, not a guarantee for long-term training,
and it provides no A/B speed comparison or playing-strength evidence. The mainline is unchanged.
