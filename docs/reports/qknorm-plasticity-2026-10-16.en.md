[中文](qknorm-plasticity-2026-10-16.md) | **English**

# Q/K Norm Adjustment: Offline Plasticity and Adam State Verification (2026-10-16)

Status: **local CPU verification complete; no training was started, and no training checkpoint was modified or written.**
The user's authorization covered offline scaling verification, policy forward checks, and checks of directional gradients and Adam state handling.
Every one-step Adam counterfactual started independently from the original state and acted on a throwaway in-memory copy; there was no repeated optimization.

## Conclusion and next step

All four levels of per-head Q/K scaling passed the preset CPU forward thresholds. Scaling only the Q/K projection weight and
bias essentially preserves the current policy while increasing the size of directional adjustment at the same learning rate.
But the intrinsic directional gradient gains nothing new: this is a conditioning adjustment, not a proven fix for query direction collapse,
and not evidence of playing strength or continued-training benefit.

If further verification is approved later, the **preferred conservative candidate is a joint norm of 16 per head,
with the Q/K Adam moments migrated in gradient coordinates as `m/a`, `v/a²`, keeping the original step, lr and eps**. This candidate was
steadier in this independent one-step counterfactual; 16 is not an optimum selected by training. Smaller target values showed no
visible forward failure but caused larger subsequent directional updates, and there is no evidence that it must first be lowered to the random-initialization scale.

This work does not wire the candidate into resume, does not modify the population, and does not write a migrated checkpoint.
The next engineering verification should be an isolated CUDA forward/backward and a full actual actor loss / gradient-clipping check,
including the merged snapshot path and the snapshot migration rules; full PPO and benefit are still unverified.
This recommendation does not authorize starting any training.

## 1. Identity, samples and method

Following on from the [500M mechanism check](qknorm-mechanism-2026-10-16.en.md), only the qk-both
u94488 / 6,192,365,568 decisions checkpoint is handled:

- Checkpoint SHA256: `a4bed2bfb4c3b8c1382a8ed5604e8e797307a37ea2088523dffb1243de6a58bd`.
- Actual model source SHA256: `8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`,
  matching the corresponding entry in the checkpoint's `run_identity.source`.
- Fixture SHA256: `9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8`.
- The original fixture's 328 decisions plus the three previously saved fresh sets of 192 decisions each, for **904 independent
  sample rows**. The new data cover 24 match identities, four seats, rounds 0–3 and prefixes 0–263;
  the sample file hashes were checked one by one against the previous record. No resampling was done this time.
- PyTorch 2.14.0 / CPU / FP32, all SDPA forced to math; this does not represent L40S CUDA results.

For each head, the weight rows and the matching bias are flattened jointly into `theta_h=[W_h,b_h]`, and
`a_h=min(1, target/||theta_h||)` is chosen. Q's weight/bias are scaled synchronously by the same factor; for K only the first 128 rows of
`kv_proj` and the first 128 biases are handled, and the second half block (V) is kept bit for bit. All other model parameters,
query_norm and the temperature are kept bit for bit.

Joint norm before scaling: Q about 22.71–113.72 across heads, K about 19.98–101.16.
Test targets are 16, 8, 4 and 2.309401; the last level is roughly the per-head weight Frobenius norm of a linear layer at random
initialization, used only as a reference and not meant to suit a trained model.

Three CPU private attention paths each compare before and after scaling:

1. learner grouped `_attend_by_match`: all 904 rows;
2. explicit public encode, scalar-private `_attend`: the same 904 rows;
3. batched independent-private `_attend_independent`: 16 evenly spaced rows per dataset, 64 rows in all.

Four levels × four datasets × three paths = **48 forward comparisons**. These paths reuse the sample rows,
so the number of paths must not be taken as the number of independent samples.

## 2. Policy forward

Thresholds set before running: maximum absolute candidate log-prob difference ≤1e-4, maximum per-decision TV ≤1e-4,
maximum per-decision KL ≤1e-6, argmax flips 0. KL/TV are renormalized per decision in FP64,
to avoid false negative KL from the tiny normalization error of an FP32 log-softmax; the log-prob difference uses the raw outputs.

| Per-head target joint norm | Max log-prob difference | Max TV | Max KL | Argmax flips |
|---|---:|---:|---:|---:|
| 16 | 4.01e-5 | 3.81e-6 | 2.93e-11 | 0 |
| 8 | 4.01e-5 | 3.81e-6 | 2.93e-11 | 0 |
| 4 | 3.62e-5 | 3.81e-6 | 2.91e-11 | 0 |
| 2.309401 | 3.05e-5 | 4.05e-6 | 4.87e-11 | 0 |

All passed; RMSNorm has an eps, so it cannot be claimed to be strictly bit-for-bit unchanged or to hold for arbitrary inputs.
KV cache, merged population, CUDA graph, and migration after save/reload have not been specifically verified.

## 3. Directional gradient: faster adjustment, no new signal

On the original fixture the gradients of three scalars, outcome, belief and negative policy entropy, were computed separately, without mixing losses.
The belief's hidden-card labels enter only the auxiliary loss and not the actor input; there was no policy fitting or training.

The tangential gradient of each head's joint parameters is defined as

`g_tan = g - theta * <theta,g>/||theta||²`.

Under approximate scale invariance, `theta'=a*theta` and `g'=g/a`, so:

- the raw tangential gradient is enlarged by about `1/a`;
- the directional change rate `||g_tan||/||theta||` under SGD at the same learning rate is enlarged by about `1/a²`;
- the intrinsic directional gradient `||theta|| * ||g_tan||` should be essentially preserved.

Across all targets, all three losses and every Q/K head, the largest error in the gradient-coordinate relation
`||a*g_scaled-g_original||/||g_original||` is about **1.91e-4**.
The preserved intrinsic directional gradient supports that this is an approximate reparameterization. It does not make queries that were
previously similar automatically diverse, nor does it prove the gradient points toward a better policy.

## 4. Adam state and one-step counterfactuals

The actual actor uses Adam: lr=3e-4, betas=(.9,.999), eps=1e-8, weight_decay=0.
The saved step of Q weight/bias and of the joint KV weight/bias is **2,787,152**;
it counts optimizer minibatch steps and is not the checkpoint's update 94488.
The existing serialized state relies on the parameter registration order of the same source; this probe checks the parameter count and state shapes and
maps by that actor's named_parameters, without guessing independent steps for K/V.

Each candidate independently runs one native `torch.optim.Adam.step()` from the same saved state:
Q/K use that candidate's `0.1*outcome_loss` gradient, all non-Q/K elements use the same cotangent of the original model,
with the non-Q/K gradients fixed to isolate the effect of migration. The native whole-actor grad_clip=10;
each candidate's raw norm is about 1.56248, and none triggered clipping.

This is a counterfactual for the direction of a single auxiliary loss, and **is not equivalent to the next actual PPO step, the total auxiliary loss,
DDP reduction or the training trajectory**. The original model also takes one independent native Adam reference step as the comparison baseline.

| State policy (target norm 16) | Median Q rotation multiple | Median K rotation multiple | Max policy TV after one step vs. original native step | V update identical to original native step |
|---|---:|---:|---:|---|
| Moments unchanged | 26.30× | 19.20× | 1.10e-4 | Yes, bit for bit |
| `m/a, v/a²`, keep step | **9.42×** | **5.68×** | **3.44e-5** | **Yes, bit for bit** |
| Clear only Q/K moments, keep old step | 38.03× | 62.60× | 5.71e-4 | Yes, bit for bit |
| Clear whole projection moments and step (counterexample) | 59.25× | 50.18× | 4.00e-3 | **No** |

The rotation here is the directional change of the joint weight/bias parameters, not the rotation of the attention query over all inputs.
The multiples are large partly because the original step is very small; at target 16 with moment migration, the absolute rotation of Q is
5.7e-5–2.74e-4 rad and of K is 4.1e-5–2.97e-4 rad.

Smaller targets together with moment migration:

| Target norm | Median Q rotation multiple | Median K rotation multiple | Max policy TV vs. original native step |
|---|---:|---:|---:|
| 8 | 20.41× | 11.68× | 8.82e-5 |
| 4 | 42.85× | 23.72× | 1.98e-4 |
| 2.309401 | 75.95× | 41.36× | 3.72e-4 |

### How the state migration should be handled

The gradient coordinate becomes `g/a`, so the natural conversion that keeps the history is **`m/a`, `v/a²`**, rather than
multiplying the moments by a along with the parameters. It is applied only to the Q and K rows, with the same per-head
factor for weight and bias; the moments of V and other parameters and the shared step are left as they were. The item-by-item assertions passed this time.

This does not "fully preserve the Adam trajectory". lr and eps were held fixed this time, precisely to change the subsequent directional step size.
For a pure coordinate transformation that keeps the original function's trajectory, one would also need per-head
`lr'=a*lr` and `eps'=eps/a`; the native optimizer has only one scalar lr/eps per parameter group,
so it cannot directly set this for different heads/KV rows of the same weight.

The effect of eps is indeed not negligible: at target 16, about 36.5% of the elements of Q weight have
`sqrt(v)<eps` before migration, and about 7.68% after moment migration. Therefore the rotation multiple need not equal `1/a` exactly.
This change in effective dynamics must be recorded, and must not be called a lossless optimizer migration.

Clearing only the moments while keeping the mature step is also not a fresh Adam. When eps does not dominate, the first-step factor becomes
`(1-beta1)/sqrt(1-beta2) ≈ 3.162`, while a normal fresh Adam has a first-step factor of about 1.
An independent scalar native Adam test reproduced this difference. The head's actual eps may still weaken the first step,
so it cannot be assumed that all elements are amplified by exactly 3.162.

If a fresh step for K is ever really wanted, it needs independent K parameter/optimizer state or an equivalent per-slice
clock implementation, with all call and serialization paths verified; **the step of the joint kv_proj must not simply be zeroed**.
The counterexample here clears the whole block of moments and the step together and was measured to change the V update; the difference
from this whole-block reset cannot all be attributed to the step alone.

## 5. Verification, files and rerun

Implementation: [bench/qknorm_plasticity.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_plasticity.py).
The new [numerical test](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_qknorm_plasticity.py) has **6 passed**, covering:
Q/K scaling not touching V; the three safe state operations preserving V, the shared clock, other state and the source copy;
the correct moment scales; the Adam coordinate-transformation equality including eps; and the difference between clearing moments under the old clock and a fresh step.

The main probe additionally asserts: the actor's original weights are the same before and after; the original optimizer state is unchanged; the original checkpoint
file SHA is unchanged; all gradients are finite. No migrated checkpoint was written, and no training entry point or scheduler was called.

Local evidence: `.work/qknorm-plasticity-2026-10-16/plasticity.json`, `probe.log`,
`validation.json`, `evidence-manifest.json`. These files exist, but are ignored local
artifacts; the report keeps the key source identity, numbers and limits and does not depend on their being portable resources.

```sh
PYTHONPATH=.claude/worktrees/heuristic-kirch-e482e8:python:oracle:. \
  .work/external/danlm-venv/bin/python bench/qknorm_plasticity.py \
  --checkpoint .work/qknorm-mechanism-2026-10-16/remote/qk-both/500M-update-094488.pt \
  --fixture .work/stack-fixture-2026-10-14/rank1-fixture.pt \
  --batches .work/qknorm-mechanism-2026-10-16/results \
  --output .work/qknorm-plasticity-2026-10-16

PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python \
  -m pytest -q tests/test_qknorm_plasticity.py
```

Follow-up on 2026-10-16: the user-approved [isolated CUDA and full actor loss verification](qknorm-cuda-gate-2026-10-16.en.md) has passed on an L40S (7937); it is still not wired into resume and no training has started, so continued-training or playing-strength benefit cannot be inferred.
