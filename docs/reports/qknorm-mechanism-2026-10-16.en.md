[中文](qknorm-mechanism-2026-10-16.md) | **English**

# QK-norm Three-Arm 500M Artifact Verification and Mechanism Probe (2026-10-16)

Status: **artifact verification and the local CPU probe are done; no new training was started, and the main-line model and training configuration were not modified.**
The user's authorization for this work covered only verifying existing artifacts, the three-arm 500M mechanism probe, and the next-step judgment.

## Conclusions

`qk-both` removed the original extreme one-hot attention and the zero Q/K gradients on the fixture; it is not
near-uniform in every head throughout, and the original extreme saturation did not reappear at the endpoint. But the queries are still highly collinear,
and most of the history output's effect on the policy can be preserved by one independently calibrated mean. The existing data support "some
reader plasticity was restored" and do not support "useful cross-deal adaptation has been learned" or "the normalization is ineffective".

**The next step should first check the plasticity of the reading direction and of the content signal, rather than first adding a temperature cap or retraining 500M.**
The suggested next item is a training-free per-head Q/K norm adjustment candidate check: the forward policy stays essentially unchanged, only K
changes and not V, and it checks the scale of the direction gradient and a plan for handling optimizer state. It can only determine whether this surgery is safe to
test and cannot show a gain from continued training; this surgery was not carried out. A complete FULL/ROUND match evaluation is still needed afterward
to answer the cross-deal gain. No follow-up training was approved or submitted.

## 1. Artifact and Source Identity

Starting point `u86800.pt`: 5,688,524,800 decisions, SHA256
`639ccda15452ef101561e836f684f238cb985bfcf412edd48fb063e383d4c720`.

All three arms use the existing `evals/500M-update-094488.pt`, u94488, 6,192,365,568 decisions,
**503,840,768 decisions** actually added from the starting point (the nominal 500M save point overshoots consistently).
The final checkpoints of qk-both after about 200M further decisions were not used.

| Arm | query_norm / qk_norm | SHA256 |
|---|---|---|
| control | false / false | `63b497d5efdeb769ac0dae2d2be8aea0fae5dbe8ff8f47f5b8bd03b902369e4f` |
| query | true / false | `cf40f59e37feef00001292d7475b6940b03340daa03fd768dbafc49ddb1e038d` |
| both | true / true | `a4bed2bfb4c3b8c1382a8ed5604e8e797307a37ea2088523dffb1243de6a58bd` |

Checks passed: the server's original `segments/lr-main/update-094488.pt`, the evals copy and the local copy
have the same SHA; the candidate/baseline SHAs of the existing internal evaluations correspond to these weights; the lineage of the three arms
is consistent and the teacher is empty; relative to the starting point, the training config adds only the two normalization switches.

The `run_identity.source` recorded by the three arms is exactly the same as the server's `train-src-qknorm/source-identity.json`.
The hashes of the eight files `history_model`, `history_attention`, `history_rollout`, `history_aux`, `history_cache`, `history_response`, `logs` and `model` on the local qknorm branch all match
the corresponding entries of that identity. The probe imports that branch directly, without copying the model implementation into the main line.
The actual `train/history_model.py` SHA is
`8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`,
which differs from the pre-hotfix version in the kit's old manifest; this work takes the actual training identity as authoritative.

For the two normalization arms, `aux_start_update` was reset to 86800, while control kept 9989; all three arms have
`aux_warmup_updates=0` and `aux_coef=0.1`, so this difference in progress does not change the auxiliary loss coefficient.
The original design of inserting the normalization into the population in sync remains a confound: the result belongs to the whole migration recipe and cannot
be attributed to a single learner module. One continued run of a single lineage also cannot establish a multi-seed causal conclusion.

## 2. Probe Scope and Checks

A new reusable entry point was added: [bench/qknorm_mechanism.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_mechanism.py).
Mac CPU / PyTorch 2.14.0 / FP32 forward and backward, with every call forced to math SDPA;
the attention distribution is rebuilt in FP64 from the captured actual Q/K. It is not a reproduction of the CUDA kernel root cause.

- The original rank1 fixture is kept: 328 decisions; SHA256
  `9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8`.
- For each endpoint with frozen weights, self-play inference sampled 8 environments × 192 vector steps, with no optimizer.
  Each of the three groups drew 192 decisions, for 576 new decisions and 24 match identities in total, covering the four seats and rounds 0–3;
  the new samples have prefixes 0–263, shorter than the original fixture, so they are supplementary coverage rather than the full training distribution.
- The starting point and the three arms were all tested on the same four datasets, 16 baseline forwards in total.
- A calibration mean is computed separately for each checkpoint under test: it uses only the
  48 rows of `out_proj(attention)` from fresh-control environments 0/1. The intervention statistics on the new samples exclude environments 0/1 themselves, 144 rows each;
  all 328 rows of the original fixture are used for testing. The calibration and test match identities do not overlap.
- Mean/zero replacement both keep the original public prefix, private observation, legal candidates and policy head, and replace only
  the history reader output. They measure offline policy sensitivity, not returns.
- `H / log(prefix+1)` gives the normalized entropy; rows with BOS only are defined as 0. The probability mass on BOS, the current deal and earlier deals sums to 1 row by row.
  The deal split uses the round label of the last visible event; between deals, when there is no event of this deal yet,
  a row may be assigned to the previous deal, so this mass statistic cannot be taken as a strict ROUND ablation.

Verification passed: the identity reconstruction of the reader output, the identity intervention's TV being exactly 0, conservation of probability mass,
finite backward gradients, and the actor state_dict being identical tensor by tensor before and after. Across the 16 forwards, the maximum absolute difference between the FP64 explicit attention
reference and the CPU math output is 6.93e-5. A separate re-measurement of both's fixture with the original `attention_probe.py` agrees on entropy
(difference in the median definition <0.02), and the Q/K gradients differ per head by <1e-10.
The script compiles syntactically; the whole-repository tests unrelated to this diagnosis were not run.

## 3. Mechanism Results

The attention table below is for the original fixture, with columns arranged by head 0–7; the three new sample groups give the same
qualitative result. The gradients refer only to the outcome loss on the same history fixture and do not represent all training losses.

| Arm | Normalized entropy median (heads 0–7) | Heads with nonzero Q/K gradient under outcome |
|---|---|---|
| start | all 0 | 0/8 |
| control | all 0 | 0/8 |
| query | medians all about 0, a few rows of head 7 have gradients | 1/8 |
| both | .995, 1.000, .236, 1.000, .999, 1.000, .939, .531 | 8/8 |

The effective scale `sqrt(depth) * temperature` of both is
`[9.454, 8.872, 7.483, 8.409, 7.837, 6.694, 10.242, 6.637]`,
against an initial value of about 6.238. The scale has grown, but the endpoint distribution does not support "the temperature again causing extreme saturation".
On the fixture, the median maximum probabilities of heads 2/7 are .267/.200; on fresh-control they are
.513/.355, showing some selectivity already exists, so this arm cannot be summarized as uniform reading throughout.

The pairwise query cosine median of both is still .99875–.99998; the Q projection's first singular value is
235.32, and the first direction accounts for 97.60% of the squared Frobenius norm (97.96% at the start);
the corresponding share for K fell from 93.88% to 92.32%. The representation is still dominated by one direction, but these
statistics alone do not prove that a fixed query has no use.

On the fixture, both's average BOS mass is only about .005–.023; the mass on earlier deals is about .763–.893.
This only shows that it reads earlier encodings, and cannot prove that it exploits the opponent's habits. Near uniform, the argmax
can always fall on BOS while giving BOS very little mass: the share of BOS argmax cannot substitute for the mass statistic.

## 4. Is the History Branch a Bias or Content?

The table below uniformly uses the independent test environments of fresh-control, 144 decisions in total. TV is the total variation of the
action distribution, and mean replacement uses the independent calibration set described earlier in this report.

| Arm | Mean replacement: mean KL | Mean TV | argmax changed | Zero replacement: mean TV |
|---|---:|---:|---:|---:|
| start | .000469 | .00662 | 2.08% | .22296 |
| control | .000670 | .00671 | 2.08% | .27552 |
| query | .000800 | .00842 | 1.39% | .22704 |
| both | .002045 | .01232 | 0.69% | .22052 |

On the three new datasets, both's mean TV under mean replacement is .0102–.0128 and argmax changes in
0–1.39% of decisions; its content sensitivity has increased but is still small. These are descriptive statistics; no independent
training repeats were done, and no confidence interval was built for the sensitivity differences.

On the same fresh-control test set, the median RMS of both's private branch with the feature mean removed is
123.54, against 75.65 for the history output; the median change of the history output relative to the calibration mean is only 4.87,
the median RMS change of the fusion output after mean replacement is .0332, and for the final decision state it is .0207.

**The history branch as a whole is not numerically close to zero.** The large change under zero replacement and small change under mean replacement support
"the constant/shared part of the history branch carries much of the policy function, and the marginal effect of content changes is weak".
But this cannot yet separate the responsibilities of the state dependence of Q/K, the V/output representation, the fusion and the policy head;
the raw norms of the two paths alone cannot be used to declare that the residual swallows the history, still less to directly amplify the history branch.

## 5. Verification of the Existing Single-Deal Evaluation

Only the existing internal evaluations were read; no new DanLM or strength evaluation was started.

| Arm vs control | Net levels/deal | Paired bootstrap 95% CI |
|---|---:|---|
| query | −.0265 | [−.0770, +.0255] |
| both | +.0060 | [−.0458, +.0580] |

Both are 2,000 duplicate deals / 4,000 actual single deals. The intervals cannot separate the arms, so equal strength cannot be claimed;
still less can an independent single-deal evaluation prove that cross-deal history has no value.

## 6. Follow-up Decisions and Artifacts

1. Keep the math fallback; do not adopt the new architecture and do not start new training.
2. Do not put the temperature cap first: the current evidence shows no renewed extreme saturation.
3. The suggested next item is an offline candidate check of reader plasticity. If a per-head Q/K norm adjustment is made,
   handle the projection bias in sync and process only the K rows of kv_proj, first checking the FP32 forward KL and the gradient change;
   how Adam's local state migrates must be recorded separately, and the shared step of the whole kv_proj must not be reset arbitrarily.
4. Do not continue running by default just because entropy recovered: cross-deal gain still needs full-match FULL/ROUND; to assess
   strength improvement, the missing endpoint external evaluation and multi-seed evidence are still not in hand.

The local raw evidence is in `.work/qknorm-mechanism-2026-10-16/`:
`artifact-audit.json`, `results/mechanism.json`, `results/fresh-*.pt`,
`remote/` checkpoints/evaluations/source identity, `legacy/both.json`, `validation.json`,
`probe.log` and `verify_artifacts.py`. These files exist, but `.work` is ignored local
evidence, not a portable dependency. The key identities and measurements are written into this report.

Rerun command (needs the local checkpoints and fixture above and the matching qknorm branch):

```sh
PYTHONPATH=.claude/worktrees/heuristic-kirch-e482e8:python:oracle:. \
  .work/external/danlm-venv/bin/python bench/qknorm_mechanism.py \
  --checkpoint start=.work/velocity-milestones/u86800.pt \
  --checkpoint control=.work/qknorm-mechanism-2026-10-16/remote/500M-update-094488.pt \
  --checkpoint query=.work/qknorm-mechanism-2026-10-16/remote/qk-query/500M-update-094488.pt \
  --checkpoint both=.work/qknorm-mechanism-2026-10-16/remote/qk-both/500M-update-094488.pt \
  --fixture .work/stack-fixture-2026-10-14/rank1-fixture.pt \
  --output .work/qknorm-mechanism-2026-10-16/results
```

The server was used only for reading and downloading. At the time of this check, `gz-main` / `gz-watch` were already PENDING;
these existing jobs were not submitted, canceled or resumed. This report does not claim that the server queue is paused.

Follow-up on 2026-10-16: the offline plasticity check approved by the user is done; see [Q/K scaling and Adam verification](qknorm-plasticity-2026-10-16.en.md). The four-level CPU forward passed; the conservative candidate is norm 16 with moment-coordinate migration, there is no training/gain conclusion yet, and no training was started.
