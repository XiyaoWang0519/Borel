[中文](overnight-results-2026-09-24.md) | **English**

# GuanZero overnight experiment results — 2026-09-24

The endpoint of the five-hour continued training beat B11 in both the internal match and the independent DanLM comparison; endgame search also gave a small independent gain. Advantage filtering clearly degraded, and candidate expansion was not shown to improve. The "best" main-training checkpoint picked on the development set did not pass the independent gain test, so the development-set ranking cannot be treated as the final strength ranking.

The measured RunPod balance decrease this time was **$7.34834**, below the **$20** total cap. The provider check at 12:33 UTC showed **0 pods, $0/hour** on the account, with both training pods and all three probes released; no experiments were added just to use up the budget. Training, evaluation, backup and report archiving are complete, and the scheduled check `guanzero` has been turned off (PAUSED).

**Training and comparisons**

Starting at 06:21:44 UTC, with a deadline of 13:21:44 UTC. The main GPU completed 18,000.28 seconds of training, 4,450 updates, 583.16M total decisions, of which 284.80M were the learner's decisions. The main training used frozen source `4940246`, seed 240924, the B11 warm start and an explicitly rebuilt opponent pool. The opponent pool did not fully carry over the original B11 training state, so this demonstrates the effect of this continued-training configuration and cannot be strictly attributed to "more training alone".

The other GPU used frozen source `cf40250` and ran control, filter and union in turn, 4,500 seconds each, with the same training seed 2026092431, the same B11 starting point and the same opponent pool. The filter used an absolute-advantage quantile threshold of 0.8 and a minimum threshold of 0.05; union used the reference policy's top-32 plus 8 uniformly random candidates. Both features default to off. The arms completed 1,153 / 1,137 / 1,088 updates; within the same wall-clock budget union processed about 5.6% fewer decisions. The comparison therefore includes compute overhead, and the effect of candidate quality cannot be isolated on its own. The main training is not a matched control for these three arms.

**Final DanLM results**

The development set is fixed at 1,000 duplicate deals, seed 2026092401; the final set is another 4,000 deals with seed 2026092477, 50% with tribute, each deal played twice with the sides swapped and refereed by the DanLM engine. The final seed was not used to pick checkpoints. A negative net level-up score means still behind DanLM; the win rate in the table is the fraction of single deals where one side finishes first, not a full-match win rate.

| Model | Valid deals / 4,000 | Net level-up score per deal | Single-deal win rate |
|---|---:|---:|---:|
| B11 starting point | 3,998 | −2.0562 | 11.67% |
| 75-minute control endpoint | 3,998 | −2.0271 | 12.33% |
| 75-minute filter endpoint | 3,997 | −2.2761 | 8.81% |
| 75-minute union endpoint | 3,998 | −2.0479 | 11.96% |
| Main training development-set best | 3,999 | −2.0320 | 11.89% |
| Main training five-hour endpoint | 3,997 | **−1.9601** | **13.21%** |

Everything below is a difference over whole deals that are valid for both sides on the same deals, with a 95% percentile bootstrap CI from 5,000 whole-deal resamples. Subtracting means over the different valid sets in the table above cannot replace the paired difference.

| Comparison | Common valid deals | Net level-up score difference [95% CI] | Interpretation |
|---|---:|---:|---|
| Five-hour endpoint − B11 | 3,995 | **+0.0974 [+0.0567, +0.1368]** | Improvement supported for this continued training |
| Development-set best − B11 | 3,997 | +0.0246 [−0.0148, +0.0630] | Improvement not shown |
| control − B11 | 3,996 | +0.0293 [−0.0095, +0.0673] | Improvement not shown |
| filter − control | 3,995 | **−0.2489 [−0.2876, −0.2116]** | Current filtering configuration rejected |
| union − control | 3,996 | −0.0210 [−0.0589, +0.0186] | Neither improvement nor clear degradation shown |

The paired single-deal win rate of the five-hour endpoint relative to B11 rose by **1.56 percentage points [0.70, 2.44]**. The pre-specified five-hour endpoint and the development-set best were both frozen before these two final results were seen. The development-set best comes from update 2,000, about 2.22 hours, and its development-set score of −1.9860 is higher than the endpoint's −2.0145, but on the final set the endpoint is stronger. Endpoint minus development-set best is +0.0727 [+0.0343, +0.1130]; this is a supplementary between-checkpoint comparison, and one cannot afterwards rename the endpoint "development-set best", or keep tuning against this final set and then claim independent validation. Both models and the raw results are kept, and the project's default model was not replaced automatically.

The deal IDs excluded from the comparison of the five-hour endpoint with B11 are 846, 1009, 1361, 2719, 3984; for the development-set best with B11 they are 846, 1361, 2417. The cause in every case was the bridge engine `mirror_failed`; the full failed legs, the excluded IDs of all other comparisons and the per-deal differences are saved in the raw files. Differences in the representation of legal actions still exist in the valid deals, so this is an external calibration result under a fixed bridge protocol. The intervals for the three search/training directions and the multiple comparisons are per-comparison intervals, with no multiple-comparison correction across all experiments; an interval from a single training seed also does not measure the variability of retraining.

**Internal match and endgame search**

The internal 4,000-deal duplicate score difference of the five-hour endpoint against B11 is **+0.1386 [+0.0979, +0.1779]**; in 1,000 full matches it won **594, 59.4% [56.3%, 62.4%]**. The intervals for the three cells greedy, bomb-happy and bomb-shy are positive, while the other five cells include zero, including the three heldout styles; there is no evidence that every style improved or is non-inferior. See the [main-training internal report](main-continuation-internal-2026-09-24.md) for the full audit.

Filter against control internally is −0.3284 [−0.3660, −0.2894], full match 197/1,000; union is +0.0020 [−0.0353, +0.0411], 490/1,000. The independent and internal results point the same way. The filtering diagnosis found that pass makes up a clearly higher share of the retained samples and that gradient norm and KL increase, but no single failure mechanism has been identified. See the [filtering diagnosis](filter-diagnosis-2026-09-24.en.md) and the [candidate expansion report](candidate-union-pilot-2026-09-24.md).

The endgame search resamples the hidden cards using its own hand and public constraints and does not read the real hidden cards; it is a uniform legal-sampling prototype, not yet a learned belief distribution. With B11 as the base, the internal independent 4,000 deals give **+0.0490 [+0.0381, +0.0601]**. Another independent DanLM seed 2026092497 with 3,998 common valid deals gives **+0.01588 [+0.00925, +0.02251]**. This supports a small search gain under the fixed protocol; the combined effect of "new five-hour model + search" was not measured.

The internal search records 38,995 triggers, all completed, 774 of which changed the action, with extra search latency p50 **9.66 ms**, p95 **30.41 ms**, max **114.68 ms**. This is aggregate latency from the internal run, cannot be taken as per-decision latency in a DanLM run, and is not a formal G9 acceptance. See [search implementation and latency](stage-c-search-v0.md) and the [independent transfer report](stage-c-search-transfer-2026-09-24.md).

**Cost, quota and resource reclamation**

| Resource | Estimated cost from manifest duration |
|---|---:|
| Main RTX 4090, from allocation to confirmed release, about 5.326 hours | $3.9733 |
| Three-arm experiment RTX 4090, about 4.236 hours | $3.1600 |
| Three cleanup-mechanism probes in total | $0.2235 |
| Estimated total, including conservative storage cost | $7.3567 |

The provider's actual balance went **$50.3131313317 → $42.9647907151**, an observed charge of **$7.3483406166**; the duration-based estimate is about $0.0084 higher than the observed value, and both figures are kept, without treating the estimate as the bill. The live check shows 0 pods, $0/hour, and all reserved balance released. The cloud cost associated with each development agent was below $15, and there was no automatic top-up or purchase of Codex quota.

At the closing check, the Codex **7-day shared quota had 83% remaining**; no second window was returned, so the five-hour headroom is unknown. At the start 96% remained; the change is shared account usage and cannot be attributed exactly to this task or converted into a dollar cost per agent. The three GPT-6-sol agents use the shared Codex quota; the dollar accounting above is the observable RunPod cloud cost.

Both the provider's scheduled deletion and the container self-delete probes failed, so in practice a separate local guard, backup scripts and scheduled checks were used. Two timeouts at the end of the main backup recovered, the 95th backup succeeded, and the final status is complete; the experiment had 79 backups in total, status complete. Resources were released by these scripts, and this cannot be taken to claim that the provider itself has a hard deadline protection. After completion, the development-set monitoring for this task was also stopped.

**Delivery locations and review**

- [Machine-readable full summary](data/overnight-results-2026-09-24.json): results of each arm, paired intervals, excluded deals, frozen selection, costs and provider confirmation.
- Five-hour endpoint checkpoint (`.work/overnight-20260924/final/main-final.pt`): SHA-256 `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`.
- Development-set best checkpoint (`.work/overnight-20260924/evals/main/20260924T091154Z/checkpoint.pt`): SHA-256 `c282f13aff3f194c531c945068ac268c55f24731253b13eba59875a565d6e83d`. The selection record is in main-final-selection.json (`.work/overnight-20260924/main-final-selection.json`).
- Final file hash manifest (`.work/overnight-20260924/final-artifact-manifest.json`): the final models, each arm's raw `.raw.json.gz`, result/paired JSON, evaluation scripts, the frozen source archive and provenance information.
- Main GPU backup manifest (`.work/overnight-20260924/main-results/sha256-manifest.json`) and experiment GPU backup manifest (`.work/overnight-20260924/experiments-results/sha256-manifest.json`): 94 / 139 files, covering cfg, training/evaluation logs, checkpoints and league. The hashes are SHA-256 of the locally downloaded files; no independent remote hash comparison is claimed.
- Cost ledger (`.work/overnight-20260924/budget-ledger.json`) and provider final status (`.work/overnight-20260924/final-provider-confirmation.json`).

The feature code is integrated in `codex/overnight-20260924`: advantage filtering `b521030`, candidate expansion `413fcd8`, independent evaluation `cf40250`, safe search `fdf684d`. The source archive used in the run was never modified. Cloud training/resume preflight passed; the main frozen source passed C++ 76 cases and Python 27 tests; the search integration additionally has C++ 81 cases, 47 related Python tests and the main agent's integration check. All final DanLM batches exited normally, and the main results were also recomputed deal by deal by an independent agent for cross-checking.

The next round's priority is to verify whether the five-hour endpoint reproduces under a new training seed with the same fixed opponent pool, and then to evaluate "endpoint + search" on new held-out deals. The variance of choosing a model on the development set needs to be reduced. The current filtering configuration gets no further investment, and candidate expansion is kept as an unconfirmed experiment. No new training or paid resources will be started tonight.
