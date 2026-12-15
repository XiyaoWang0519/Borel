[中文](history-decision-value-2026-10-17.md) | **English**

# CPU Screening of the Local Decision Value of Public History

Date: 2026-10-17. Status: the fixed budget is complete; no decision gain was established. The user authorized implementing and running a local CPU decision-value trial; this round had no policy training and no change to main-line behavior.

2026-10-17 follow-up: [Expanded deal sample and independent re-measurement](history-decision-stability-2026-10-17.en.md) completed 40,960 deals; value-estimate noise fell, but the ranking is still not stable, and the independent gain intervals for identity and public history still cross zero. What follows preserves the historical result of the first round with 6/12 deals.

## Results and next-step judgment

**With 8 independent hand information sets, 4 frozen opponents and 2,880 independent scoring branches, we did not establish an acceptance task for "knowing the opponent and switching actions increases return".** The independently evaluated gain of choosing actions with the true identity is −0.00521, with an exploratory root-node bootstrap 95% interval of [−0.14844,+0.10417], in units of the PPO team `seat_return` for the deal. All 32 choices of the public-history posterior equal the prior plan; the current actor's greedy first choice under these histories also always equals its ROUND first choice.

This is not proof that identity information has no value. Each type and each action has only 6 action-selection deals and 12 evaluation deals, and the true-identity plan uses noisy Q estimates. This round did not yield a reproducible positive-gain task, so it does not proceed to the native/history4 PPO adaptation comparison, and no norm16 training is added.

## Correction to the interpretation of the previous summary report

The layer-wise readings in the [summary report](history-utilization-investigation-summary-2026-10-17.en.md) support that the later stages are less linearly readable, but they do not yet establish the fusion structure as the root cause. Identity cues can enter decisions through nonlinear interaction between the current position and the history; that the final state is hard to decode linearly for identity does not mean the information needed for action is lost. Near-collinearity of the queries is also not by itself a sufficient condition for the repair to fail.

Under the fixed calibration mean, `history4` does not enlarge the original policy function set. The actual implementation is `r=Wu+b`, and `q+rbar+4*(r-rbar)=q+4Wu+4b−3rbar` can be fully absorbed into an `out_proj` with bias. On the real frozen control endpoint, checking the projection and subsequent layers with 64 rows of synthetic input gives a maximum state error of 1.669e−6, passing the 1e−5 threshold; no weights were modified. If history4 gains anything later, it should first be explained as an improvement in initial scale or optimization path. This derivation does not apply to postnorm4.

So "that cross-deal public history has no value at all has been refuted" should be tightened to "within the four-opponent pool tested, the explanation that it adds no predictive information at all has been refuted". What this round checked directly is the next layer, decision gain. The weakly positive full-match signal of the original control is retained; the original FULL/ROUND matches were neither rerun nor overturned here.

## Task and fixed budget

This is a frozen diagnostic of "observe the old behavior, then open fresh scoring deals". The observed history comes from the first three deals of the original diverse-pool public records; the scoring deals are independently re-dealt, starting from level 2 with seat 0 leading. It is not a complete match in which score and tribute carry over naturally.

| Item | Fixed setting |
|---|---|
| Scoring actor and partner | the short PPO control endpoint u94608, i.e. the endpoint of the original qk-both continued for 120 updates |
| Opponent type z | u2623, u20264, u35588, u86800; both opponent seats use the same type |
| Own and partner seats | 0 and 2; all information sets fix seat 0 as the leader |
| Independent information sets | 8 fresh deal seeds; at each, our own 27 cards and the legal observation are fixed |
| Type prior | uniform over the four; in the new scoring deal our cards, seats, level and type are independent |
| Candidate actions | at most 5; first include all greedy first choices under ROUND and the four FULL histories, then fill by ROUND probability |
| Action-selection deals | 6 legal deals of the other three hands per information set; all types and candidates share these samples |
| Independent evaluation deals | another 12 per information set; used paired across all types and candidates |
| Continuation | self and partner use the same frozen control; opponents use the frozen Transformer of type z; all seats see only the scoring deal's own history, sampling at temperature 1 |
| First action | prior-Q choice, true-identity-Q choice, public-history-posterior-Q choice, native actor greedy FULL/ROUND |
| Return | `RoundResult.seat_return[0]`, the same semantics as the PPO per-deal team return |
| Budget | 8×4×5×(6+12)=2,880 scoring branches; all completed, none dropped |

Public history takes part only in choosing the first action; afterwards the deal's own history is used throughout, so the continuation of `Q_z(o,a)` does not vary with the observed history. The current-actor comparison here is explicitly limited to the **greedy first action**; the continuation uses stochastic sampling. The expected return of the actor's full first-action softmax was not estimated.

The total wall-clock of the full rollout is about 39.12 seconds, excluding model loading, history-statistics calibration and post-processing; this is a record from this run, not a throughput comparison.

## Information boundary and sampling order

At each information set, the actor-visible hand, seat, public starting point and candidate actions are fixed. The engine's `determinize_uniform(0,seed)` re-deals the three other hands from the remaining double deck consistent with that information; the original actual private hands do not take part in action selection. The new scoring deal is independent of the old observed deal, so there is no need to infer the new deal's private hands from the old deal's actions.

For each type and candidate, hidden worlds are averaged first:

`Qhat[z,a] = mean_world return[z,a,world]`.

Then the types are weighted by the uniform prior, the true-identity one-hot, or the public-history posterior, and the argmax is taken. There is no per-deal maximum followed by averaging. Candidate construction uses only probabilities from the actor's legal inputs, not rollout returns or the type-Q ranking.

Independent evaluation uses fresh deals for all candidates and computes the return of the choice already determined by the action-selection data. Although the evaluation table contains the other candidates, the reporting function does not re-select actions from them. The 48 action-selection world seeds and the 96 evaluation world seeds are disjoint sets.

The simulator and each seat's frozen actor may separately access the actual private hands they need and their own observation; identity, the other seats' private hands and `hidden_counts` do not enter the root-node actor or the posterior. At the start of each branch it is asserted row by row that the root obs and the full candidate tensor equal the original information set. A separate test further verifies that changing the original true private hands first and then resampling with the same seed still yields the same hidden worlds.

Each branch takes only the actual full return of the first deal. After the first deal finishes, model inference stops for that slot; if not all finish within 512 vector steps, the whole batch errors out, and slow deals cannot be dropped. The public cache keeps this deal's events, and the frozen models have no optimizer or parameter updates.

## Public-history posterior

The existing count-table method and its fixed temperature are reused: calibrated on 512 matches of public data from diverse-pool waves 00–07; the behavior of the first three deals is tallied by pass/single/bomb/other and lead/follow, and `softmax(history_logits)` forms the type probabilities. Labels are used only for calibration grouping and evaluation, not as held-out features.

The histories this round are fixed from waves 12–13: for the i-th information set, `wave=12+i//4` and `env=(i%4)*8+2*z`, giving 32 first-three-deal histories, all from the original control side, team 0. The history is built only from the schedule and public events, not screened by scoring return. The original history set was already used in earlier exploration, so what is independent this round is the scoring deals and returns; these histories should not be called a brand-new confirmation set.

The type-argmax accuracy on these histories is 16/32, i.e. 50%; the posterior's maximum probability averages only 26.97%, ranging 25.33%–31.50%. The mean entropy is 1.3831, close to ln(4)=1.3863 of a uniform four-way distribution. **The identity argmax has some predictive power, but the posterior probabilities are very close to the prior.** These probabilities did not change any action on this round's value table. They are not the optimal decoding of all exploitable information in the reader, and the temperature and predictor were not retuned this round.

## Independently evaluated gain

The intervals below use the 8 information sets as clusters with 10,000 paired resamples, all exploratory 95% bootstrap intervals. The four types are equally weighted within each information set; individual deals or actions are not treated as independent research samples.

| First-choice method | Independently evaluated mean return | Gain over the prior-Q plan | Exploratory 95% interval |
|---|---:|---:|---|
| Prior-Q plan | 1.02083 | 0 | reference |
| True-identity-Q plan | 1.01563 | −0.00521 | [−0.14844,+0.10417] |
| Public-history-posterior-Q plan | 1.02083 | 0 | same action, identical sample by sample |
| Current actor greedy ROUND | 1.18750 | +0.16667 | [−0.02083,+0.37507] |
| Current actor greedy FULL | 1.18750 | +0.16667 | [−0.02083,+0.37507] |

The true-identity-Q plan changes the prior action in 15 of the 32 type conditions; the posterior changes 0. The FULL actor's first choice differs from the ROUND actor's in 0/32, but the whole action distribution has a mean TV of 6.410% and a maximum of 12.622%. So it cannot be written as "the actor does not respond to history at all". Here FULL/ROUND changes both history length and position at once, so this TV cannot be compared directly with the roughly 0.4% from the earlier equal-length content replacement.

The zero difference for the posterior and for actor FULL−ROUND is an identity caused by this round's fixed decision rule choosing the same action; a [0,0] bootstrap interval produced from these zeros must not be taken as "the value of history is bounded exactly at zero".

On the action-selection data the plug-in identity value averages **+0.20833**; after independent evaluation it becomes **−0.00521**. In theory the true-identity value using exact Q is non-negative, but here actions are selected with 6-world estimates, which produce selection error. This contrast shows that independent evaluation must be kept; it does not prove the theoretical identity value is negative.

The current actor's point estimate is also above this small-sample Q prior plan, which further shows that this planner is not yet a reliable upper bound. The exploratory difference of the true-identity plan minus actor FULL is −0.17188, interval [−0.33333,−0.00260]; this is an additional description under this round's fixed rule, with no multiple-comparison correction, and cannot be generalized to a general actor advantage.

## Limitations and research priorities

This round did not construct a stable positive-gain problem suitable for accepting PPO's use of history. The most direct limitations are that the Q estimates are too coarse and the posterior is very close to uniform. 8 opening hands, 5 candidates each, a fixed level 2 and lead, and adapting to the opponent through a single action all limit the scope of the test. The 40 candidates comprise Single 11, Pair 4, FullHouse 10, Straight 12, Plate 2, Tube 1, and do not cover arbitrary legal counter-strategies.

Even with no gain this round, we cannot distinguish a small true identity value, insufficient candidates, Q-selection error, or a fixed continuation that cannot execute multi-step counter-play. The intervals are also limited by the small number of information sets; this round is not a power design for a 3–4 pp full-match win-rate difference, and the PPO return unit cannot be converted into match wins.

The priority remains to establish decision value first and then check whether PPO can realize it. If the budget is increased next time, first fix a plan that can evaluate Q stability, such as the ordering consistency of independently repeated value estimates, or selecting high-impact positions on a screening set separate from the formal evaluation. Any position picked from this round's gains needs fresh confirmation data. For now we do not automatically expand the sample, do not change the next-token weights, and do not start native/history4 or norm16 training.

## Code, verification and artifacts

Entry point: [history_decision_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_decision_value.py).
Tests: [test_history_decision_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_decision_value.py).

The new instrument has 6 passing tests, plus 7 existing public-data/diverse-pool tests passing, 13 in total. The new tests cover averaging private hands before choosing actions, evaluation data not re-selecting, candidates including all actor first choices, the original hidden truth not affecting resampling, real-engine first-deal termination with frozen weights unchanged, and rejection of an invalid posterior. The tests also ran 4 small-model first-deal branches, which count as instrument verification and not among the 2,880 formal frozen-endpoint scoring deals.

Local raw artifacts: `.work/history-decision-value-2026-10-17/run/`:

- `protocol.json`: the budget, source/engine/model/checkpoint identities and seeds written before the run; `complete.json` confirms that the 2,880 deals completed.
- `root-XX-inputs.json`: our own hand, legal candidate indices, history schedule and public token hash.
- `root-XX-{selection,evaluation}.npz`: the full type×candidate×world return table and independent world seeds.
- `root-XX-result.json`, `summary.json`: the predetermined selection rule and paired gains; `analysis.json` holds absolute returns, probability sensitivity and integrity checks.
- `history4-equivalence.json`: the numerical check of the algebraic absorption on the real frozen later stages.

control checkpoint SHA256: `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7`; matching `history_model.py` SHA256: `8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`. The four opponents and the runner hash were checked again after the run and agree.

Local Python 3.12.12, PyTorch 2.14.0, NumPy 2.5.3, one torch thread and one engine thread, CPU. Dependencies reuse the existing local cache and were not installed into the system environment. Re-running needs the original checkpoint and the matching model source; this round used `.claude/worktrees/heuristic-kirch-e482e8`, whose `train` must come ahead of the main line on the import path. The following command runs from the project root, and `python` should point to a Python 3.12 environment that already has torch/numpy:

```sh
PYTHONPATH="$PWD/.claude/worktrees/heuristic-kirch-e482e8:$PWD:$PWD/python:$PWD/oracle" \
  python bench/history_decision_value.py --output .work/history-decision-value-repeat
```

The output directory must be new. `.work/` and the matching worktree are local evidence and cannot be treated as dependencies shipped automatically with the repository. The code adds only a frozen CPU instrument; it did not modify the engine, trainer, production config or any checkpoint.
