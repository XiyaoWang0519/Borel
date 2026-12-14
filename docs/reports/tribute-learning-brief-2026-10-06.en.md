[中文](tribute-learning-brief-2026-10-06.md) | **English**

# How to learn tribute / return tribute: problem statement for an outside advisor (2026-10-06)

Nature: **a problem statement and the existing evidence; not an experiment plan, and not an indication that any new experiment has been approved.**
Written for an outside advisor (ChatGPT Pro). The repository is public: <https://github.com/XiyaoWang0519/GuanZero>.
Every number below is marked with its source; paths are relative to the repository root.

## 1. The problem we want to solve

At present the main-line model's tribute and return tribute are both chosen by a fixed rule (C++ `tribute_bot`), and the model has never learned in these two phases.
We want the model to learn them itself:

- When returning a card to the **partner**, help: for example, return a card that lets the partner complete a bomb or straight flush.
- When returning a card to an **opponent**, do harm: do not send the opponent a card that lets them complete a bomb, straight flush or straight, and also try not to break up your own card patterns.
- Tribute: the suit can only be chosen among the several highest cards of the same rank, so the choice space is small, but the suit affects straight flushes for oneself and for the receiver.
- The cards exchanged are all public, and later play can use this information (who definitely holds which card).

We tried learning tribute once before, and the result was worse than the fixed rule (Section 4). We would like your advice: within the existing training framework and constraints,
which method is most likely to reliably beat the fixed rule, and how many samples are needed to detect the difference.

## 2. Latest progress (as of 2026-10-06)

- Main line: a randomly initialized history Transformer (1.36M parameters, reading the public event stream of the whole match), pure self-play PPO,
  with opponents being the current network and past snapshots. Auxiliary heads predict the next step, the hidden hands and the deal outcome.
  See the [README](../../README.md), [DESIGN.md](../DESIGN.md), [TRAINING.md](../TRAINING.md).
- External yardstick DanLM (currently the strongest public Guandan agent), 4,000 duplicate deals, in net level-ups per deal:
  u675 −2.13 → u9989 −1.73 → u20264 −1.36 → m2 u35588 −0.87 → **m3 u43276 −0.665** (2.84B decisions).
  Sources: [strength summary](strength-summary-2026-10-04.md), [DanLM review](danlm-game-review-2026-10-06.en.md).
- Test-time search (sampling hidden hands and comparing candidate actions by rollout) adds on average about another +0.30 levels/deal (m2 with search −0.77).
- The long run continues on the university's 4×L40S cluster; on the evening of 10-06 it had archived up to u47368 (3.10B decisions), not yet tested.
- We are also considering distilling search back into the policy ([plan](search-distillation-plan-2026-10-06.md), not started).
- Conclusion of the 10-06 game review: m3's bomb timing is already close to DanLM's, and the gap is mainly in hand organization, endgames, **and tribute/return tribute**.
  The review found that DanLM returns ♠4 to its partner to help complete a bomb, while our rule returned a 2 to the opponent, helping the opponent complete a bomb.

## 3. Rules and the current approach

The full rules are in [RULES.md §9](../RULES.md); this project uses the `house` configuration:

- Single tribute (last deal was not a double-down): the last finisher D tributes one card to the 1st finisher B, B returns one, and D leads. If D alone holds two big jokers, it is a tribute refusal.
  **D and B can be partners** (the last deal's ranks were 1, 2, 3, 4 with 1 and 4 on the same team, `tribute_between_partners = true`),
  in which case tribute and return tribute are between partners.
- Double-down: the two losers each tribute one card, the larger to B and the smaller to F (the 1st finisher's partner). If the two losers together hold two big jokers, it is a tribute refusal.
  When ranks are equal, "tribute to the left, return to the right" applies (`tribute_tie = downstream`).
- Tribute: must give the card of highest rank in hand (not counting the heart level card, the wild card). Among several cards of the same rank any may be chosen,
  so it is actually only a **choice of suit** (usually 1–4 candidates).
- Return tribute: any card from 2–10, but not the level card. In our review data the candidates (distinct card ids) average 14.5, with a minimum of 10 and a maximum of 20.

The current fixed rule (`tribute_bot` in `cpp/src/bots.cpp`, used by both training and evaluation):

- Tribute: among the several cards tied for highest rank, prefer the suit that does not affect one's own straight flush.
- Return tribute: score each candidate, `(to partner ? +rank×10 : −rank×10) − penalty`.
  Breaking a pair costs 300, breaking a triple 600, breaking a bomb 5000, affecting one's own straight flush 400, a 5 or 10 costs 200 (straights all need a 5 or 10).
  That is: to a partner, give the largest card one can spare; to an opponent, give the smallest.
- It **only looks at its own hand** and does not consider at all what the receiver might complete with this card.

How training handles it (`train/history_rollout.py`, `train/history_ppo.py`): tribute and return tribute are chosen by the engine's `greedy_choice`
(the rule above), and these steps **produce no PPO training rows**. But the exchange events (which card, from whom to whom) are written into the public event stream,
and the model sees them when playing. The observation also has "known holdings": before a tribute card received by someone is played, everyone knows who holds it.

This rule is fixed on purpose. [DESIGN.md §1.3](../DESIGN.md) specifies that the first phase learns only card play,
with tribute/return tribute using a fixed rule, identical across all experiment groups, and learning tribute is left for a separate later effort, so it is not confounded with other variables.

## 4. Earlier attempt: Stage A2 (2026-09-21, failed)

See [M2-A2.md](M2-A2.md) and [M2-A2-summary.json](data/M2-A2-summary.json) for details. The model at the time was still the old MLP (M1), not the current Transformer.

- Method: freeze M1's card-play policy. For each tribute/return-tribute position, starting from the same engine snapshot, play out the deal for every candidate separately
  (later exchanges by the rule, card play by the frozen policy's argmax), take the deal score as the regression target, de-centered within the same position.
  Train only the two exchange heads (Huber loss), leaving other weights untouched.
- Data: 293 matches, 4,096 positions, 52,257 counterfactual branches. Of these, 639 are tributes and 3,457 are return tributes;
  in 3,724 positions the different candidates have different scores.
- Result: 3 fitting seeds, evaluated on the same 1,000 duplicate deals, the learned heads were **all worse than the rule**:
  −0.08, −0.06, −0.09 levels/deal, with two of them having 95% intervals entirely below 0.
  On held-out positions, the learned heads' ranking was also worse than the rule's.
- Explanations at the time (not verified): each position played only one branch, so the end-of-deal score is too noisy;
  the card-play policy is a deterministic argmax, so "playing out this deal" is itself biased;
  only two small heads were tuned, limiting expressiveness; 4,096 positions are too few relative to the noise.

## 5. New evidence: how the rule and DanLM choose with the same hand

Source: the 10-06 game records (the first 300 deals of DanLM's official evaluation set seed 20260929, each duplicate deal played twice, 4 checkpoints,
2,400 deals in total, about half of them tribute deals). In the two plays of a duplicate deal, the same seat holds exactly the same hand and receives the same tribute card,
and in one play our rule chooses and in the other DanLM chooses, so they can be compared directly as pairs.
Extraction script: `eval/tribute_review.py`. Results: [summary.json](tribute-brief-2026-10-06/summary.json),
pair-by-pair details: [paired_choices.jsonl](tribute-brief-2026-10-06/paired_choices.jsonl).

**Choice agreement rate** (same-hand pairs; DanLM chose the same under all 4 checkpoints):

| Decision | Pairs | Rule and DanLM pick the same card |
|---|---:|---:|
| Tribute to an opponent | 139 | 91% |
| Tribute to a partner | 46 | 83% |
| Return tribute to an opponent | 127 | 42% |
| Return tribute to a partner | 38 | **24%** |

**Consequences of return tribute** (using all four hands; the returner cannot see them at decision time, so these are consequences, not information available at decision time):

| Returned to | Metric | Rule | DanLM |
|---|---|---:|---:|
| Opponent | the opponent has ≥4 cards of this rank after receiving (new bomb or bigger bomb) | 45.7% | 36.2% |
| Opponent | the opponent completes a straight flush (natural cards only) | 1.6% | 3.9% |
| Opponent | oneself broke a pair or a bigger pattern | 18.1% | 31.5% |
| Partner | the partner has ≥4 cards of this rank after receiving | 42.1% | 34.2% |
| Partner | oneself broke a pair or a bigger pattern | 18.4% | 31.6% |

The samples are small (127 pairs of return tribute to opponents, 38 to partners), so these proportions only indicate a direction and cannot be taken as conclusions.
Examples: deal-10, we returned ♣8 to the partner and DanLM returned ♠4, and the partner just completed four 4s;
deal-185, we returned ♦2 to the opponent, who completed four 2s.

**Scores of tribute deals** (DanLM official 4,000 deals, grouped by the deal's tribute type, levels/deal; file `.work/velocity-milestones/m*-vs-danlm.json`, not committed):

| checkpoint | all | no tribute (≈2,005 deals) | single tribute (≈1,260) | double tribute (≈505) | tribute refusal (229) |
|---|---:|---:|---:|---:|---:|
| m1 u27900 | −1.151 [−1.189, −1.113] | −1.174 | −1.136 | −1.094 | −1.151 |
| m2 u35588 | −0.869 [−0.905, −0.831] | −0.900 | −0.840 | −0.813 | −0.871 |
| m3 u43276 | −0.665 [−0.703, −0.628] | −0.667 | −0.669 | −0.615 | −0.738 |

The groups are different deals, not a paired comparison. But in duplicate play the two sides face the same exchange situation on the same deal, so "tribute deals − no-tribute deals" roughly reflects the gap between our rule and DanLM
in the exchange (plus the card-play differences caused by different positions after the exchange). In all three checkpoints, tribute deals are **not** worse than no-tribute deals:
single tribute is about the same as no tribute, and double tribute is slightly better. We did not compute intervals for the groups; scaling from the overall interval (about ±0.04),
the single-tribute group is about ±0.07 and the double-tribute group about ±0.11. So the only thing that can be said: **against DanLM, the rule's total loss in the exchange is too small to detect,
probably no more than 0.1 levels/deal**. This does not contradict the "large differences in card choice" seen earlier in Section 5: choosing differently does not mean the whole deal's result differs by much.
The upside from learning the exchange may not be large, so the statistical power must be worked out in advance.

(In the small sample of 300 deals, m3 has −0.64 on tribute deals and −0.57 on no-tribute deals, with heavily overlapping intervals, again indistinguishable.)

## 6. Constraints

These are project rules ([AGENTS.md](../../AGENTS.md), [DESIGN.md](../DESIGN.md)); a proposal needs to stay within them,
or state explicitly which one must change:

1. **Self-play from scratch**. No imitation of DanLM, no imitation of the old MLP, no human games. DanLM is only a measuring yardstick, and the goal is to surpass it across the board,
   not to target it specifically (no training of an exploiter that can only beat DanLM).
2. **Public information only**. The actor's inputs and caches must not contain the opponents' private information (hands, legal-action lists, private tribute flags).
   The critic and auxiliary heads may use hidden hands as labels during training (the current belief head does exactly this).
3. No lowering precision for speed (fp16/bf16 inference shortcuts are forbidden); changes that alter training dynamics need an A/B.
4. Compute: the university cluster 4×L40S (free, SLURM, a single job at most 1 day), the local Apple M4 Pro.
   Paid GPUs are paused. The main line runs about 1.6B decisions per day (about 19k decisions/second).
5. Evaluation yardstick: DanLM on 4,000 duplicate deals (external), old and new checkpoints playing each other on 2,000 deals (internal).
   For a single checkpoint against DanLM on 4,000 deals, the 95% interval half-width is about ±0.04 levels/deal.
6. Rules cannot be hardcoded: all rules go in `RuleConfig`/`ActionConfig`.

## 7. What we think is hard

- **Too few decisions**: each deal has at most 2 tributes and 2 return tributes, while card play has over a hundred decisions. Under PPO the gradients of these few steps are easily drowned out.
- **Noisy credit assignment**: the effect of the exchange shows only after the whole deal is played, and the variance of the end-of-deal score comes mainly from card-play sampling
  (an internal measurement of 10-03, not made into a separate report: about 69% of u15094's critic MSE comes from action-sampling noise and 31% is critic error).
- **The effect may be very small**: A2's difference is within 0.1 levels/deal; the grouped results against DanLM also say the rule's loss in the exchange
  cannot be detected (Section 5). So measurement needs many deals, or an evaluation method with smaller variance.
- **But there are few candidates and the starting point is fixed**: the exchange happens at the start of the deal and the state can be fully copied, so every candidate can be played from the same snapshot (which is what A2 did).
  This suits counterfactual branches, common random numbers, or search directly.
- **The receiver's hand cannot be seen**: to "help the partner" or "harm the opponent", one can only guess from public information what the other side lacks,
  such as the tribute cards already known, the last deal's plays, and rankings. The model's belief head can provide an estimate of the hidden hands.
- **Return tribute may be a signal**: which card is returned to the partner and which suit is chosen in tribute are visible to everyone.
  If a convention forms in self-play, partners could use it to pass information (the opponents can see it too).
- **The fixed rule is a not-weak baseline**: what A2 learned was actually worse.

## 8. Questions we would like you to answer

1. In the existing PPO self-play Transformer, is it feasible to make the exchange phase PPO rows too?
   Does it need separate advantage normalization, loss weights, a separate learning rate or entropy? How can these steps avoid being drowned out by the gradients of card-play steps?
2. Is the better way to exploit "the state at the start of the deal can be copied": for each exchange position run multi-candidate, multi-repeat branch rollouts
   (common random numbers, symmetric or paired deals, a critic baseline), learn a ranking or Q head, and then do policy improvement
   (for example softmax or argmax distillation on Q)? How should the number of branches, rollouts per branch and sample size be set? How should A2's failure be fixed?
3. Or use search directly at test time: a dedicated determinized search for the exchange phase (sample the receiver's hand, play each candidate N times)?
   With only 10–20 candidates per exchange, is it computationally worthwhile? Can it be distilled back into the policy?
4. The receiver's hand cannot be seen; how best to use the belief head? Roll out with sampled worlds, or use the belief only as a feature?
5. Signals between partners: should they be encouraged? Would they appear naturally under the constraints of public information only and self-play?
   How to prevent the convention from degenerating, or failing against partners without the convention (such as DanLM or humans)?
6. How to evaluate with enough statistical power? If the true difference is about 0.05 levels/deal, how many duplicate deals are needed?
   Is there an evaluation quantity with smaller variance than whole-deal score (for example a counterfactual comparison with a fixed follow-up card-play policy, or the position value after the exchange)?
7. Should tribute and return tribute be done in two phases (learn return tribute first, since its choice space is much larger)?
8. Is there related literature or other card-game AI practice to refer to (such as Doudizhu, bridge bidding, DouZero, DanZero, Suphx)?
9. Should the learned tribute policy be trained together with the card-play policy? Is it more stable to learn the exchange first on a frozen card-play policy and then fine-tune together?

Please give the one plan you most recommend: concrete steps, which files to change, sample size and compute estimates, criteria for success and failure,
and the reasons it might fail.

## 9. Related files

| Content | Location |
|---|---|
| Rules (tribute, return tribute, tribute refusal) | `docs/RULES.md` §9, §12 (test vectors T-TRB, T-FLOW, T-OBS)|
| Fixed rule | `tribute_bot` in `cpp/src/bots.cpp`; `cpp/include/gd/bots.h` |
| Candidate generation | `cpp/src/movegen.cpp` (tribute and return-tribute candidates) |
| Observation encoding (exchange context, known holdings, tribute-candidate flags) | `cpp/src/encoder.cpp`; the table in `docs/DESIGN.md` §6 |
| How training handles the exchange | `train/history_rollout.py` (`greedy_choice`); `train/history_ppo.py` |
| Model (public event stream, candidate head, auxiliary heads) | `train/history_model.py`; `train/history_aux.py` |
| A2 old experiment code | `train/tribute_data.py`; `eval/tribute.py`; `tribute_policy` in `train/ppo.py` |
| Search (reusable for the exchange phase) | `eval/search_rollout.py`; `cpp/src/search.cpp` |
| New paired data | `eval/tribute_review.py`; `docs/reports/tribute-brief-2026-10-06/` |
| Project status | `docs/STATUS.md`; `docs/reports/README.md` |
