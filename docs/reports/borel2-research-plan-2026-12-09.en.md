[中文](borel2-research-plan-2026-12-09.md) | **English**

# Plan: Borel 2 research route and a low-cost Stage 0 validation scheme (2026-12-09)

> **Status: `〔Plan · not executed〕`** (written on December 9, 2026, Toronto time).
>
> This document records the **Borel 2 research route and Stage 0 validation scheme**, converged from the owner's decision, a web-based Deep Research literature survey, and a code-level peer review by Claude Fable 5.2 (xhigh). This file is a plan awaiting execution, **not** an experimental result, and it is **not** authorization to stop the running training (Borel 1 Lemma / Theorem), modify the main training code or rent new compute.
>
> **Research boundary**: strictly follow [DESIGN.md](../DESIGN.md) §1.1: 100% pure same-lineage self-play reinforcement learning, with zero external knowledge, zero human game records, zero hand-written play strategies, and zero hidden-card leakage into the play network or public caches.

---

## 1. Goal, compute boundary and core judgments

- **Goal**: under a single machine with two GPUs (2× L40S or 2× RTX PRO 6000) and the full multi-deal level-up + tribute/return tribute + passing-A format, find algorithm and architecture upgrades for **Borel 2** with the potential for a **generational leap of +0.3 to +0.5 levels per deal or more**, deliberately skipping fragmentary tuning worth around +0.05 levels.
- **Window**: Borel 1 Lemma and Theorem are currently on long two-machine runs, leaving a window of about 8-10 days until December 17. This plan first completes a very low-cost **Stage 0 health check and falsification** on the local Mac, then runs **Stage 1 short-arm ablations** once cards are available on December 17, and only changes that clear the bar are merged into the Borel 2 long run.
- **Three bottom-line disciplines**:
  1. **Re-measure the old foundation**: the key diagnostic numbers cited before (69% action sampling noise, 0.00-0.04 correlation in the first half of a deal, 25-119× gradient conflict of the `next` auxiliary head) were all measured on the small model of the old October main line, not on the current Borel 1 Lemma (unmasked + 15-rank front end + `--snapshot-greedy`). **The first step must be a fresh health check of the current Lemma.**
  2. **Account at equal GPU time**: any scheme that raises the per-step time to 1.3×-1.4× already owes about 0.07-0.10 levels at the start under equal GPU time. Every gain target must distinguish "same number of decisions" from "same GPU time".
  3. **No stew of everything**: never stack five or six unvalidated changes at once into a two-week, 5-billion-decision long run, or neither a strengthening nor a weakening could be attributed.

---

## 2. The retained foundation of Borel 2

The following foundations have been validated on Borel 1 or retained by the owner's decision, and Borel 2 continues them without tearing them down:

1. **Scale anchored at 40M-55M (the Lemma sweet spot)**: Borel 1 Theorem (92.16M parameters) did not lead Lemma (43.26M parameters) in direct play at 382 million decisions (−0.041 levels); before the recipe is settled, do not blindly scale parameters above 100M, saving the compute for a longer effective number of training steps.
2. **Keep whole-hand all-legal candidates + the 243-dimension exact remaining cards + the 4-round advisor (军师) + candidates reading the rank drawers directly**: do not rewrite into the MIT FTT's segmented autoregressive card assembly (the latter loses the exact remaining-card lookahead after a play, which hurts early-game card splitting and heart wild-card planning in Guandan).
3. **Keep the per-round summary (每局摘要, `RoundSummarizer`)** (the owner's decision):
   - Relative to a flat whole-match history, the per-round summary is a net speedup (measured on December 6: whole step from 8.66 seconds down to 7.85 seconds), and the cache, snapshot batching and Botzone paths have all been wired through.
   - **Two facts are recorded explicitly**: its main cost is not in the parameter count (about 500K) but in the sampling-side CPU work of arranging the cache; the December 9 probe showed that the current per-round summary has no measurable effect on play, so keeping it preserves an **interface for later fine-tuning of cross-deal / pickup-partner adaptation without retraining**, not immediate playing strength.
   - Protection of peak strength relies on **cleaning the training pool** (the early novices have been cleared with `archive_max_age=4000`, and Borel 2 further avoids weak partners polluting it), not on deleting the summary interface.

---

## 3. Three core candidate engines (code-level pros and cons, risks and alternatives)

### Engine 1: 16-slot four-player 15-rank structured Critic + a minimal online VRPO (Q-Boosting)

- **What problem it solves**:
  1. The value networks of the current Borel 1 Lemma (10.2M) and Theorem (16.74M) are still **flat MLPs**, which find it hard to reason about bomb suppression, straight-flush potential and heart wild-card coordination among the four players, and a large flat Critic without residuals also risks loss of TD plasticity. Replacing it with a **16-slot four-player 15-rank structured Critic (about 4.5M parameters)** of the same origin as the play network sits only on the training side, touching no snapshot batching, paged cache or any parallel Botzone forward pass, so it has the smallest blast radius in the whole plan.
  2. Standard PPO + GAE accumulates, along the sampled trajectory, the action sampling noise of the four players' future random play; the online **VRPO (Q-Boosting)** builds a control variate with a full-information Q-Critic to subtract the future random-play deviation move by move.
- **Key engineering relief (a code-level finding)**:
  - The earlier [vrpo-design-2026-10-04.md](vrpo-design-2026-10-04.md) was written before `--snapshot-greedy` was turned on, and held that a four-player VRPO must save the observations, hidden cards, candidates and probability tables of all old-snapshot seats (data up 1.6× and changes to 3 snapshot inference paths).
  - Both current training lines have **`--snapshot-greedy`** enabled (old-checkpoint seats always take the highest score, with no randomness), so the sampling-correction term at old-checkpoint steps is always 0: **no need to store old-checkpoint seat data, no need to change the three snapshot inference paths, and the buffer does not grow 1.6×**!
  - Only three things really need doing: (1) a training-side 16-slot four-player Q-Critic; (2) storing the learner's own all-candidate probability table (about 8 MB per update); (3) changing the trajectory in `finalize` of `train/history_rollout.py` from per-team to per-deal, chaining the two teams' learner decisions.
- **Rational expectation and risk control**:
  - Because old-checkpoint seats already play deterministically, the action sampling noise in the real training distribution is lower than the 69% measured in October with pure sampling; the expected real gain from VRPO, converted by effective sample size, is about **+0.07 to +0.21 levels** (not the +0.45 levels optimistically estimated in the survey report).
  - What the October offline test measured was a full four-player multi-step Expected SARSA(0.95) (a 4.5M-step flat MLP Q-Critic), where MSE dropped 50% but through shrinkage, and the ranking correlation after PPO normalization barely rose (`+0.013 [-0.012, +0.037]`). Stage 0-3 must instead use **within-group noise variance + regression slope ≥ 0.8**, strictly guarding against the shrinkage illusion.
  - **Fallback**: if Stage 0-3 shows that the Q-Critic's effective-sample gain is below 1.3×, drop VRPO and keep only the **16-slot structured V-Critic + the best GAE $\lambda$ screened on the same data** (zero extra runtime cost).
  - **ART (stop-gradient privileged-representation transfer)**: it largely overlaps the existing `belief` auxiliary head and adds one more auxiliary gradient path, so it goes last and is not bundled into the first release.
  - **Extra requirement**: from the first day of Borel 2 training, **record the Critic calibration error segmented by remaining card count**, leaving data for evaluating semi-endgame rollouts in the future.

### Engine 2: expressing negative pass evidence: a minimal "pass cumulative table" first, not 2L-FTT by default

- **Why we do not recommend going straight to a shared public 2-layer spatio-temporal encoder (Shared-Public 2L-FTT)**:
  1. **Limited marginal gain under no masking**: Borel 1 Lemma/Theorem already have `private_obs_mode=full`, and the 15-rank front end already directly receives the four players' played-card counts and the last hand of the other three; in our earlier own comparison, "unmasked vs. masked" showed no stable large gap even by 1.4 billion decisions, and a voluntary pass is weaker evidence, so the incremental gain may be below +0.05 levels.
  2. **Conflict with keeping the per-round summary**: `RoundSummarizer` depends on the whole-deal output of the existing flat public encoder, so keeping the summary means 2L-FTT would have to be stacked as a second, parallel encoder rather than a replacement.
  3. **KV cache memory is tight**: the key-value page volume of 16 slots × 2 layers per event is about 8 times that of the existing flat stream, while Lemma's single-card peak memory on the L40S has already reached 32 / 44.4 GiB.
  4. **A naive pass marker loses semantics**: passing on "a pair of 10s" is not the same as passing on "a single 10", and passing on the partner's cards means something quite different from passing on an opponent's cards.
- **The minimal alternative to validate first**:
  - **Pass Cumulative Table**: mirroring the existing `kObsPlayed` in `cpp/include/gd/encoder.h`, add a corresponding negative-evidence cumulative block that records the pass count over `seat × combination-type category × passed rank × top-owner (partner/opponent)`. It **falls naturally into the existing 15-rank drawers**, needing **no major change to the paged cache, snapshot batching, per-round summary or Botzone structure**, with almost zero extra memory (note: changing `obs` changes the engine fingerprint, so it is strictly for a brand-new Borel 2 run).
  - **Next cheapest alternative**: the pass token in the current `train/public_history.py` contains only the seat, the pass flag and the remaining card count; it can be directly extended to write in the type, rank and holder of the top card at that moment.
- **How to decide**: in Stage 0-2, run a three-arm pure supervised probe on the same batch of Lemma data (**status quo vs. pass cumulative table vs. 2L-FTT**), and let the measured numbers decide rather than deciding by intuition.

### Engine 3: training-dynamics upgrades: Muon + tribute learning first, and cautious isolation of small Clip / EMAgnet / `next`

Ordered by risk-reward ratio and engineering cleanliness:

1. **Muon optimizer (high priority, learning rate must be re-tuned)**:
   - It acts only on the 2D weight matrices of hidden layers; embeddings, output heads, Norm and 1D parameters stay on AdamW, with a per-step time increase of about 2%.
   - **Risks and engineering prerequisites**: by analogy with an audio multi-band limiter, if the noise floor is too high or the policy gradient is clipped away, Muon amplifies the remaining noise/auxiliary gradients into full-size steps; and 8-process DDP has each process stepping locally, so it must strictly pass the `check_synchronized` sync check, with 3 learning rates first run at 50 million decisions each to screen the parameters.
2. **Formally turn on tribute/return-tribute learning (high priority, code already merged into `main`)**:
   - `--tribute-policy learned` is ready on the main branch, completing the full-format pure self-play loop (note: the December 8 split evaluation shows the ceiling of the tribute item alone is about 0.041 levels, so it is completeness infrastructure rather than a standalone big leap).
3. **Whether to keep the `next` auxiliary head (decided by Stage 0-1 measurement, not guessing)**:
   - The 25-119× gradient conflict is an old measurement from the failure period of the old main line on October 20, and every strong line since has carried it. In Stage 0-1, run 16 small batches on the current Lemma to measure the gradient ratio and direction; delete/truncate it only if it clears the bar, and keep it otherwise.
4. **A very small Clip (`0.02`) + dynamic damping (high risk, measurable only together with 1 PPO epoch)**:
   - The current Lemma runs 2 epochs per update with `approx_kl` of about 0.009-0.013 (the probability of the chosen action moving about ±14% per step), and `clip=0.2` basically never triggers.
   - If it is forced straight down to `0.02`, the KL ceiling per update shrinks about 50-fold, after the first few small steps the great majority of rows go out of bounds and are zeroed, and the second epoch is almost entirely idle; more dangerously, the relative weights of the entropy and auxiliary losses, which are not limited by the clip, blow up by an order of magnitude, and combined with Muon this can easily drag the backbone off.
   - **Hard constraint**: if a small clip is to be tested, **PPO must be changed to 1 epoch at the same time** (the whole-step time can drop from about 14.8 seconds to about 9.5 seconds), and tested in an arm isolated from Muon and EMAgnet.
   - **Workspace reminder**: the current local workspace has concurrent uncommitted cleanup changes that delete the learning-rate decay switch; if Stage 1 needs to test dynamic scheduling, the ability to schedule the learning rate/clip must be preserved.
5. **EMAgnet parameter-space moving magnet (high risk, last in the ablation)**:
   - Memory is acceptable (one Actor is about 132 MB, about 0.5 GiB for 4 processes per card), with about 9% more throughput cost (caching the magnet probabilities once per update).
   - **Three real risks**: (1) when the model and the judge are both weak early on, turning on the magnet drags early bad habits off and locks them in, so a cold-start warm-up period is required; (2) in positions where it already bets 95% on the wrong move, the past-averaged magnet bets 95% on the wrong move as well, and the penalty term actually holds the model back from leaving the wrong move: it prevents new collapse but cannot cure an existing lock-in; (3) removing `entropy=0.03` directly loses the entropy floor, and stacked with a small clip it forms a double brake.

---

## 4. Directions explicitly postponed and firmly cut

### Postponed until after Borel 1 wraps up / the Borel 2 backbone is trained

1. **2v2 team exploiter test (Team RL Exploiter, an absolute yardstick + vulnerability checker)**:
   - After Borel 1 wraps up on December 17, first freeze the champion checkpoint in seats `(0, 2)`, and warm-start from its own weights a parameter-shared pair `(1, 3)` team exploiter, trained against it for 12-24 hours.
   - **Reporting requirement**: report both when the tested side **plays the highest score (deterministic; the exploiter may infer the hand backwards, giving higher exploitability)** and when it **samples by policy**; export the Top-20 deals with the highest exploiter winning scores for manual review.
2. **Semi-endgame rollout System 2 (the owner explicitly postponed it and corrected the trigger definition)**:
   - **The survey report's trigger of "the three players' unseen cards total ≤ 16" is rejected**: in real Guandan the four players' hands rarely drop evenly to `(4, 4, 4)`, and by the time the total unseen is ≤ 16 the 1st and 2nd finishers are usually already decided.
   - The real decisive moment is the **semi-endgame**: one player rushes first to **4-7 cards (calling out / nearly out)** while the others still hold 15-20 cards, so the total unseen cards are **35-45** (consistent with the common weakness "choosing the combination type when leading in the mid-to-late game" located by the [November 29 review](decision-replay-review-2026-11-29.en.md)).
   - A semi-endgame cannot be simulated to the end; it must rely on **15-rank autoregressive joint card guessing + 2-4 step truncated MMDS rollouts + a strong privileged Critic for leaf valuation**, depending heavily on Engines 1 and 2 first training the judge and the pass memory to be strong, so it is strictly placed after the Borel 2 backbone converges (at which point search support for the Botzone structure with summaries is added too).
3. **Pickup-partner adaptation (two-stage decoupled post-training)**: using the retained per-round summary interface, do a low-cost fork fine-tune after Borel 2 Core converges, and do not mix weak or odd partners into the backbone.

### Firmly cut (do not waste compute and engineering time)

- **ESCHER / Deep CFR / R-NaD (NeuRD) / NFSP** (there is already negative evidence from large games, and on December 6 NeuRD was measured to hit a KL explosion of 3.4-44.8).
- **Duplicate-pairing control variates inside training sampling** (with a privileged Critic already, the ceiling of net variance reduction at equal compute is only 10%-18%, so it is left to the evaluation arena).
- **Full public-belief subgames (DeepStack / ReBeL / SoG / Gravel)** (endgame combinatorial worlds still reach tens of millions to hundreds of millions, and 2v2 teams' imperfect recall breaks the two-player zero-sum assumption).
- **Tearing down to switch to FTT segmented autoregressive play**, **blindly scaling parameters to 100M+**, **a looped-depth advisor (Looped ISAB, not the main contradiction at present)**.
- **All external data, human game records, hand-written play strategies and LLM integration** (they violate the pure self-play boundary).

---

## 5. Stage 0: low-cost local health check and falsification schedule (December 9 - December 17)

**Shared data principle**: use the latest **Borel 1 Lemma** slim checkpoint (which retains the Critic and can serve directly as a baseline) to generate one unified self-play dataset under the real training seat rules (learner sampling + old checkpoints with `--snapshot-greedy`): about 1 million decisions (expanded to 4.5 million if the Stage 0-3 Q-Critic underfits), storing at each step `obs`, hidden cards, candidates, the learner's full probability table, the chosen action, the event stream and the final-deal return, plus 2,000 sampled decision points that save the engine state for continuing rollouts. **Any local task taking more than 15 minutes must first be confirmed with the owner before execution.**

| Order | Health check / falsification experiment | Estimated time | Core measured metrics | Pass threshold (into Borel 2) | Kill threshold (stop loss / switch to fallback) |
|---:|---|---|---|---|---|
| **0-1** | **Lemma gradient and training-state check** (16 small batches + cross-check the dashboard `clip_fraction`/KL/entropy) | About 30 minutes on the Mac | Multiple of the `next` head's gradient on the public encoder relative to the policy gradient, and the fraction pointing the opposite way; the current actual KL and `clip_fraction` | `next` gradient ≥ 10× the policy gradient and mostly opposite → Borel 2 removes or truncates `next` | Below 3× and not opposite → keep `next`, do not blindly delete |
| **0-2** | **Three-arm probe of negative pass evidence** (status quo vs. pass cumulative table vs. 2L-FTT) | Half a day on the Mac | Cross-entropy and AUC of purely supervised prediction of "whether this seat can beat the top card on the table at this moment" and of mid-game hidden cards (big joker / level cards / bombs) | The pass cumulative table gets **≥ 70%** of 2L-FTT's gain → build only the pass cumulative table and abandon 2L-FTT; evaluate a caching scheme only if 2L-FTT is far above the cumulative table and the gain is solid | 2L-FTT's loss reduction relative to the status quo **< 3%** → build neither |
| **0-3** | **Current Lemma noise accounting + 16-slot Critic / VRPO offline test** (2,000 points × 48 continuations) | About 2 days to port the script + a night on the Mac | **Within-group noise variance** of the 48 continuations of the same (position, action); **regression slope** of the within-group mean against the true value (guarding against the shrinkage illusion); different GAE $\lambda$ measured at the same time | Within-group noise variance ≤ half of GAE's, regression slope **≥ 0.8**, first-half-of-deal effective sample **≥ 1.5×** → minimal VRPO on Engine 1 | Effective sample **< 1.3×** or slope < 0.8 → no VRPO, keep only the **16-slot structured V-Critic + best $\lambda$** |
| *(optional 0-0)* | *Weight average of 4 adjacent Lemma slim checkpoints, 4,000 duplicate deals* | *About 1 hour on the Mac* | *Net level difference of the averaged version against the latest single checkpoint (for reference only; the owner has made clear not to chase small averaged gains, skipped by default)* | *Used only when later deciding whether to schedule an EMAgnet arm, to judge whether "weight averaging / magnet" is a truly effective teacher or a pure brake* | *Interval contains 0 → EMAgnet goes last for good or is cancelled* |

> **One-way test reminder**: a Stage 0-3 offline failure can basically be declared dead; passing offline still does not guarantee a big online gain (the online Critic has to chase a moving policy), and the final call rests on the Stage 1 short-arm real play.

---

## 6. Stage 1: short-arm ablation protocol and Borel 2 finalization (after cards are available on December 17)

- **Unified specification**: each arm is trained from scratch for **300 million decisions** (resuming does not allow changing clip, entropy or the optimizer, so training from scratch is required), at Lemma scale, with the same seed and the cleaned opponent pool (`archive_max_age=4000`).
- **Item-by-item ablation order (never stack at once)**:
  1. **Baseline**: directly reuse Borel 1 Lemma's own already evaluated checkpoints at 200 million / 250 million / 300 million decisions.
  2. **Arm 1 (Muon)**: first run 3 learning rates for 50 million decisions each to screen quickly, and run the winning learning rate for the full 300 million decisions.
  3. **Arm 2 (Stage 0 winning structure + tribute learning)**: on top of Arm 1, stack the items that cleared Stage 0 (16-slot Q-Critic + minimal VRPO, or 16-slot V-Critic + best $\lambda$; add the pass cumulative table if 0-2 passes; remove `next` if 0-1 triggers) + the already merged `--tribute-policy learned`.
  4. **Arm 3 (optional, cautious)**: add a very small clip schedule + **change to 1-epoch PPO** (measuring the net gain at equal GPU time).
  5. **Arm 4 (last, only if necessary)**: replace the uniform entropy with EMAgnet that has a cold-start warm-up.
- **Hard acceptance threshold**: since adjacent Lemma checkpoints fluctuate by about 0.074 levels, a single-point evaluation is unreliable. Each arm takes the three checkpoints at **200 million, 250 million and 300 million** and plays 4,000 duplicate deals with each, requiring **the three points to agree in sign with an average net win ≥ +0.08 levels (accounted at equal GPU time, roughly ≥ 1.3× training efficiency)** before merging into the Borel 2 long run.
- **December 10 compute window memo**: Borel 1 Theorem is expected to reach its 1-billion-decision checkpoint on December 10. If Theorem still has not led Lemma by then, the owner decides whether to release CloudRift early (2× RTX PRO 6000, where Lemma takes about 8.55 seconds/step; one 300-million-decision short arm takes about 10.9 hours / about 43 dollars, and five arms about two and a half days / about 215 dollars) to finish the Stage 1 ablations ahead of time, so Borel 2 can be finalized and launched right around December 17.

---

## 7. Unverified items and engineering prerequisites to confirm

- The hyperparameter details and the transferability to Guandan of several new 2026 papers in the survey report (EMAgnet, ScaleRL, Muon for long-horizon RL, etc.) have not been measured in this repository; this plan lets Stage 0 and the Stage 1 short-arm evidence decide all of it, and copies none of it directly.
- The cluster was not connected when this document was written, so Lemma's current (after u9000+) live `clip_fraction`, KL and Critic explained variance are left for Stage 0-1 to read.
- Muon's parameter grouping, learning-rate magnitude and the 8-process sync check (`check_synchronized`) need unit-test validation before the Stage 1 code is written.
- On December 9, 2026 the workspace has concurrent uncommitted cleanup changes involving the learning-rate decay switch; if Stage 1 needs to enable learning-rate/clip scheduling, first confirm that the relevant parameters have not been removed.
