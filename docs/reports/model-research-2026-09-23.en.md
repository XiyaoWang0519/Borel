[中文](model-research-2026-09-23.md) | **English**

# GuanZero model route research: Transformer, inference and search

> Historical record. The proposals, budgets and next steps below belong to
> this dated experiment. The active route is now random-start Transformer
> self-play, with old MLPs used only for evaluation; see
> [DESIGN.md](../DESIGN.md) and [STAGE_C_TODO.md](../archive/STAGE_C_TODO.md).
> Preserve the recorded results and artifacts; do not launch an old plan as
> the new experiment or infer current provider state from its snapshot.

Research date: 2026-09-23. Repository snapshot read: `a18b2d41e05429fc7a1cd9d6f31ae84963618834`. This document is a research recommendation, not a new training result. Only this document was added; no training or evaluation was started, and no training code, performance-optimization code or running process was changed. In-flight results from other sessions are not part of the conclusions here.

**Judgment: the existing route of self-play, PPO, a privileged-information critic and a league is worth continuing. The Transformer suits Guandan, and it is worth redoing experiments in which it takes part directly in decisions; it cannot yet be concluded to beat the MLP under our budget. To pursue a higher ceiling, the combination I favor most is an in-deal history representation, rule-consistent joint hand inference, and limited search.**

"Stronger than every product on the market" can only be verified with reachable opponents, unified rules and time limits. The rigorous goal that can be set at present is: under agreed rules and an inference budget, to beat the strong models that can be obtained, and to test with unfamiliar partners and human play. There is no verifiable unified strength ranking for unpublished commercial models.

**1. What evidence the existing route already has**

| Fact read | What it can support | Evidence boundary |
|---|---|---|
| B6's PPO beat the continued DMC with the same training time 318/500 matches, 95% Wilson interval 59.3%-67.7%; net level-up gain on repeated deals +0.256 [0.219, 0.292] | Under this budget, the PPO recipe is worth keeping | One training seed per arm; not a win rate against public strong models, and the critic's contribution was not isolated |
| B8's league beat the fixed-opponent training version 552/1000 matches; net level-up gain +0.087 [0.061, 0.110] | The opponent distribution does affect playing strength | The original G3 had a failed clause and later passed under the user's revised standard; this history cannot be erased |
| B9's exploiter, trained specifically for about two hours, caught up from a very weak start to about a 40% match win rate against the league | The current model still has learnable weaknesses; worth continuing to introduce targeted opponents | The attack strength at a fixed budget is an empirical metric, not exact game-theoretic exploitability |
| In the corrected 100,000-deal supervised experiment, history beat no_history in one seed and lost in two; mean CE 0.336681 vs 0.336602 | The current history recipe did not pass the set supervised gate | This cannot rule out gains from a Transformer directly optimizing decisions, from different objectives, or from a different data distribution |
| The benefit of cross-deal memory is unstable; the adaptation intervals of all three seeds span zero | Cross-deal memory is for now lower priority than in-deal decision experiments | This does not prove that opponent habits have no value |

Sources: [B6](stage-b-ppo.md), [B8](stage-b-league.md), [B9](stage-b-exploiter.md), [the corrected in-deal history experiment](M2-belief-corrected.md), [the cross-deal memory experiment](M2-memory.md). These values come from the reports read this time; the experiments were not rerun.

The model that actually plays is still the state MLP, action MLP and fusion scoring head of `train/model.py`. The query tower in the `no_history` supervised control did not thereby automatically become the Stage B playing model. `train/ppo.py` already has the perfect-information critic and the hand and finishing-order auxiliary losses; B11's live exploiter import code also already exists. These should not be taken as new recommendations to implement again.

Another directly relevant limitation comes from `train/policy.py`: PPO chooses actions among the **top-32 of the frozen M1 plus the legal pass**. A stronger policy is still limited by this old candidate set. Whether it has become a significant bottleneck has not been measured, but this is a hypothesis with a clear basis in the code.

**2. What external research changes in our judgments**

The following distinguishes paper experiments, author-repository reports, and research hypotheses transferred to Guandan. The recent work found does not mean that all commercial systems have been exhausted.

| Work and date | Direct evidence | Inspiration and limits for GuanZero |
|---|---|---|
| [DanLM, public repository 2026](https://github.com/dashidhy/DanLM) | History Transformer + hand/action MLP, trained jointly with DMC and next-token prediction; the author reports a single-deal win rate of 59.6% and a whole-match win rate of 74.9% against their enhanced reproduction DanZero V1T, 1000 each, one evaluation seed | The closest architectural reference. It is the author's report and has not been reproduced by us; their DanZero reproduction is not the original authors' checkpoint, and no unified ranking against GS2 was established |
| [FableDan, a public implementation available in 2026](https://github.com/lrx0716/FableDan) | Provides source for the Transformer, DMC, NTP and belief auxiliary training; the model implementation was read this time | The engineering design can be checked; its leaderboard rank or results against strong models were not verified in this research |
| [OpenGuanDan, first commit 2026-01-31](https://arxiv.org/html/2602.00676v1) | GS2's whole-match win rate against its SDMC blueprint is 56.7%; the tested GS2 against humans won 45 of 106 single deals | Search already brings gains in Guandan. The human sample is small and the opponents' experience distribution is uneven, so it cannot be generalized to the level of all existing AIs |
| [Reevaluating Policy Gradient Methods, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fe1c4991d57f37dfef62d01b3901ca54-Abstract-Conference.html) | In the imperfect-information games tested and more than 7000 training runs, specialized deep FP/DO/CFR algorithms did not beat general policy-gradient methods | Supports continuing to optimize PPO seriously; it is not proof that PPO is optimal in every Guandan setting |
| [Ataraxos, 2025-11](https://arxiv.org/html/2511.07312v1) | Stratego uses a Transformer, self-play, joint hidden-information generation and decision-time search; 15 wins, 4 draws and 1 loss against top players | Stresses the combination of representation, stable policy updates and search. Final policy training used 16 H100s for a week, and the belief another 4 H100s for four days; this is not a promise of direct reproduction on a single-GPU budget |
| [Test-time RL in Imperfect Information Games, 2026-08-31](https://arxiv.org/html/2608.30635v1) | Studies test-time subgame solving with policy gradients and a generative belief, and analyzes regularization; experiments cover Goofspiel, Battleship and others | The newest and worth following. Under finite compute it can still degrade; two-player zero-sum theory cannot directly cover Guandan's four seats with dispersed information |
| [A Generalist Hanabi Agent / R3D2, ICLR 2025](https://arxiv.org/abs/2503.14555) | Studies policy transfer and cooperation across different numbers of players and different partners | "Strong with two copies of itself" and "strong with unfamiliar players" should be evaluated separately; Hanabi results are not evidence of gains in Guandan |
| [Big 2 self-play, 2026-05, revised in June](https://arxiv.org/html/2605.28863v2) | In a small-budget experiment, card-set attention with candidate scoring works with PPO; current-policy self-play beat the historical-pool experiment | The card-set representation can be borrowed, and the simple self-play control kept; this is an adjacent game with four competing players and mostly single-seed results |
| [PaW, 2026-06, revised in September](https://arxiv.org/abs/2606.02388); [ECHO, 2026-05](https://arxiv.org/abs/2605.24517) | In language agents, combine prediction of subsequent observations with policy learning | Supports studying denser prediction supervision; they do not directly prove gains in Guandan |

The DanLM repository tree checked this time is `16ace5ada4db39086bb4c8ebb372ed16cb82fab1`: released weights exist, but the key model, encoder and engine are mostly CPython 3.12 macOS binary extensions, and no complete training source was seen. "Has weights" cannot be described as "training fully open source". The FableDan version checked is `7cc5e311b9860bc44f76c082d9c1b21fc8b2d3ec`, with readable training source, and its README says the weights are not included in git. Both need their rules and action protocols checked before they can become our opposing baselines.

The novelty statement in `docs/DESIGN.md`, "no published Guandan agent uses this kind of history Transformer", needs to be restated more carefully: whether or not these repositories are peer reviewed, public precedents already exist. Simply "adding a Transformer" is not enough to constitute a research difference. This document did not modify design documents that other sessions might be using.

**3. Why the Transformer fits, and why the old experiments did not give a final answer**

Guandan's observation contains three structures: the hand is a set with multiplicities; the play record has a temporal order; and the four seats have partner and opponent relations. Set attention can represent combinatorial relations among cards, causal attention can look back at the plays of specific moments, and seat markers can keep the cooperative relations. These are inductive biases worth verifying.

For example, an opponent passing while the partner is ahead has a different meaning from an opponent passing when facing an enemy about to go out. History helps judge "cannot beat it" versus "chose not to beat it". **A pass is not a hard constraint of having no big cards.** Inference needs to combine behavioral policy, not only card counting.

The old probe mainly measured the 0/1/2-card classification loss for each hidden seat and each card. This objective has three limitations:

1. The current 1849-dimensional input already contains one's own hand, unseen cards, each player's cumulative plays, remaining card counts and recent actions. History must provide extra behavioral information to win, and the simple card-counting advantage has already been absorbed by a strong control.
2. Mean prediction error is not equivalent to action value. Judging accurately whether the opponent can catch a given pair may affect the result more than correcting the probabilities of many unrelated cards. Diagnostics should be added for undetermined cards, key decision positions, and partner/opponent groupings.
3. Marginal probabilities predicted card by card do not automatically form a joint deal that satisfies the player, card-count and card-pool constraints. They suit auxiliary representation, and cannot be sampled card by card independently and then used directly for search.

This explains why the old experiment's negative result should be kept while a **playing policy under different training objectives** is also tested. It does not prove that these hypotheses hold. The new experiment must let the win/loss gradient enter the history encoder, and use playing strength to decide whether to keep it. The old prototype with two layers of width 128 also did not cover all scales, but "bigger will be better" has equally no evidence.

There is no need to start with a billion-parameter natural-language model. We recommend starting from a dedicated history encoder with 2-4 layers and width 128-256, as a configuration to be tested; modern modules such as RoPE and RMSNorm can be added, but these details are not verified main sources of gain. A larger network reduces the self-play data for the same budget, so sample efficiency and actual training time must both be compared.

**4. Proposed candidate system**

```mermaid
flowchart LR
    H[Public play record of this deal] --> T[Small causal Transformer]
    O[Own hand and known position] --> S[State and card-set encoding]
    A[Legal candidates and the hand left after playing] --> C[Action encoding]
    T --> P[Candidate action policy scores]
    S --> P
    C --> P
    T --> X[Auxiliary task: predict later behavior]
    T --> B[Constraint-consistent joint hand distribution]
    S --> B
    P --> R[Optional limited simulation and policy correction]
    B --> R
    R --> D[Actual play]
    F[Full true state at training time] --> V[Privileged-information critic]
    V -.advantage signal.-> P
```

This is a candidate combination to be verified step by step; we do not recommend replacing all components at once.

Keep the current legal-action enumeration and the usable state features, and add a history branch to the policy. First encode the same deal's public history once, then let each private state query it. One can start from the existing strong policy with a very small but nonzero history residual weight; strictly zero-output initialization may temporarily block the encoder's gradient and needs to be checked. The distillation or initialization cost of the new model is counted in the architecture-comparison budget.

The action encoding is worth adding an **afterstate**: what is left in one's own hand after playing the candidate cards. For example, with the same pair played, one way of playing breaks up a key straight, and another keeps a bomb; representing the remaining hand explicitly may help learning. Testing first with an MLP given the same information, and then card-set attention, is the way to tell whether the gain comes from the added information or from attention.

For the auxiliary prediction, start from the next non-forced play on the real trajectory, distinguishing partner and opponents, and predict pass/card type/main rank and so on. When the prediction happens after one's own action, it can be conditioned on that candidate action. **Only the consequences of the action actually executed are observed, and these cannot be forged into supervision labels for all unexecuted actions.** Unexecuted actions need simulation or other legitimate estimates.

NTP may have most of its loss taken up by deterministic seats, format symbols, forced passes and one's own behavior. Scoring these parts separately and adjusting weights tests whether the model really understands others' responses better. PPO provides the policy-improvement direction, and the prediction loss provides representation supervision. The opponents' set of real legal actions also depends on the hidden hands, so a deployed prediction head cannot use that set as a mask that leaks information.

The shared history stream may contain only public information; one's own hand and legitimately known private exchange information enter through the private branch. The next-event labels under teacher forcing cannot enter the context of the current play. After the model is updated, old KV/hidden states need to be recomputed or invalidated, and sequence training must also ensure each decision reads only its own prefix.

**5. The three experiments most worth doing first**

**Experiment A: quantify whether the old M1 action filtering limits the ceiling. Highest priority, relatively low cost.**

First count the proportion of actual pruning, the number of candidates at each stage, the card types pruned, and the use of special cards. Check how many of the actions the current policy prefers on the full canonical set are excluded by M1; this is only a divergence metric, since the logits of untrained actions may be unreliable.

Then verify these divergent positions with a rule-consistent restricted simulation, and train a small control: fixed top-32 versus gradually expanding to 64/128, or "old candidates + current-policy candidates + a little diverse exploration". Each rollout saves the actual sampled set and the behavior probabilities, and the PPO recomputation must use the same set; the support cannot be quietly changed during the update. Full concrete actions versus canonical reduction is a second, independent layer of question, and should also be audited by sampling.

The success condition is that the new candidate mechanism raises the repeated-deal gain under the same training budget and passes full-match evaluation. Merely having actions outside the top-32 appear is not success. Simply lifting the pruning at inference time also cannot replace the training control.

**Experiment B: let in-deal history directly optimize play, and jointly learn later behavior. The main architecture candidate.**

First do pipeline and gradient checks, then arrange three main training arms: an MLP with the same state information; MLP + history Transformer; MLP + history Transformer + a behavior-prediction auxiliary objective. All arms use the same PPO, critic, opponent schedule and action set, and keep the existing auxiliary tasks. If a gain appears, add a cheap control of GRU + the same prediction task, to judge whether the gain really needs attention. Shuffle or mask the history to diagnose actual dependence, without treating the illegal game sequences produced by shuffling as real supervised trajectories.

First diagnose learning efficiency at the same number of environment decisions, then judge whether it is worth adopting at the same hardware and actual training time. Arms that occupy the same GPU in parallel will contend with each other, so resources must be fixed or runs rotated; equal training time does not automatically mean equal resources. At least three independent training seeds; initialization and offline pretraining are counted in the cost.

The first round of screening is done on pre-fixed validation opponents, and after selection, evaluation is only on test deals and opponents not used for tuning. We suggest the final report give 10,000 groups of repeated-deal net level-up gain and at least 1,000 complete matches, and decide by effect size whether more samples are needed. The adoption threshold can be pre-registered as: the 95% interval of the repeated-deal gain at equal budget is above zero, the whole-match win-rate interval is above 50%, and there is no pre-defined major degradation across opponents. Confidence intervals are clustered by whole deal groups / whole matches, with training seeds shown separately; many correlated decisions cannot be treated as independent samples.

If the model only improves CE, or is stronger at equal samples but weaker at equal time, it is kept as a research result and does not directly replace the main model. A failure in a smaller-budget first round can only negate that configuration, and cannot be claimed to negate the whole architecture.

**Experiment C: joint belief + restricted search. The candidate for a second phase with a higher ceiling.**

Allocate the unseen cards step by step, producing hand samples for the three other players that are complete and mutually consistent. Use hard constraints such as the current remaining card counts, the total multiplicities of the two decks and already public holdings; treat passes and style as soft behavioral evidence. Compare "uniform legal deals" with "a learned deal distribution", to identify whether the gain comes from search or from inference.

First, in few-card endgames, compare candidate actions on the same set of possible deals and the same random numbers. The root action is shared across all samples; afterward each simulated player sees only the information legally visible to itself in that sample, and cannot read the true hands of the whole table. Ordinary per-deal omniscient optimal search produces strategy fusion, that is, pretending that the future policy can differ according to cards not yet known, leading to false optimism.

One can first fix the later blueprint policy, estimate the root action's value with many rollouts, and then make a small KL-constrained correction to the original policy. This is an empirical algorithm and does not get the automatic safety guarantee of ReBeL or two-player zero-sum subgame theory. The critic's leaf value must also correspond to the simulated later policy, and the perfect-information optimal value cannot be treated as a truly reachable value.

Run three arms, no search, uniform-belief search and learned-belief search, and draw strength curves over inference budgets such as 20/100/500 milliseconds. These times are budget points to be tested, not implemented speeds. First verify a real win-rate gain within the budget, then extend to key middle-game positions. Distilling the search results is worth testing later, but its total training cost-benefit must be verified separately; the Ataraxos result is a reminder that adding search everywhere at training time can lower data output and not be worth it.

**6. Divergent candidates and trade-offs**

| Direction | Why it might raise strength | Current recommendation |
|---|---|---|
| Afterstate, card-set/card-group representation, candidates cross-attending to history | Presents to the scoring head the cost of breaking up cards, later combinations and action-relevant cues | A cheap control right after A/B; do not attribute adding features and swapping architecture at the same time |
| Model whole-match victory, or predict combinations of finishing orders then connect a match value | The current PPO ends at the deal's return; the local level-up gain is not fully equivalent to the final probability of winning | Do a value diagnosis first, then use a small-weight joint objective or potential shaping with boundary conditions; check A-level and tribute positions |
| Stable policy updates, coordinated scheduling of KL/entropy/learning rate | Imperfect-information self-play may cycle or become deterministic too early | Borrow the mechanisms of Ataraxos, ablating item by item against the existing PPO; do not switch the whole algorithm because of a new paper |
| Exploiters, opponent sampling of suitable difficulty, diverse main policies | Prevents learning only to beat the weaknesses of its own family | B11 already has an implementation and should continue the ongoing work; keep a simple current-policy self-play control, since a larger pool is not necessarily better |
| Unfamiliar-partner training, partner embedding, cross-play | Strength when paired with itself does not guarantee strength with humans | If the product is an assistant/practice partner, this item is promoted to the main goal; if it is a fixed AI team, make it an independent robustness metric |
| Cross-deal style posterior / few-shot adaptation | Might recognize opponents' tendencies to keep bombs, take risks or cooperate | Later. Verify with newly collected trajectories of multi-style strong policies and seat-swap/history-swap controls; learning to adapt cannot be concluded merely from a rise in the scores of later deals |
| Distributional value / multi-head ensemble / adaptive search on key positions | Expresses the probabilities of different outcomes and spends compute on positions where policies disagree most | Research candidate; risk preference should be set by the final winning goal, and a fixed conservative penalty may depress strength |
| Distillation of teacher or search trajectories | Learns rare endgames and cooperation faster | Privileged information is allowed at training time, but the executed policy sees only legal observations; a single omniscient action label may conflict, and uncertainty must be kept |
| Larger Transformer, MoE, Mamba, etc. | May improve capacity or speed | First get scaling curves and evidence of the actual bottleneck; there is currently not enough basis to make any one name the main direction |
| End-to-end general world model that learns the rules / large language model playing directly | May bring generality | Low priority for the current strength goal. We already have an accurate engine, and the new learning focus is hidden information and player behavior; models can still play a role in research, data and explanation |

One question worth studying separately: **under the same inference budget, does training the history representation with the objective of "predicting other players' responses to candidate plays" improve the policy or search more than per-card hidden-hand CE?** DanLM/FableDan already cover history + RL + NTP, and GS2/Ataraxos already cover belief and search, so this question is only a testable candidate difference, and an exhaustive review sufficient to claim paper novelty has not been completed.

**7. What decision basis the first week should produce**

Arranged in dependency order; the specific GPU time depends on run throughput and the existing training occupancy:

1. Fix the strong checkpoints already completed, the rule configuration and the opponent list; build a list of rule/interface differences with DanLM. This external strong baseline takes priority over continuing to report win rates only against M1.
2. Complete Experiment A's pruning coverage and counterexample analysis; give evidence on "whether releasing the candidates is worthwhile".
3. Complete Experiment B's three-arm small-scale training and validation-set screening; first answer whether history is really used by the policy, then decide on multi-seed expansion. GRU is the natural backup plan.
4. Use the existing strong policy to build C's few-card endgame prototype, first verifying that inferred samples are legal, that the simulation has no omniscient-information leakage, and whether adding thinking time improves actions.
5. Make a continue/stop decision on this week's results: if B has a stable strength gain under the actual budget, expand it and connect C; if B does not hold for now, continue the existing PPO main line and prioritize verifying A and C. Do not work around a negative result by continually adding components.

External evaluation should separately keep the whole-match win rate, the single-deal net level-up, full-match matrices against different policies, unfamiliar partners and human tests. Leaderboards, win rates in papers under different rules, a single Elo, and high win rates against old checkpoints cannot substitute for one another. Recording the training cost and per-step inference latency for each improvement is how we know whether it raises actually usable strength or only the score under more compute.
