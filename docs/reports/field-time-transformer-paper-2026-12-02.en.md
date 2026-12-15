[中文](field-time-transformer-paper-2026-12-02.md) | **English**

# Paper Notes: Field-Time Transformers and Our Model (2026-12-02)

> **Correction of the comparison scope, 2026-12-13.** "Clearly stronger than ours today" below refers to the December 2 Sketch u8809 and the paper's authors each playing DanZero. The two never played each other. The later [Sketch u36000](greedy-fresh-u33728-2026-12-05.en.md) beat [DanLM](https://github.com/dashidhy/DanLM#updates), once ranked first on Botzone, in this project's standard evaluation. These results use different checkpoints, opponents and protocols, so they cannot rank the final Sketch against the paper's model.

Notes and recommendations from reading the paper, plus a set of evaluations run the same day under the paper's rules (section 2). No training took place; the running job 23525 was not touched. The training recommendation in section 5 is still a plan and has not been carried out.

Paper: Zhiyuan Fan and Gabriele Farina (MIT), *Field-Time Transformers: Universal Model Architecture for Imperfect-Information Games by Structured Attention*, arXiv [2611.35759](https://arxiv.org/abs/2611.35759), v1 submitted 2026-11-26, 25 pages. What was read is the HTML version's main text, §4.1–4.2, appendices A–C and table 4; appendices D and E (evaluation details) were not read word for word, and everything marked "unverified" below comes from a paraphrase of that part.

## Conclusions

1. **The "history" it talks about is not the "history" we have been examining.** The paper's time window is the most recent 64 steps of each component, and Guandan is tested at the first level in single deals, so it studies how to lay out what has happened **within one deal** for the model; what we examined in September–November was mainly whether the model remembers opponents' habits **across deals** ([topic page](../topics/history-use.en.md)). The paper has no evidence on cross-deal memory.
2. **What is really worth borrowing is the "split by rank" structure.** It splits the card face into 15 ranks, one group each (2 through A plus the big and small jokers). At each step the groups look at one another (same moment), and then each group looks along its own timeline (the past 64 steps of the same rank). Our model compresses each event into one 186-dimensional vector and arranges them in a sequence; relations between ranks can only be learned by ordinary fully connected layers. The biggest shared weakness found in our [November 29 replay review](decision-replay-review-2026-11-29.en.md) is "which play type to lead in the second half of a deal", which is exactly a decision that needs a clear view of how many cards of each rank remain and who has played what. Splitting by rank is more likely to help this kind of decision than to help cross-deal memory.
3. **At least three things are mixed behind the 72.7%: structure, training algorithm, and training volume.** It uses the same author's VRPO training method (we read it in October; the offline screening showed no effect, see [VRPO design](vrpo-design-2026-10-04.md)), and its Guandan training is about 2.10×10¹⁰ steps, about 36 times our current line (577 million decisions at u8809; the meaning of "one step" may differ on the two sides, see below). The paper has no "change the structure, hold everything else" comparison on Guandan, so the value of the structure itself can only be judged from the Hanabi comparison.
4. **Measured under the paper's rules (first level, single deals, 2,000 duplicate deals)**: our u8809 against the original DanZero gives **+0.671 levels [+0.617, +0.725]** per deal and a single-deal win rate of **60.6% [59.3%, 61.9%]**; the paper's FTT gets +1.532 levels and 72.7%. Against the same opponent under the same rules the gap is 0.86 levels and 12 percentage points, far larger than the error, so the paper's model is clearly stronger than ours today. A different way of wiring the referee program and DanZero may cause a small bias, but cannot explain a gap this large.
5. **Recommendation**: after the current training finishes, take the "history encoder split by rank" as a candidate for one from-scratch training run, keeping our current whole-play candidate scoring. Details are in section 5.

## 1. What the paper did (the part that can be verified from the text)

- **Split into "fields"**: each game is split into several fixed components (the paper calls them fields). Guandan uses 15 rank fields plus one global field.
  - Each rank field has 24 numbers per step: for each of the four suits, "how many I hold, how many each of the four players has played, how many are in the play being assembled" (two decks, each entry 0–2).
  - The global field has 34 numbers: level, the seat playing and the seats that have finished, the play to beat, how many cards each player has left, tribute cards.
  - The wild card is expressed only through "counting by suit separately", with no dedicated marker; partner and opponents are not distinguished specially, only by seat number.
- **Structure**: each layer has three steps, with several layers stacked (depth on Guandan is unverified; the paraphrase says 6 layers).
  1. Time attention: each field looks only at its own most recent W steps (Guandan W=64, with RoPE position encoding, causal, cacheable).
  2. Field attention: the 16 fields look at one another at the same moment.
  3. Feed-forward layer: each field passes through its own SwiGLU.
  Guandan width is 384. The paper does not give the Guandan parameter count (it is not in the part that was read).
- **Way of playing**: it does not score each legal play; it works in two stages: first choose the play type, then choose cards group by group; each rank field outputs 13 scores and the global field outputs 4, 172 outputs in total. "The play being assembled" is also an input, so assembling one play itself takes several steps (how each step counts toward W is unverified).
- **Training**: self-play from random initialization, VRPO (a PPO-like method with a value network that sees everything), 40,000 iterations × 1,024 environments × 512 steps ≈ 2.10×10¹⁰ steps; Guandan was trained with only one seed. The GPU model and duration were not found. Whether code and weights are public was not found.
- **Hanabi comparison** (the only evidence for "the structure itself", 2 and 3 players): with the same 40,000 iterations, the perfect-game rate is 84.7% / 97.1% for FTT and 73.2% / 83.4% for a compute-matched LSTM (more than 10 times the parameters, 27.70M against 2.56M). The version with time attention removed and only field attention kept scores slightly below the full version in the paraphrased numbers (unverified).
- **Other games**: in Dou Dizhu against Ataraxos's base policy, +0.236±0.015 points per deal, and still +0.194±0.015 with Ataraxos's playout search on (10,000 duplicate deals); in Stratego, 59.6±2.0% score against a search tree of 1 million nodes.

## 2. How the Guandan 72.7% was measured

Original text: measured at the first level in single deals, "against DanZero it wins 1.532±0.023 more levels per deal, single-deal win rate 72.7%, 2,000 duplicate deals".

- The opponent is DanZero (Lu et al., arXiv 2210.17087). Which weights were used and how they were wired in is not written in the part that was read.
- The 72.7% has no error range; ±0.023 is given only for levels, and it does not say whether it is a standard error or a confidence interval. Estimating from 2,000 deals with two deals per pair, the sampling error of the win rate is about ±1–2 percentage points; this is only a calculation.
- Only the first level is played; no tribute, and no level changes besides the wild card.

**Why our earlier numbers cannot be compared with it directly**: our [u8809 evaluation](greedy-fresh-u8809-2026-12-02.en.md) was against DanLM (an opponent stronger than DanZero), 4,000 deals with two deals per seat swap, levels and tribute appearing at random as set: −0.219 levels per deal, win rate 46.05%. The opponents and deal conditions differ, so there is no conversion between the two numbers.

## 2a. Measured under the paper's rules (2026-12-02)

**What was tested**: u8809 (end point of the first stage of the November 30 training line; the evaluation uses a copy with the opponent pool removed, SHA-256 `8ecd46f9…`), taking the highest-scoring play at every step, no search. 2,000 deals, each played twice with swapped seats; both teams at level 2 (first level), no tribute; same seed 2026120201, with the same hands used in all four groups. Local CPU, 12 processes, 2–14 minutes per group.

| Opponent | Referee | Level | Net level difference per deal (95% interval) | Single-deal win rate (95% interval) |
|---|---|---|---:|---:|
| Original DanZero (`DanZero_v3` weights in the DanLM repository) | DanLM engine | First level | **+0.671 [+0.617, +0.725]** | **60.6% [59.3, 61.9]** |
| DanLM v1 | DanLM engine | First level | −0.228 [−0.283, −0.175] | 45.8% [44.5, 47.0] |
| DanZero-V1T (the DanLM author's strengthened reproduction) | Our engine | First level | +0.254 [+0.199, +0.309] | 53.2% (about ±1.5) |
| DanZero-V1T | Our engine | Random level, half the deals with tribute | +0.234 [+0.182, +0.283] | 52.1% (about ±1.5) |
| The paper's FTT against DanZero (paper's own text) | Paper's own | First level | +1.532 ±0.023 | 72.7% |

"Net level difference per deal" is our team's levels gained minus the other side's, averaged over the two deals; "single-deal win rate" is the share where the first player to finish is on our team, the same definition as DanLM. The level-difference intervals come from resampling whole deals 2,000–5,000 times; for the two V1T rows the tool stored only each deal's level difference, so the win-rate interval is a binomial approximation. In neither of the two DanLM-engine groups were deals excluded; our candidates with no corresponding play recorded on the DanLM side numbered 67 and 90 respectively, and caused no exclusions.

**How to read it**:

- Closest to the paper is the first row: the same DanZero, the same first-level single-deal duplicate. We get +0.671 levels and 60.6%, the paper gets +1.532 levels and 72.7%. The gap far exceeds the sampling error.
- First level against DanLM (−0.228) is almost the same as the random level in the [original u8809 evaluation](greedy-fresh-u8809-2026-12-02.en.md) (−0.219); on V1T first level and random level are also the same. So playing only the first level does not make our numbers noticeably better or worse, and the gap is not caused by the rule conditions.
- Consistency check: the DanLM README gives DanLM a single-deal win rate of 65.1% against DanZero (random level, 1,000 deals); we get 60.6% against DanZero and 45.8% against DanLM, which orders the same way. The paper's FTT gets 72.7% against DanZero, higher than DanLM's 65.1%; but the conditions differ on the two sides, so this only says FTT is probably also stronger than DanLM, not directly measured.
- **Training volumes are not equal**: the comparison above is "u8809 now" against "the paper after training". u8809 used 577 million decisions and the paper about 2.10×10¹⁰ steps, about 36 times; the paper's "step" may include intermediate steps of assembling a play, so the multiple in real decisions may be smaller. This line's target of 36,000 updates is about 2.36 billion decisions, which is still only about one ninth of the paper's when finished. So these numbers say "how large the gap is now", not "how much the structure differs at equal training volume"; only an equal-volume comparison like the one in section 5 can answer the latter.
- Still different: the paper uses its own Guandan implementation as the referee, and how DanZero is wired (whether the weights are the same, whether tribute uses a heuristic) is not stated; whether the paper used playout search while playing is not stated (the Dou Dizhu set is marked separately for playout, the Guandan one is not). These may cause a small bias, not enough to explain 0.86 levels.

**Changes**: `eval/v1t/arena.py` and `eval/danlm/arena.py` gained `--level` in duplicate mode, which fixes every deal at one level (0 is level 2); the hands and first player are the same as without it; behavior without it is unchanged. 33 tests in `tests/test_v1t.py` and the DanLM match tests pass.

Reproduction:

```sh
export DANLM_ROOT=$PWD/.work/external/DanLM PYTHONPATH=python:oracle:.
PY=.work/external/danlm-venv/bin/python
$PY -m eval.danlm.arena duplicate --checkpoint <u8809.slim.pt> \
  --danlm ckpts/DanZero_v3/v3_default_param_cycle000007000_int8.onnx \
  --deals 2000 --seed 2026120201 --workers 12 --tribute-fraction 0 --level 0 --output out.json
```

(In zsh do not use `path` as a loop variable: it is tied to PATH, and it makes the source-version lookup before the result is written to disk unable to find git. The first two passes this time were lost that way.)

Data: [original DanZero](data/ftt-first-level-2026-12-02/u8809-danzero-level2.json.gz) · [DanLM](data/ftt-first-level-2026-12-02/u8809-danlm-level2.json.gz) · [V1T first level](data/ftt-first-level-2026-12-02/u8809-v1t-level2.json.gz) · [V1T random level](data/ftt-first-level-2026-12-02/u8809-v1t-randomlevel.json.gz) (local absolute paths removed; the raw files are in `.work/v1t-level2-2026-12-02/` on this machine).

## 3. Differences from our model

| | The paper's FTT | Ours ([DESIGN 7.6](../DESIGN.md)) |
|---|---|---|
| How history enters the model | One "position snapshot" per step, split into 16 parts: 15 ranks + global | One 186-dimensional vector per public event, arranged in a sequence |
| Cumulative counts of what each player has played | Direct input (every rank, every player, every suit) | The card counter keeps: how many of each card are still unseen, how many cards each player has left. Masked are "which cards each player has played" and "each player's previous play", 894 values in total, which must be read out of history to tell who played them (`card_counter_tribute`) |
| How far it looks | Each field's most recent 64 steps, sliding window | All public events of the whole match (across deals) |
| Relations between ranks | Every layer has one "ranks look at one another" step | No dedicated structure; relies on fully connected layers |
| Playing | Play type first, then choose cards group by group, 172 outputs | List all legal plays and score each (including the hand left after playing, compared with the other candidates) |
| Training algorithm | VRPO | PPO + GAE, with auxiliary tasks |
| Training volume | 2.10×10¹⁰ steps, one seed | 577 million decisions at u8809, target 36,000 updates |

Two points deserve attention:

- Both sides know how many of each card remain unseen; the difference is in "who played it": at every step the paper directly gives how many cards each player has played at each rank and each suit, and time attention only looks at how these numbers changed; we give only the unseen totals and mask the per-player part, leaving the model to find it in the history. Our [recovery test](history-answer-learnability-2026-11-14.en.md) shows the information can be read out of history, but the reading is the hard part; the paper's approach effectively sidesteps this difficulty.
- The paper's way of playing conflicts with our [full action set](play-support-review-2026-11-29.en.md) and [merge principle](../DESIGN.md): choosing cards group by group splits different groupings of the same ranks and cards into several steps, which would need rechecking against the rule "merge only when cards and ranks are identical". The smallest change is to keep our whole-play scoring and only pass the representations of the rank fields involved in each candidate play to the scorer, in summarized form.

## 4. Relation to the "history use" question

- Our September–November conclusion: cross-deal information exists but is of little value, and the old main line barely uses it; whether the new recipe uses it across deals has not been measured ([topic page](../topics/history-use.en.md)). The paper does not answer this question.
- What the paper supports is something else: **within one deal**, laying the history out by the structure of the cards learns faster than compressing it into one state (LSTM). Our model is already a Transformer and can see all of the history, so its LSTM comparison cannot be carried over directly; the question meaningful to us is whether "split by rank" is better than "one vector per event". Nobody has measured this on Guandan.
- If we want to keep cross-deal ability, we can keep our current whole-match event sequence as a second pathway beside an FTT-style single-deal encoder; but the cross-deal value has been measured as very small, so the first trial should not bring it along.

## 5. Recommendation after the current training ends (a plan; not approved, not carried out)

1. ~~Measure first, no training~~: done on December 2, see section 2a.
2. **Train an FTT-style encoder from scratch once**, changing as little else as possible: the same PPO, opponent pool, auxiliary tasks and whole-play candidate scoring; replace the public-history encoder with "15 rank fields + a global field, alternating time attention and field attention", window 64 steps, with cumulative counts as the input at each step (equivalent to removing the mask of `card_counter_tribute`). Compare it against the current line on the same cards against DanLM at equal decision counts.
   - Following the checklist in [train/README.md](../../train/README.md), the new structure must reach every parallel implementation (reference model, snapshot merge, paged cache) or raise an explicit error in them; the new option defaults to off and old checkpoints load as usual.
   - Cost: attention over 16 fields × 64 steps per step is heavier than one vector per event now, so the speed must be measured on the cluster first.
3. **Not recommended**: first changing to group-by-group card selection, or adding VRPO at the same time: we screened VRPO offline and it had no effect, and changing two things at once would make it impossible to tell which one did the work.

## Unverified

The Guandan depth and parameter count, the source of DanZero's weights, what kind of error ±0.023 is, the GPU and duration, whether the code is public, and the exact scores of the Hanabi group with time attention removed. These come from a paraphrase of appendices D and E or were not found, and must be checked against the PDF before quoting.
