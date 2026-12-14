[中文](opponent-styles-plan-2026-12-03.md) | **English**

# Plan: give opponents distinct play styles and teach the model to read them from earlier deals (2026-12-03)

Status: **plan, not executed.** This is not launch permission: training starts only after the current run ([launch record](greedy-fresh-run-2026-11-30.en.md)) finishes and the owner confirms. All times are Toronto time. For terms you do not understand, see the [glossary](../GLOSSARY.en.md).

## What to solve

Human players have habits: some like to bomb early, some like to play straights. After three or four deals you can size them up, and once you have, you can play against them on the one or two key plays (especially leads). The owner wants the model to learn this too.

Today's measurements (data and scripts are listed at the end):

- **The latest checkpoint u16740 (1.097 billion decisions) barely relies on the plays of earlier deals.** It played 60 full matches against itself; from them 3,399 positions were taken, and the earlier deals were swapped for those of another match: play probabilities changed by 1.65% on average [1.54, 1.75], and the top choice changed 1.8% [1.4, 2.2]; deal 2 and deal 9 onward are about the same. Looking only at the truly close positions (top-choice probability < 50%, 17% of them), the top choice changes 7.5%. So it does look at earlier deals, but it cannot be seen "recognizing people".
- **The most likely cause is the training environment.** The sparring partners are all itself and its old versions, with no stable personal habits, so remembering an opponent wins nothing; the history-swap check also used plays by the same model, so a small reaction is only reasonable. Whether there is a structural flaw has not been ruled out; this result only supports "try changing the sparring partners first". Of the 16 archived versions in the opponent pool, 14 are novices from within u1600 (read from the u16740 checkpoint), whom one sees through in the first deal and so there is no need to remember across deals.
- **Opponents really do have stable differences.** Over the same 2,000 deals, DanLM and u16740 are close in strength, but there are several stable differences: playing the big joker when holding 20 or more cards, 21% versus 33%; not following when the opponent plays a straight, 51% versus 62% ("shoot the first straight"); feeding a single card when the partner has one card left, 50% versus 64%. Comparing on the same hand is more accurate: facing our straight, DanLM beats it with a bomb 18.1% of the time, while u16740 holding the same cards does so 13.7%, a difference of +4.4 percentage points [2.7, 6.0] ([straight-lead replay](u16740-straight-leads-2026-12-03.en.md)).
- **How to play sometimes depends on who the opponent is.** The same replay picked 160 positions in the second half of the deal about "lead a straight or lead something else" and replayed them: changing one lead changed the winner in 18 positions; changing only the next seat's first response from DanLM to u16740 flipped which lead was better in 3 positions (deal 602 is the clearest). These positions were picked, and averaged out the difference between the two kinds of opponent is −0.094 levels [−0.218, +0.019], an interval that crosses zero. So the value of "playing against the opponent" is concentrated in a few key plays, and averaged over each deal it will be small.

## Principles set by the owner

1. **No human labeling of habits.** What humans can name is only a few coarse labels; habits should be distilled inside the model by itself.
2. **No human games.** Neither training nor testing depends on human data.
3. **Compute is not the main constraint of this research** (about $200 available); money must still be confirmed before it is spent.
4. **Lay the foundation first.** Let the current run reach 36,000 updates to get a strong base model, then start this.

## Plan

### Phase one: train two "personality branches" first, then test whether reading them is worth anything

Fork branches from the base model (expected to be u36000), each changing only **how each deal is scored**, with not one play rule written, letting the personality grow by itself. The first round trains only two with opposite directions:

| Branch | Scoring change (originally our team gets +1/+2/+3 or −1/−2/−3 per deal) | What it should grow into |
|---|---|---|
| Go for double-up | A win of +3 is recorded as +4.5, the rest unchanged | Daring, grabs the double-up (both our finishers 1st and 2nd) |
| Avoid double-down | A loss of −3 is recorded as −4.5, the rest unchanged | Steady, afraid of being double-downed |

- Each branch continues training for about 4,000 updates (260 million decisions). On two L40S, at the current roughly 9.6 seconds per update, that is about 11 hours each.
- Branches that can be added later: steady (scores squashed: ±3 → ±2.2, ±2 → ±1.7) and risky (scores stretched: ±3 → ±4, ±2 → ±2.2, ±1 → ±0.6). There are also "fight for 1st finisher" and "protect the partner": these need the score credited to a single seat, while current training records trajectories as "one score per team per deal" (`train/history_rollout.py`), so the bookkeeping must be changed first; not done in the first round.
- After each branch is trained, first test two things:
  - **Strong enough**: on the standard 4,000 deals against DanLM, no more than 0.15 levels below the base model.
  - **Different enough**: on the same hand and the same position, compare the branch's top choice with the base model's (method as in the same-position comparison in the [straight-lead replay](u16740-straight-leads-2026-12-03.en.md)), focusing on close positions (top-choice probability < 50%).

**Value test (before training the learner).** After both branches qualify, first answer "once you have sized it up, can you win more?", without training anything, using only frozen models replaying on a new batch of deals:

1. **Find key positions.** Have the base model and the two branches play full matches; at positions from deal 3 onward, replay several of our candidate plays to the end of the deal against "the next seat is go-for-double-up" and against "the next seat is avoid-double-down" (all four hands fixed). Find positions like deal 602 where "against A play this, against B play that", and record how many times per deal they come up and how many more levels choosing right wins.
2. **See whether earlier deals reveal who it is.** At these positions ask: looking only at the cards this seat has publicly played in earlier deals, can one tell whether it is A or B? Use the two branches' own play probabilities to score the public plays that have happened, and compute the confidence of "A or B". This is the upper bound of what reading history can do, in the spirit of the [November 15 identification diagnostic](history-identification-2026-11-15.en.md).
3. **Combine into an attainable value.** A "reader who knows the answer": uses earlier deals to judge who the opponent is and picks the matching play at key positions; compare it with "no reading, play as the base model does", replaying in pairs, and give how much more it wins per deal and the interval.

Only if this attainable value is stably positive on new deals (even if used only once every dozen deals) do we proceed to phase two. If it is zero: first enlarge the scoring change (for example +3 recorded as +6), or change the branch directions, and test again; if it is still zero, that means this cultivated personality is not worth reading, and this path stops for now. The weak habit "likes to lead singles" added artificially on [October 18](habit-crossround-value-2026-10-18.en.md) had a cross-deal memory value of zero, and this step exists so as not to repeat that.

**Exam opponents.** The first round has only two branches, both going into the sparring pool. The exam uses ones not seen in training: mixtures of the two branches at new ratios, flavors with new random seeds, and branches trained later (steady, risky).

### Phase two: a sparring pool with personalities

During training, each sparring seat draws an identity at the start of each match, **fixed for the whole match**:

- Half of the sparring seats stay as before, using its own recent and archived old versions, to keep basic strength.
- The other half are personality sparring partners, drawn from three kinds:
  1. A single branch.
  2. **A mixture of two branches**: each match randomly fixes a ratio and mixes the two branches' play probabilities by that ratio (interpolating on log probabilities). This makes the personality continuous, so the model cannot memorize ids. Directly averaging weights (a "model soup") may work; on [October 20](eval-baseline-avg4-2026-10-20.md) averaging adjacent checkpoints of the same lineage was in fact +0.096 levels stronger. But whether branches with different scoring are still in "the same basin" has not been tested, so use probability mixing first, and consider weight averaging only after its strength has been tested locally.
  3. On top of a branch or a mixture, add a **random flavor**: a set of random numbers that add or subtract points for each candidate according to "play type and cards used × how many cards remain in hand, how many remain in the opponent's", fixed for the whole match. It is not named after any human style, and serves to supplement habits the branches do not cover. Its magnitude is capped, and with the flavor added it must not be more than 0.15 levels weaker than the original branch. The code extends the bias mechanism of `train/history_habit.py`.
- **Archive threshold**: the opponent pool's "keep checkpoints by difference in play style" no longer keeps versions within u2000, so that novices do not fill the slots. Both groups use this rule, so the comparison is unaffected.

### Learner

- Resume training from the base model, in two groups with the same number of updates (provisionally 10,000 each, 660 million decisions):
  - **Personality group**: uses the sparring pool above.
  - **Control group**: sparring pool as before (with only the archive threshold added).
- Why resume instead of training from scratch: the sparring branches have to fork from the base model anyway; a learner trained from scratch spends its first billion decisions on basic skills, when reading people is not yet usable. The owner has always leaned toward training from scratch; if he insists, it can be changed to training the personality group from scratch and using the current run as the control, at a cost of about one whole round of training.
- **Reading history adds no human labels**, relying only on existing objectives: win/loss score, "guess how the opponent responds to this play of mine" (response), "guess who leads the next trick" (lead), outcome, guessing hands (belief), and "guess the next play" (next) on the public encoder. Note: next hangs on the public encoder and does not go through the three-layer private decoder; what brings earlier deals into the decision is PPO and the several heads hanging on the decoder (`train/history_model.py`).
- **Fallback**: if the test shows the opponent can be recognized inside the public encoder (a probe can read which branch it is from the encoding) but the play does not change accordingly, add a "guess what this opponent plays next" head on the decoder output. This answer needs no labels: the cards the opponent actually plays are the answer.

## How to judge success

All use opponents unseen in training: branch mixtures at new ratios, flavors with new random seeds, and branches trained later. No human data.

1. **Main metric: how much more reading earlier deals wins.** The same checkpoint plays full matches, comparing "see the whole match" with "see only this deal" (at evaluation the earlier deals are deleted), counting the per-deal score difference from deal 3 onward, with an interval by resampling matches. The personality group should be clearly positive against exam opponents, and the control group should be near 0. The two views are paired with the same deals and the same random seeds: both sides play by fixed rules, and before the first time the two sides play different cards the deal is exactly the same, so the difference comes only from those deals where plays truly differed. Because the value is concentrated in a few key plays (see above), the number of matches must be computed in advance from the interval width, and conclusions cannot be drawn from running only a few hundred matches.
2. **Key-position exam.** Following the replay method of the [straight-lead replay](u16740-straight-leads-2026-12-03.en.md), find in the full matches of the exam opponents the positions where "the best play depends on who the opponent is": at the same position, replay each candidate against each different exam opponent and see which play is best. Then see whether, after the model has seen this opponent's earlier deals, it picks the best play against that opponent; the see-only-this-deal view serves as the control. This answers "did it recognize the person" more directly than the average score.
3. **Upgraded history-swap check.** Swap the earlier deals for "another match of the same opponent" and for "the earlier deals of a different-personality opponent", and compare the change in play. If it has learned to recognize people, the former is small and the latter is large. Today's u16740 shows no difference between the two (Gemini checked with 60 positions: swapping in u16740 itself gives 1.69%, swapping in u2232 gives 1.62%).
4. **Strength must not drop.** On the standard 4,000-deal evaluation against DanLM, the personality group is not lower than the control group. The goal is to surpass DanLM, not to learn to bully odd opponents.
5. **Auxiliary observations.** Whether a probe can read which branch the opponent is from the decoder output; how much attention falls on earlier deals.

Items 1 and 2 are the evidence for "stronger and recognizes people"; items 3 and 5 only explain the mechanism. If the main metric is positive but item 4 drops, what was learned is bullying weak opponents, and this result is not adopted.

## Code to change (new switches default to off, old checkpoints load as usual)

- Training: the per-deal scoring transform (two kinds in the first round). Per-seat scoring (fight for 1st finisher, protect the partner) requires changing how trajectories are recorded, to be done later.
- Value test: a tool to replay candidates against a specified opponent within full matches (changed from `.work/habit-reading-2026-12-03/replay.py` into a full-match one that can specify the opponent); an identifier that computes "is it A or B" from the branches' play probabilities.
- Sparring pool: load a fixed set of branch checkpoints; each seat draws an identity per match, fixed for the whole match; probability mixing; random flavor; a minimum update number for the archive.
- Evaluation: full matches against a specified opponent with the see-only-this-deal view (`habit_view=round` already has a similar implementation); the upgraded history-swap check (today's `swap_selfplay.py` plus "choose the replacement source by opponent").
- The learner's model inputs and network structure are not changed, so the multiple parallel implementations of the forward pass are not involved ([rule 7](../../AGENTS.md)). Only the play probabilities of the sparring seats are changed.

## Needs the owner's confirmation

1. **A change to the research boundary.** The current rule is "training sparring partners use only current and past Transformer versions". The personality branches are Transformers forked from our own model with only the scoring changed; the random flavor adds preferences onto their play probabilities. Entering main-line training requires the owner's explicit agreement and must be written into [DESIGN.md](../DESIGN.md).
2. **Compute.** Rough estimate: phase one's two branches about 22 hours, with the value test run on the Mac; phase two's two groups about 30 hours each (personality sparring partners need several more sets of weights computed, expected to be 20-30% slower, to be measured), about 80 "two-L40S hours" in total, not counting queueing. Whether to use the free cluster or spend money will be confirmed again before spending.

## Not doing

- Human-labeled style tags and human games (the owner's decision).
- Branches whose "reward differs from the others'": they easily swap cards arbitrarily on unimportant plays just to create a difference, or simply get weaker.
- A branch built specifically to counter the base model: its style is "do the opposite of you", not a stable personal habit.
- Models trained under the old rules before November 29 (old main line, widened version, u7316) do not enter the sparring pool: under today's rules they would need a conversion layer to play.

## Today's data

- History-swap check: `.work/history-swap-u16740-2026-12-03/` (`swap_selfplay.py`, per-position results in `swap-u16740.json`).
- Record and analysis of u16740 against DanLM over 2,000 deals: `.work/habit-reading-2026-12-03/` (`u16740.jsonl`; `habits.py` play-by-play comparison; `check_gemini.py` checks the four habits; `bombbreak.py` bomb-breaking frequency of each model; `replay-break.json` replay of 252 bomb-breaks: changed to not breaking, +0.024 levels on average [−0.27, +0.30], so breaking bombs does not look wrong overall).
