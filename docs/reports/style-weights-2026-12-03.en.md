[中文](style-weights-2026-12-03.md) | **English**

# Which weights make a model more willing to answer with a bomb? A same-hand experiment on DanLM and GuanZero u17856

December 3, 2026, Toronto. Weights were changed only temporarily in local memory. For GuanZero we used u17856, the latest periodic archive at the time of the pull (1.170 billion decisions), and also checked u16740, which had been reviewed earlier. DanLM uses the v1 weights of the standard evaluation.

## Given the same hand, how does play change

On 200 fresh deals with seats swapped, 400 rounds were played, leaving 27,280 positions where both models had a choice. Each time, both models were put in the acting player's seat and saw the same hand and table. The table below counts only the 19,358 cases where **a player is following and both models can legally beat the play with a bomb**. Bombs include straight flushes and the four jokers (king bomb). The percentages are the share of times the model's top choice was actually to play a bomb.

| Model | Tuned toward fewer bombs | Original | Same set of weights tuned the other way, more bombs |
|---|---:|---:|---:|
| GuanZero u17856 | 10.63% | 11.42% | 12.36% |
| DanLM v1 | 14.69% | 19.20% | 31.68% |

Each model changes 16 numbers in its own last scoring layer; the indices on the two sides have their own meanings. The difference from the original is computed with a 95% interval from resampling deals. GuanZero is lower by 0.79 percentage points [0.65, 0.93] and higher by 0.94 percentage points [0.79, 1.10]. DanLM is lower by 4.51 percentage points [3.53, 5.50] and higher by 12.48 percentage points [11.62, 13.36]. The set of numbers found on the earlier GuanZero u16740, applied unchanged to u17856, still makes it bomb 0.58 percentage points more often [0.46, 0.71].

**One concrete hand.** Test deal number 2, seat A, hand 4, playing 2. The player before plays a straight of 10, J, Q, K, A. It is seat 3's turn, holding four 3s and also four Qs. With the original GuanZero holding this hand, it chooses the four-3s bomb; tune those 16 numbers toward fewer bombs and it passes; tune them the other way and it again chooses the four 3s. This is the first hand found, by deal number, of the kind "the previous or next player plays a straight, and the two edits give one a bomb and one a pass". Which of the two choices wins more was not replayed separately for this hand.

## Can a single weight be named

Yes. The two below are each the top-ranked single weight in the discovery deals, and were then zeroed out on their own, with the effect computed on the fresh deals above. Indices start from 0.

| Model | Position and original value | After zeroing it alone |
|---|---|---|
| DanLM | `q_head.6.weight[0,253]`, −0.030779 | When a bomb is available, drops from 19.20% to 16.47%, 2.72 percentage points fewer [2.49, 2.98]. Leading a single is also 3.36 percentage points more frequent [2.85, 3.87]. |
| GuanZero | `fusion.1.weight[0,652]`, −0.325738 | When a bomb is available, goes from 11.42% to 11.57%, 0.15 percentage points more [0.10, 0.22]. The change in leading a single is −0.04 percentage points [−0.14, +0.06]. |

"Bombing less" and "saving bombs for later" are also different things. Split by how many cards the player has left, GuanZero's more-bombs version rises from 7.51% to 8.32% when at least 20 cards are still in hand, and from 28.91% to 30.51% when 8 or fewer remain (8 included). It is more willing to bomb in both stages. DanLM's fewer-bombs version changes only −0.34 percentage points [−1.81, +1.08] when the hand is large, but −9.78 percentage points [−13.05, −6.51] when the hand is small. The same set of weights can affect different positions differently.

## How much playing strength is this change worth

A further 256 fresh deals were played, each with seats swapped. Each time only one side's weights are changed, and the modified version plays the other side's original. In the table a positive number means the side with changed weights gains. The win rate counts single-round wins and losses, and the level count keeps the distinction between winning by one, two or three levels. The brackets give paired 95% intervals.

| Which model is changed | Valid deals per group | Original win rate → changed win rate | Win-rate difference (percentage points) | Change in net levels per round |
|---|---:|---:|---:|---:|
| GuanZero fewer bombs | 256 | 48.2% → 46.3% | -2.0 [-4.7, +0.6] | -0.055 [-0.172, +0.053] |
| GuanZero more bombs | 256 | 48.2% → 50.2% | +2.0 [-0.6, +4.5] | +0.006 [-0.107, +0.127] |
| DanLM fewer bombs | 256 | 51.8% → 22.5% | -29.3 [-34.0, -24.8] | -1.584 [-1.785, -1.385] |
| DanLM more bombs | 256 | 51.8% → 45.9% | -5.9 [-10.4, -1.6] | -0.379 [-0.559, -0.207] |

DanLM's win rate drops with both edits, especially the fewer-bombs version. Applying the same method to GuanZero makes the habit mild, and 256 deals cannot yet tell whether playing strength changed. If I had to pick a sparring partner for the opponent-reading experiment, I would pick the GuanZero more-bombs version first. The strength here answers only how well they play against the other side's original. The results of zeroing out the whole group are in the per-deal data.

## How the 16 numbers were found

1. First, another 100 deals were played with seats swapped. Each time the two sides most wanted to play different move types, and we look at how many points each of the 1,024 weights in their last layer pulls apart "the move I want to play" and "the type of move the other side wants to play". Within the other side's move type, the legal play that this model scores highest is taken. u17856 has 2,889 such disagreements with DanLM, and u16740 has 2,967. The move types both sides wanted can be found among the other side's legal candidates.
2. The 1,024 contributions of each disagreement are scaled to the same length, and we find the direction in which they most often change together across positions (the first principal component). The 16 entries with the largest components are taken, and by sign the original weights are doubled or zeroed; tuning the other way swaps them. This step did not tell the program which move type counts as a bomb or that it should bomb more; it uses move types to find the deals where the two sides disagree. Only after seeing the performance on fresh deals was the direction named "more bombs, fewer bombs".
3. Another 16 entries with the highest average contribution were taken, with the whole group zeroed or doubled, and zeroed one by one on u17856's positions. As a control, 32 groups of weights with similar influence magnitude were also chosen in the same number. After zeroing these 16 entries, the share of fresh-deal positions where the two sides choose the same move type falls: GuanZero by 0.11 percentage points [0.01, 0.21], DanLM by 10.03 percentage points [9.32, 10.70]. Removing the weights that best explain the original disagreement did not turn one model into the other.
4. Then the same 16 positions, the same edit magnitude and the same number of doubled and zeroed entries were held fixed, and only which positions get doubled was shuffled. Each model was tried with 32 arrangements. Tested by "how much the bomb-playing share changes when a bomb is available", none of the 32 random arrangements for either model exceeded the direction found from the data (only the edit with a positive direction is compared, taking the absolute value of the change size). This control covers only these 16 positions.
5. The same-hand comparison changes the scores only in positions the original actually reached, and the original's top choice was checked move by move. The strength test really changes the in-memory parameters, with each version playing the whole deal independently. The three batches of deal seeds used for behavior, strength and weight selection are independent of each other; the two rounds with swapped seats are always resampled together. The intervals are each item's own 95% interval.

## What this means for the idea that "personality is inside"

In GuanZero's play weights one can indeed find a direction that repeatably changes the habit of answering with a bomb. DanLM's direction of the same kind is more conspicuous, and some individual weights also change its willingness to lead a single at the same time. The upstream network has already computed in the whole hand and the current position, and what is found here is part of how it makes the final trade-off. The experiment checked only the last layer of each side, and the remaining layers may hold other differences in play style.

If the same fixed vector is added to the last-layer input of all candidates, every move gets the same extra score and the ranking stays the same. This time the edit changes the scoring weights, and the size of the effect on each move varies with the position. Whether an arbitrary random direction can produce a recognizable strong style, or whether knowing the opponent likes to bomb can win more, remain separate questions. The latter can be addressed by playing the same deal against the more-bombs and fewer-bombs versions, and finding the deals where the best lead changes.

## Materials for review

- [Weight indices, edit directions, statistical intervals, one-by-one zeroing, version hashes and example hands](data/style-weights-2026-12-03/weights-and-results.json). The full SHA-256 of the u17856 archive is `7305be13e20249601aaf00e6500d2bae000d386200cc88a536c0ca60b1c4ff27`; the full and slim versions have the same model identity. GuanZero code version `0dde43daf21c`, DanLM version `16ace5ada4db`.
- [All last-layer weights of u17856 and their disagreement contributions](data/style-weights-2026-12-03/u17856-readout.npz) · [the corresponding data for u16740](data/style-weights-2026-12-03/u16740-readout.npz). Within each file, GuanZero and DanLM are laid out in that order, indices 0 to 1023.
- [Choices before and after the edit at every position of u17856](data/style-weights-2026-12-03/u17856-heldout.npz) · [the corresponding data for u16740](data/style-weights-2026-12-03/u16740-heldout.npz) · [move-by-move results with the direction of the same 16 weights shuffled](data/style-weights-2026-12-03/u17856-sign-controls.npz) · [per-deal results of the strength test](data/style-weights-2026-12-03/u17856-strength.jsonl.gz) · [the experiment program and the card-tracking program](data/style-weights-2026-12-03/experiment-source.tar.gz).
- The seeds for discovery, the same-hand test and the strength test are `2026120319`, `2026120320` and `2026120321` respectively. The evaluation uses the standard DanLM dual engine, greedy move selection, and 50% tribute sampling. Cards are redealt for every deal, and cross-deal memory is reset with it. Both sides decide only from information visible to the player to move. The local raw records and the move-by-move breakdown are kept in `.work/style-weights-2026-12-03/`.
