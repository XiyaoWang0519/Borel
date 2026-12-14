[中文](STATUS.md) | **English**

# How far GuanZero is from first place

**First reach the Botzone top five, then hold first place for a long time, with a lead too large for short-term luck to explain.** It should also win with a new partner and, when playing humans, read their habits. Play is learned only from self-play starting from zero; external models and human games are used for evaluation only.

## Where the ladder, evaluation and training stand

As of December 13, 2026, Toronto time. The number after u is how many updates that line has completed. The score against DanLM is the average net levels won per deal; the 95% interval in brackets is computed over whole deals.

| Model | Botzone | Checkpoints tested against DanLM | Training progress as of 22:31 |
|---|---|---|---|
| Sketch | Was about 1167 points; taken down when Theorem went up | [u36000](reports/greedy-fresh-u33728-2026-12-05.en.md) · +0.200 [0.184, 0.215] | Finished |
| Lemma | Not on the ladder | u33232 · +0.600 [0.565, 0.633] | u33752, running |
| Theorem | [u21700](topics/action-set-and-botzone.en.md) · 22:54 rank 60 | u36456 · +0.661 [0.626, 0.694] | u37955, running |

Sketch's rank is from the project owner's recollection; it once reached the top ten. Only one version can stay on the ladder. Theorem has only just gone up, so a single rank cannot compare the two. DanLM starts every deal from scratch, so it cannot test reading a player across deals. Sketch used 20,000 deals; the other two lines used the same 4,000 deals. [Per-deal data and comparison](reports/ladder-2026-12-13.en.md)

## How we will decide what comes next

1. **Which model goes on the ladder.** Fixed level 2, no tribute; the second deal [reverses the seating and redeals](reports/botzone-pairs-2026-12-14.en.md). Each candidate is paired with Sketch, DanLM and guandan-rl. Different candidates get the same cards, with the other three seats fixed.
2. **Keep training in parallel.** Compare direct head-to-head play at the same number of decisions and the same training time. A short-term gap cannot show the ceiling. The school compute has been renewed. Theorem runs on the [current credit](TRAINING.md#theorem-credit-and-recovery); the next decision is expected around December 17, and no extra spending is authorized.
3. **Humans and reading opponents.** A full match keeps the per-round summary (每局摘要), and tribute and return tribute use fixed rules. The [blind-test table](reports/table-trial-2026-12-14.en.md) has passed the 8-table test on this machine and has no human samples yet.

## Entry points

Both lines continue from the December 12 training version `training/2026-12-12-3b83aea95caf`. When resuming, verify the checkpoint by provenance and avoid the withdrawn `9c77ebebf72c`. [Training and recovery](TRAINING.md) · [Measured speed-up](topics/speed.en.md) · [Research boundary](DESIGN.md) · [Topics and reports](README.md) · [Glossary](GLOSSARY.en.md) · [Earlier status](archive/STATUS_HISTORY.en.md)
