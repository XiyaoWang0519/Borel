[中文](table-trial-2026-12-14.md) | **English**

# Human Blind-Test Table and In-Browser Inference

**Try a small blind test first on a separate CPU machine.** This machine can run 8 tables at once and finish whole matches even at the busiest. Sketch can compute plays directly in a desktop browser, which suits offline practice. The blind test still keeps a server referee and server-side inference; otherwise the browser could see the other seats' hands and the opponent version, and players could tamper with results.

December 14, Toronto. The first test ran only on this machine's loopback address, with no server rented. The same day it was retested on an evaluation machine already rented, see below. Neither test was exposed to the public internet. **The human sample is 0**, so we cannot yet answer which model plays better against humans.

## What one match can test

After [starting the table](../../play/README.md#blind-evaluation-on-localhost), the player sits in the south seat with a fixed partner, Sketch u36000. The two opposing seats are, with equal probability each match, Lemma u33232 or Theorem u36456, played from 2 up to A, with the same tribute and return-tribute rules. The client cannot see the model name, hints, predictions, seed, or other seats' forced-pass flags. Thinking time and play style may still let someone familiar with the models guess the version.

Saving is off by default. Ticking the box applies to this match only. The server links voluntarily saved deals by a digest of a random browser ID. The evaluation first looks at how many started, finished the first deal, and finished the whole match on each side, then at the win rate with each browser weighted equally. People who played both sides can be compared with themselves. Switching browsers, shared devices, cherry-picked deals, and quitting halfway all affect the conclusions. Human records are used only for evaluation and review.

Click the question mark in the play record to mark a hand; click a second time to unmark. `python -m play.trial record-directory --marks` restores, by seat, the hand at that time, each side's remaining card counts, the current trick, and the chosen action. In 4 browser walkthroughs, each left one mark, and refresh, undo, re-mark, next deal, and file-based review all succeeded. Unticked matches create no record, and a failed restart keeps the original table. Real browsers covered Chinese and English, light and dark color schemes, and 12 window sizes, the smallest being 320×568 in portrait and 568×320 in landscape. No phone hardware was tested.

## Compute needed for 8 tables

This machine has 14 logical cores, and other local evaluations were also running during the stress test. Each model move uses 1 CPU thread, each table plays in turn, and different tables compute at most 4 moves at once. Each row of the table below runs 8 tables. A request runs from the player's play to receiving the next position that needs a human decision or the settlement, including all AI plays in between, and excludes public-internet latency and animation. The "95%" in the table is the percentile of elapsed time over these operations.

| Case | Concurrent compute limit | Operations | Median | Within 95% | Slowest | CPU seconds | Peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| Play as soon as cards are dealt, 8 matches, 57 deals | 2 | 862 | 431 ms | 1,404 ms | 3,506 ms | 151.84 | 1,268 MiB |
| Same 8 matches | 4 | 862 | 334 ms | 898 ms | 2,751 ms | 167.18 | 1,455 MiB |
| 2-second pause per hand, 16 deals | 2 | 266 | 95 ms | 475 ms | 1,644 ms | 26.60 | 939 MiB |
| Same 16 deals | 4 | 266 | 82 ms | 268 ms | 717 ms | 27.55 | 971 MiB |

The plays and settlements of each of the 8 full matches are identical. Raising the limit to 4 concurrent moves cut the whole batch from 88.21 seconds to 61.60 seconds, with total CPU time about 10% higher. Extrapolating from this batch, 1,000 matches take about 5.8 core-hours, and response bodies total about 177 MB. The core-hours include the simulated clients in the same process, saving, and replay verification. Idle time, boot time, static web files, and request and network overhead are not counted. A dedicated machine is billed by uptime, so core-hours cannot be converted directly into rent.

Separately, 1, 2, 4, and 8 tables each ran three rounds of first deals; the 95% response times under the final settings were 150, 214, 407, and 921 milliseconds. Repeating 24 deals across different settings, 216 deals in all, gave identical record digests for the same deal. On the first attempt with 8 tables connecting at once, only 6 succeeded; after raising the connection queue capacity, repeats passed. When the number of tables hits the limit, newcomers get a table-full message. A table expires after 30 minutes without action, and a restart loses the state. Before a public-internet trial we still need a separate host, encrypted connections, request rate limiting, a data retention agreement, and a cost cap.

## December 14 cloud retest

**For the first opening, limit it to 4 tables.** While the evaluation machine was fairly idle, 4 tables of simulated players pausing 2 seconds per move never waited a full second. At 8 tables, with the machine busier, 14 moves waited more than 2 seconds. See how long real players wait on the target host before adding tables.

The table process was pinned to 4 logical cores, 1 thread per inference, with at most 4 tables computing plays at once. The same Xeon Platinum 8352V virtual machine was also running other evaluations, so the cores were not dedicated. The seeds, models, actions and timing scope were the same as in the local trial. All 38 simulated game records from 6 batches were compared one by one; plays and settlements are identical to the local run.

| Load from other jobs | Tables | Player pace | Actions | Median | 95% within | Over 2 s | Slowest |
|---|---:|---|---:|---:|---:|---:|---:|
| Lower | 2 | 2 s pause per move | 71 | 189 ms | 623 ms | 0 | 870 ms |
| Lower | 4 | Same | 138 | 234 ms | 697 ms | 0 | 924 ms |
| Lower | 8 | Same | 266 | 233 ms | 803 ms | 0 | 1,718 ms |
| Higher | 8 | Same | 266 | 464 ms | 2,022 ms | 14 | 4,448 ms |
| Lower | 8 | Play immediately | 862 | 801 ms | 2,065 ms | 49 | 5,206 ms |
| Higher | 8 | Play immediately | 862 | 1,764 ms | 4,526 ms | 358 | 12,269 ms |

Two complete 8-match runs of 57 deals each used 318 and 340 CPU seconds, with peak resident memory of 1,233 MiB. Each condition ran only one batch, reusing the same deals. The percentiles describe this observation and do not guarantee public-internet latency. 4 tables were tested only under lower load; it was not verified that they hold this level when the machine is busy. The [per-request records and recheck summary](data/table-cloud-2026-12-14.json.gz) include checksums of the service code, models, engine and run scripts.

## If it is open for only one evening

**A 4-hour trial costs about 0.29 USD in host fees.** Estimated on December 14 from [DigitalOcean Basic public pricing](https://www.digitalocean.com/pricing/droplets). The plan with 4 shared virtual cores and 8 GiB of memory costs 0.07143 USD per hour, about 12 USD for a continuous week, and at most 48 USD for a billing month. [Toronto has this series](https://docs.digitalocean.com/platform/regional-availability/). Tax, domain, backups, and overage traffic are not counted, and no machine was rented. Whether shared cores can reach this machine's response times still needs retesting.

The cost depends on how long the machine is kept. Per the [billing notes](https://docs.digitalocean.com/products/droplets/details/pricing/), a powered-off droplet is still billed, and host billing ends only when the instance is destroyed. If a trial is approved later, set the end time on the server first, measure a few tables, and then scale up. Before the deadline, stop accepting new tables, export the records approved for saving, and verify the instance has been destroyed.

## Can Sketch stay in the browser

Taking all the plays that Sketch partner had to choose in the same 8 matches, plus each match's first hand, and deduplicating gives 984 choices, including 978 partner plays, 52,440 candidates, a longest history of 1,013 steps, and at most 1,764 candidates for one hand. Each time, only the actor's own observation, the public history, and all legal candidates for this hand are provided. Checked hand by hand against the original PyTorch in single precision, **all 984 top choices are identical**. After subtracting each hand's top score, the maximum absolute difference in candidate scores is 0.000321.

In an isolated exported copy, the existing causal attention is kept, and the dimension that varies with the number of candidates is left to runtime. The first version hardcoded the 29 candidates of the example and failed on the first hand with 402 candidates. After the fix, in Chrome 158 using the WebAssembly backend of single-threaded [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/deploy.html) 1.30.0, a single computation has a median of 27 milliseconds, 95% within 117 milliseconds, and a slowest of 268 milliseconds. The model is 26.34 MB, and the inference runtime needs another 14.31 MB. Two local loads and initializations took 308 and 390 milliseconds. What was measured here is the model's move choice; dealing, legal candidate generation, and interaction remain the responsibility of the existing system. Larger models, phones, and public-internet downloads were not tested.

[Per-request data and browser comparison](data/table-trial-2026-12-14.json.gz) contains only the latency, operation counts, verification digests, and layout checks of the simulated records. Engine and model identities and the service source digest are in each batch of data. The test tools are in the local `.work/borel-review-2026-12-13/web/`, including `load.py`, `table.cjs`, and `browser/`. In the concurrency comparison the deal seed is fixed at 3571 plus the table number, opponents are split by table-number parity, and the player uses the engine's built-in greedy play. The formal blind test will be randomly assigned independently by the server.
