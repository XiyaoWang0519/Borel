[中文](batched-rollout-design-2026-10-18.md) | **English**

# Design: C++ batched environment + GPU batched inference for search rollouts (2026-10-18)

Status: implemented and verified (2026-10-18). Used for [phase 0b](habit-attention-ab-plan-2026-10-17.en.md) and for later evaluations that need heavy search. No training code and no main line is changed.

## Why change it

Measured (CUDA benchmark (`.work/gpu-bench-2026-10-17/bench.json`), 2026-10-17): after the existing `team_rollout` moves the model to CUDA, a single process is 4.7 times faster. But a larger batch only brings each line from 11.7 down to 8.4 ms, because every line, at every step, still computes legal actions, encodes candidates, encodes observations and appends events in Python. As a result, 12 processes sharing one 4090 reach only 607 lines/second, about the same as a 64-core CPU machine.

## Three changes

**1. Environment stepping moves into C++ (`gd.VecEnv`)**

- `VecEnv.load(states)` (new): puts arbitrary positions into slots, for example one slot per re-dealt hand world.
- `EnvConfig.stop_at_round_end` (new): after a deal ends, a `RoundResult` is recorded and the slot goes idle and no longer appears in `pending()`.
- `drain_public_arrays()` (new): public events are returned directly as numpy arrays, for vectorized writing into history tokens.
- Legal actions, encoding of observations and candidates, and automatically playing when only "pass" remains are all already done in batch in C++ (`pending()` / `step()`).

**2. One network, one forward pass**

The style opponents and our side use the same u2623 weights; a style only adds `z·b·f(a)` to the final log probabilities and renormalizes. So each step does **one** forward pass for all active lines, then adds each opponent seat's own z bias row by row. Previously this took three forward passes and three caches.

**3. KV cache for the shared prefix**

The existing `ForkedHistoryCache` copies the root position's whole-history KV to every line. In deal 3 the history has several hundred events, about 2.4 MB per line, and several thousand lines do not fit. The new cache works as follows:

- the root history's KV and encoder output are stored **once per search**;
- each line stores only the events it adds during its rollout (usually fewer than 100);
- every layer of the stream encoder, and the private attention at decision time, compute scores in two parts, a "root part" and a "suffix part", then merge them before the softmax. Mathematically this equals attention over the whole sequence; only the floating-point accumulation order differs.

## Batching across matches

Each match is written as a generator that yields a request whenever it needs the model:

- `probs`: a single live decision;
- `search`: one endgame paired search (root position, candidates, world seeds).

The scheduler advances dozens of matches at once and merges all `search` requests of the same round across matches into one large batch: all lines `pending` / forward / `step` together until all are finished. `probs` requests are merged into one forward pass.

## Random numbers

- **Reference mode**: keeps `MatchSampler`, with an independent numpy generator per line and per seat. Used for bit-for-bit comparison with the existing `team_rollout`.
- **Fast mode**: a counter hash (splitmix64) over (line seed, seat, step count), fully vectorized. The sampling distribution is the same; the specific values differ from reference mode. Production runs use fast mode.

## Verification (on the Mac, done before fixing compute)

1. **C++**: greedy rollouts with `load` + `stop_at_round_end` match the scalar engine bit for bit (`cpp/tests/test_env_search.cpp`, passed).
2. **Single step**: candidate log probabilities from the batched forward agree with `decision_probabilities` within 1e-5, covering our side and the two styles.
3. **Single search**: in reference mode, the Q table matches `team_rollout` (tested with a small model and the real u2623).
4. **Whole match**: in reference mode, the generator version matches the result of `habit_crossround_value.play_match`.
5. **Speed**: compare against the old version on Mac CPU and record lines per second. CUDA speed can only be measured on a GPU.

## Measured results (2026-10-18)

- Equivalence: for the small model and u2623 in reference mode, the Q table matches `team_rollout` bit for bit; CPU and CUDA results match bit for bit; the scheduler's exact mode matches `play_match` bit for bit ([tests/test_batched_rollout.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_batched_rollout.py), [tests/test_habit_crossround_batched.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_habit_crossround_batched.py); the C++ part is in `cpp/tests/test_env_search.cpp`).
- Speed (the same 384-line search): 1.57 seconds on CUDA on an RTX 4090, 12.8 seconds on the same machine's CPU, 4.5 seconds for the old version on CUDA. With 16 searches merged into one batch, a single process reaches about 530 lines/second, held back mainly by the fixed per-step overhead. On the actual phase 0b task, 4 processes sharing one 4090 reach about 1,900 matches/hour; 3 processes on the local Mac CPU reach about 68 matches/hour.
- Note: with 4 processes and 4096 lines per batch, GPU memory is close to the 24 GB limit, so set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or lower `--max-branches`.
- Still to improve: small per-search loops in each step, and scattered host-to-GPU copies.
