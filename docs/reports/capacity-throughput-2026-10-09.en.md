[中文](capacity-throughput-2026-10-09.md) | **English**

# Width 256 x 4 layers: full PPO update throughput and GPU memory (2026-10-09)

Status: complete. A short engineering test; no playing-strength evaluation was done and no formal scale-up experiment was started; the Velocity main line was not modified.

## Results and judgment

On the same L40S with the same training configuration, going from width 128 to 256 raised the mean time of a full update
**from 6.711 to 9.362 seconds (+39.5%)**, and the global environment-decision throughput fell
**from 4,882 to 3,500 per second (-28.3%)**.
The increases in update time for the two seeds were +42.7% and +36.4%; these are two engineering repeats, not a playing-strength conclusion from formal multi-seed training.

With 4 ranks x 128 tables on a single card, width 256 ran out of memory (OOM) at the 16th update on a 24 GB RTX 4090;
on the L40S each of the two seeds finished 40 updates, but the highest whole-card memory sample reached **44.16 GiB**.
Width 128 peaked at **24.83 GiB** on the L40S. Median memory was about 13.18 and 24.77 GiB respectively.

The throughput cost is worth continuing with a controlled strength experiment, but the memory headroom of the current single-card concurrency is very small.
The formal experiment should first verify a lower per-card concurrency, or test memory-engineering optimizations separately, while keeping the global training batch and the number of tables as the control basis.
More parameters do not prove improved strength or sample efficiency; a scale-up experiment must still compare at equal decision count and at equal GPU time.

## Configuration, timing and raw statistics

- Source: `81cd8e5746f9aff3b60fb727e0dafea0fe1915a3`, clean source tree; source file set digest
  `b512ada2c1f0d521db44cd3cc2811dff0da7988f6dd85c873ea0092d140b396c`. Packed with the project's `infra.history_artifacts.pack_source`; unpacking and per-file identity verification passed.
- The recipe was extracted from the config of the local m4 checkpoint; only the configuration was read, and **its weights, optimizer or population pool were not loaded**.
  For each width, the actor, critic and auxiliary heads were randomly initialized, and the snapshot pool was built from each model's own Transformer self-play.
- Model: 4 layers, 8 heads, full history; the only architecture variable is width=128/256.
  action_width=128, fusion_width=128, critic_width=256, critic_layers=3 all stay unchanged.
  The actor including the response/auxiliary heads has 1,509,870 -> 5,109,614 parameters (3.384x); the critic has 646,913 parameters in both.
- 4 ranks share one GPU, each rank has 128 tables and 64 steps per update; globally 32,768 decisions per update.
  PPO 2 epochs, lr=3e-4, entropy=0.03, epsilon=0, minibatch_matches=8 per rank, global minibatch on.
  4 recent snapshots, snapshot_updates=2, archive_every=0; response auxiliary; next/belief/outcome, aux_coef=0.1.
- Uses the current paged KV, merged snapshot encoder, learner cache prefill, length_groups=2,
  causal SDPA, batched/wide private attention and merged snapshot policies; trim on;
  private graphs, Triton cache, cProfile and the synchronized stage profiler off. The exact configuration is in each group's `bench-config.json`.
- Order **128 (seed 1) -> 256 (seed 1) -> 256 (seed 2) -> 128 (seed 2)**; seeds 2026100901/02.
  Each group ran 40 real updates, the first 12 for warm-up and the last 28 timed, so each width has 56 timed updates in total.
- Wall-clock timing wraps `HistoryDDPTrainer.update()`, with CUDA synchronize before and after and a rank barrier, and takes the maximum time over ranks.
  It includes collection, PPO learning, snapshot updates, logging and the existing parameter-sync check; it excludes initialization, building and checkpoint saving.
  This short test did not save training checkpoints. The numerator of the throughput uses global_step_decisions; global_decisions_per_sec, whose denominator is the collect time only,
  cannot be substituted for full-update throughput.
- The two widths produce their own real trajectories; the same batch of replay is not fixed. The mean prefix of the two seed groups is close, but the trajectories or PPO rows are not claimed to be identical.
- Memory is a once-per-second nvidia-smi **whole-card** reading; the median is taken over the timing window, and the peak covers the whole arm.
  Sampling may miss shorter spikes. The nvidia-smi total is 46,068 MiB: at the largest sample only about 851 MiB remained (same basis).
  CUDA device properties report 44.39 GiB; different counters must not be mixed to infer the allocatable tensor headroom.

| Group | Seed | Width | Seconds per full update | Decisions/s | Median memory GiB | Whole-card sampled peak GiB | Mean prefix | Max prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a128 | 2026100901 | 128 | 6.592 | 4,971 | 13.00 | 21.91 | 713.3 | 2504 |
| b256 | 2026100901 | 256 | 9.407 | 3,483 | 24.75 | 41.93 | 719.2 | 2708 |
| c256 | 2026100902 | 256 | 9.316 | 3,517 | 24.78 | 44.16 | 700.3 | 2921 |
| d128 | 2026100902 | 128 | 6.830 | 4,797 | 13.36 | 24.83 | 704.8 | 2656 |

The L40S host is a Xeon Gold 6430 with a measured cgroup CPU quota of 30.72 cores, usable=30;
PyTorch 2.11.0+cu128, CUDA 12.8, FP32, TF32 off. The engine's 84 test cases passed;
each group actually ran collect/backward/optimizer update and the existing per-update rank parameter-sync check.
No NaN/Inf was found in the 160 rank-0 scalar timing rows; this is not a complete numerical audit of all tensors / all ranks.

## Failure record, cost and lifecycle

1. The first 4090 launch omitted source-identity.json and exited before the update. The log was kept; the file was added, independently verified with the project's packer, and the run retried.
2. Second 4090 run: width 128 finished 40 updates, width 256 finished 15, and ran out of memory (OOM) in the
   paged KV cache `_append` packing during the collection stage of the 16th update (requesting 352 MiB). After the failure the leftover processes were not used further; results were saved and the instance destroyed.
   That group has only 3 post-warm-up scaled-up updates, so it is **not a full-throughput conclusion**; nor can it be used to say the 256 model cannot run on any 24 GB configuration.
3. L40S: four groups of 40 full updates each, exit code=0; the 31 result files were verified for size/SHA256 before destruction and re-checked after download.

An independent local guard was verified: a single rental lasts at most 45 minutes and the workload timeout is within 40 minutes;
the total budget cap for this run is $1.25. The two 4090 quotes were about $0.371/$0.404 per hour, the L40S $0.607 per hour.
Vast's initial available credit was about $5.535; read again after destruction it was about **$5.228**, a decrease of about $0.307;
the balance change includes platform settlement lag and cannot replace the final bill. All instances of this run were destroyed, and the account instance list was re-checked as empty.

## Artifacts and limitations

- `.work/capacity-throughput-2026-10-09/`: `benchmark.py`, `config.json`, `source.json`,
  `lifecycle.py`, `verify_outputs.py`, `analyze.py`, `summary.json`, plus the output-verification, destruction and balance receipts.
- `download/`: each group's `timings.jsonl`, `bench-config.json`, manifest, whole-card `gpu.jsonl`, host/hardware facts, console and engine test logs.
- `attempt1/` and `attempt2-4090/` keep the failure and OOM records, and negative results are not overwritten.

`.work/` is ignored local evidence, not a portable dependency. This conclusion applies only to this single-card 4-rank, freshly initialized workload.
Although the mean history is about 700 tokens and the maximum close to 3,000, there is still no guarantee that a mature policy, a long run or a longer history will not OOM.
Velocity's 8 ranks / multi-card, different per-card concurrency, GPU sharing/scheduling and checkpoint overhead need separate tests,
and the -28.3% here must not be taken as the exact slowdown of production training. There is no new conclusion about strength, history use or the main line's capacity bottleneck.
