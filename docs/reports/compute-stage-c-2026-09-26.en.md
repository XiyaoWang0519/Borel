[中文](compute-stage-c-2026-09-26.md) | **English**

# Stage C compute platform screening: speed first

Queried: 2026-09-26 03:58–04:00 UTC (late 09-25 to midnight 09-26 in Toronto).
User preference: speed first, and more than US$2 per hour is acceptable. This document is read-only research only; no machine was rented, no funds were added and no training was started.

The current first choice for a trial is **Vast.ai's RTX PRO 6000 Blackwell Workstation 96GB + Ryzen 9950X/9950X3D single-GPU host**; the speed control is the same platform's **H100 NVL 94GB + Ryzen 9900X**. **Hyperstack RTX PRO 6000 SE** is a fallback on another platform. This ordering rests on the current code, public configurations and quotes, and is not yet a ranking of measured training speed.

## Where it was slow before

We re-checked the local experiment reports:

- [CPU quota investigation](compute-cpu-isolation-2026-09-24.en.md): a RunPod instance advertised as 64 vCPU actually had a cgroup quota of only 13.6 or 17.85; the same workload fluctuated clearly across hosts and times. This cannot be taken to mean every RunPod suffers CPU contention.
- [CUDA profile](perf-gpu-2026-09-24b.md): the old PPO made about 281–342 kernel launches per collection step, covering Python scheduling, data preparation, upload, the engine and GPU computation. The same learner work once fluctuated by 19–70 ms. Four actors raised throughput in a specific old-model trial, which does not mean the new Transformer already supports the same topology.
- [Pipeline trial](perf-pipeline-2026-09-25.md): on a 4090 with a 54.4 CPU quota and no obvious host contention observed, a single Python control flow was still the limit. Splitting into more pipeline groups made it slower; with four actors the GPU SM busy was only 24–33%. Not all slowness can be blamed on the platform or the GPU model.

## The latest training needs are different

[Stage C](../archive/STAGE_C_TODO.md) is Transformer self-play PPO from random initialization with the complete public match history; the old MLP is used for evaluation only. The current [trial plan](history-t4-readiness-2026-09-26.md) uses width=64, 2 layers, FP32 and TF32 off, and first sweeps 4/8/16 environments; the normal architecture default is separately width=128, 4 layers, and the two cannot be mixed into one performance conclusion.

The current collection path recomputes the full history at every decision and has no incremental KV cache yet. Longer history raises compute and activation cost; the 2,500→580 decisions/s already recorded on CPU cannot predict the absolute speed on GPU.

While this was being put together, the repository gained the [completed T4 GPU trial report](history-t4-pilot-2026-09-26.md). We read the downloaded `sweep/envs-{4,8,16}/metrics.jsonl` directly and recomputed:

| RTX 4090, width=64 / 2 layers | Long-history collect decisions/s | Long-history collect+learn unique training rows/s | Max reserved GiB |
|---|---:|---:|---:|
| 4 environments, mean prefix 760 | 532 | 479 | 1.41 |
| 8 environments, mean prefix 754 | 663 | 557 | 6.69 |
| 16 environments, mean prefix 729 | 751 | 649 | 17.31 |

On this end-to-end throughput, 16 environments are about 16.4% higher than 8, but they exceed the preset 70% reserved-memory gate, so the trial chose 8 environments. The report records that the later population trial finished 200 updates with a longest prefix of 2,403; the allocator's reserved peak was 24.31GB while the allocated peak was only 1.55GB, with no OOM. **Reserved memory is not active tensor usage, and it is not proof that the model really needs 24GB**; the allocator's behaviour with variable-length sequences needs to be investigated before judging the benefit of more memory and more environments. This is a short-run baseline for the new model; the long-run learning curve and the cross-platform speed ranking are still not established.

So selection looks at four things: single-thread CPU speed and effective quota, actual GPU compute speed, the memory taken by long history / many environments / historical policy snapshots, and the time of a complete collect+learn. The current entry point has no verified multi-GPU training scaling, so buying four GPUs does not automatically make one training job four times faster.

## Current concrete candidates

The Vast data comes from the official public [search offers API](https://docs.vast.ai/api-reference/search/search-offers), a snapshot of verified on-demand instances available to rent at the time. The required fields are saved in the [quote snapshot](data/compute-stage-c-2026-09-26.json). The Vast prices in the table include a 50GB container disk and exclude traffic and tax; CPU thread counts are not physical core counts, RAM is approximate nominal capacity, and the actual visible values are in the JSON. Inventory changes, so it must be re-checked before creating anything.

| Priority | Platform and configuration | CPU / host memory | Quote at the time US$/h | Assessment |
|---|---|---|---:|---|
| First trial choice | Vast, Pennsylvania USA, RTX PRO 6000 WS 96GB; offer 52591556 / machine 135371 | Ryzen 9950X3D, 16 cores/32 threads; about 128GB RAM | 1.5037 | New CPU, 96GB memory, reported GPU power limit 600W; suited to testing larger environment batches. Note that traffic is expensive |
| Similar fallback | Vast, Australia, RTX PRO 6000 WS 96GB; offer 50850184 / machine 93097 | Ryzen 9950X, 16 cores/32 threads; about 96GB RAM | 1.3339 | Same GPU tier, cheap traffic; far from Canada for access, but the single-machine self-play loop itself needs no cross-ocean communication |
| Speed control | Vast, Kansas USA, H100 NVL 94GB; offer 27615974 / machine 34267 | Ryzen 9900X, 12 cores/24 threads; about 128GB RAM | 2.1421 | Higher memory bandwidth; whether it can beat the PRO 6000 depends on the actual operators and batch |
| Platform fallback | Hyperstack, RTX PRO 6000 SE 96GB | The website lists a maximum of 31 pCPU / 180GB RAM per GPU | 1.85 | Clear on-demand price; the actual flavor, CPU isolation and regional inventory are not yet confirmed |
| Another speed control | Hyperstack, H100 SXM 80GB | The website lists a maximum of 24 pCPU / 240GB RAM per GPU | 3.20 | Worth using if throughput measurements support it; the GPU model alone cannot establish which is fastest |

Hyperstack source: [current price list](https://www.hyperstack.cloud/gpu-pricing). The maximum configuration does not mean any instance is allocated those resources; extra volumes and public IPs are charged separately, and the price list gives the public IP as $0.00672043/h with free traffic. We did not log in this time to verify the account quota or any instance that could be delivered immediately.

At the Vast quotes above, the Pennsylvania PRO 6000 costs about $15.04 for 10 continuous hours and the H100 NVL about $21.42, plus transfer and tax. The Pennsylvania candidate's API traffic prices are $81.92/TB upload and $53.33/TB download, about $0.08/GB and $0.0521/GB (the API converts using 1024); frequent full downloads of checkpoints will add cost. The Australian candidate is $4.00/TB and $2.6667/TB; the H100 candidates are about $0.6827/TB for both. The actual export volume should be counted in the total cost, with incremental sync preferred.

All three main Vast candidates report `num_gpus=1`, `gpu_frac=1`. Per the [official allocation rules](https://docs.vast.ai/guides/instances/docker-environment), the CPU baseline is allocated in proportion to the share of the machine's GPUs rented. This is better for controlling the resource share than renting a single GPU on an eight-GPU machine, **but these fields do not prove the underlying physical server has no other workloads, and it is not a dedicated bare-metal contract**. Verified and reliability are the platform's test/historical metrics, not a guarantee for future runs; after getting on the machine we still need to measure effective quota, throttling and throughput fluctuation.

## Why compare PRO 6000 and H100 first

The current strict-FP32 plan will not directly get the advertised low-precision Tensor Core peak. NVIDIA gives the [PRO 6000 Workstation](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf) a theoretical FP32 of 125 TFLOPS and 96GB of memory; the [H100 NVL](https://www.nvidia.com/en-eu/data-center/h100/) has 60 TFLOPS, 94GB and 3.9TB/s memory bandwidth. The PRO 6000 Server Edition is a different SKU with an official FP32 of 120 TFLOPS, and the specifications cannot be mixed.

These parameters only explain why both should be tested: arithmetic-intensive paths may favour the PRO 6000, bandwidth-intensive paths may favour the H100, and small operators and host scheduling may also swamp the difference between the two. More memory can allow more parallel environments or longer history, but it turns into throughput only if the batching implementation and learning settings actually use it. There is no suggestion to trade speed for lower numerical precision or truncated history.

## Trade-offs on other platforms

- [RunPod](https://www.runpod.io/pricing): currently Secure 4090 $0.74/h and 5090 $0.99/h; changing cards should still check the CPU quota. The existing deployment and reclaim tools support it, so migration engineering cost is low. The old hosts' results do not rule out a suitably configured new RunPod.
- [TensorDock](https://console.tensordock.com/deploy): the current public entry has 4090 from $0.50/h and 5090 from $0.60/h, with configurable CPU/RAM. The starting price is not a full quote for our target configuration, and CPU exclusivity has not been verified, so it is not placed near the top for speed priority for now.
- [Lambda](https://lambda.ai/instances): single-GPU H100 SXM $4.29/h with 26 vCPU and 225GiB RAM; H100 PCIe $3.29/h. Worth considering as an alternative with a wider budget, but there is currently no evidence it is faster than the table above on this project.
- [CloudRift](https://www.cloudrift.ai/pricing): 5090 on demand $0.60/h; PRO 6000/H100 on demand currently shows "ask for a quote", and $1.16/$1.70 are monthly reserved prices that cannot be used as short-trial prices.
- Hetzner GEX131 is a genuinely dedicated-server route, but the current [official adjustment table](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/) lists GEX131-1 at a monthly price of $1,397.10 and a setup fee of $699, both excluding tax and IPv4; the [delivery table](https://docs.hetzner.com/general/infrastructure-and-availability/order-processing/) lists about 10–12 working days in Germany. The old report's low-price, quick-start expectation no longer suits the current short experiment.
- The Latitude.sh page only has a public starting price for H100 of "from $1.68/h"; this time we did not confirm the corresponding region, billing term or actual delivered quote, so it is not treated as a verified short-term rental price.

## Suggested next step

We suggest separately approving a **sequential comparison test with a total of no more than US$10**, rather than settling on a long-run platform first. This figure is a suggested budget, and no authorization to rent a machine has been given yet.

1. Fix the current source snapshot, dependencies, precision, seed, model size and environment count, and first run the same `bench.history_ppo` on the PRO 6000 and the H100 NVL; the 5090 can serve as a cheaper third comparison. Repeat short tests on each piece of hardware, keep host differences in the report, and do not attribute every difference to the GPU.
2. Cover real games with mean history lengths of about 144, 720 and longer, recording for each the collect time, learn time, time to finish the same batch of training work, unique learner rows/s, GPU memory, CPU quota/throttling, and GPU utilization. Measure before and after the population separately, to avoid looking only at short histories from new games.
3. Make the same-configuration comparison first, then find a suitable environment count within each card's capacity. Throughput from changing the batch/environment count is not learning efficiency, so keep the learning-curve acceptance separately.
4. For speed priority, pick the qualifying configuration with the fastest long-history end-to-end result across repeated tests; also list the cost per million unique training samples and the total bill including installation, storage and export. When two cards are close in speed, take the cheaper and less variable one.
5. If both slow down clearly with history length, first optimize and verify the batched KV cache and the rebuild after weight updates, then repeat the tests. The current trial gate is that long-history collection throughput keeps at least 50% of the early level; the 4/8 environments on the 4090 have passed the short sweep, while the memory headroom of the population long run and the new platform still need independent verification.

Before migrating to Vast or Hyperstack, we need that platform's budget/time-limit reclaim protection, checkpoint export, and confirmation that billing stops after deletion. The existing `infra/runpod.py` cannot directly manage other providers. This round did not modify the training program and did not run any paid tests.
