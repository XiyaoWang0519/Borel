[中文](compute-cpu-isolation-2026-09-24.md) | **English**

# Supplementary compute platform survey: CPU isolation (2026-09-24)

This report supplements [compute-options.md](compute-options.en.md) (09-22) and adds only one dimension: whether the CPUs allocated to us are really dedicated, or whether other tenants can take them. All prices were checked on 09-24 on official sites or public APIs, and **none has had its throughput measured yet**.

## First, correct the requirement

By today's measurements ([COMPUTE_GUIDE](../archive/COMPUTE_GUIDE.md), [perf-gpu](perf-gpu-2026-09-24.md)):

- In collection, 86% is inference and the engine is only 3%. Going from 4 to 16 engine threads raises throughput only from 49k to 60k decisions/s. So **64 cores are not needed**.
- What we really fear is something else: a single Python thread runs the engine, upload, forward pass and buffer writes in sequence. As soon as another tenant pushes that thread off its core, the GPU can only sit and wait.

So what we are looking for is **about 16 dedicated cores per experiment group, with the actual quota matching the advertised one**.

### Where the fluctuation comes from

| Observation | Data | Nature |
|---|---|---|
| Same code on a different machine | 27,894–40,803 decisions/s | Large differences between hosts |
| ABBA alternating runs on the same machine | 31k–57k | It drifts even within one machine |
| Collection time per update in this overnight control run | Median per segment of 100 updates: rises gradually from 2.02 s to 2.96 s, then stays at 2.95–2.98 s | A trend of the training itself (deals get longer); **no sign of being preempted on this machine** |
| 4090 pod advertised as 64 vCPU | Actual cgroup quotas 13.6 and 17.85 | Advertised value and actual quota do not match |

So the main problem is that which machine you draw is pure luck, and the actual quota does not match the advertised value. Drift also occurs on the same machine (the ABBA row), but not on every machine. The root cause is the shape of RunPod: it is a Docker container on a shared host, limited by cgroups.

- The "dedicated" in the official documentation only means the pod will not be pushed off by others; **it does not say the CPU is exclusive** ([pods pricing](https://docs.runpod.io/pods/pricing.md)).
- The pricing page lists only the minimum vCPU configuration per GPU (6 for the 4090, 9 for the 5090). How many you actually get depends on the machine, and it does not say whether those vCPUs are dedicated.
- RunPod's bare-metal servers can only be negotiated with sales and are not billed by the hour.

## Isolation by platform

| Platform | Form | Per-GPU price ($/h) | Is the CPU dedicated | Can the instance terminate itself without holding the master key | Conclusion |
|---|---|---|---|---|---|
| **Vast.ai whole machine** | A host has only 1 GPU (`gpu_frac=1`) and we rent the whole host | 4090 **0.47** (64 threads, EPYC 7713, reliability 0.997); 5090 **0.60** (64 threads, EPYC 9554, 0.99), 0.64 (48 threads, 0.997) | **No other Vast tenants on the whole machine**; whether the host itself is a virtual machine cannot be confirmed | Yes: the instance has `CONTAINER_API_KEY`, or use a scoped key limited to this one instance ID | **First choice** |
| Vast.ai slice | Part of a multi-GPU host | 5090 from 0.48 (1/8 of a 256-thread host) | Only the cores proportional to the GPU share are guaranteed; others also come and take them when busy | Same | Essentially the same as RunPod |
| Hyperstack (CANADA-1) | Virtual machine | A6000 0.50, L40 1.00, 28 cores per GPU | The pricing table column is "pCPUs per GPU", but the documentation does not promise no overselling | Hibernation can stop compute charges; **`shutdown` inside the instance is still billed** | **Alternative**, billed by the minute, nearby |
| TensorDock | KVM virtual machine | 4090 about 0.37, plus 0.003/h per vCPU (32 vCPU plus 64 GB about +0.23) | Explicitly says the GPU is dedicated, **does not say the vCPUs are dedicated** | No scoped key and no maximum runtime setting | Third choice |
| Hetzner GEX131 | Dedicated server | About 1.59 (24 physical cores, RTX PRO 6000) | **Definitely dedicated** | Cannot confirm whether orders and cancellations can be made by API | Too expensive, data center in Europe |
| Nebius / Lambda / Verda / DO / OVH / Scaleway | Virtual machine | 1.1–1.9 | None of them states it | Most still bill when shut down inside the instance | More expensive, and equally no guarantee of dedicated CPUs |
| AWS g6.8xlarge / GCP g2-standard-32 | Virtual machine | 2.0 / 1.9 (spot 1.2 / 1.15) | Dedicated by industry convention; not verified item by item this time | AWS can be set to "delete on shutdown inside the instance" | Expensive, and the L4 is slow too |

**Key point**: none of these platforms states in its documentation that "vCPUs are dedicated and not oversold". The cheapest option that is most certain to give the whole machine's CPU is a **single-card whole machine on Vast.ai**. It is even cheaper than RunPod's 5090 community (0.69).

Note that the `cpu_cores` shown by Vast is a thread count, not physical cores. Also, many hosts there are individuals or small data rooms, so filter by `reliability` and `verified`.

## Suggested order of trials

RunPod has about $50 left; use it up as originally planned. But preparation for switching platforms can be done now for a few dollars.

1. **First turn "is the CPU being taken" into a measurable number.** Add two items to `infra/cpu_budget.py --facts`:
   - the increase of steal time in `/proc/stat` over a few seconds;
   - the elapsed time of a single-thread busy loop.

   After that, on any platform the first check can quantify how much CPU is being taken, with no guessing. This item is not yet implemented.
2. **Run a 30-minute control on a Vast.ai whole machine, expected to cost under $1.**
   - Filters: `num_gpus=1`, `gpu_frac=1`, `verified`, `reliability>=0.98`, on-demand instance, `cpu_cores_effective>=32`, 4090 or 5090.
   - Run `bench/ppo_throughput.py` several times and look at two things: cost per million decisions, and the variance between runs. Compare with the RunPod data.
   - For self-termination use a scoped key (limited to this one instance ID) and hook it into the existing deadline logic. `infra/runpod.py` does not support Vast, so a separate launch and guard path has to be written.
3. **If Vast does not work well (variance is still large, or too few hosts are available), try the Hyperstack CANADA-1 A6000 ($0.50, 28 cores) instead.** It is a virtual machine and it is in Canada. The drawback is that shutting down inside the instance does not stop billing, so the guard must call the delete API. Also, the A6000's compute is weaker than the 4090's, and that has to be counted in the cost.
4. **Until the RunPod balance is used up, check the CPU quota after each pod boots** (item 2 of COMPUTE_GUIDE). If the quota is far below what is needed, release this one and start another.

Expectation: a Vast whole machine can remove the kind of fluctuation where "other tenants take the CPU", but differences from different CPU models between hosts will remain. So experiment groups that are compared in pairs should still be placed on the same machine, or the report should state which host each group ran on.

## Not confirmed

- Exactly which permissions Vast's `CONTAINER_API_KEY` has; whether the Vast host itself is a virtual machine and whether it oversells.
- How many vCPUs TensorDock can attach to a single card at most, and whether it has a 5090 or L40S.
- Whether Hyperstack's CPUs are really dedicated: this needs the steal measurement of step 1 after boot to confirm.
- Prices of Nebius's large configurations; Genesis Cloud (SSL error on the official site, cannot be opened).
