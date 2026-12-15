[中文](compute-options.md) | **English**

# Compute options survey (2026-09-22)

Purpose: find compute cheaper than, or free compared with, the current RunPod for Guandan RL training, and judge strictly against our workload whether each option fits.

## Our workload (the criteria)

- A single training run takes 6-10 hours unattended; the C++ simulator consumes CPU threads, and a PyTorch model of about 5M parameters uses one GPU.
- **CPU is the bottleneck**: on the last run, 64 vCPU + RTX 5090, the GPU was only 44-73% busy. The useful range is 16-64 vCPU; a 4090/5090/A40/L4-class GPU is enough; memory of 32 GB or more.
- Needs: Linux, SSH or scripted control, cmake/ninja/compiler, pip, PyTorch compatible with CUDA 12.8, the ability to download several GB of results. Being able to create and delete instances programmatically, or to shut down reliably on its own, matters a lot.
- Baseline: RunPod secure 5090 + 64 vCPU $0.99/h (what was actually obtained); RunPod CPU pod $0.03-0.035/vCPU-h; A40 $0.49/h.

One important conclusion first: **per vCPU, the existing 5090 pod is already cheap** (64 vCPU comes to $0.015/vCPU-h, less than half of a RunPod CPU-only pod, so the GPU is effectively free). It is hard to find a paid channel that is more than half as cheap; what can really save money is an academic cluster.

## Comparison table

| Option | Price | GPU | vCPU | Time limit | Fit for us | Application bar | Links |
|---|---|---|---|---|---|---|---|
| **Alliance (formerly Compute Canada) default allocation**, Nibi at Waterloo, run by SHARCNET | Free | H100 80GB, can be split with MIG (1g.10gb / 2g.20gb / 3g.40gb) | Recommended at most 14 cores per GPU (Nibi), 12 (Fir/Narval), 16 (Rorqual); asking for more cores is billed as more GPUs and lowers priority | Fir up to 7 days; Nibi's maximum **not found** (the official wiki is blocked by anti-scraping) | **Fits, but usage must change**: Slurm batch processing, not SSH into a pod; the default allocation is lowest priority with no guaranteed queue time; compute nodes may have no outside network, so pip must be run on a login node using Alliance's wheelhouse. A CPU-only job (32-64 cores) can also be requested separately for the rollout-heavy part | A faculty member (PI) at a Canadian university must register in CCDB and then add the student as a sponsored user; undergraduates can be sponsored | [Nibi](https://www.alliancecan.ca/en/services/compute/nibi), [account management](https://www.alliancecan.ca/en/our-services/advanced-research-computing/account-management), [default allocation / RAS](https://www.alliancecan.ca/en/our-services/advanced-research-computing/accessing-resources/rapid-access-service), [CPU/GPU ratio](https://mint.westdri.ca/python/gpu_clusters) |
| **WATGPU** (UW CS school GPU cluster) | Free | Specific models not listed | Not listed | Not listed | May fit; a Slurm cluster whose GPUs belong to the funding professors' groups and are available to everyone when idle | Must belong to a CS (or cross-appointed) research group; an undergraduate needs a professor to email on your behalf | [watgpu.cs.uwaterloo.ca](https://watgpu.cs.uwaterloo.ca/) |
| **MFCF teaching GPU cluster** (Faculty of Mathematics) | Free | 8x GTX1080Ti, 5x RTX 6000 Ada, 1x RTX PRO 6000, 3x L40S | 288 cores in the whole cluster; each job can use only 1 node | **Maximum 12 hours per job** | Marginal: the time limit can hold 6-10 hours, but it is for teaching and needs a course-linked Slurm account; queueing and per-user quotas unclear | Take a Faculty of Mathematics course (the official text says a non-CS Math course) and have the course open an account | [partitions and limits](https://uwaterloo.ca/math-faculty-computing-facility/services/service-catalogue-teaching-linux/teaching-gpu-cluster-slurm-partitions), [access](https://uwaterloo.ca/math-faculty-computing-facility/services/service-catalogue-teaching-linux/access-teaching-gpu-cluster) |
| Vector Institute / Killarney | Free | H100, L40S | Not checked | Not checked | Basically unrealistic for us | Needs a CCDB account, and the PI must be granted an AIP-type RAP by the AI institute; UW has only a few Vector faculty | [Killarney](https://www.alliancecan.ca/en/services/compute/killarney) |
| **Vast.ai** | 5090 on-demand lowest about $0.41-0.43/h, spot as low as about $0.09; 4090 interruptible about $0.29, on-demand $0.35-0.50 | 4090/5090 etc. | **Varies by host**; filter for >=32 cores; quotes with many cores are usually more expensive, **actual price not found** | No hard limit; interruptible instances can be preempted | Fits, provided you filter for many-core, high-reliability on-demand hosts; has a CLI and can destroy itself from inside the instance | Sign-up, credit card | [5090](https://vast.ai/pricing/gpu/RTX-5090), [4090](https://vast.ai/pricing/gpu/RTX-4090), [price comparison](https://getdeploying.com/gpus/nvidia-rtx-5090) |
| RunPod (current) | 5090: community $0.69, secure $0.99; 4090: $0.34 / $0.74; A40: $0.35 / $0.49; L4: $0.44 / $0.49 | Same as left | The pricing page lists the **minimum spec per GPU** (5090 9 vCPU, A40 9, L4 12); how many cores you actually get depends on the machine | None | Fits, it is the current workflow. Community cloud is about 30% cheaper, but you must confirm you can get >=32 vCPU | Already have | [pricing](https://www.runpod.io/pricing) |
| TensorDock | 4090 about $0.35-0.37/h | 4090 etc. | vCPU can be configured on demand (priced per core separately, **specific price not found**) | None | May fit, VM form, SSH available; host quality is uneven | Sign-up, credit card | [4090](https://www.tensordock.com/gpu-4090.html) |
| GCP Spot g2-standard-16 | About $0.83/h (us-central1, June 2026 data), on-demand $1.15 | L4 | 16 | May be preempted | More expensive than the current one, fewer CPUs; not recommended | Needs a GPU quota request | [holori](https://calculator.holori.com/gcp/vm/g2-standard-16) |
| AWS g6.4xlarge | On-demand $1.32/h, spot about $1.11/h (us-east-1) | L4 | 16 | Spot can be preempted | Expensive, not recommended | GPU quota | [vantage](https://instances.vantage.sh/aws/ec2/g6.4xlarge) |
| GCP Spot c2d-highcpu-56 (CPU only) | From about $0.61/h | None | 56 | Can be preempted | Suitable only for pure rollout; the unit price is already not below the current 5090 pod | GCP account | [spare cores](https://sparecores.com/server/gcp/c2d-highcpu-56) |
| Hetzner | After the June 2026 increase: AX102-1 EUR257/month + EUR129 setup fee; cloud CCX63 (48 vCPU) about EUR1.63/h; GPU server GEX131-1 EUR1197/month | The GEX series has RTX PRO cards | AX102 16 cores | Monthly (dedicated server) | **Not recommended**: after the increase it is neither cheap nor billed hourly | Sign-up | [price adjustment](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/) |
| Lambda Cloud | A100 $1.99+/h, H100 $3.99+/h | Data-center cards | Many | None | Too expensive | - | [pricing](https://lambda.ai/pricing) |
| Salad | 4090 about $0.16-0.20/h (batch tier 4 vCPU) | Consumer cards | About 4 | Can be preempted at any time | **Not suitable**: too few CPUs, containers only, no SSH | - | [pricing](https://salad.com/pricing/) |
| Google Colab Free / Pro / Pro+ | Free / $9.99/month (100 CU) / $49.99/month (500-600 CU, sources differ) | T4, L4, A100 | About 2 (about 8 on the high-memory tier, **not verified**) | Free tier up to 12 hours and disconnects when idle; Pro+ background up to 24 hours | **Not suitable**: too few CPUs; the free tier forbids SSH | Google account | [FAQ](https://research.google.com/colaboratory/faq.html) |
| Kaggle | Free, GPU about 30 hours/week | T4x2 / P100 | About 4 (**commonly stated, not verified**) | 12 hours per session | Not suitable: too few CPUs | Phone verification | [docs](https://www.kaggle.com/docs/efficient-gpu-usage) |
| Lightning AI | Free 15 credits/month (about 22 hours of T4) | T4/L4/A10G/L40S | Free Studio 4 cores | Studios restart | Not suitable for real training; usable for compilation and smoke tests | Sign-up | [pricing](https://lightning.ai/pricing/) |
| SageMaker Studio Lab | Free | T4-class | Few | 4 hours of GPU per day | Not suitable; reportedly new sign-ups stopped on 2026-07-30 (**third-party source, official site returns 403, not verified**) | - | [source](https://www.thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025) |
| Modal | Free $30/month; academic credit up to $10k (application needed) | T4 to B300 | CPU billed per core ($0.0000131/core-second, about $0.047/core-h) | Functions have timeouts | The academic credit is worth applying for; but it is serverless, so the code must be turned into Modal functions, and per-core billing is more expensive than RunPod | Academic application | [pricing](https://modal.com/pricing) |
| Azure for Students / GitHub Student Pack | $100 Azure credit | No GPU actually available | A student subscription's default quota is only 3 vCPU | - | **Not suitable** | School email | [Q&A](https://learn.microsoft.com/en-us/answers/questions/2141487/request-for-gpu-enabled-vm-quota-increase-for-azur) |
| DigitalOcean (formerly in the student pack) | Dropped from the student pack from 2026-08-01, and from June it could no longer be used for GPUs | - | - | - | No longer available | - | [source](https://aistudentdiscount.com/digitalocean-github-student-developer-pack-credits/) |
| GCP education credit / AWS Educate | GCP new users $300 (90 days); education credit is generally issued via a course or professor, about $50 for a course; AWS Educate credit **not verified** | GCP has no GPU quota by default | - | - | Usable only as a one-time small subsidy | - | [GCP edu](https://cloud.google.com/edu/students) |

## Recommended ranking

**Best free / academic path: an Alliance account, Nibi first (right in Waterloo, run by SHARCNET)**
- Free, H100 plus plenty of CPU; Fir allows up to 7 days per job, so our 6-10 hour jobs are very comfortable.
- Costs to note:
  1. The default allocation has the lowest priority, with no guaranteed GPU queue time.
  2. Each GPU comes with only 12-16 cores. We need 32 or more, so we must either take more GPU shares (lowering priority) or split rollout into CPU-only jobs. In practice, first try "1 GPU or MIG 3g.40gb + 14 cores" and measure throughput.
  3. The `preflight.sh` / launch scripts have to be changed to sbatch form. Dependencies use `module load gcc cmake cuda` plus torch from the Alliance wheelhouse; before installing a CUDA 12.8 build of torch, first confirm whether the wheelhouse has that version.
- WATGPU as a supplement: needs a CS professor as sponsor, and the person can be the same one as for Alliance.

**Best paid path: keep using RunPod, and try cheaper tiers**
- The current secure 5090 + 64 vCPU at $0.99/h is, per vCPU, the cheapest measured quote in this survey.
- Things to try:
  - RunPod community 5090 ($0.69) or A40 ($0.35), provided you get >=32 vCPU; check the vCPU count before ordering.
  - Vast.ai on-demand 4090/5090, filtering `cpu_cores_effective>=32`, `reliability>0.98`, verified hosts. Expected $0.4-0.7/h, **not measured**.
- Both can create/delete via CLI and destroy themselves from inside the instance, which meets the cost-safety requirement.

**Avoid**
- Colab, Kaggle, Lightning free tier, Salad: only 2-4 CPU cores, which is our bottleneck, and there are session or preemption limits.
- Azure student: a 3 vCPU quota, cannot start a GPU.
- Hetzner: June 2026 price increase, dedicated servers are billed monthly with a setup fee.
- AWS / GCP L4 instances: 10-70% more expensive, with only 16 CPUs.
- Lambda: data-center cards are too expensive, a waste for a 5M-parameter model.

## Next steps (actionable by a student)

1. **Find a professor to sponsor an Alliance account**: prefer a CS/Math/ECE professor working on RL, game AI or ML (using the name of a URA, USRA, course project or directed study). Points for the email:
   - A paragraph introducing the project (Guandan RL, C++ engine plus PPO, with reproducible results and reports already).
   - Compute need: 6-10 hours each time, 1 GPU + 16-32 cores, several times a week.
   - Request: ask the professor to register as a PI in CCDB (if not already) and add you as a sponsored user. You need their CCRI (format like `abc-123-01`).
   - Also ask whether they can help you apply for WATGPU (watgpu-admin@lists.uwaterloo.ca, which needs the professor to send or copy).
2. After getting the CCRI, register at [ccdb.alliancecan.ca](https://ccdb.alliancecan.ca/account_application), choose the undergraduate role, enter the professor's CCRI, and wait for the professor to approve.
3. On a Nibi login node, confirm three things: the torch wheel version, the CUDA module version, and whether compute nodes can reach the outside network. Then run preflight once with `sbatch --gpus=h100:1 --cpus-per-task=14 --time=10:00:00`, recording queue time and throughput.
4. On the paid side, run a comparison at the same time: filter Vast.ai for 4090/5090 with >=32 cores, run a 30-minute throughput test, and compare cost per thousand deals with the RunPod $0.99 tier.
5. Optional: apply for Modal academic credit (up to $10k) as a no-queue backup.

## Numbers that could not be confirmed

- Nibi's maximum job time limit, cores per GPU node, and the queue time under the default allocation (docs.alliancecan.ca is blocked by anti-scraping).
- Actual Vast.ai quotes for 4090/5090 with >=32 vCPU; TensorDock's per-vCPU unit price.
- The vCPU counts of Colab and Kaggle; whether Colab Pro+ is 500 or 600 CU per month (sources disagree).
- SageMaker Studio Lab stopping new sign-ups (third-party source only); the $100 credit for AWS Educate.
- WATGPU's hardware and time limits.
