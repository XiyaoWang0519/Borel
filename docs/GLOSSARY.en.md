[中文](GLOSSARY.md) | **English**

# Glossary (术语对照表)

Written on November 19, 2026, updated on December 7, 2026. Reports and code comments in this repository often use
project-internal terms; this page explains them in plain words. The English wording is given alongside the Chinese,
so you can search for either in code and reports.

When writing a new document, say the thing directly if you can instead of using these terms; if you must use one,
explain it the first time it appears.

Sections 1 to 7 cover the words you meet on the status page and the topic pages. Sections 8 and 9 are **words for developers and AI**; the owner can skip them.

## 1. Models and opponents (模型和对手)

| Term | Meaning |
|---|---|
| **Borel** (模型系列名, model family name) | The family of Guandan (掼蛋) models trained by GuanZero, named after the French mathematician Émile Borel, who used card games early on to lay foundations of game theory. It has three tiers by parameter count: **Borel 1 Sketch** (轻量版, lightweight, 6.88M, i.e. the `u36000` finished on November 30), **Borel 1 Lemma** (主力版, workhorse, 43.26M, old codename `B+`) and **Borel 1 Theorem** (旗舰版, flagship, 92.16M, old codename `C`). In conversation and documents, use only Sketch / Lemma / Theorem, not the codenames B+ or C tier; the codenames survive only in identifiers that cannot be changed, such as run names and directory names |
| Parameters / weights (参数 / 权重) | The adjustable numbers inside a model. Training changes them bit by bit; "6.58M parameters" means 6.58 million such numbers. The more there are, the bigger and slower the model |
| MLP models / B11 / M1 (MLP 模型) | Early simple networks. B11 is the strongest of them. They take no part in training. [How to reproduce the old evaluations](../eval/README.md#historical-evaluations) |
| Transformer / history model (Transformer / history 模型) | The model trained now. It reads the play records of this deal and of previous deals (the history), then decides what to play |
| DanLM | An external strong Guandan AI, used to track playing strength over the long term |
| guandan-rl | Another public opponent. Like DanLM, used for evaluation only |
| Training line (训练线) | One model trained segment after segment, starting either from random parameters (which know nothing) or from some saved checkpoint. Checkpoint numbers repeat across training lines, so say which line you mean when naming a checkpoint |
| Old main line (旧主线, lineage / main) | The line trained continuously since September, about 1.51M parameters, paused at u234993 since November 17. Other experiments branched off it, and after being measured they were not necessarily merged back |
| Widened version (加宽版; old reports call it the "big model", English large) | The model trained from scratch on November 20, with the part that decides the play enlarged to 6.58M parameters; it was trained until u36000 on November 26 |
| Big model (大模型) | The old reports' name for the "widened version", see the previous row. Exception: in the reports of late September (for example the titles of the two reports of September 28), "big model" means the enlarged architecture of that time, from which the old main line started; it is not the widened version |
| New recipe (新配方, large-fix) | The model trained from scratch on November 27, with six switches turned on together on top of the widened version, 6.76M parameters. See the six rows below |
| 　Switch 1: keep a slope on the negative side (负数侧留斜率, `--negative-slope 0.01`) | When a unit in the network receives a negative number it still outputs a little, so it never shuts off completely |
| 　Switch 2: middle-layer normalization (中间层归一化, `--hidden-norm`) | Every layer of the scoring part and of the value network rescales its values to a fixed size so they do not keep growing (see section 2 for "normalization") |
| 　Switch 3: candidates carry the remaining hand (候选附余牌, `--candidate-afterstate`) | Each way of playing is attached with "what is left in hand after playing it"; see "afterstate" |
| 　Switch 4: candidates see each other (候选互相可见, `--candidate-context`) | When scoring, a candidate can see the other options of the same decision |
| 　Switch 5: the value network knows who the opponents are (评价网络知道对手是谁, `--critic-seat-identity`) | During training the value network knows whether the other seats are old versions and how old; the network that plays cards cannot see this |
| 　Switch 6: give back the tribute information (还回贡牌信息, `card_counter_tribute`) | On top of "masking what each player has played", the record of this deal's tribute and who holds the tribute cards is given back to the model |
| uNNNN (e.g. u234993) | The model saved after the NNNN-th update (one pass of changing the parameters), also called a checkpoint. The larger the number, the longer it was trained |
| m1, m2 ... (里程碑, milestones) | A fixed checkpoint left every roughly 500 million decisions on the old main line; the reports use m1 to m8, and the October 20 record already has m10 |
| Snapshot (快照, snapshot) | An old version of itself saved during training. During training the new model plays against these old versions |
| Opponent pool / archive pool (对手池 / 存档池, population / archive) | The set of old snapshots available during training |
| `nearest_pair` | When the archive pool is full, merge away one of the two snapshots whose play is most alike, instead of deleting the oldest |
| Behavior probe (行为探针, behavior probe) | A fixed set of deal situations used to compare how alike two snapshots play. Not the same thing as the "probe" in section 6 |
| TV distance (TV 距离) | How much two models differ in their play probabilities in the same situation; 0 means identical |

## 2. Inside the model (模型内部结构)

| Term | Meaning |
|---|---|
| Public stream / public history (公共流 / 公共历史, public stream) | Handles the information everyone can see: cards already played, the turn order, and so on |
| Encoder (编码器, encoder) | The part of the model that "reads": it turns the play record into a string of numbers for later judgments |
| Private part (私有部分, private) | Handles information only you know, mainly your own hand |
| Fusion (融合, fusion) | The layer that merges public and private information |
| Trunk (主干, trunk) | The few layers after merging and before each playing option is scored |
| Candidate head (候选头, candidate head) | The part that scores every currently playable option (candidate action) |
| Action reduction (出法约简, action reduction) | Remove candidates that look like duplicates so fewer scorings are needed. Since November 29 it merges only plays that the rules cannot tell apart |
| critic / value network / evaluation network (价值网络 / 评价网络) | A network that estimates "playing on from this situation, roughly how much can we win"; used only in training |
| Auxiliary heads / auxiliary tasks (辅助头 / 辅助任务, aux heads) | Extra small prediction tasks that help the model learn better and do not directly affect play. There are four: `next` predicts the next move in the public record, `belief` guesses what cards the others hold, `outcome` predicts the result of this deal, and `lead` predicts who leads the next trick |
| Who leads the next trick (下一墩谁领出, lead head) | One of the four auxiliary heads: guess who plays first in the next trick after this move (or that the deal has ended). In the new-recipe round it was added from the second segment; the full-actions round (job 23393) carried it from the first step |
| response head (response 头, the fifth small prediction task) | Predicts how the opponents will respond to the cards we play. It comes from the experiment of September 27 (codename T7), and now serves only as an auxiliary task that does not directly affect play scoring (called `auxiliary` in the code) |
| `card_counter` masking (`card_counter` 遮挡) | During training, part of the input is deliberately hidden, leaving only your own hand, the unseen cards, the level card, how many cards each player has left, and the plays in the current trick, which forces the model to keep count of cards from the history itself. The `card_counter_tribute` used by the new recipe additionally keeps the tribute information |
| No masking (不遮挡, `full`) | No masking as above; all public play statistics are shown to the model. The December 4 comparison and the new training lines from December 5 use it |
| Masking warmup (遮挡预热, obs mask warmup) | The masking ratio rises slowly from 0 to full instead of hiding everything at once |
| Attention (注意力, attention) | The part of the model that decides which stretch of history to look at. "Stuck" means it always stares at the same position regardless of the cards in front of it |
| Query (查询, query) | The "question" that attention carries when it searches the history. If the question is nearly the same each time, what it finds is nearly the same |
| Normalization (归一化, normalization) | Rescale a group of numbers to similar sizes by a fixed rule, so that a few unusually large numbers do not drown out the rest |
| QK-norm | A kind of normalization for attention that makes it less likely to get stuck on one position |
| Unit (单元, neuron) | The smallest computing cell in a network. Each layer has from several hundred to over a thousand |
| Hidden layer / middle layer (隐藏层 / 中间层, hidden layer) | The layers sitting between input and output |
| Unresponsive units (不响应的单元, dead units) | Units that never output a positive number on the test deals, so they just take up room. In the widened version, 982 of the 1,024 units in the last scoring layer were like this; the new recipe's u4588 has only 46 left |
| "Advisor" scorer (“军师”打分器, candidate router, `router4`) | Before scoring, all candidate plays exchange information back and forth for several rounds with 8 shared "advisor" positions (now 4 rounds, each with its own parameters), and then each is scored; this replaces the old way of "taking the maximum over all candidates as the background". Trained since December 5 |
| Per-round summary (每局摘要; originally called Route A, round summaries) | A new way to read history: the plays of this deal are read one by one, while each past deal is compressed into 4 per-seat summaries and then read, so what is read is much shorter. Trained since December 6 (job 23860, stopped at u2994 on December 7); the current Lemma and Theorem use it too |
| 15-rank frontend (15 点数前端, rank frontend) | A new way to read your own hand: split it into 15 slots by the 15 ranks, 2 to A plus the two jokers (plus 1 more slot for global information), let the slots "look at" each other for a few rounds and then pool; each candidate play also directly carries the rank slots it uses. It replaces the old approach of reading the hand as one block. Trained with Lemma since December 7 |
| **Borel 1 Lemma** (old codename B+, run name `scale-bplus-2026-12-07`) | The workhorse-tier training line running since December 7 (job 23881): per-round summary + 4 rounds of "advisor" + no masking + 15-rank frontend, widened to 43.26M parameters (33.07M for playing, 10.20M for value), trained from scratch with no cap |
| **Borel 1 Theorem** (old codename C tier, run name `scale-c-2026-12-07`) | The flagship-tier model: the same recipe as Borel 1 Lemma, made deeper and wider (6-layer history encoder and 15-rank frontend, 6 rounds of 512-wide "advisor", value network `2048×4`), 92.16M parameters in total (75.42M for playing, 16.74M for value) |
| W&B (Weights & Biases) | An online dashboard of training curves. Lemma's and Theorem's metrics are pushed every 30 seconds and can be viewed on a phone too |
| Afterstate (余牌, afterstate) | The cards left in your own hand after playing this move. The model sees it when scoring each play, so it need not work it out in its head |
| 1024 / 512 wide (1024 / 512 宽) | The number of neurons in a layer. The wider, the bigger and slower the model |

## 3. The training process (训练过程)

| Term | Meaning |
|---|---|
| PPO | The reinforcement-learning algorithm used. First play a batch of deals by itself, then use that batch to update the model |
| Sampling / collecting (采样 / 收集, rollout / collect) | The step of "first play a batch of deals" |
| Learning (学习, learn) | The step of "use that batch to update the model" |
| Forward / backward (前向 / 反向, forward / backward) | The two computation steps in learning. Forward: compute the model's judgment from the cards. Backward: work backwards to find how each parameter should change |
| Gradient (梯度, gradient) | The result of the backward pass: which way and by how much each parameter should change. "Receives no gradient" means this part of the parameters gets no signal at all about how to change; "gradient explosion" means these numbers become abnormally large, which can ruin the model |
| Synchronizing gradients / sum / reduce (同步梯度 / 求和 / 归约, reduce) | After several training processes each compute their gradients, add them together and then change the model |
| Learning rate (学习率, learning rate) | How big a step each update takes. Large is fast but easily chaotic; small is steady but slow |
| Batch / batch size (批次 / 批量, batch) | A small batch of deals taken for one computation; batch size is how big that batch is |
| One update (一次更新, update) | Play a batch of deals plus update the model once, counted as one step. One update is now about 65,000 decisions |
| Decisions (决策数, decisions) | How many times the model has played a card in total, used to measure the amount of training |
| Seed (种子, seed) | The starting point of the random numbers. Train once with each of several seeds to see whether a result is just luck |
| Entropy (熵, entropy) | How "random" the model's play is. Too low means the model fixed its play too early |
| Segment / slice (段 / slice / segment) | A cluster job runs at most 24 hours, so a long training is cut into segments (up to and including the first segment on November 27 each segment was 12 hours, 24 hours after that) |
| Automatic resubmission (自动续交) | After a segment finishes, the script submits the next one to the queue system by itself, until enough updates are done or a `STOP` file appears in the run directory |
| `STOP` file (`STOP` 文件) | Put this file in the run directory and training saves and stops, and does not resubmit the next segment either |
| Sync (同步, sync) | The training machine copies checkpoints and logs to the server's home directory. A stalled copy stops training |
| Checkpoint (检查点, checkpoint) | A saved model file (`.pt`) |
| Resume / cold start (续训 / 冷启动, resume / init) | Continue from where it last stopped, or start a new line from some checkpoint |
| Converted by equal GPU time (按同样显卡时间折算) | The widened version trains fewer decisions per second, so an old model's matching checkpoint is found by "the same number of GPU hours used" for comparison; this is a conversion, not a measurement |
| History cache (历史缓存, KV cache) | Store the play records already read so the next step does not recompute them |
| Throughput (吞吐, throughput) | How many decisions can be processed per second |
| Compute precision (计算精度, FP32, TF32, BF16) | How many digits each number keeps when computing. FP32 is the finest; TF32 makes matrix multiplication faster and slightly coarser, approved by the owner on December 5 and used in training since December 6 (checked: the chosen plays hardly change); BF16 and FP8 are coarser and are not used |
| Non-finite (非有限, non-finite) | The computation produced "infinity" or "not a number", which means something went wrong, and training stops |

## 4. Evaluation (评测)

| Term | Meaning |
|---|---|
| Duplicate / same-deal evaluation (复式 / 同牌评测, duplicate) | Play the same deal twice with the two sides swapping seats, cancelling out the luck of the draw. When two models both play the same set of deals, subtracting deal by deal gives the "same-deal difference", which has a smaller error |
| Deal / leg (副 / 腿, deal / leg) | One dealt hand is called a deal; each pass in duplicate play is called a leg |
| Level difference / levels per round (级差 / 每局级数, levels per round) | How many more or fewer levels each deal gains on average; the main playing-strength metric. A positive number means we win |
| Paired comparison (配对比较, paired) | Two models play exactly the same deals and are compared deal by deal, which has a smaller error |
| Win rate / single-deal win rate (胜率 / 单局胜率) | The share of deals in which our side gets the 1st finisher (the first to play out all cards) |
| Voided deal (作废牌) | During evaluation the two sides' rules programs disagree on whether some move is legal, so this deal is not counted |
| Internal strength (内部强度) | Checkpoints play each other and a strength number is computed, without using an external opponent |
| Replay (重打, replay) | Replace one step in a record with another play, play everything else as before to the end, and see what this step is worth |
| Confidence interval (置信区间, e.g. [0.17, 0.46]) | At 95% confidence, the true gap lies within this range. An interval that crosses 0 means the two cannot be told apart |
| External yardstick (外部尺子) | Duplicate play against DanLM. The random seed of the standard deal set is 2026111001, 20,000 deals in all; the quick check uses its first 4,000 deals. Earlier reports used other sets of 4,000 deals (seeds 20260929, 20261020, 20261104); different sets can be compared only roughly |
| Internal yardstick (内部尺子, `lineage_eval`) | Two of our own checkpoints play each other for 2,000 deals |
| Botzone | An online AI match platform on which our model has a ranking |
| Search (搜索, search) | While playing, briefly look a few steps ahead before choosing the play, without changing the model itself |
| Search distillation (搜索蒸馏) | Teach the model the benefit of search so it plays well without searching. Only planned, never done |
| Determinization (确定化, determinization) | In search, first randomly guess the others' hands, then look ahead on the guessed deal |
| Sampler (采样器, sampler) | The method used in search to "guess the others' hands"; `uniform` guesses uniformly at random, `belief` uses the model's guess |
| Trigger (触发条件, trigger) | In which situations search is switched on |

## 5. Guandan rules terms (掼蛋规则用语)

| Term | Meaning |
|---|---|
| Tribute (进贡) | From the second deal on, the losing side hands over the biggest card in hand (not counting the heart level card) to the winners |
| Return tribute (还贡) | After receiving the tribute, the winner gives back to the other side one card from 2 to 10 that is not a level card |
| Tribute refusal (抗贡) | When the losing side together holds two big jokers, this deal has no tribute |
| Level card (级牌) | The rank currently being played is the level card, and it is bigger than A |
| Wild card / heart level card (配子 / 逢人配) | The heart level card, which can stand in for other cards |
| Wild card declared small (配子报小, `pure_wild_declarations`) | When playing a single wild card or a pair of wild cards, declare them as a card smaller than the level card so the partner can take over. Allowed by our rules since November 29 |
| Full action set (完整出法集合) | Every legal way of playing a hand is offered to the model to choose from, including different suits and the same cards declared differently; only plays the rules cannot tell apart are merged. Before November 29 the model could choose only some of them |
| Trick / lead (墩 / 领出) | A trick is one round from one player playing first until everyone passes. The lead is the first play of the trick |
| Showing the jokers (亮王) | In tribute refusal it is public who holds the two big jokers; since November 29 the model can see "who showed the jokers" |

## 6. Research diagnostics terms (研究诊断用语)

| Term | Meaning |
|---|---|
| Habit (习惯, habit) | An opponent's fixed play tendency. The project hopes the model can read an opponent's habit from the history and exploit it |
| Style (风格, style) | Artificially set different play tendencies, used to create a variety of opponents |
| Swap history / SWAP test (换历史 / SWAP 测试) | Replace the history of previous deals with other deals and see whether the model's decisions change. If they do not change, the model is not using the history |
| Probe (探针, probe) | A small separately trained predictor used to check whether the model stores some piece of information internally. If it can predict it, the information is inside. Not the same thing as "behavior probe" |
| Ideal observer (理想的观察者) | A hypothetical referee who knows in advance how each possible opponent would play, and from the cards played works out which one is most likely. Used to estimate whether the information is sufficient and how much there is |
| Baseline / control (基线 / 对照, baseline) | The group without the new change, used for comparison |
| Arm (臂, arm) | One group of configuration in a comparison experiment; for example "history cache on" is one arm |
| Training set / validation set (训练集 / 验证集) | Practice problems and unseen exam questions. If the practice problems are all right and the exam gets worse, it is rote memorization |
| Value noise (估值噪声) | Estimating "how much this play can win" from a limited number of lookaheads; with too few of them the estimate bounces up and down, and may lead to a wrong choice |
| Brier score (Brier 分数) | A prediction accuracy metric; smaller is more accurate |
| one-hot saturation (one-hot 饱和) | Attention stares at one position and ignores all the others, which usually means learning has gone wrong |

## 7. Machines and cluster (机器和集群)

| Term | Meaning |
|---|---|
| Velocity | The University of Waterloo's GPU server. It originally had 4 L40S cards and 3 can be used now, one of which is occupied by others for long periods, so only one 2-card job can run at a time; free to use |
| L40S / 4090 / 5090 | Different models of NVIDIA graphics cards |
| Vast, RunPod | Platforms that rent graphics cards by the hour; both are paused now, and renting requires the owner's approval first |
| rank / training process (rank / 训练进程) | The several programs training together, each called a rank |
| MPS | An NVIDIA feature that reduces queueing when several processes share one graphics card |
| Slurm | The queue system on Velocity. A job queues first and is given graphics cards only when its turn comes |
| Job number (作业号, e.g. 22151) | The number Slurm assigns to each submitted job |
| nice / priority (nice / 优先级) | The larger the nice value, the further back the job queues |
| Dependency (依赖, dependency) | Make one job wait until another job ends successfully before starting |
| ECC error (ECC 错误) | A storage error the graphics card memory detects by itself. An "uncorrectable" one means the card can no longer be used |
| NumPy | The basic numerical tool in Python. The Botzone platform has only this and no PyTorch used for training, so the card-playing program there has to be written separately |

## 8. Words for developers and AI: training and speed-ups (给开发者和 AI 的词：训练和提速)

The owner can skip this. By design, speed-up methods change only how the computation is done, not the result.

| Term | Meaning |
|---|---|
| logp / log probability (对数概率) | The logarithm of the probability with which the model picks a card. When comparing whether two algorithms compute the same thing, this number is often compared |
| ratio | The ratio of the probabilities that the new model and the old model at play time give to the same choice; PPO uses it to control how much to change each time |
| DDP | PyTorch's multi-process training method |
| Migrate (迁移, migrate) | Convert a checkpoint of the old architecture into a format the new architecture can read |
| SDPA / math version (SDPA / math 版) | PyTorch's function for computing attention; math is one of its algorithms, used in the backward pass of training (for the reason see the October 14 failure record) |
| Causal (因果, causal) | When reading history, each step can see only what comes before it |
| Paged cache / page span (分页缓存, paged cache / page span) | Cut the history cache into fixed-size pages to manage it and save GPU memory; page span means computing only the pages actually used |
| Triton paged attention (Triton 分页注意力) | Read the paged cache directly with a self-written GPU program, which is faster |
| decoder K/V cache (decoder K/V 缓存) | Also cache some intermediate results of the private part |
| Compact projection (紧凑投影, compact snapshot projection) | Merge part of the computation of snapshot opponents into smaller matrix multiplications |
| Batched snapshot calls (合并快照调用, batch snapshot policies) | Compute several snapshot opponents together rather than one by one |
| Pinned memory (固定内存, pinned) | Host memory that the operating system will not move, which makes moving data to the graphics card faster |

## 9. Words for developers and AI: checks and experiment management (给开发者和 AI 的词：检查和实验管理)

The owner can skip this.

| Term | Meaning |
|---|---|
| Gate (门禁, gate) | A set of automatic checks before formal training or before adopting a change. If the numbers do not match, or speed or GPU memory falls short, it is not let through |
| Frozen replay (冻结回放, frozen replay) | Play the same set of deals with the same model and the same random seed, with and without an optimization, and compare whether the probabilities computed on the two sides agree |
| Cold / long prefix (冷 / 长前缀, cold / long) | Cold: compare from the start of a new deal; long prefix: first play many moves and compare when the history is already long |
| Bitwise identical (逐位一致, bitwise) | Every binary bit of the two results is the same |
| Tier 1 / Tier 2 | Acceptance levels for a change. Tier 1 requires bitwise identical results; Tier 2 requires only agreement within floating-point rounding error and an unchanged play distribution |
| ULP | The smallest gap that a floating-point number can represent. A difference of 1 ULP means "rounded differently" and is not a real difference |
| parity test (parity 测试) | Check whether two implementations (such as CPU and GPU, cache on and off) compute the same result |
| Smoke test (冒烟测试, smoke) | Only confirm that the program runs from start to end without errors; does not test quality |
| Preflight (预检, preflight) | A small-scale check before the formal run starts |
| Fingerprint (指纹, fingerprint) | A checksum computed over a model output or a file, used to confirm it was not changed by accident |
| Source identity / SHA-256 (源码身份 / SHA-256) | A checksum computed over the source package or scripts, used to confirm that what runs remotely is this local copy |
| Receipt (回执, receipt) | The record left when a job is submitted: job number, submission time, file checksums |
| Kit (套件, kit) | A set of scripts, source and configuration packaged and uploaded to the cluster |
| Fallback (回退, fallback) | When a new configuration falls short, automatically switch to a conservative configuration and try once more |
