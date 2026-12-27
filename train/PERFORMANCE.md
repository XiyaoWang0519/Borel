# Training performance options

Use this reference for implementation details, compatibility and fallback
behavior. For the active switches, check the [formal recipe](../docs/TRAINING.md#3-the-live-recipe)
and the run manifest. See the [training map](README.md#files),
[measurement tools](../bench/README.md) and [speed results](../docs/topics/training-speed.md).

| Area | Options and implementation |
|---|---|
| Memory and inputs | [Allocator cache](#reusing-the-cuda-allocator-cache) · [Host packing](#packing-binary-decisions-on-the-host) · [Public context](#compact-public-context-indices) · [Summary pages](history_summary_pages.py) |
| Multiple ranks | [IPC sums](#ordered-ipc-sums) · [Frozen weights](#sharing-frozen-candidate-weights) · [Shared Adam](history_shared_adam.py) |
| Saving | [Periodic checkpoint copies](#periodic-checkpoint-copies) |
| Inference | [Merged grid and router](#merged-grid-and-router-graph) · [Seat review](#seat-review-launch-settings) · [Decoder graph](history_decoder_graph.py) · [Summary graph](history_summary_graph.py) |
| Learning | [Adam replay](#fused-adam-replay) · [Prefetch](#learner-input-prefetch) · [Small attention](#small-attention-products) · [LayerNorm](#parallel-layernorm-gradients) |
| Candidates | [Feedback](#candidate-feedback) · [Residual and gate](#candidate-residual-and-gate) · [Feed-forward](#candidate-feed-forward-activations-and-gradients) |

## Reusing the CUDA allocator cache

`--rollout-adaptive-trim` (resume with `--resume-set rollout_adaptive_trim=true`)
checks device-wide free memory at the two existing allocator boundaries
after collection and learning. With more than 20% free it keeps reusable
blocks. Otherwise it runs the ordinary trim. Enable this only with trimming
active, either explicitly or through merged inference. It defaults to off.
Each `cuda_trim` record includes the device capacity and free bytes observed
before the decision and whether reclamation was skipped. Another rank on
the same device can affect these readings. The check cannot guarantee
headroom for a future update. Monitor the peak with a full population and
test recovery before extending a run. The option never releases live pages,
changes optimizer state or evicts a policy.

`--ddp-coordinated-trim` optionally coordinates the after-learning decision
across IPC ranks sharing a GPU. It requires `--rollout-adaptive-trim`.
After synchronizing the learner, ranks exchange free, total and idle bytes
over Gloo. At or below 20% free on any peer, the rank with the most idle
bytes on that device releases unused blocks first. If the measured free
space still does not exceed 20%, its peers release theirs too. The record
adds `first_rank`, `free_after_first` and `fallback`. This has a collective
cost even when no release is needed. Single-process jobs, one IPC rank
per device, the host gradient backend and the after-collection decision
keep the ordinary adaptive behavior. Both options default to off.

## Packing binary decisions on the host

`--rollout-host-bytes` (resume with `--resume-set rollout_host_bytes=true`)
converts the engine's binary observation and legal action arrays to the
existing byte storage format once, before gathering rows for inference and
learning. The default defers conversion to the two gathers. Each destination
owns its storage. Action order, all suits, the FP32 network inputs and the
separate critic-only hidden counts are unchanged. This option also packs
rows with no policy decision, so measure the net effect on actual deals.

## Compact public context indices

`--rollout-summary-graph` optionally replays the two-layer public round
summarizer on CUDA. It preserves the span of model identities and the number
of rounds per identity. Only masked time positions are padded, from 65–128
positions including BOS up to 128. Each new shape is checked bitwise against
eager evaluation on its first call. A difference disables replay for that
shape. All shapes share one caller stream and graph memory pool. The limit
is 32 graphs per stack, 16 slots, 4 entries per slot and 32 total padded
entries per call. Larger, gradient-enabled and off-stream calls use eager
evaluation. A table resize discards the graphs. The flag defaults to off
and is also available as `--resume-set rollout_summary_graph=true`.

`--rollout-summary-pages` adds direct public page reads and writes to
that graph option on L40S with PyTorch 2.11.0+cu128 and Triton 3.6.0.
It needs the snapshot decoder cache, three decoder layers, a 128-wide
grid and the standard 64-token pages. Only 65–192 positions are eligible,
in two width buckets of 128 and 192. Each bucket holds at most 48 graphs.
The implementation restricts the slot span, entries per slot and actual
length to the tested layouts. With one slot, padding across 1,440 rows
of the cross-attention projection can change the FP32 result and is
excluded. On a new shape the ordinary calculation at the actual event
length supplies all writes. An asynchronous bit check compares every
active summary, decoder and grid projection before enabling direct writes.
Only one stream may use a graph. In-place slot updates remain visible,
table relocation drops the graphs and pool growth never invalidates a
captured pointer. The default is off. Resume with
`--resume-set rollout_summary_pages=true` and the preceding graph option.

`--rollout-compact-context` (resume with `--resume-set rollout_compact_context=true`)
is off by default. With Triton paged attention, four summary tokens and
sixteen summary slots, the retained summaries fit on a single 64-token page.
Upload the current round number, length and public page ids per stream. A CUDA
kernel expands the indices for the initial token, chronological summaries,
current events and zero padding. Each call uses the current page assignment.
Contexts over 1,024 positions and pools with other page sizes use the host path.
The switch affects neither the page contents nor the learner.

## Ordered IPC sums

`--ddp-fused-local-sum` (resume with `--resume-set ddp_fused_local_sum=true`)
is off by default. With the IPC backend, each device leader can sum the
local FP32 gradient vectors directly into its accumulator in a single pass.
Two ranks use an out-of-place addition. Three or four use Triton. The order
of additions, the active-rank count, both process barriers and the inter-GPU
NCCL step stay the same. Other group sizes keep the ordinary local sum.
The flag has no effect on single-process training or the Gloo backend.

`--ddp-overlap-router` (resume with `--resume-set ddp_overlap_router=true`)
is a separate experiment for IPC on one or two GPUs, with the four-round
384-wide IEEE FP32 router. It does not enable the padded learner graphs.
For a single backward, a temporary parameter hook checks that the entire
router interval has gradients. A worker waits for the local copy and reduces
that interval while the main stream finishes backward. An unused parameter,
a different autograd order or multiple microbatches defer the copy to the
end of backward. Every rank participates in both sums in the same order,
including padding ranks. The count is carried once in the second sum. Both
sums finish before the normal per-rank division, clipping and Adam step.
`router_reductions` counts early, deferred and padding cases cumulatively
since process start. Single-process and Gloo jobs do not use overlap.

With `--learner-adam-graph --ddp-shared-adam`, training on multiple IPC ranks
per GPU first performs one ordinary paired optimizer step per learning
interval. Before the next step it checks the FP32 bits of the parameters,
Adam moments and counters against the local leader. It then shares their
storage only until learning ends. Each rank still reduces and clips its own
averaged gradient and checks for nonfinite norms. A device leader performs
the paired step and synchronizes before any peer can read those parameters
again. The original per-process storage is restored before a new collection
or checkpoint. A mismatch aborts the job. Optimizer hooks during sharing,
nonstandard state and changing optimizer settings are unsupported.
Use `--resume-set learner_adam_graph=true --resume-set ddp_shared_adam=true`
on resume. Sharing is off by default and inactive with Gloo, a single
process, or any GPU with only one rank. Do not combine it with
`learner_cuda_graphs`, whose persistent captures require fixed model storage.
The per-rank Adam counters distinguish
local eager calls, graph replays and steps received from another rank.

## Sharing frozen candidate weights

`--ddp-shared-router` is an independent storage option for IPC with multiple
ranks per GPU. It needs the joint grouped FP32 router and
`--rollout-router-columns`. A frozen CPU actor is verified against its saved
weight digest before reuse. Ranks on the same device share the 52 projection
matrices of each matching snapshot. Each process has its own current-policy
position, local slot map, biases, observations and public caches. The logical
slot and candidate order is unchanged. Changing the device allocation drops
the captures that reference it. One process or any device with a single
rank leaves the collector in its regular mode.

The ordinary per-process `snapshot_heads.bytes` count excludes the shared
allocation. Count `snapshot_heads.shared_matrix_bytes` once per GPU. The
corresponding capacity includes reserved learner positions and unused
headroom. This optional cache is rebuilt after a restart.

`--rollout-reserve-slots` (resume with `--resume-set rollout_reserve_slots=true`)
sets a storage floor of 24 positions for the local stacked tables and, if
enabled, the shared projections. It requires the grouped graph and defaults
to off. It spends device memory early to reduce table moves and graph
recaptures as snapshots appear after a restart. The first slot write still
allocates the tables. They can grow beyond 24 and shrink back to that floor.
The setting does not create population members, change their selection, or
keep retired slots live. Check device headroom with all ranks active.

## Periodic checkpoint copies

The opt-in `--checkpoint-copy` (or `--resume-set checkpoint_copy=true`) serializes
the periodic save once. Rank zero first publishes `latest.pt`, then streams
those same bytes into the numbered checkpoint. Each file has its own storage,
file sync, atomic rename and directory sync. If the second write fails the
trainer reports the error and the complete latest file remains usable.
Both files represent one instant, including the elapsed time in the payload.
Final saves, cadence, optimizer state and multi-rank barriers are unchanged.
Budget disk space for both copies and always stage both to persistent storage.

With `--checkpoint-copy --checkpoint-overlap`, the writer rank takes a private
CPU snapshot at the same boundary and writes both files in one background
thread. The next update can run while the files are published. Its end waits
for completion and propagates write errors. The writer also drains on stop,
exception and normal exit before the final synchronous save. Keep enough host
memory for one staged checkpoint plus both training and serialization buffers.
Resume with `--resume-set checkpoint_overlap=false` to return to synchronous
copies. Old checkpoints default to synchronous saves. The periodic file may
appear during the following update. Include one more interval after that
update or time through the final save when comparing cost.

## Candidate feedback

`--candidate-tiled-feedback` (resume with `--resume-set candidate_tiled_feedback=true`)
splits the feedback queries into disjoint groups of 16. The original sorted
owner array identifies overflow blocks without a new sort, CPU synchronization
or any change to candidate order. Each candidate still attends to all eight
slots. Only the query axis is split. Backward retains its original reduction
order. Requires grouped Triton inference, IEEE FP32, eight heads, eight slots
and width 384. The switch is off by default. It applies to the learner,
live grouped collection and replay of the merged graph.

`--candidate-split-report` (resume with `--resume-set candidate_split_report=true`)
parallelizes the opposite direction on the gated L4 and L40S stack.
Each 64-candidate tile computes scores independently. One-tile decisions
finish in the same kernel. Longer decisions update the running maximum,
denominator and value sum in their original order. The final offset bounds
the live owner array on graph replay, including a shorter batch following
a longer batch. No new information or parameters enter the router. The
temporary score and maximum arrays occupy at most 48.75 MiB per call.
The option defaults to off and requires the same router geometry and
grouped inference as tiled feedback. More than 1,024 decisions, more than
131,072 candidates and unrecognized layouts use ordinary report attention.
The backward implementation is independent of this choice.

`--learner-candidate-partials` (resume with `--resume-set learner_candidate_partials=true`)
splits backward in both directions of the router. Independent candidates
write their gradients and the coefficients needed by the shared board.
The board reduction consumes the original blocks of 64 in order, including
the last partial block. It requires the same FP32 Triton dimensions and is
independent of tiled feedback and merged collection. Scratch storage per
backward call is at most 64 MiB. Above 131,072 candidates the original
backward processes the entire batch. Inference is unchanged. Default off.

## Merged grid and router graph

`--rollout-router-columns` (resume with `--resume-set rollout_router_columns=true`)
packs the common 384-wide router matrices with adjacent output columns in
the stacked inference copy. A slot rewrite transposes the storage once.
The grouped Triton kernel already accepts explicit strides. The parameter
shapes, total weight bytes, optimizer and checkpoint format stay the same.
The switch applies to both ordinary grouped calls and CUDA replay. It requires
IEEE FP32 grouped inference with eight slots and eight heads, and defaults
to off. Non-grouped inference cannot use a stack packed this way.

For an eight-slot, 384-wide FP32 grouped router,
`--rollout-grouped-tiles` selects 128-row candidate blocks inside the router
and wider columns for large board projections. The action tower retains
its original 64-row blocks. The same per-slot boundaries apply
both inside and outside graph capture. This switch changes neither the
learner nor the order and contents of the candidate rows.

`--rollout-append-graph` applies only to compact public-history appends on
CUDA. It requires IEEE FP32, the grouped snapshot encoder, Triton paged
attention and cached public projections for the decoder and grid. Page
assignment, round boundaries and summary writes stay outside the graph. A
fresh page map and new event rows drive each replay. Only live destinations
can be written. Page 0 stays untouched. A new pool allocation or weight
table requires a new capture. Ordinary appends handle oversize calls
(over 640 events, 160 streams, 64 new events per stream, a 256-position
span or 32 consecutive slot groups) and all noncompact calls.

`--rollout-decoder-graph` packs each layer's query and three relative
projections on a slot write. Each replay reads the current private state,
seat, round and prefix, along with indices into the existing public page
pool. It writes no public cache. Only the standard three-layer, four-query,
IEEE FP32 Borel 2 decoder and 1024/2048 residual trunk are eligible. The
ordinary decoder handles one-slot calls, layouts below 96 or above 128
decisions, fewer than 40 rows per padded slot, over 32 slots, shared streams
and contexts over 160 positions. Page-pool or parameter reallocation requires
new capture. Check `snapshot_heads.decoder_graph_replays` to verify coverage.

The separate `--rollout-rank-graph` option packs the 16 tokens of each
private hand into the real row order for the four-layer, 192-wide, eight-head
Borel 2 rank encoder. It requires `--rollout-grouped-router`, 1,024 private
outputs and IEEE FP32. Dense and heavily padded calls use separate CUDA
graphs. Both read the live weight table, refresh every row and clear private
scratch after returning real outputs. A resize or invalidation discards both
graphs. Calls outside 96–128 rows or over 32 groups fall back. The dense
graph additionally requires at most 12 slots, at least 48 rows per padded
slot and at least 256 padded rows. No limits are placed on the legal actions.
The `snapshot_heads` counters include attempts, captures and replays.

`--rollout-early-ranks` (resume with `--resume-set rollout_early_ranks=true`)
requires the rank graph, merged public encoder and cached decoder and grid
projections. It queues the hand reader for this decision on the same stream
before the host prepares the public pages. The public encoder takes only its
original cache and stream inputs. The decoder still waits for both results.
The order applies to fallback hand reads as well. Slot selection, random
draws, policy version and cache lifetimes are unchanged. This option is off
by default.

`--rollout-grouped-graph` (resume with `--resume-set rollout_grouped_graph=true`)
captures the merged grid and the four candidate rounds on CUDA. Use IEEE FP32,
`--rollout-grouped-router`, a private decoder and grid width at most 128.
The graph reads the same stacked weights as the ordinary grouped call. It
is released before any resize or invalidation. Each replay refreshes the
projection tiles, candidate spans, private inputs and public history. Only
the real logits go to the ordinary segmented softmax and sampler.

Each graph retains its real decision count to preserve board attention
geometry. It writes the final FP32 score products and bias separately.
Only the real candidate rows enter the final sum, since padding can change
the reduction order on small hands. The products are cleared after use.
Up to 16 decision counts share a private pool on one replay stream.
Larger or unsupported layouts take the complete ordinary grouped path. This
includes more than 128 rows, 8,192 candidates, 256 history positions or 32
groups, and shared or reordered streams. These are capture capacities, never
model limits. The `snapshot_heads` metrics count attempts, successful replays
and graph captures cumulatively, including across weight table resizes.
The graph reserves device memory per process. Verify peak use with a mature
opponent pool before increasing ranks per GPU. The switch defaults to off.

With `--rollout-short-graph`, calls with up to 5,120 candidates across the
batch can use eight additional captures indexed by the exact decision count.
They share input storage, the graph pool and the serial caller stream with
the regular graphs. Once the short cache fills, new shapes follow the regular
path. Check `short_graph_captures` and `short_graph_replays` in
`snapshot_heads` for use. Both are subsets of the corresponding graph totals.
The option requires `--rollout-grouped-graph` and defaults to off.

`--rollout-fused-readout` gathers each action's five rank vectors directly
into a 384-wide FP32 sum. The rank counts, indices, weights, mask, normalization
and gate stay unchanged. This option applies only to the merged CUDA graph.
It defaults to off. Each new graph checks the full readout bitwise on the
warmup input before capture. A mismatch selects the original gather and sum
for that graph. Monitor `readout_checks`, `readout_rejected` and
`readout_replays` in `snapshot_heads`. The learner keeps its embedding bag.

Two independent experiments apply only during merged graph inference.
Both default to off and support `--resume-set`.

- `--rollout-live-norm` checks the last candidate offset on device. A
  LayerNorm program beyond the current batch returns immediately. The
  partial final block still does the same per-vector arithmetic.
- `--rollout-fused-residual` keeps the residual and channel gate inside
  the two final candidate projections of each discussion round. One
  matrix tile always belongs to one policy. Bias and gate use the
  logical policy slot even when the weight matrix is shared. This avoids
  expanding all four gates over every padded candidate. The two branches
  of CUDA `lerp` retain their separate FP32 rounding. This path requires
  four 384-wide rounds on L40S or L4 with PyTorch 2.11.0+cu128 and
  Triton 3.6.0. The separate `--learner-candidate-gate` controls PPO.

Switching either option invalidates existing router captures. Oversize
layouts still use the ordinary grouped path with every legal candidate.

## Seat review launch settings

`--grid-review-shared` (resume with `--resume-set grid_review_shared=true`)
computes the eight width-128 query-key scores once per block of 16 public
events within one decision. Four independent masked softmax reductions keep
the start token and the acting seat's relative position in each readout.
The four-warp forward uses IEEE FP32 in the learner, ordinary rollout and
merged actor, including captured graphs. It shares no state between
decisions or discussion rounds. The original and partials backward passes
use the same saved normalizers as before. This option defaults to off and
requires the width-128 Triton review path.

`--grid-review-four-warps` (resume with `--resume-set grid_review_four_warps=true`)
selects four warps instead of eight per Triton program for width-128 grid
reviews, including the merged snapshot path and learner backward pass. It
requires `--candidate-router-triton` and enabled grid reviews. The query and
history tile sizes, ordered context reductions, seat masks and public cache
stay unchanged. The option defaults to off. Run `tests/test_history_grid_kernels.py`
on the target CUDA stack to check both cached reads and gradient parity.

`--learner-review-partials` (resume with `--resume-set learner_review_partials=true`)
is an independent opt-in backward pass for the same review shapes. It saves
the score and value derivatives while computing the query gradient, then
sums the contributions in original decision order for each public context.
There are no atomics. An invocation requiring more than 64 MiB of temporary
FP32 storage takes the existing path that recomputes the derivatives.
Collection, grid initialization and the public cache are unaffected.

`--learner-grid-init-partials` (`--resume-set learner_grid_init_partials=true`)
uses a similar split in the initial eight history reads. This path retains
probabilities and score gradients, then computes the value gradient inside
the ordered reduction. It has the same 64 MiB scratch limit and no effect on
collection. Neither option adds fields to a public cache or model weights.

## Fused Adam replay

The separate `--learner-clip-graph` switch (resume with
`--resume-set learner_clip_graph=true`) captures the existing FP32 clipping
calls and encoder diagnostics after one warm-up step. IPC gradients retain
their original views. Other gradients are staged once and can feed Adam
replay directly. A changed gradient mask, missing network or replaced IPC
view uses ordinary clipping for that step. Check `clip_graph_counts`. Both
the host check for finite gradients and the optimizer run outside this graph.

`--learner-adam-graph` (resume with `--resume-set learner_adam_graph=true`)
requires `--fused-adam` on CUDA and IEEE FP32. After the first real step of
each update, capture both optimizer calls once on a side stream. Each replay
follows the usual reduction, clipping, statistics read and finite check.
Optimizer state, step counters and parameters stay at stable addresses from
capture to last replay. With device sharing the switch to IPC storage
precedes capture.
The shared GPU reducer supplies fixed gradient views. Other trainers copy into
private inputs, costing up to one extra gradient buffer. Changes to the set of
active gradients, parameter groups or attached optimizer hooks force eager steps.
Inspect `adam_graph_counts` in the metrics. The graph lives only inside one
`learn()` and assumes the trainer owns optimizer and tensor storage throughout
that call. No graph state is serialized. This switch is independent of learner
forward/backward graphs and defaults to off.

## Learner input prefetch

`--learner-reuse-labels` (resume with `--resume-set learner_reuse_labels=true`)
computes each completed Play row's opponent response and next trick leader
once per update. Subsequent epochs gather those two integer targets in their
own shuffled order. The learner drops the tables before returning from
`learn()`, including on error. They never enter collection, public history
caches, checkpoints or actor features. The switch is off by default.

`--learner-prefetch` (resume with `--resume-set learner_prefetch=true`) packs
the first chunk of the next local minibatch immediately after submitting
backward. With `GUANZERO_PINNED_UPLOAD=1` host preparation can overlap queued
GPU work. The transfer stays on the learner stream. This uses a single
additional packed input, never retains it across epochs or updates, and
skips padding on ranks without local rows. Inputs contain only finalized
rollout data and labels. Both networks, their targets, global moments, clipping
and optimizer steps keep their original order. The option defaults to off.

## Small attention products

`--learner-small-attention` is off by default. Resume with
`--resume-set learner_small_attention=true`. The kernels read the strided V
view of the projection and write token-major output directly. There are
separate accumulation orders for the two forward products and their four
derivatives. Bias assembly, scaling and softmax stay in PyTorch.

The implementation targets L40S and L4 on PyTorch 2.11.0+cu128 and Triton
3.6.0 with IEEE FP32. Other stacks reject the opt-in. Batches outside
128–512 decisions, unrecognized shapes or layouts, and inference without
gradients use the ordinary products. Preserve the stack guard when changing
libraries or kernels. Recheck the forward pass, all gradients and the
optimizer on the deployment hardware before enabling it in a new recipe.

## Candidate residual and gate

`--learner-candidate-gate` combines the candidate FFN residual addition and
the channel gate, saving the rounded difference for the backward pass.
The per-channel weight gradient still uses the PyTorch reduction. This
first-order training option defaults to off. Resume experiments can use
`--resume-set learner_candidate_gate=true`. The implementation requires
the same FP32 stack as the small attention products and a 384-wide router.
It applies to contiguous candidate tensors with at least 4,096 rows.
Strided upstream gradients use PyTorch products to preserve the reduction
order. Other layouts, small batches, inference and the board use ordinary operations.

## Candidate feed-forward activations and gradients

`--learner-hidden-grad` fuses the IEEE FP32 multiplication by the second
weight matrix during backpropagation with the derivative of the in-place
LeakyReLU. Each candidate saves one write and one read of 1,536 floats.
The forward uses PyTorch by default. The independent L40S-only option
`--learner-hidden-forward` fuses the first projection with the bias and
LeakyReLU, avoiding another temporary of the same size. Both options
keep the second projection, parameter gradients and first input gradient
in PyTorch.
Both first-order options are off by default. They require the same library
versions as the gate, width 384 and a negative slope of 0.01. Use
`--resume-set learner_hidden_grad=true` and/or
`--resume-set learner_hidden_forward=true` for a controlled comparison.

The kernels handle 8,192 to 32,768 rows of contiguous learner inputs
with 16-byte alignment. On L40S, cuBLAS can accumulate shorter matrices
in a different order, including batches of 6,544 legal actions.
Strided and misaligned gradients fall back to PyTorch, as do small or unusually
large inputs, per-module hooks, frozen parameters, evaluation and sampling.
The board and merged snapshots keep their existing implementations.

## Parallel LayerNorm gradients

`--learner-head-stats` and `--learner-head-grad` are independent, off by
default and limited to the learner's rank encoders and candidate rounds.
Use `--resume-set learner_head_stats=true` or `--resume-set learner_head_grad=true`.
They select the Welford forward and the input gradient respectively for
aligned FP32 heads of width 16, 24, 32 or 48, with 8,192 to 4,194,304 rows.
Both follow the vector grouping of [PyTorch 2.11 CUDA](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L124-L277)
and its [aligned input gradient](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L433-L542).
The statistics path saves contiguous Q/K inputs for backward. Check peak
memory before increasing the number of ranks. Inference keeps native LayerNorm.

`--learner-parallel-norm` is an opt-in training implementation switch. For a
full checkpoint, use `--resume-set learner_parallel_norm=true`. The default is
off and absent from legacy configuration records. The rank encoders of both
networks and the actor's candidate rounds keep the selected forward pass and
input gradient. For 8,192 through 65,536 narrow heads (width 16, 24, 32 or
48), the affine gradients use parallel FP32 reductions in Triton. These match
the ordering of [PyTorch 2.11 CUDA](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L897-L962)
for these shapes. Run `tests/test_history_parallel_norm.py` when changing the
GPU stack. The training operation supports first-order gradients. It is
installed before optional learner graph capture. Other shapes, no-grad
inference, snapshot evaluation and exported players use the original paths.
