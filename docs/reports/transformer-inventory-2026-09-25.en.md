[中文](transformer-inventory-2026-09-25.md) | **English**

# Transformer self-play implementation inventory (updated 2026-09-25)

This page is updated according to this round of plan discussion and replaces the old inventory ("first imitate the MLP offline, then enter RL").
The current plan follows [DESIGN.md](../DESIGN.md) v0.6, and the execution order is in
[STAGE_C_TODO.md](../archive/STAGE_C_TODO.md) T0--T8. This page records only implementation boundaries;
the plan update is not written up as completed training or improved playing strength.

## Settled direction

- The standard history Transformer starts from random parameters and goes straight into self-play reinforcement learning.
- The four seats in training use only the current Transformer and its past versions; the old MLP is used only for independent evaluation.
- The actor, critic and action head are all re-initialized; no old weights, old training logs, imitation labels,
  MLP opponents/partners, frozen M1 candidate ranking or KL regularization toward the old MLP are used.
- The public history of the whole match is kept in its original order; a seat's own private information queries the public representation separately.
- The looped decision module is an experiment, compared against an ordinary history Transformer that is also trained from scratch.
- Next-public-event prediction is optional, and its data comes only from the new Transformer's self-play. Human thinking time is considered last.

## Reusable code and gaps

| Component | What is reusable now | What the new route still has to complete |
|---|---|---|
| `VecEnv` and `drain_public_actions()` | Game identifiers, ordered public actions, tribute and automatic-pass events | The new collector consumes the full stream; define deal/match boundaries clearly; verify equal event semantics across all evaluation backends |
| `train/belief_model.py` | Structure of the causal public stream and the private query | Reuse the structure, but do not load historical belief weights; connect it to real policy RL |
| `train/history_cache.py` | Single-environment, prefix-by-prefix reference implementation | Batched, multi-model and cross-deal cache; rebuild after weights are published; four seats with different snapshots must not share an encoding by default |
| `train/logs.py` | 186-dimension base token; schema 3 adds candidates and action metadata | New training-source manifest, full prefix references; separate visible fields from supervision/diagnostic metadata |
| `train/behaviour_probe.py` | Prototype of offline BC/NTP, candidate and vocabulary-head diagnostics | Not an entry point for the new RL and not an admission gate; its weights and old data are not carried over to the new policy |
| `train/policy.py`, `train/ppo.py` | Reference implementations of segmented probabilities, PPO/GAE, checkpoints, etc. | Remove M1 initialization, reference KL, top-k/union reference scoring and the old league source from the new training path |
| `train/rollout_buffer.py` | Own storage, trajectory returns and the old PPO data structure | Raw event stream, plus per row env/match/round/seat/prefix/weight version/loop count; the learner recomputes the causal prefix |
| `eval/policies.py` and the arenas | Old model loading and paired evaluation | New checkpoint type, a notification for every public action, match reset; the ordinary position interface is not enough to evaluate a history policy |
| Abstract vocabulary prototype | `gd.NUM_ABSTRACT` and candidate metadata | Coverage from the vocabulary to concrete cards must still be verified independently; the first version scores all canonical concrete candidates to avoid this dependency |

The above is a workspace inspection, not a statement that code developed in parallel has passed tests. When the implementation status is updated, attach the specific
code, tests and run evidence. Changes to the existing offline probes may be kept as diagnostic tools, but they should no longer drive the main route.

## Information boundary

`PublicActionEvent.forced` is true when only pass is legal in the engine, which may expose information about other players' hands.
An automatic pass must itself enter the history, but this reason flag cannot be fed directly to the actor; a voluntary pass and a forced pass
that are indistinguishable from outside should be encoded as the same public event. The flag can serve as metadata for selecting training targets or for diagnostics.
Likewise, do not put other seats' candidate lists, private tribute features or the real remaining hands into the public stream.

The round-end boundary can be built from the engine result; cards revealed at the end of a deal enter the history only if the rules and the actual observation interface allow it.
The training simulator being able to see hidden cards does not make them public.

## Next deliverables

1. T1: a brand-new actor/critic and candidate head, with an initialization and save/load path that needs no old checkpoint.
2. T2: whole-match sequence rollout and PPO recomputation; confirm that the win/loss gradient reaches the history encoder.
3. T3: connect history evaluation first, so that the MLP comparison and full-match evaluation can be trusted.
4. T4--T5: bounded self-play trial runs on a remote GPU and a fixed-MLP learning curve; the local machine only does tests and limited pipeline checks.
5. T6: add the looped decision module to the same pipeline. Test the number of loops covered by training, latency and playing strength,
   and compare against the ordinary Transformer with training and inference budgets matched.
6. T7--T8: self-play NTP/history ablation, multiple seeds and the final independent test.

For the first version, tribute and return tribute keep the existing fixed heuristics, identical across experiments; they are not a teacher or opponent for the play phase.
The critic may reuse the network construction code, but it must be randomly initialized and trained on the new self-play data.
Resource scale, budget, the actual CLI and completion evidence follow [TRAINING.md](../TRAINING.md);
the old MLP throughput and offline imitation loss cannot be taken as a promise of gains for the new route.
