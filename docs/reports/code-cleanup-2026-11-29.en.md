[中文](code-cleanup-2026-11-29.md) | **English**

# Removing code that is no longer used (2026-11-29)

This is a record of a code cleanup. There are no new measurements, and nothing changed in the model, the rules engine or the training recipe.

## What was done

Starting from the entry points that are still in use, we followed the imports to find every file that is reachable. Files that are not reachable were deleted, together with the tests that covered only those files.

"Entry points still in use" means:

- Training: `train.history_ddp` and `train.history_ppo` (these are what runs on Velocity), `train.checkpoint_average`, and the old MLP's `train.dmc` (the CI preflight still uses it).
- Evaluation: `eval.danlm.arena`, `eval.danlm.batched_arena`, `eval.history_frozen`, `eval.lineage_eval`, `eval.paired`, `eval.crossplay`, `eval.record_games`, `eval.search*`, `eval.tribute*`, `eval.back_return_*`, `eval.private_attention_audit`.
- Playing side: `eval/botzone/`, `play/`.
- The OpenGuanDan ladder kept by the November 25 decision (`eval/ogd_ladder/`, `eval/ogd_adapter/`), and the DanZero-V1T baseline on Linux (`eval/v1t/`).
- The six speed-measurement tools whose usage is written in `docs/TRAINING.md` (`bench/history_arms.py` and others).
- The C++ rules engine, the Python bindings and the oracle were not touched.

## What was deleted

| Category | Files | Lines | Notes |
|---|---:|---:|---|
| One-off diagnostic scripts in `bench/` | 69 | 13,973 | Diagnostics that are finished (history memory, qknorm, public-history prediction and so on); their conclusions are in their own reports |
| Old MLP PPO/league training | 5 | 3,549 | `train/ppo.py`, `ppo_actors.py`, `league.py`, `opponents.py`, `rollout_buffer.py` |
| Old MLP critic and Q-boost experiments | 3 | 557 | `train/critic.py`, `q_boost.py`, `q_critic.py` |
| M2 belief/memory/tribute-learning experiments | 6 | 2,500 | `train/behaviour_probe.py`, `belief_experiment.py`, `belief_memory.py`, `memory_experiment.py`, `tribute.py`, `tribute_data.py` |
| One-off checkpoint conversion scripts | 2 | 1,210 | `train/history_sequence_migrate.py`, `history_fusion_migrate.py` |
| Evaluation scripts used only by the items above | 12 | 3,322 | `eval/collect_belief.py`, `collect_critic.py`, `critic_noise*.py`, `q_boost_*.py`, `exploiter.py`, `league_smoke.py`, `pruning_audit.py`, `style_coverage.py`, `history_habit_eval.py` |
| Old RunPod launch and experiment orchestration | 14 | 2,527 | `infra/runpod.py`, `watchdog.py`, `history_pilot.py`, `history_*_experiment.py`, `Dockerfile` and others |
| Old MLP training configs | 14 | 503 | The ones in `train/configs/` starting with ppo, league, b8, b9, b11 |
| Tests that covered only the items above | 56 | 8,051 | In addition, 10 test files had only the cases that used deleted code removed |
| `scripts/benchmark-paged-attention.sh` | 1 | 65 | The script it called was deleted |

In total 182 files were deleted. Code other than documentation went from 99,004 lines to 61,819, a reduction of 37.6%.

`scripts/preflight.sh` lost its `ppo` branch; only the DMC branch remains (that is the one CI uses).

## What was not affected

- Old MLP models can still be loaded and evaluated: B8, B11 (trained by PPO) and the M1 checkpoint were all actually loaded with `eval.policies.load_policy` after the deletion.
- Current Transformer checkpoints (the old main line u99200, and the large models u17465 and u35588) were loaded as well.
- Every remaining command-line entry point was run with `--help`.
- Python tests: before the deletion 2,061 passed, 2 failed (both depend on `.work` files that no longer exist on this machine, and test exactly the diagnostic scripts that were deleted) and 434 were skipped; after the deletion 1,586 passed, 0 failed and 430 were skipped.
- Three tests of the current training code had borrowed small helpers from deleted modules. They were changed to not depend on them and kept: `test_unsupported_large_paths_reject`, `test_cuda_habit_views_start_on_policy`, `test_split_habit_collected_log_probs_match_recompute`.

## Things to know

- **Scripts mentioned in old reports may no longer exist.** To read or run one, use the last commit before the deletion: `git show 767f7f9:bench/some_script.py`, or `git checkout 767f7f9 -- path` to get it back.
- **The source fingerprint changed.** The "same source" check when resuming training will treat this deletion as a source change (any commit does). Job 23390 queued on Velocity uses its own packaged source and is not affected; if this tree is used later to build a new package and resume, `--allow-source-change` is needed as usual.
- Historical documents (`docs/archive/STAGE_B_TODO.md`, `docs/archive/TRAINING_EVIDENCE.md`, `docs/archive/STATUS_HISTORY.md` and others) are kept as they were; the old paths inside them were not changed. The places in `TRAINING.md`, `DESIGN.md`, `PY_API.md` and `docs/archive/COMPUTE_GUIDE.md` that mentioned deleted files were updated.

## Why the deletion did not go further

Almost nothing idle is left in the remaining code: checking function by function, only about 44 lines are referenced by nobody, and about 315 lines are referenced only by tests. Going further would mean touching tools that still work (for example `eval/v1t/`, the attention audit, the six speed-measurement tools, the OpenGuanDan cross-check tool, and the old MLP's DMC training), and deleting all of them would reach only about 45%, so they were left alone.
