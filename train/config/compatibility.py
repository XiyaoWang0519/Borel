"""Old history run and architecture options accepted only at their inactive values."""
from __future__ import annotations

from typing import Any

# Rollout options removed in December 2026 (non-paged Triton KV cache, private
# CUDA graphs, decision graphs). Checkpoints saved before then still carry
# them; from_payload drops them when off and refuses a stored config that had
# one switched on. The budgets and the Triton minimum batch only applied to
# the removed paths, so any stored value is dropped.
RETIRED_SWITCHES = ("rollout_private_graphs", "rollout_decision_graphs", "rollout_triton_cache")
RETIRED_SETTINGS = ("rollout_graph_budget_mb", "rollout_graph_policy_budget_mb",
                    "rollout_triton_min_batch")
# Abandoned experiment options removed on December 9, 2026 (reduced-history
# window, planted-habit diagnostic, private Q/K norms and split fusion, shared
# router rounds, exploration floor, learning-rate decay, initialization from a
# checkpoint, in-process snapshot A/B, split rollout device, observation-mask
# warmup). Stored configs carry them at these values, which from_payload drops;
# any other stored value is refused. ``rollout_device`` "cuda" was the learner's
# own device in the old main line.
RETIRED_OPTIONS = {
    "window": (0,),
    "habit_pack": ("",), "habit_axis": ("lead_single",), "habit_strength": (1.0,),
    "habit_view": ("full",), "habit_init": ("",),
    "private_qk_norm": ("none",), "private_fusion": ("sum",),
    "candidate_share_rounds": (False,), "candidate_loop_steps": ("",),
    "rollout_temperature": (1.0,), "rollout_epsilon": (0.0,), "behaviour_weight_cap": (1.0,),
    "lr_final": (0.0,), "lr_decay_start": (0,), "lr_decay_updates": (0,),
    "init_checkpoint": ("",), "batch_snapshot_policies_schedule": ("",),
    "rollout_device": (None, "cuda"), "obs_mask_warmup_updates": (0,),
    "normalize_advantages": (True,),
}


# Architecture keys of options removed on December 9, 2026 (planted-habit style
# input, private Q/K norms, split private fusion, shared router rounds) and the
# only value a stored ``model_config`` may carry for each (``from_record``).
RETIRED_POLICY_KEYS = {"style_input": False, "private_qk_norm": "none",
                       "private_fusion": "sum", "candidate_share_rounds": False}



def check_retired_options(config: dict[str, Any]) -> None:
    on = [k for k in RETIRED_SWITCHES if config.get(k)]
    if on:
        raise ValueError(f"stored config enables removed rollout option(s) {on}; "
                         "resume it with an older source tree")
    retired = {k: config[k] for k, allowed in RETIRED_OPTIONS.items()
               if k in config and config[k] not in allowed}
    if retired:
        raise ValueError(f"stored config sets removed option(s) {retired}; "
                         "resume it with an older source tree")
