"""Rule choices, reward records and population options shared with the runtime."""
from __future__ import annotations

WILD_USAGES = ("all", "minimal")
# Who chooses Tribute/BackTribute cards: the engine's fixed rule (greedy_choice,
# tribute_bot) or the learner's own policy (learned-tribute plan, December 2026).
TRIBUTE_POLICIES = ("heuristic", "learned")

ARCHIVE_FILTERS = ("thin", "strength_behavior", "nearest_pair")
DEFAULT_BEHAVIOR_PROBE_ROWS = 128
DEFAULT_BEHAVIOR_PROBE_SEED = 20261117


REWARD_SEMANTICS = {
    "reward": "RoundResult.seat_return[team], team = seat % 2, on the team's last stored "
              "row of the (env, team, round) trajectory; zero elsewhere",
    "terminal": "done at round end; no bootstrap across rounds (value past the last "
                "row is zero)",
    "values": "current HistoryCritic(obs, hidden_counts) at learn time",
    "trajectories": "completed rounds only; unfinished rounds carry over to the next update",
    "advantages": "GAE(gamma, gae_lambda), normalized per minibatch",
    "tribute": "engine greedy heuristic for Tribute/BackTribute rows; those rows are "
               "never PPO rows but their public exchange events are in the stream",
}

# ``tribute_policy="learned"``: exchange rows with a real choice are PPO rows.
_LEARNED_TRIBUTE = {
    "tribute": "learned: every seat's policy chooses Tribute/BackTribute cards; the "
               "learner's exchange rows with two or more candidates are PPO rows (same "
               "loss, same minibatch advantage normalization as Play rows); a single "
               "forced candidate is executed and not stored. Exchange events are public "
               "only after the phase settles (simultaneous double tribute/back-tribute)",
    "simultaneous_steps": "a double tribute or double back-tribute is one time step of "
                          "the team trajectory: both teammates' rows bootstrap from the "
                          "first row after the phase, with no gamma*lam between them",
    "auxiliary_targets": "response and lead labels and losses on Play rows only",
}


def reward_semantics(tribute_policy: str = "heuristic") -> dict[str, str]:
    """``REWARD_SEMANTICS`` of a run with this tribute policy (manifest record)."""
    if tribute_policy not in TRIBUTE_POLICIES:
        raise ValueError(f"tribute_policy must be one of {TRIBUTE_POLICIES}")
    if tribute_policy == "heuristic":
        return dict(REWARD_SEMANTICS)
    return {**REWARD_SEMANTICS, **_LEARNED_TRIBUTE}
