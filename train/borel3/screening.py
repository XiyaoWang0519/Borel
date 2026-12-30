"""Public-information decision profiles for Borel 3 branch screening.

Borel 2 search override anatomy found that most high-value overrides happen in
endgames, while following an opponent, and on close play-versus-pass choices.
These helpers classify a play-phase decision from public state and policy
logits only, then rank branch probes toward those positions.
"""
from __future__ import annotations

from dataclasses import dataclass

import gd
import numpy as np

ENDGAME_MIN_CARDS = 9
# Public trick-holder one-hot indices in state.observation(seat) (kObsTrickHolder=959):
# 959 = self/none, 960 = next (opponent), 961 = partner, 962 = previous (opponent).
_OBS_HOLDER_NEXT = 960
_OBS_HOLDER_PREV = 962


@dataclass(frozen=True)
class DecisionProfile:
    min_cards: int
    is_endgame: bool
    is_follow_opp: bool
    is_play_vs_pass: bool
    gap: float


def classify_decision(state: gd.MatchState, legal: list[gd.Action],
                      logits: np.ndarray, *,
                      obs: np.ndarray | None = None) -> DecisionProfile:
    """Classify one decision using only public state and this row's logits.

    Reads public hand sizes, ``top_is_open``, the public trick-holder one-hot
    in ``state.observation(seat)[959:963]`` (or a precomputed ``obs`` row),
    each legal action's ``is_pass`` flag and the logits. No seat's private
    cards are inspected, so reshuffling hidden hands leaves the profile
    unchanged. ``gap`` matches ``Root.gap()``: top logit minus the second-best
    logit at the sampled depth, before sampling noise.
    """
    if len(legal) < 2:
        raise ValueError("decision screening requires at least two legal actions")
    scores = np.asarray(logits)
    if scores.shape != (len(legal),):
        raise ValueError("one logit per legal action required")
    min_cards = min(int(state.hand_size(seat)) for seat in range(4))
    if obs is None:
        obs_arr = np.asarray(state.observation(int(state.to_move)))
    else:
        obs_arr = np.asarray(obs)
    if obs_arr.ndim != 1 or obs_arr.shape[0] <= _OBS_HOLDER_PREV:
        raise ValueError("expected a 1D engine observation vector")
    is_follow_opp = (not bool(state.top_is_open)
                     and (float(obs_arr[_OBS_HOLDER_NEXT]) > 0.5
                          or float(obs_arr[_OBS_HOLDER_PREV]) > 0.5))
    order = np.argsort(-scores, kind="stable")
    best, second = int(order[0]), int(order[1])
    is_play_vs_pass = bool(legal[best].is_pass) != bool(legal[second].is_pass)
    return DecisionProfile(
        min_cards=min_cards,
        is_endgame=min_cards <= ENDGAME_MIN_CARDS,
        is_follow_opp=is_follow_opp,
        is_play_vs_pass=is_play_vs_pass,
        gap=float(scores[best]) - float(scores[second]),
    )


def screening_key(profile: DecisionProfile) -> tuple[int, float]:
    """Priority for branch probes: lower sorts first, then smaller gap.

    Bucket 0 is an endgame follow-opponent play-versus-pass choice and bucket
    4 covers early or mid-game leads and follow-partner decisions.
    """
    if profile.is_endgame and profile.is_follow_opp and profile.is_play_vs_pass:
        bucket = 0
    elif profile.is_endgame and profile.is_follow_opp:
        bucket = 1
    elif profile.is_endgame or (profile.is_follow_opp and profile.is_play_vs_pass):
        bucket = 2
    elif profile.is_follow_opp:
        bucket = 3
    else:
        bucket = 4
    return bucket, profile.gap
