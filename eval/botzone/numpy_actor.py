"""NumPy forward pass of a ``train.history_model.HistoryActor`` (greedy play).

Botzone's Python sandbox has NumPy but no usable PyTorch, so the bot scores
candidates with this re-implementation of the actor's inference path:
causal public-stream encoder (pre-LN ``nn.TransformerEncoder``), then either
the single-reader private query or the private trunk with its multi-slot
cross-attention decoder (``train.history_decoder``), then the candidate tower
(with the afterstate and context inputs when enabled) and fusion head. The
auxiliary heads and the response head never enter the policy's scores at
inference and are not exported. ``eval/botzone/export.py`` writes the
weights; ``tests/test_botzone.py`` checks the logits against the torch actor.

NumPy only, Python 3.6 compatible.
"""
import json
import math
from typing import Dict, Sequence

import numpy as np

TOKEN_DIM = 4 + 154 + 28
PLAY_PHASE = 3
_EPS = 1e-5


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + _EPS) * weight + bias


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def sinusoidal(length: int, width: int) -> np.ndarray:
    positions = np.arange(length, dtype=np.float32)[:, None]
    frequencies = np.exp(np.arange(0, width, 2, dtype=np.float32)
                         * np.float32(-math.log(10000.0) / width))
    table = np.zeros((length, width), dtype=np.float32)
    table[:, 0::2] = np.sin(positions * frequencies)
    table[:, 1::2] = np.cos(positions * frequencies)
    return table


# Decoder relative-position buckets (``train.history_decoder``).
REL_SEAT_BUCKETS = 5
REL_STEP_EXACT = 32
REL_STEP_BUCKETS = 39
# Public-observation dims kept by ``mask_public_obs`` (``train.history_decoder``).
OBS_KEEP_SLICES = {"private_only": ((0, 108), (748, 790), (793, 805), (1430, 1439)),
                   "card_counter": ((0, 216), (648, 968), (1430, 1439)),
                   "card_counter_tribute": ((0, 216), (648, 968), (1430, 1849))}
# Candidate afterstate layout (``train.history_candidates``).
NUM_CARD_IDS = 54
HAND_DIM = 2 * NUM_CARD_IDS
RANKS = 13
MAX_RANK_COPIES = 8
MAX_HAND = 27
OBS_WILD_HELD = 787
ACT_WILDS = 143
WILD_STATES = 3


def _act(x: np.ndarray, slope: float) -> np.ndarray:
    return np.maximum(x, 0.0) if not slope else np.where(x >= 0, x, x * np.float32(slope))


def validate_architecture(config: dict) -> None:
    """Reject architectures the NumPy policy path cannot represent.

    Two families are implemented: the single-reader actor (one cross-attention
    from the private query, ``private_hidden`` 0) and the decoder actor
    (``private_hidden`` > 0 with ``private_decoder_layers`` > 0, a private
    trunk, optional leaky units, hidden norms, observation masking, candidate
    afterstate and candidate context)."""
    if int(config.get("candidate_router_rounds", 0)) > 0:
        raise ValueError("candidate_router is not supported by the NumPy Botzone actor")
    if int(config.get("private_rank_layers", 0)) > 0 or config.get("candidate_rank_readout"):
        raise ValueError("the rank field frontend (private_rank_layers > 0) is not supported by "
                         "the NumPy Botzone actor")
    if int(config.get("round_summary_tokens", 0)) > 0:
        raise ValueError("round summaries (round_summary_tokens > 0) are not supported by the "
                         "NumPy Botzone actor")
    if config.get("window", 0):
        raise ValueError("only the full-history actor (window 0) is supported")
    if config.get("response_mode", "none") == "explicit":
        raise ValueError("the explicit response bridge is not supported")
    if config.get("style_input"):
        raise ValueError("style-input actors are not supported")
    if config.get("private_qk_norm", "none") != "none":
        raise ValueError("private Q/K norms are not supported")
    if config.get("private_fusion", "sum") != "sum":
        raise ValueError("private fusion modes other than 'sum' are not supported")
    mode = config.get("private_obs_mode", "full")
    if mode != "full" and mode not in OBS_KEEP_SLICES:
        raise ValueError("unknown private_obs_mode %r" % (mode,))
    hidden = int(config.get("private_hidden", 0))
    decoder = int(config.get("private_decoder_layers", 0))
    if bool(hidden) != bool(decoder):
        raise ValueError("the NumPy actor implements private_hidden only together with "
                         "private_decoder_layers > 0, and the reverse")
    slope = float(config.get("negative_slope", 0.0))
    if not 0.0 <= slope < 1.0:
        raise ValueError("negative_slope must be in [0, 1)")


def exported_tribute_policy(config: dict) -> str:
    """Who chooses tribute and back-tribute for these weights.

    ``tribute_policy`` when the export wrote it; older exports carry only
    ``heuristic_tribute`` (or nothing, which means the heuristic)."""
    policy = config.get("tribute_policy")
    if policy is None:
        policy = "heuristic" if config.get("heuristic_tribute", True) else "learned"
    if policy not in ("heuristic", "learned"):
        raise ValueError("unknown tribute_policy %r" % (policy,))
    return policy


def decoder_buckets(pos_seat: np.ndarray, pos_round: np.ndarray, prefix: int, seat: int,
                    my_round: int, max_rounds: int):
    """(allowed, seat, round, step) buckets ``[S]`` of one decision's stream positions."""
    s = len(pos_seat)
    pos = np.arange(s, dtype=np.int64)
    allowed = pos <= prefix
    valid = (pos > 0) & allowed & (pos_seat > 0)
    seat_b = np.where(valid, ((pos_seat - 1 - seat) % 4) + 1, 0)
    round_b = np.where(valid, np.clip(my_round - (pos_round - 1), 0, max_rounds - 1) + 1, 0)
    delta = np.maximum(prefix - pos, 0)
    coarse = REL_STEP_EXACT + sum((delta >= t).astype(np.int64)
                                  for t in (32, 64, 128, 256, 512, 1024))
    step_b = np.where(valid, np.where(delta < REL_STEP_EXACT, delta + 1, coarse), 0)
    return allowed, seat_b, round_b, step_b


def stream_positions(tokens: np.ndarray, rounds: np.ndarray, max_rounds: int):
    """1-based seat and round of every encoded position, 0 at BOS, ``[T + 1]`` each."""
    tokens = np.asarray(tokens).reshape(-1, TOKEN_DIM)
    seat = np.zeros(len(tokens) + 1, dtype=np.int64)
    rnd = np.zeros(len(tokens) + 1, dtype=np.int64)
    if len(tokens):
        seat[1:] = tokens[:, :4].argmax(1) + 1
        rnd[1:] = np.clip(np.asarray(rounds, dtype=np.int64), 0, max_rounds - 1) + 1
    return seat, rnd


def afterstate_features(obs: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """``[candidates, AFTERSTATE_DIM]``: the hand each candidate of one decision leaves."""
    hand = np.asarray(obs, dtype=np.float32)[:HAND_DIM]
    played = np.asarray(cand, dtype=np.float32)[:, :HAND_DIM]
    held = hand[:NUM_CARD_IDS] + hand[NUM_CARD_IDS:]
    left = np.maximum(held[None] - played[:, :NUM_CARD_IDS] - played[:, NUM_CARD_IDS:], 0.0)
    n = len(left)
    cards = np.concatenate([left >= 1.0, left >= 2.0], 1).astype(np.float32)
    per_rank = left[:, :RANKS * 4].reshape(n, RANKS, 4).sum(-1)
    steps = np.arange(1, MAX_RANK_COPIES + 1, dtype=np.float32)
    copies = (per_rank[:, :, None] >= steps).reshape(n, RANKS * MAX_RANK_COPIES).astype(np.float32)
    size = np.zeros((n, MAX_HAND + 1), dtype=np.float32)
    size[np.arange(n), np.clip(left.sum(-1).astype(np.int64), 0, MAX_HAND)] = 1.0
    values = np.arange(WILD_STATES, dtype=np.float32)
    wild_held = float((np.asarray(obs, dtype=np.float32)[OBS_WILD_HELD:OBS_WILD_HELD + WILD_STATES]
                       * values).sum())
    wild_used = (np.asarray(cand, dtype=np.float32)[:, ACT_WILDS:ACT_WILDS + WILD_STATES]
                 * values).sum(-1)
    wilds = np.zeros((n, WILD_STATES), dtype=np.float32)
    wilds[np.arange(n), np.clip(wild_held - wild_used, 0, WILD_STATES - 1).astype(np.int64)] = 1.0
    return np.concatenate([cards, copies, size, wilds], 1)


class NumpyHistoryActor(object):
    """Scores the candidates of one decision from its public stream."""

    def __init__(self, weights: Dict[str, np.ndarray], config: dict) -> None:
        validate_architecture(config)
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.config = dict(config)
        self.tribute_policy = exported_tribute_policy(config)
        self.width = int(config["width"])
        self.heads = int(config["heads"])
        self.layers = int(config["layers"])
        self.max_rounds = int(config["max_rounds"])
        self.slope = float(config.get("negative_slope", 0.0))
        self.hidden_norm = bool(config.get("hidden_norm"))
        self.private_hidden = int(config.get("private_hidden", 0))
        self.private_layers = int(config.get("private_layers", 2)) if self.private_hidden else 2
        self.decoder_layers = int(config.get("private_decoder_layers", 0))
        self.query_slots = int(config.get("private_query_slots", 1))
        self.obs_mode = config.get("private_obs_mode", "full")
        self.afterstate = bool(config.get("candidate_afterstate"))
        self.context = bool(config.get("candidate_context"))
        prob = self.w.get("obs_mask_prob")
        self.obs_mask_prob = float(prob) if prob is not None and self.obs_mode != "full" else None
        if self.obs_mask_prob is not None:
            keep = np.zeros(int(config["obs_dim"]), dtype=np.float32)
            for lo, hi in OBS_KEEP_SLICES[self.obs_mode]:
                keep[lo:hi] = 1.0
            self.obs_keep = keep

    @staticmethod
    def load(path: object) -> "NumpyHistoryActor":
        with np.load(path, allow_pickle=False) as z:
            config = json.loads(str(z["__config__"]))
            weights = {k: z[k] for k in z.files if not k.startswith("__")}
        return NumpyHistoryActor(weights, config)

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        out = x.dot(self.w[name + ".weight"].T)
        bias = self.w.get(name + ".bias")
        return out if bias is None else out + bias

    def _norm(self, x: np.ndarray, name: str) -> np.ndarray:
        return _layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _mlp(self, x: np.ndarray, name: str, layers: int, norm: bool = False) -> np.ndarray:
        """``train.model.mlp``: Linear, optional LayerNorm, activation, per layer."""
        step = 3 if norm else 2
        for i in range(layers):
            x = self._linear(x, "%s.%d" % (name, step * i))
            if norm:
                x = self._norm(x, "%s.%d" % (name, step * i + 1))
            x = _act(x, self.slope)
        return x

    def _self_attention(self, x: np.ndarray, prefix: str) -> np.ndarray:
        """Causal multi-head self-attention, x [T, w]."""
        length, width = x.shape
        depth = width // self.heads
        qkv = x.dot(self.w[prefix + ".in_proj_weight"].T) + self.w[prefix + ".in_proj_bias"]
        q, k, v = (qkv[:, i * width:(i + 1) * width].reshape(length, self.heads, depth)
                   .transpose(1, 0, 2) for i in range(3))
        scores = np.matmul(q, k.transpose(0, 2, 1)) / np.float32(math.sqrt(depth))
        future = np.triu(np.ones((length, length), dtype=bool), 1)
        scores = np.where(future[None], np.float32(-np.inf), scores)
        out = np.matmul(_softmax(scores), v).transpose(1, 0, 2).reshape(length, width)
        return self._linear(out, prefix + ".out_proj")

    def encode_stream(self, tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray
                      ) -> np.ndarray:
        """``[T + 1, width]``: BOS then one position per public token."""
        w = self.w
        tokens = np.asarray(tokens, dtype=np.float32).reshape(-1, TOKEN_DIM)
        rounds = np.clip(np.asarray(rounds, dtype=np.int64), 0, self.max_rounds - 1)
        phases = np.clip(np.asarray(phases, dtype=np.int64), 0, 3)
        embedded = (self._linear(tokens, "public") + w["round_embedding.weight"][rounds]
                    + w["phase_embedding.weight"][phases])
        x = np.concatenate([w["bos"].reshape(1, self.width), embedded], 0)
        x = x + sinusoidal(len(x), self.width)
        for i in range(self.layers):
            p = "stream.layers.%d" % i
            x = x + self._self_attention(self._norm(x, p + ".norm1"), p + ".self_attn")
            h = self._norm(x, p + ".norm2")
            x = x + self._linear(_act(self._linear(h, p + ".linear1"), self.slope), p + ".linear2")
        return self._norm(x, "stream_norm")

    def private_input(self, obs: np.ndarray, seat: int, prefix: int) -> np.ndarray:
        """The observation as the private tower reads it: ``mask_public_obs`` applied."""
        obs = np.asarray(obs, dtype=np.float32)
        if self.obs_mask_prob is None:
            return obs
        weights = np.arange(1, 109, dtype=np.int64)
        hand_hash = int((obs[:108].astype(np.int64) * weights).sum())
        h = (int(prefix) * 2654435761 + int(seat) * 40503 + hand_hash * 1013904223) & 0xFFFF
        u = np.float32(h) * np.float32(1.0 / 65536.0)
        return obs * self.obs_keep if u < np.float32(self.obs_mask_prob) else obs

    def _decode(self, query: np.ndarray, encoded: np.ndarray, pos_seat: np.ndarray,
                pos_round: np.ndarray, prefix: int, seat: int, round_index: int) -> np.ndarray:
        """``PrivateCrossDecoder`` for one decision, ``[1, width]``."""
        w = self.w
        width, heads = self.width, self.heads
        depth = width // heads
        k_slots = self.query_slots
        my_round = min(max(int(round_index), 0), self.max_rounds - 1)
        d = "private_decoder"
        base = (self._norm(query + w[d + ".reader_bias"], "attention_norm")
                + w[d + ".query_round.weight"][my_round])
        z0 = base + w[d + ".slot_embeddings"] if k_slots > 1 else base
        z = z0
        allowed, seat_b, round_b, step_b = decoder_buckets(
            pos_seat, pos_round, prefix, seat, my_round, self.max_rounds)
        mask = np.where(allowed, np.float32(0.0), np.float32(-np.inf))
        length = len(encoded)
        for i in range(self.decoder_layers):
            p = "%s.layers.%d" % (d, i)
            kv = self._linear(encoded, p + ".kv_proj")
            keys = self._norm(kv[:, :width].reshape(length, heads, depth), p + ".k_norm")
            values = kv[:, width:].reshape(length, heads, depth)
            q_in = self._norm(z, p + ".q_ln")
            q = self._norm(self._linear(q_in, p + ".q_proj").reshape(k_slots, heads, depth),
                           p + ".q_norm")
            r_seat = self._linear(q_in, p + ".rel_seat_proj").reshape(k_slots, heads, -1)
            r_round = self._linear(q_in, p + ".rel_round_proj").reshape(k_slots, heads, -1)
            r_step = self._linear(q_in, p + ".rel_step_proj").reshape(k_slots, heads, -1)
            bias = r_seat[:, :, seat_b] + r_round[:, :, round_b] + r_step[:, :, step_b]
            # [heads, K, S]
            scores = (np.matmul(q.transpose(1, 0, 2), keys.transpose(1, 2, 0))
                      / np.float32(math.sqrt(depth)) + bias.transpose(1, 0, 2) + mask)
            attended = np.matmul(_softmax(scores), values.transpose(1, 0, 2))
            z = z + self._linear(attended.transpose(1, 0, 2).reshape(k_slots, width),
                                 p + ".out_proj")
            hidden = _act(self._linear(self._norm(z, p + ".ffn_ln"), p + ".ffn.0"), self.slope)
            z = z + self._linear(hidden, p + ".ffn.2")
        if k_slots == 1:
            return z
        return base + self._linear((z - z0).reshape(1, -1), d + ".slot_proj")

    def decision_state(self, encoded: np.ndarray, obs: np.ndarray, seat: int,
                       round_index: int = 0, positions=None) -> np.ndarray:
        """The decision state from the private observation and every encoded position.

        ``positions`` is ``(pos_seat, pos_round)`` of the encoded positions
        (``stream_positions``); the decoder actor needs it and ``round_index``,
        the single-reader actor reads neither."""
        w = self.w
        width, heads = self.width, self.heads
        depth = width // heads
        seat = int(seat)
        prefix = len(encoded) - 1
        if self.private_hidden:
            if positions is None:
                raise ValueError("the decoder actor needs the stream positions")
            private = self._mlp(self.private_input(obs, seat, prefix)[None], "private",
                                self.private_layers)
            query = self._linear(private, "query_proj") + w["seat.weight"][seat][None]
            base = self._decode(query, encoded, positions[0], positions[1], prefix, seat,
                                round_index)
            hidden = self._linear(_act(self._linear(base, "feed_forward.0"), self.slope),
                                  "feed_forward.2")
            readout = self._norm(base + hidden, "output_norm")
            combined = self._norm(np.concatenate([private, readout], 1), "trunk_norm")
            trunk = self._linear(_act(self._linear(combined, "trunk.0"), self.slope), "trunk.2")
            return self._norm(private + trunk, "state_norm")[0]
        query = (self._mlp(self.private_input(obs, seat, prefix)[None], "private", 2)
                 + w["seat.weight"][seat][None])
        kv = self._linear(encoded, "kv_proj")
        keys = kv[:, :width].reshape(-1, heads, depth).transpose(1, 0, 2)
        values = kv[:, width:].reshape(-1, heads, depth).transpose(1, 0, 2)
        q = self._linear(query, "q_proj").reshape(heads, 1, depth)
        scores = np.matmul(q, keys.transpose(0, 2, 1)) / np.float32(math.sqrt(depth))
        attended = np.matmul(_softmax(scores), values).reshape(1, width)
        attended = self._linear(attended, "out_proj")
        state = self._norm(query + attended, "attention_norm")
        hidden = self._linear(_act(self._linear(state, "feed_forward.0"), self.slope),
                              "feed_forward.2")
        return self._norm(state + hidden, "output_norm")[0]

    def candidate_logits(self, state: np.ndarray, cand: np.ndarray,
                         obs: np.ndarray = None, chunk: int = 512) -> np.ndarray:
        """One logit per candidate of one decision. ``obs`` (unmasked) is needed
        with ``candidate_afterstate``."""
        cand = np.asarray(cand, dtype=np.float32)
        parts = []
        for start in range(0, len(cand), chunk):
            features = cand[start:start + chunk]
            if self.afterstate:
                if obs is None:
                    raise ValueError("candidate_afterstate needs the decision's observation")
                features = np.concatenate([features, afterstate_features(obs, features)], 1)
            parts.append(self._mlp(features, "action_tower", 2))
        actions = np.concatenate(parts, 0)
        if self.context:
            context = actions.max(0)[None]
        logits = np.empty(len(actions), dtype=np.float32)
        for start in range(0, len(actions), chunk):
            a = actions[start:start + chunk]
            columns = [np.repeat(state[None], len(a), 0), a]
            if self.context:
                columns.append(np.repeat(context, len(a), 0))
            fused = np.concatenate(columns, 1)
            logits[start:start + len(a)] = self._linear(
                self._mlp(fused, "fusion.0", 2, norm=self.hidden_norm), "fusion.1")[:, 0]
        return logits

    def score_actions(self, context: np.ndarray, actions: Sequence, state,
                      obs: np.ndarray = None) -> np.ndarray:
        """Score every legal action of ``state`` (pyengine) for the seat to move."""
        from . import pyengine as pe
        cand = np.stack([pe.encode_action(a, state, state.to_move) for a in actions])
        if self.afterstate and obs is None:
            obs = pe.encode_observation(state, state.to_move)
        return self.candidate_logits(context, cand, obs)

    def logits(self, tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray,
               obs: np.ndarray, seat: int, cand: np.ndarray, round_index: int = 0) -> np.ndarray:
        """One logit per candidate; the greedy policy takes the argmax."""
        encoded = self.encode_stream(tokens, rounds, phases)
        positions = stream_positions(tokens, rounds, self.max_rounds)
        state = self.decision_state(encoded, obs, seat, round_index, positions)
        return self.candidate_logits(state, cand, obs)


class IncrementalStream(object):
    """Branch-local causal KV cache; frozen actor weights are shared."""

    def __init__(self, actor):
        self.actor = actor
        self.cache = [None] * actor.layers
        self.encoded = np.zeros((0, actor.width), dtype=np.float32)
        self.positions = sinusoidal(1024, actor.width)
        self.pos_seat = [0]
        self.pos_round = [0]
        self._append(actor.w["bos"].reshape(1, actor.width))

    def fork(self):
        child = object.__new__(IncrementalStream)
        child.actor = self.actor
        child.cache = list(self.cache)
        child.encoded = self.encoded
        child.positions = self.positions
        child.pos_seat = list(self.pos_seat)
        child.pos_round = list(self.pos_round)
        return child

    def _append(self, embedded):
        a, w = self.actor, self.actor.w
        pos = len(self.encoded)
        if pos >= len(self.positions):
            self.positions = sinusoidal(pos + 1024, a.width)
        x = embedded + self.positions[pos:pos+1]
        depth = a.width // a.heads
        for i in range(a.layers):
            p = "stream.layers.%d" % i
            h = _layer_norm(x, w[p + ".norm1.weight"], w[p + ".norm1.bias"])
            qkv = h.dot(w[p + ".self_attn.in_proj_weight"].T) + w[p + ".self_attn.in_proj_bias"]
            q, k, v = [qkv[:, j*a.width:(j+1)*a.width].reshape(1, a.heads, depth)
                       .transpose(1, 0, 2) for j in range(3)]
            if self.cache[i] is not None:
                pk, pv = self.cache[i]
                k, v = np.concatenate([pk, k], 1), np.concatenate([pv, v], 1)
            self.cache[i] = (k, v)
            scores = np.matmul(q, k.transpose(0, 2, 1)) / np.float32(math.sqrt(depth))
            out = np.matmul(_softmax(scores), v).transpose(1, 0, 2).reshape(1, a.width)
            x = x + a._linear(out, p + ".self_attn.out_proj")
            h = _layer_norm(x, w[p + ".norm2.weight"], w[p + ".norm2.bias"])
            x = x + a._linear(_act(a._linear(h, p + ".linear1"), a.slope), p + ".linear2")
        x = _layer_norm(x, w["stream_norm.weight"], w["stream_norm.bias"])
        self.encoded = np.concatenate([self.encoded, x], 0)

    def stream_positions(self):
        """``(pos_seat, pos_round)`` of the encoded positions, as ``stream_positions``."""
        return (np.asarray(self.pos_seat, dtype=np.int64),
                np.asarray(self.pos_round, dtype=np.int64))

    def append_token(self, token, round_index, phase):
        a = self.actor
        self.pos_seat.append(int(np.argmax(np.asarray(token)[:4])) + 1)
        self.pos_round.append(min(max(int(round_index), 0), a.max_rounds - 1) + 1)
        self._append(a._linear(np.asarray(token, dtype=np.float32)[None], "public")
                     + a.w["round_embedding.weight"][min(max(round_index, 0), a.max_rounds-1)]
                     + a.w["phase_embedding.weight"][min(max(phase, 0), 3)])

    def append(self, event):
        from .mirror import TokenStream
        stream = TokenStream()
        stream.append(event)
        self.append_token(stream.tokens[0], stream.rounds[0], stream.phases[0])
