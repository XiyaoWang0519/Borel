"""NumPy forward pass of a ``train.history_model.HistoryActor`` (greedy play).

Botzone's Python sandbox has NumPy but no usable PyTorch, so the bot scores
candidates with this re-implementation of the actor's inference path:
causal public-stream encoder (pre-LN ``nn.TransformerEncoder``), then either
the single-reader private query or the private trunk with its multi-slot
cross-attention decoder (``train.history_decoder``), then the candidate tower
(with the afterstate and context inputs when enabled) and either the fusion
head or the candidate/board router (``train.history_candidate_router``).
The Lemma/Theorem structure adds the 15-rank private frontend and the
candidate rank readout (``train.history_rank_encoder``) and per-round
summaries (``train.history_round_summary``): the decoder then reads
``[BOS, summaries of the finished rounds, the current round's events]``.
Borel 2 uses that same memory for its private belief grid and seat reviews
(``train.history_grid``). Only the acting seat's decision carries the grid.
The auxiliary heads and the response head never enter the policy's scores at
inference and are not exported. ``eval/botzone/export.py`` writes the
weights (FP32, or FP16 storage that is widened to FP32 at each use);
``tests/test_botzone.py`` checks the logits against the torch actor.

NumPy only, Python 3.6 compatible.
"""
import io
import json
import math
from typing import Mapping, NamedTuple, Sequence, Union

import numpy as np

TOKEN_DIM = 4 + 154 + 28
PLAY_PHASE = 3
_EPS = 1e-5


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    centered = x - x.mean(-1, keepdims=True)
    var = (centered ** 2).mean(-1, keepdims=True)
    centered /= np.sqrt(var + _EPS)
    centered *= weight
    centered += bias
    return centered


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    """The grid uses the erf form of torch.nn.GELU. NumPy has no erf ufunc."""
    scaled = (x * np.float32(1.0 / math.sqrt(2))).ravel()
    erf = np.fromiter(map(math.erf, scaled), dtype=np.float32, count=x.size)
    return (0.5 * x) * (1.0 + erf.reshape(x.shape))


class _GridContext(NamedTuple):
    """Decision-local slots and the same public memory used by the decoder."""
    slots: np.ndarray
    keys: np.ndarray
    values: np.ndarray
    seat_bias: np.ndarray


RankInput = Union[np.ndarray, _GridContext]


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
OBS_KEEP_SLICES = {"card_counter": ((0, 216), (648, 968), (1430, 1439)),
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
# Round summaries (``train.history_decoder``): true 1-based rounds up to this
# limit, and the step bucket of a finished round's summary token.
POS_ROUND_LIMIT = 254
MAX_SUMMARY_ROUND = POS_ROUND_LIMIT - 1
SUMMARY_STEP_BUCKET = REL_STEP_BUCKETS
SEATS = 4
# 15-rank private frontend (``train.history_rank_encoder``).
OBS_DIM = 1849
OBS_LEVELS = 748
RANK_SLOTS = 15
RANK_TOKENS = 16
GRID_CELLS = SEATS * RANK_SLOTS
CARD_PLANE_STARTS = (0, 54, 108, 162, 216, 270, 324, 378, 432, 486, 540, 594,
                     805, 859, 968, 1022, 1122, 1176, 1276, 1330,
                     1439, 1501, 1563, 1625, 1687, 1741, 1795)
PLANES = len(CARD_PLANE_STARTS)
CARD_INDEX = np.asarray([start + card for start in CARD_PLANE_STARTS
                         for card in range(NUM_CARD_IDS)], np.int64)
GLOBAL_INDEX = np.setdiff1d(np.arange(OBS_DIM, dtype=np.int64), CARD_INDEX)
POWER_REL_BUCKETS = 30


def _power(rank: int, level: int) -> int:
    if rank >= RANKS:
        return rank
    if rank == level:
        return 12
    return rank if rank < level else rank - 1


POWER_TABLE = np.asarray([[_power(r, level) for r in range(RANK_SLOTS)]
                          for level in range(RANKS)], np.int64)          # [13, 15]
POWER_REL_BUCKET = np.full((RANKS, RANK_TOKENS, RANK_TOKENS), POWER_REL_BUCKETS - 1, np.int64)
POWER_REL_BUCKET[:, :RANK_SLOTS, :RANK_SLOTS] = (POWER_TABLE[:, :, None]
                                                 - POWER_TABLE[:, None, :] + 14)


def _act(x: np.ndarray, slope: float) -> np.ndarray:
    """ReLU, or leaky ReLU ``max(x, slope * x)`` (equal to ``where(x >= 0, x, slope * x)``
    for ``0 < slope < 1``, with one temporary instead of three)."""
    if not slope:
        return np.maximum(x, 0.0)
    out = x * np.float32(slope)
    return np.maximum(x, out, out=out)


def round_bounds(rounds: np.ndarray, length: int, round_index: int):
    """``[start, end)`` of the events of ``round_index`` in a non-decreasing round array."""
    head = np.asarray(rounds, dtype=np.int64)[:length]
    return (int(np.searchsorted(head, round_index, side="left")),
            int(np.searchsorted(head, round_index, side="right")))


def validate_architecture(config: dict) -> None:
    """Reject architectures the NumPy policy path cannot represent.

    Two families are implemented: the single-reader actor (one cross-attention
    from the private query, ``private_hidden`` 0) and the decoder actor
    (``private_hidden`` > 0 with ``private_decoder_layers`` > 0, a private
    trunk, optional leaky units, hidden norms, observation masking, candidate
    afterstate and candidate context). The decoder actor may also have the
    Lemma/Theorem parts: the candidate router with independent rounds, the
    15-rank private frontend, the candidate rank readout and round summaries,
    plus the Borel 2 grid with four router rounds and eight board slots."""
    if config.get("architecture") == "borel3":
        raise ValueError("the NumPy player does not implement Borel 3")
    hidden = int(config.get("private_hidden", 0))
    router = int(config.get("candidate_router_rounds", 0))
    grid = int(config.get("grid_layers", 0))
    if grid:
        if (grid < 0 or int(config.get("grid_width", 128)) < 1 or not hidden
                or not config.get("candidate_rank_readout") or not config.get("round_summary_tokens")
                or not config.get("candidate_afterstate") or router != 4
                or int(config.get("candidate_router_slots", 8)) != 8):
            raise ValueError("the belief grid needs positive dimensions, rank readout, round "
                             "summaries, afterstates and four router rounds with eight slots")
        spec = config.get("grid_reviews", "1,3")
        if not isinstance(spec, str):
            raise ValueError("grid_reviews must be a comma-separated string")
        reviews = spec.split(",") if spec else []
        if not set(reviews) <= {"1", "2", "3"} or len(reviews) != len(set(reviews)):
            raise ValueError("grid_reviews must list unique rounds from 1,2,3 or be empty")
    if router > 0:
        if not hidden:
            raise ValueError("the NumPy actor implements candidate_router only on the decoder "
                             "actor (private_hidden > 0)")
    if int(config.get("private_rank_layers", 0)) > 0 and not hidden:
        raise ValueError("the rank field frontend needs private_hidden > 0")
    if config.get("candidate_rank_readout") and (int(config.get("private_rank_layers", 0)) < 1
                                                 or router < 1):
        raise ValueError("candidate_rank_readout needs private_rank_layers > 0 and "
                         "candidate_router_rounds > 0")
    summary = int(config.get("round_summary_tokens", 0))
    if summary:
        if summary < 0 or summary % SEATS:
            raise ValueError("round_summary_tokens must be a positive multiple of 4")
        if not hidden:
            raise ValueError("the NumPy actor implements round summaries only on the decoder "
                             "actor (private_hidden > 0)")
    mode = config.get("private_obs_mode", "full")
    if mode != "full" and mode not in OBS_KEEP_SLICES:
        raise ValueError("unknown private_obs_mode %r" % (mode,))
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
                    my_round: int, max_rounds: int, summary: bool = False):
    """(allowed, seat, round, step) buckets ``[S]`` of one decision's stream positions.

    ``summary`` (round-summary actors): ``pos_round`` and ``my_round`` are true
    rounds, and a valid position of an earlier round is a summary token with its
    own step bucket."""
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
    if summary:
        step_b = np.where(valid & (pos_round <= my_round), SUMMARY_STEP_BUCKET, step_b)
    return allowed, seat_b, round_b, step_b


def stream_positions(tokens: np.ndarray, rounds: np.ndarray, max_rounds: int):
    """1-based seat and round of every encoded position, 0 at BOS, ``[T + 1]`` each.

    ``max_rounds`` is the clip bound (``POS_ROUND_LIMIT`` for round-summary actors)."""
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


class SplitWeights:
    """Read CRC-checked NPY members, parsing identical array headers once per turn."""

    def __init__(self, archives):
        self.parts = {key: part for part in reversed(archives) for key in part.files}
        self.headers = {}

    def __getitem__(self, key):
        part = self.parts[key]
        data = part.zip.read(key + ".npy")
        if data.startswith(b"\x93NUMPY\x01\x00"):
            # The 1.0 prefix holds a two-byte header length. Keep the full header
            # as the key, never the payload. NumPy validates the shape and dtype.
            offset = 10 + int.from_bytes(data[8:10], "little")
            header = data[:offset]
            if header not in self.headers:
                self.headers[header] = np.lib.format.read_array_header_1_0(io.BytesIO(header[8:]))
            shape, fortran, dtype = self.headers[header]
            if not dtype.hasobject and dtype.itemsize:
                return np.frombuffer(data, dtype, offset=offset).reshape(shape, order="F" if fortran else "C")
        return part[key]


def _unpack_fp32(value):
    low = value["low"]
    out = np.empty(low.shape, dtype="<f4")
    out.view("<u2").reshape(-1, 2)[:, 0] = low.ravel()
    lanes = out.view(np.uint8).reshape(-1, 4)
    lanes[:, 2] = value["mid"]
    codes = value["codes"].tobytes()
    for side, table in enumerate(value["fp32_high"]):
        high = np.frombuffer(codes.translate(table.tobytes()), dtype=np.uint8)
        lanes[side::2, 3] = high[:(low.size + 1 - side) // 2]
    lanes[value["indices"], 3] = value["extra"]
    return out


class _Weights:
    """Read one tensor at a time from an open archive or a resident dictionary."""

    def __init__(self, source):
        self.source = source
        self.reused = {}

    def __getitem__(self, key):
        if key in self.reused:
            return self.reused[key]
        value = self.source[key]
        if value.dtype.names == ("fp32_high", "low", "mid", "codes", "indices", "extra"):
            value = _unpack_fp32(value)
        elif value.dtype == np.uint8:  # Four byte planes from export --compact.
            restored = np.empty(value.shape[1:], dtype="<f4")
            lanes = restored.view(np.uint8).reshape(-1, 4)
            for i in range(4):
                lanes[:, i] = value[i].ravel()
            value = restored
        else:
            value = np.asarray(value, dtype=np.float32)
        # Every candidate block reads the same small tower and router norms.
        # Keep those weights, leaving the large router matrices on disk.
        if key.startswith("action_tower.") or (key.startswith("candidate_router.") and value.ndim == 1):
            self.reused[key] = value
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class NumpyHistoryActor(object):
    """Scores the candidates of one decision from its public stream."""

    def __init__(self, weights: Mapping[str, np.ndarray], config: dict) -> None:
        validate_architecture(config)
        self.w = _Weights(weights)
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
        self.router_rounds = int(config.get("candidate_router_rounds", 0))
        self.context = bool(config.get("candidate_context")) and not self.router_rounds
        self.router_heads = int(config.get("candidate_router_heads", 8))
        self.router_slots = int(config.get("candidate_router_slots", 8))
        self.router_width = int(config.get("candidate_router_width", 256))
        self.router_block = 256          # candidate rows per block (memory, not results)
        self.rank_layers = int(config.get("private_rank_layers", 0))
        self.rank_heads = int(config.get("private_rank_heads", 8))
        self.rank_readout = bool(config.get("candidate_rank_readout"))
        self.summary_tokens = int(config.get("round_summary_tokens", 0))
        self.summary_layers = int(config.get("round_summary_layers", 2))
        self.grid_layers = int(config.get("grid_layers", 0))
        if self.grid_layers:
            self.grid_width = int(config.get("grid_width", 128))
            self.grid_reviews = frozenset(int(i) for i in config.get("grid_reviews", "1,3").split(",") if i)
        prob = self.w.get("obs_mask_prob")
        if prob is not None and float(prob) != 1.0:
            raise ValueError("weights saved during the removed observation-mask warmup "
                             "(obs_mask_prob < 1) are not supported")
        self.obs_keep = None
        if self.obs_mode != "full":
            keep = np.zeros(int(config["obs_dim"]), dtype=np.float32)
            for lo, hi in OBS_KEEP_SLICES[self.obs_mode]:
                keep[lo:hi] = 1.0
            self.obs_keep = keep

    @staticmethod
    def load(path: object) -> "NumpyHistoryActor":
        """Borrow an open archive for one turn. Own the arrays when given a path."""
        if isinstance(path, np.lib.npyio.NpzFile):
            weights = path
        else:
            with np.load(path, allow_pickle=False) as archive:
                weights = {k: archive[k] for k in archive.files}
        return NumpyHistoryActor(weights, json.loads(str(weights["__config__"])))

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        out = x.dot(self.w[name + ".weight"].T)
        bias = self.w.get(name + ".bias")
        if bias is not None:
            out += bias
        return out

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
        return obs if self.obs_keep is None else obs * self.obs_keep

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
        if self.summary_tokens:
            # Buckets compare true rounds; the query embedding keeps the clamped one.
            my_round = min(max(int(round_index), 0), MAX_SUMMARY_ROUND)
        allowed, seat_b, round_b, step_b = decoder_buckets(
            pos_seat, pos_round, prefix, seat, my_round, self.max_rounds,
            summary=bool(self.summary_tokens))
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

    def _sdpa(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, bias: np.ndarray
              ) -> np.ndarray:
        """``softmax(q k^T / sqrt(depth) + bias) v`` on the last two axes."""
        scores = np.matmul(q, k.swapaxes(-1, -2)) / np.float32(math.sqrt(q.shape[-1]))
        return np.matmul(_softmax(scores + bias), v)

    # -- round summaries (``train.history_round_summary``) ----------------------------

    def summarize(self, encoded: np.ndarray, pos_seat: np.ndarray, round_index: int
                  ) -> np.ndarray:
        """``RoundSummarizer`` of one finished round: ``encoded`` ``[T + 1, width]``
        (BOS then the round's events), ``pos_seat`` ``[T + 1]``; ``[K, width]``."""
        w = self.w
        tokens, heads, width = self.summary_tokens, self.heads, self.width
        depth = width // heads
        per_seat = tokens // SEATS
        length = len(encoded) - 1
        s = "round_summarizer"
        q_index = np.arange(tokens)
        q_seat, q_slot = q_index // per_seat, q_index % per_seat
        t = np.arange(len(encoded))
        event = (t > 0) & (np.asarray(pos_seat) > 0)
        seat_bucket = np.where(event[None], (pos_seat[None] - 1 - q_seat[:, None]) % SEATS + 1, 0)
        progress = np.where(event, (4 * (t - 1)) // max(length, 1) + 1, 0)
        self_seat = (q_seat[None, :] - q_seat[:, None]) % SEATS
        q = (w[s + ".slot_embed"][q_slot]
             + w[s + ".round_embed.weight"][min(max(int(round_index), 0), self.max_rounds - 1)])
        for i in range(self.summary_layers):
            p = "%s.layers.%d" % (s, i)
            qp = self._norm(self._linear(self._norm(q, p + ".cross_q_ln"), p + ".cross_q")
                            .reshape(tokens, heads, depth), p + ".cross_qn")
            kv = self._linear(self._norm(encoded, p + ".cross_kv_ln"), p + ".cross_kv")
            kv = kv.reshape(len(encoded), 2, heads, depth)
            keys = self._norm(kv[:, 0], p + ".cross_kn")
            bias = (w[p + ".cross_seat_bias"][:, seat_bucket]
                    + w[p + ".cross_progress_bias"][:, progress][:, None, :])
            out = self._sdpa(qp.transpose(1, 0, 2), keys.transpose(1, 0, 2),
                             kv[:, 1].transpose(1, 0, 2), bias)
            q = q + self._linear(out.transpose(1, 0, 2).reshape(tokens, width), p + ".cross_out")
            qkv = self._linear(self._norm(q, p + ".self_ln"), p + ".self_qkv")
            qkv = qkv.reshape(tokens, 3, heads, depth)
            sq = self._norm(qkv[:, 0], p + ".self_qn").transpose(1, 0, 2)
            sk = self._norm(qkv[:, 1], p + ".self_kn").transpose(1, 0, 2)
            sbias = w[p + ".self_seat_bias"][:, self_seat]
            if per_seat > 1:
                sbias = sbias + w[p + ".self_slot_bias"][:, q_slot[:, None], q_slot[None, :]]
            out = self._sdpa(sq, sk, qkv[:, 2].transpose(1, 0, 2), sbias)
            q = q + self._linear(out.transpose(1, 0, 2).reshape(tokens, width), p + ".self_out")
            hidden = _act(self._linear(self._norm(q, p + ".ffn_ln"), p + ".ffn.0"), self.slope)
            q = q + self._linear(hidden, p + ".ffn.2")
        return self._norm(q, s + ".output_norm") + w[s + ".summary_kind_bias"]

    def memory(self, tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray,
               round_index: int = 0):
        """What the decoder reads at a decision of round ``round_index`` after these
        public tokens: ``(encoded [S, width], (pos_seat, pos_round))``.

        The whole stream, encoded at once, for the actors without round summaries.
        A round-summary actor reads ``[BOS, Z_{r-n} .. Z_{r-1}, H_r[1 .. p]]``
        (``decode_round_states``): each finished round of the stream encoded from
        its own BOS and summarized, the current round encoded alone. A round with
        no event in the stream (a Botzone deal that opens with tribute is round 1
        of a match the bot never saw) is summarized as an empty round, as the
        torch reference does on the same stream."""
        tokens = np.asarray(tokens).reshape(-1, TOKEN_DIM)
        rounds = np.asarray(rounds, dtype=np.int64)
        phases = np.asarray(phases, dtype=np.int64)
        if not self.summary_tokens:
            return (self.encode_stream(tokens, rounds, phases),
                    stream_positions(tokens, rounds, self.max_rounds))
        r = int(round_index)
        if not 0 <= r <= MAX_SUMMARY_ROUND:
            raise ValueError("round summaries support decision rounds 0..%d, got %d"
                             % (MAX_SUMMARY_ROUND, r))
        count = len(tokens)
        if count and (np.diff(rounds) < 0).any():
            raise ValueError("public stream rounds must not decrease")
        if count and int(rounds[-1]) > r:
            raise ValueError("a decision reads an event of a later round than its own")
        k_tokens = self.summary_tokens
        parts, seats, numbers = [], [], []
        for k in range(max(0, r - self.max_rounds), r):
            lo, hi = round_bounds(rounds, count, k)
            encoded = self.encode_stream(tokens[lo:hi], rounds[lo:hi], phases[lo:hi])
            pos_seat = stream_positions(tokens[lo:hi], rounds[lo:hi], POS_ROUND_LIMIT)[0]
            parts.append(self.summarize(encoded, pos_seat, k))
            seats.append(np.arange(k_tokens, dtype=np.int64) // (k_tokens // SEATS) + 1)
            numbers.append(np.full(k_tokens, min(k, MAX_SUMMARY_ROUND) + 1, dtype=np.int64))
        start = round_bounds(rounds, count, r)[0]
        current = self.encode_stream(tokens[start:], rounds[start:], phases[start:])
        cur_seat, cur_round = stream_positions(tokens[start:], rounds[start:], POS_ROUND_LIMIT)
        encoded = np.concatenate([current[:1]] + parts + [current[1:]], 0)
        pos_seat = np.concatenate([cur_seat[:1]] + seats + [cur_seat[1:]])
        pos_round = np.concatenate([cur_round[:1]] + numbers + [cur_round[1:]])
        return encoded, (pos_seat, pos_round)

    # -- 15-rank private frontend (``train.history_rank_encoder``) --------------------

    def rank_field(self, obs: np.ndarray):
        """``RankFieldPrivateEncoder``: ``(private [1, state_width], rank_tokens [15, D])``."""
        w = self.w
        e = "rank_encoder"
        obs = np.asarray(obs, dtype=np.float32)
        planes = obs[CARD_INDEX].reshape(PLANES, NUM_CARD_IDS)
        suits = planes[:, :RANKS * 4].reshape(PLANES, RANKS, 4).transpose(1, 0, 2)
        roles = obs[OBS_LEVELS:OBS_LEVELS + 3 * RANKS].reshape(3, RANKS).T
        wild = suits[..., 1] * roles[:, :1]
        nat = np.concatenate([suits.reshape(RANKS, PLANES * 4), wild, roles], 1)
        level = int(np.argmax(obs[OBS_LEVELS:OBS_LEVELS + RANKS]))
        x = np.concatenate([self._linear(nat, e + ".nat_in_proj"),
                            self._linear(planes[None, :, 52], e + ".bj_in_proj"),
                            self._linear(planes[None, :, 53], e + ".rj_in_proj"),
                            self._linear(obs[GLOBAL_INDEX][None], e + ".global_in_proj")], 0)
        x = x + np.concatenate([w[e + ".seq_emb"] + w[e + ".power_emb.weight"][POWER_TABLE[level]],
                                w[e + ".global_emb"][None]], 0)
        bucket = POWER_REL_BUCKET[level]
        width = x.shape[1]
        heads = self.rank_heads
        depth = width // heads
        for i in range(self.rank_layers):
            p = "%s.layers.%d" % (e, i)
            qkv = self._linear(self._norm(x, p + ".ln1"), p + ".qkv")
            qkv = qkv.reshape(RANK_TOKENS, 3, heads, depth)
            q = self._norm(qkv[:, 0], p + ".q_norm").transpose(1, 0, 2)
            k = self._norm(qkv[:, 1], p + ".k_norm").transpose(1, 0, 2)
            bias = w[p + ".B_seq"] + w[p + ".B_power_rel"][:, bucket]
            out = self._sdpa(q, k, qkv[:, 2].transpose(1, 0, 2), bias)
            x = x + self._linear(out.transpose(1, 0, 2).reshape(RANK_TOKENS, width),
                                 p + ".attn_out")
            hidden = _act(self._linear(self._norm(x, p + ".ln2"), p + ".ffn.0"), self.slope)
            x = x + self._linear(hidden, p + ".ffn.2")
        tokens = self._norm(x, e + ".out_norm")
        private = _act(self._norm(self._linear(tokens.reshape(1, -1), e + ".out_proj"),
                                  e + ".out_ln"), self.slope)
        return private, tokens[:RANK_SLOTS]

    # -- Borel 2 belief grid (train.history_grid) ------------------------------------

    def _grid_axis(self, cells: np.ndarray, name: str) -> np.ndarray:
        """Mix the last slot axis of [seats, ranks, D] or [ranks, seats, D]."""
        flat = cells.reshape(-1, self.grid_width)
        qkv = self._linear(self._norm(flat, name + ".qkv.0"), name + ".qkv.1")
        q, k, v = np.split(qkv.reshape(cells.shape[:2] + (-1,)), 3, axis=-1)
        mixed = self._sdpa(q, k, v, 0.0).reshape(flat.shape)
        return cells + self._linear(mixed, name + ".out").reshape(cells.shape)

    def _grid(self, state: np.ndarray, ranks: np.ndarray, memory: np.ndarray,
              pos_seat: np.ndarray, seat: int):
        """The first four readers see BOS and their own events. The rest see all."""
        keys, values = np.split(self._linear(memory, "grid.history_kv"), 2, axis=-1)
        relative = (pos_seat - 1 - seat) % SEATS
        allowed = np.arange(SEATS)[:, None] == relative[None]
        allowed[:, 0] = True
        bias = np.where(allowed, np.float32(0.0), np.float32(-np.inf))
        queries = self._linear(state, "grid.readers").reshape(8, self.grid_width)
        readers = queries + self._sdpa(queries, keys, values,
                                       np.concatenate([bias, np.zeros_like(bias)]))
        cells = (self._linear(ranks, "grid.rank")[None] + readers[:SEATS, None]
                 + readers[SEATS:].mean(0))
        for i in range(self.grid_layers):
            p = "grid.layers.%d" % i
            cells = self._grid_axis(cells, p + ".row")
            cells = self._grid_axis(cells.transpose(1, 0, 2), p + ".column")
            flat = cells.reshape(-1, self.grid_width)
            hidden = _gelu(self._linear(self._norm(flat, p + ".ff.0"), p + ".ff.1"))
            cells = (flat + self._linear(hidden, p + ".ff.3")).reshape(cells.shape).transpose(1, 0, 2)
        slots = self._norm(np.concatenate([cells.reshape(-1, self.grid_width), readers]), "grid.norm")
        readers = slots[GRID_CELLS:]
        players = readers[:SEATS] + slots[:GRID_CELLS].reshape(SEATS, RANK_SLOTS, -1).mean(1)
        summary = np.concatenate([players, readers[SEATS:]]).reshape(-1)
        return state + self._linear(summary, "grid.to_state"), _GridContext(slots, keys, values, bias)

    def _grid_exchange(self, index: int, board: np.ndarray, slots: np.ndarray,
                       context: _GridContext):
        """Review history by relative seat, write back between rounds, then read."""
        if index in self.grid_reviews:
            p = "grid.review_query.%d" % index
            query = self._linear(self._norm(board, p + ".0"), p + ".1")
            reviews = self._sdpa(query[:, None], context.keys, context.values, context.seat_bias)
            board = board + self._linear(reviews.reshape(len(board), -1), "grid.review_out")
        if index:
            kv = self._linear(self._norm(board, "grid.write_kv.0"), "grid.write_kv.1")
            keys, values = np.split(kv, 2, axis=-1)
            slots = slots + self.w["grid.write_gate"] * self._sdpa(slots, keys, values, 0.0)
        query = self._linear(self._norm(board, "grid.read_query.0"), "grid.read_query.1")
        return board + self._linear(self._sdpa(query, slots, slots, 0.0), "grid.read_out"), slots

    # -- the decision state ---------------------------------------------------------

    def decision(self, encoded: np.ndarray, obs: np.ndarray, seat: int, round_index: int = 0,
                 positions=None, public_prefix: int = None):
        """``(state, rank_tokens)`` from the private observation and the decoder memory.

        ``encoded`` and ``positions`` are what ``memory`` returns (for the actors
        without round summaries, ``encode_stream`` and ``stream_positions``); the
        single-reader actor reads neither positions nor ``round_index``.
        ``public_prefix`` is the number of public events seen; it defaults to
        ``len(encoded) - 1``, which is that number unless the memory holds round
        summaries. ``rank_tokens`` is None without a rank frontend. For Borel 2
        it carries a private grid context into this decision's scorer."""
        w = self.w
        width, heads = self.width, self.heads
        depth = width // heads
        seat = int(seat)
        prefix = len(encoded) - 1
        if public_prefix is None:
            public_prefix = prefix
        if self.private_hidden:
            if positions is None:
                raise ValueError("the decoder actor needs the stream positions")
            observed = self.private_input(obs, seat, public_prefix)
            rank_tokens = None
            if self.rank_layers:
                private, rank_tokens = self.rank_field(observed)
            else:
                private = self._mlp(observed[None], "private", self.private_layers)
            query = self._linear(private, "query_proj") + w["seat.weight"][seat][None]
            base = self._decode(query, encoded, positions[0], positions[1], prefix, seat,
                                round_index)
            hidden = self._linear(_act(self._linear(base, "feed_forward.0"), self.slope),
                                  "feed_forward.2")
            readout = self._norm(base + hidden, "output_norm")
            combined = self._norm(np.concatenate([private, readout], 1), "trunk_norm")
            trunk = self._linear(_act(self._linear(combined, "trunk.0"), self.slope), "trunk.2")
            state = self._norm(private + trunk, "state_norm")[0]
            if self.grid_layers:
                return self._grid(state, rank_tokens, encoded, positions[0], seat)
            return state, rank_tokens
        query = (self._mlp(self.private_input(obs, seat, public_prefix)[None], "private", 2)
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
        return self._norm(state + hidden, "output_norm")[0], None

    def decision_state(self, encoded: np.ndarray, obs: np.ndarray, seat: int,
                       round_index: int = 0, positions=None) -> np.ndarray:
        """The decision state alone (``decision``); refused by an actor whose scorer
        also needs the rank tokens."""
        if self.rank_readout:
            raise ValueError("candidate_rank_readout needs the rank tokens: use decision()")
        return self.decision(encoded, obs, seat, round_index, positions)[0]

    # -- candidates -------------------------------------------------------------------

    def rank_addon(self, rank_tokens: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """``candidate_rank_addon``: each candidate's router input from the rank tokens
        of its (at most five) ranks, weighted by card count; zero for a pass."""
        proj = self._linear(np.asarray(rank_tokens, dtype=np.float32), "cand_rank_proj")
        counts = cand[:, :NUM_CARD_IDS] + cand[:, NUM_CARD_IDS:HAND_DIM]
        per_rank = np.concatenate([counts[:, :RANKS * 4].reshape(-1, RANKS, 4).sum(-1),
                                   counts[:, RANKS * 4:NUM_CARD_IDS]], 1)
        top = np.argsort(-per_rank, axis=1, kind="stable")[:, :5]
        top_count = np.take_along_axis(per_rank, top, 1)
        total = top_count.sum(1, keepdims=True)
        share = np.zeros_like(per_rank)
        np.put_along_axis(share, top, top_count / np.maximum(total, 1.0), 1)
        # Keep the original matrix product. Its row-wise normalization needs
        # only a block of temporary storage even for very wide openings.
        addon = share.dot(proj)
        weight, bias = self.w["cand_rank_norm.weight"], self.w["cand_rank_norm.bias"]
        for start in range(0, len(addon), self.router_block):
            rows = addon[start:start + self.router_block]
            rows[:] = _layer_norm(rows, weight, bias)
        addon *= self.w["cand_rank_gate"]
        addon *= (total > 0).astype(np.float32)
        return addon

    def _router(self, state: np.ndarray, x: np.ndarray, grid: _GridContext = None) -> np.ndarray:
        """``CandidateBoardRouter`` (independent rounds) for one decision's candidates.

        Every per-candidate step is row-wise except the report attention, which only
        needs the candidates' keys and values; those steps run ``router_block`` rows at a time,
        so a decision with thousands of candidates never holds their feed-forward
        activations all at once (the Botzone memory limit). Each weight is widened once
        per round, not once per block."""
        w = self.w
        r = "candidate_router"
        heads, slots = self.router_heads, self.router_slots
        width = self.router_width
        depth = width // heads
        count, block = len(x), self.router_block
        blocks = [slice(i, min(i + block, count)) for i in range(0, count, block)]
        lin, norm, slope = self._linear, self._norm, self.slope

        def dense(name):
            return w[name + ".weight"].T, w[name + ".bias"]

        def apply(x, layer):
            out = x.dot(layer[0])
            out += layer[1]
            return out

        def ffn(x, first, second):
            return apply(_act(apply(x, first), slope), second)

        def attend(q, k, v):
            """Softmax over the keys: q ``[Q, h, d]``, k and v ``[S, h, d]`` -> ``[Q, width]``."""
            out = self._sdpa(q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2), 0.0)
            return out.transpose(1, 0, 2).reshape(len(q), width)

        b = lin(state[None], r + ".board_in_proj").reshape(slots, width)
        g_b, g_x = w[r + ".g_b"], w[r + ".g_x"]
        if grid is not None:
            grid_slots = grid.slots
        for t in range(self.router_rounds):
            if grid is not None:
                b, grid_slots = self._grid_exchange(t, b, grid_slots, grid)
            p = "%s.rounds.%d" % (r, t)
            # Candidates report to the board slots: softmax across the candidates.
            k_proj, v_proj = dense(p + ".k_proj_x"), dense(p + ".v_proj_x")
            k_x = np.empty((count, heads, depth), dtype=np.float32)
            v_x = np.empty((count, heads, depth), dtype=np.float32)
            for rows in blocks:
                x1 = norm(x[rows], p + ".ln_x1")
                k_x[rows] = norm(apply(x1, k_proj).reshape(-1, heads, depth), p + ".k_norm_x")
                v_x[rows] = apply(x1, v_proj).reshape(-1, heads, depth)
            del k_proj, v_proj
            b1 = norm(b, p + ".ln_b1")
            q_b = norm(lin(b1, p + ".q_proj_b").reshape(slots, heads, depth), p + ".q_norm_b")
            b_mid = b + lin(attend(q_b, k_x, v_x), p + ".out_proj_b")
            del k_x, v_x
            bsa = norm(b_mid, p + ".ln_b_sa")
            q_sa = norm(lin(bsa, p + ".q_proj_sa").reshape(slots, heads, depth), p + ".q_norm_sa")
            k_sa = norm(lin(bsa, p + ".k_proj_sa").reshape(slots, heads, depth), p + ".k_norm_sa")
            v_sa = lin(bsa, p + ".v_proj_sa").reshape(slots, heads, depth)
            b_mid = b_mid + lin(attend(q_sa, k_sa, v_sa), p + ".out_proj_sa")
            b_new = b_mid + ffn(norm(b_mid, p + ".ln_b2"), dense(p + ".board_ffn.0"),
                                dense(p + ".board_ffn.2"))
            b_next = b + g_b[t] * (b_new - b)
            # Feedback reads the gated board: softmax across the slots, row by row.
            b3 = norm(b_next, p + ".ln_b3")
            k_b = norm(lin(b3, p + ".k_proj_b").reshape(slots, heads, depth), p + ".k_norm_b")
            v_b = lin(b3, p + ".v_proj_b").reshape(slots, heads, depth)
            q_proj, out_proj = dense(p + ".q_proj_x"), dense(p + ".out_proj_x")
            first, second = dense(p + ".cand_ffn.0"), dense(p + ".cand_ffn.2")
            # The board has read every row. Feedback can now overwrite each block.
            for rows in blocks:
                xs = x[rows]
                q_x = norm(apply(norm(xs, p + ".ln_x2"), q_proj).reshape(-1, heads, depth),
                           p + ".q_norm_x")
                x_mid = xs + apply(attend(q_x, k_b, v_b), out_proj)
                x_new = x_mid + ffn(norm(x_mid, p + ".ln_x3"), first, second)
                x[rows] = xs + g_x[t] * (x_new - xs)
            del q_proj, out_proj, first, second
            b = b_next
        first, second = dense(r + ".score_head.0"), dense(r + ".score_head.2")
        logits = np.empty(count, dtype=np.float32)
        for rows in blocks:
            logits[rows] = ffn(norm(x[rows], r + ".coda_norm"), first, second)[:, 0]
        return logits

    def candidate_logits(self, state: np.ndarray, cand: np.ndarray,
                         obs: np.ndarray = None, chunk: int = 512,
                         rank_tokens: RankInput = None) -> np.ndarray:
        """One logit per candidate of one decision. ``obs`` (unmasked) is needed
        with ``candidate_afterstate``, ``rank_tokens`` (``decision``) with
        ``candidate_rank_readout``."""
        grid = None
        if self.grid_layers:
            if not isinstance(rank_tokens, _GridContext):
                raise ValueError("belief grid requires this decision's grid context")
            grid = rank_tokens
            cells = grid.slots[:GRID_CELLS].reshape(SEATS, RANK_SLOTS, self.grid_width)
            rank_tokens = self._linear(cells.transpose(1, 0, 2).reshape(RANK_SLOTS, -1), "grid.to_rank")
        if self.rank_readout and rank_tokens is None:
            raise ValueError("candidate_rank_readout requires rank_tokens")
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
        del parts
        if self.router_rounds:
            state = np.asarray(state, dtype=np.float32)
            x = self._linear(actions, "candidate_router.cand_in_proj")
            del actions
            x += self._linear(state[None], "candidate_router.state_to_cand")
            if self.rank_readout:
                x += self.rank_addon(rank_tokens, cand)
            return self._router(state, x, grid)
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
                      obs: np.ndarray = None, rank_tokens: RankInput = None) -> np.ndarray:
        """Score every legal action of ``state`` (pyengine) for the seat to move."""
        from . import pyengine as pe
        cand = pe.encode_actions(actions, state, state.to_move)
        if self.afterstate and obs is None:
            obs = pe.encode_observation(state, state.to_move)
        return self.candidate_logits(context, cand, obs, rank_tokens=rank_tokens)

    def logits(self, tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray,
               obs: np.ndarray, seat: int, cand: np.ndarray, round_index: int = 0) -> np.ndarray:
        """One logit per candidate; the greedy policy takes the argmax."""
        encoded, positions = self.memory(tokens, rounds, phases, round_index)
        state, rank_tokens = self.decision(encoded, obs, seat, round_index, positions,
                                           public_prefix=len(np.asarray(tokens).reshape(-1, TOKEN_DIM)))
        return self.candidate_logits(state, cand, obs, rank_tokens=rank_tokens)


class IncrementalStream(object):
    """Branch-local causal KV cache; frozen actor weights are shared."""

    def __init__(self, actor):
        if actor.summary_tokens:
            raise ValueError("the incremental stream encodes the whole match as one stream; "
                             "a round-summary actor reads per-round encodings and summaries")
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
