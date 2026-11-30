"""Style space, behaviour histograms and schema 2 round logs."""

import gd
import numpy as np
import pytest

from train import styles as style_lib
from train.buffer import Decision
from train.logs import DRIVER_BOT, DRIVER_POLICY, TOKEN_DIM, save_round


# --- style space ----------------------------------------------------------

def test_slot_layout_is_generic_over_the_style_dimension():
    for dim in (style_lib.FALLBACK_STYLE_DIM, style_lib.FALLBACK_STYLE_DIM + 3):
        mapping = style_lib.slot_map(dim)
        assert len(mapping) == dim and sorted(mapping.values()) == list(range(dim))
        assert mapping["bomb_threshold"] == 0
        assert mapping["temperature"] == dim - 1
        assert mapping["follow_aggression"] == dim - 4
    with pytest.raises(ValueError):
        style_lib.slot_map(len(style_lib.TAIL_SLOT_NAMES) + 1)


def test_region_sampling_stays_in_its_box_and_regions_are_disjoint():
    space = style_lib.StyleSpace.default()
    rng = np.random.default_rng(3)
    train = [space.sample(rng, "train") for _ in range(300)]
    heldout = [space.sample(rng, "heldout") for _ in range(300)]
    assert all(space.in_bounds(v) for v in train + heldout)
    assert all(v.dtype == np.float32 and v.shape == (space.dim,) for v in train + heldout)
    assert not any(space.in_heldout(v) for v in train)
    assert all(space.in_heldout(v) for v in heldout)
    assert {style_lib.region_of(space, v) for v in train} == {"train"}
    assert {style_lib.region_of(space, v) for v in heldout} == {"heldout"}
    # Each held-out slot really is confined to its sub-range.
    stack = np.stack(heldout)
    for name, low, high in space.heldout:
        column = stack[:, space.index(name)]
        assert column.min() >= low and column.max() <= high


def test_mixed_region_draws_from_both_regions():
    space = style_lib.StyleSpace.default()
    rng = np.random.default_rng(11)
    labels = [style_lib.region_of(space, space.sample(rng, "mixed", 0.5)) for _ in range(400)]
    assert set(labels) == {"train", "heldout"}
    assert 0.3 < labels.count("heldout") / len(labels) < 0.7


def test_style_space_rejects_impossible_heldout_rules():
    with pytest.raises(ValueError):
        style_lib.StyleSpace.default(heldout={"bomb_threshold": (0.0, 1.0)})
    with pytest.raises(ValueError):
        style_lib.StyleSpace.default(heldout={"no_such_slot": (0.1, 0.2)})
    with pytest.raises(ValueError):
        style_lib.StyleSpace.default(heldout={})


def test_neutral_and_unknown_styles_have_the_declared_shape():
    dim = style_lib.style_dim()
    assert style_lib.neutral(dim).shape == (dim,)
    assert np.isfinite(style_lib.neutral(dim)).all()
    assert np.isnan(style_lib.unknown_style(dim)).all()
    assert style_lib.region_of(style_lib.StyleSpace.default(),
                               style_lib.unknown_style(dim)) == "unknown"


def test_match_style_rng_is_deterministic_per_match():
    first = style_lib.match_style_rng(5, 1, 2).random(4)
    assert np.array_equal(first, style_lib.match_style_rng(5, 1, 2).random(4))
    assert not np.array_equal(first, style_lib.match_style_rng(5, 1, 3).random(4))
    assert not np.array_equal(first, style_lib.match_style_rng(5, 2, 2).random(4))


# --- behaviour histograms -------------------------------------------------

class FakeAction:
    def __init__(self, kind, key=0):
        self.type, self.key = kind, key


class FakeEvent:
    def __init__(self, seat, kind, key=0, step=0, env_id=0, match_id=0, round_index=0):
        self.seat, self.action, self.step = seat, FakeAction(kind, key), step
        self.env_id, self.match_id, self.round_index = env_id, match_id, round_index
        self.phase = int(gd.Phase.Play)


def test_behaviour_histogram_counts_leads_bombs_and_types():
    events = [FakeEvent(0, "Single", key=3, step=0), FakeEvent(1, "Pass", step=1),
              FakeEvent(2, "Pass", step=2), FakeEvent(3, "Pass", step=3),
              FakeEvent(0, "Bomb", key=(4, 14), step=4), FakeEvent(1, "Pass", step=5),
              FakeEvent(2, "Pass", step=6), FakeEvent(3, "Pass", step=7),
              FakeEvent(0, "Pair", key=9, step=8)]
    histogram = style_lib.behaviour_histogram(events)
    seat0 = histogram["0"]
    assert seat0["plays"] == 3 and seat0["leads"] == 3 and seat0["bombs"] == 1
    assert seat0["type_frequency"] == {"Single": 1, "Bomb": 1, "Pair": 1}
    assert seat0["bomb_fraction"] == pytest.approx(1 / 3)
    assert seat0["mean_bomb_step"] == 4
    # Lead rank uses the bomb key's power component, not its size.
    assert seat0["mean_lead_rank"] == pytest.approx((3 + 14 + 9) / 3)
    assert histogram["1"]["passes"] == 2 and histogram["1"]["plays"] == 0
    merged = style_lib.merge_behaviour([histogram])
    assert merged["plays"] == 3 and merged["leads"] == 3 and merged["passes"] == 6


def test_behaviour_histogram_ignores_non_play_phases():
    event = FakeEvent(0, "Single")
    event.phase = int(gd.Phase.Play) + 1
    assert style_lib.behaviour_histogram([event]) == {}


# --- schema 2 round logs --------------------------------------------------

def make_round(seats=(0, 1, 2, 3)):
    tokens = np.zeros((len(seats), TOKEN_DIM), dtype=np.uint8)
    for index, seat in enumerate(seats):
        tokens[index, seat] = 1
    decisions = [Decision(np.zeros(1849, np.uint8), np.zeros(154, np.uint8),
                          np.zeros((3, 54), np.uint8), seat=seat, phase=3, prefix=index)
                 for index, seat in enumerate(seats)]
    return decisions, list(tokens)


def test_schema_two_round_trips_every_new_field(tmp_path):
    dim = style_lib.style_dim()
    decisions, tokens = make_round()
    styles = np.arange(4 * dim, dtype=np.float32).reshape(4, dim)
    meta = {"match_id": 12, "round_index": 3, "env_id": 2, "styles": styles,
            "seat_driver": [DRIVER_BOT, DRIVER_POLICY, DRIVER_BOT, DRIVER_POLICY],
            "style_region": "heldout", "styled": True}
    path = tmp_path / "round.npz"
    save_round(path, decisions, tokens, group="g", meta=meta)
    with np.load(path, allow_pickle=False) as data:
        assert int(data["schema_version"]) == 2
        assert set(data.files) == {"schema_version", "group", "obs", "hidden", "seat",
                                   "prefix", "tokens", "driver", "styles", "seat_driver",
                                   "match_id", "round_index", "env_id", "style_region", "styled"}
        assert int(data["match_id"]) == 12 and int(data["round_index"]) == 3
        assert int(data["env_id"]) == 2 and str(data["style_region"]) == "heldout"
        assert bool(data["styled"]) is True
        np.testing.assert_array_equal(data["styles"], styles)
        np.testing.assert_array_equal(data["seat_driver"], meta["seat_driver"])
        # The per-decision driver is exactly the seat's driver: a policy row can
        # never be bot-driven and a bot row can never be policy-driven.
        np.testing.assert_array_equal(data["driver"], [DRIVER_BOT, DRIVER_POLICY,
                                                       DRIVER_BOT, DRIVER_POLICY])
        for seat, driver in zip(data["seat"], data["driver"]):
            assert driver == meta["seat_driver"][seat]


def test_schema_one_is_still_written_without_meta(tmp_path):
    decisions, tokens = make_round()
    path = tmp_path / "round.npz"
    save_round(path, decisions, tokens, group="g")
    with np.load(path, allow_pickle=False) as data:
        assert int(data["schema_version"]) == 1
        assert set(data.files) == {"schema_version", "group", "obs", "hidden",
                                   "seat", "prefix", "tokens"}


def test_schema_two_rejects_malformed_style_metadata(tmp_path):
    decisions, tokens = make_round()
    meta = {"match_id": 0, "round_index": 0, "env_id": 0,
            "styles": np.zeros((3, style_lib.style_dim()), np.float32),
            "seat_driver": [0, 0, 0, 0], "style_region": "train", "styled": True}
    with pytest.raises(ValueError, match="one style vector and driver per seat"):
        save_round(tmp_path / "bad.npz", decisions, tokens, group="g", meta=meta)
