// Python bindings. The specification is docs/PY_API.md and the suites in
// tests/, which compare us with oracle/gd_reference.py shape for shape.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gd/bots.h"
#include "gd/encoder.h"
#include "gd/env.h"
#include "gd/movegen.h"
#include "gd/rules.h"
#include "gd/search.h"
#include "gd/state.h"

namespace py = pybind11;
using namespace gd;

namespace {

// Preserve native offsets for existing snapshots. Assignment can copy arbitrary
// padding from a generated Action into the top play or a seat's last action.
// Decompose the padded aggregates so adding a member requires a decision here.
std::array<char, sizeof(MatchState)> state_bytes(const MatchState& s) {
  std::array<char, sizeof(MatchState)> bytes{};
  const auto copy = [&]<class T>(const T& field) {
    static_assert(std::has_unique_object_representations_v<T>);
    const auto offset = reinterpret_cast<std::uintptr_t>(&field) - reinterpret_cast<std::uintptr_t>(&s);
    std::memcpy(bytes.data() + offset, &field, sizeof(field));
  };
  const auto fields = [&](const auto&... items) { (copy(items), ...); };
  const auto& [levels, fails, owner, index, winner, order, has_prev, round, rng] = s;
  fields(levels, fails, owner, index, winner, order, has_prev, rng);
  const auto& [hands, played, level, mover, holder, top, passes, finish_pos, finish_order,
               finished, out, phase, steps, last, acted, tribute, moves, anti, red, payers,
               receivers, paid, returned, step, leader] = round;
  fields(hands, played, level, mover, holder, passes, finish_pos, finish_order, finished,
         out, phase, steps, acted, tribute, moves, anti, red, payers, receivers, paid,
         returned, step, leader);
  const auto action = [&](const Action& a) {
    const auto& [type, key, size, wilds, pair, cards] = a;
    fields(type, key, size, wilds, pair, cards);
  };
  action(top);
  for (const auto& a : last) action(a);
  return bytes;
}

void require_range(int value, int low, int high, const char* field) {
  if (value < low || value > high)
    throw py::value_error(std::string(field) + " outside valid range");
}

void require_size(size_t actual, size_t expected, const char* field) {
  if (actual != expected)
    throw py::value_error(std::string(field) + " has incorrect length");
}

std::array<int8_t, 2> team_values(const std::vector<int>& v, int high, const char* field) {
  require_size(v.size(), 2, field);
  for (int x : v) require_range(x, 0, high, field);
  return {int8_t(v[0]), int8_t(v[1])};
}

std::array<int8_t, 4> seat_order(const std::vector<int>& v, const char* field) {
  require_size(v.size(), 4, field);
  if (std::set<int>(v.begin(), v.end()) != std::set<int>{0, 1, 2, 3})
    throw py::value_error(std::string(field) + " must be a permutation of seats 0..3");
  return {int8_t(v[0]), int8_t(v[1]), int8_t(v[2]), int8_t(v[3])};
}

// The native rank lookup uses strchr, where NUL would match the terminator.
// Keep malformed tokens invalid without splitting or joining adjacent cards.
std::string card_text(std::string text) {
  std::replace(text.begin(), text.end(), '\0', '?');
  return text;
}

Hand hand_from(const std::vector<int>& cs) {
  Hand h;
  for (int c : cs) {
    require_range(c, 0, kNumCardIds - 1, "card id");
    if (h.count(static_cast<CardId>(c)) >= 2)
      throw py::value_error("a hand cannot contain more than two copies of a card");
    h.add(static_cast<CardId>(c));
  }
  return h;
}

// Any fixed array or card list as a Python list of ints.
template <typename C>
std::vector<int> ints(const C& c) {
  return std::vector<int>(std::begin(c), std::end(c));
}

// The oracle's key shape: a plain int, except Bomb which is (size, power).
py::object key_object(Type t, int key, int bomb_size) {
  if (t == Type::Bomb) return py::make_tuple(bomb_size, key);
  return py::int_(key);
}

py::set readings_to_set(const std::vector<Reading>& rs) {
  py::set out;
  for (const auto& r : rs)
    out.add(py::make_tuple(py::str(type_name(r.type)),
                           key_object(r.type, r.key, r.bomb_size)));
  return out;
}

// Turns an oracle-shaped (type, key) pair into an Action carrying no cards.
Action action_from_reading(const py::object& obj) {
  Action a;
  if (obj.is_none()) return a;   // leading
  const auto t = obj.cast<py::tuple>();
  if (t.size() != 2 && t.size() != 3)
    throw py::value_error("expected (type, key) or (type, key, cards)");
  const std::string name = t[0].cast<std::string>();
  for (int i = 0; i < static_cast<int>(Type::kNumTypes); ++i) {
    if (name == type_name(static_cast<Type>(i))) { a.type = static_cast<Type>(i); break; }
  }
  if (name != type_name(a.type)) throw py::value_error("unknown action type");
  if (a.type == Type::Bomb) {
    const auto k = t[1].cast<py::tuple>();
    require_size(k.size(), 2, "bomb key");
    const int size = k[0].cast<int>(), power = k[1].cast<int>();
    require_range(size, 4, 10, "bomb size");
    require_range(power, 0, kNumRanks - 1, "bomb power");
    a.bomb_size = static_cast<int8_t>(size);
    a.key = static_cast<int8_t>(power);
  } else if (a.type != Type::Pass) {
    const int key = t[1].cast<int>();
    int width = kNumPowers;
    switch (a.type) {
      case Type::FullHouse:
      case Type::Triple: width = kNumRanks; break;
      case Type::Straight:
      case Type::StraightFlush: width = kNumStraightWindows; break;
      case Type::Tube: width = kNumTubeWindows; break;
      case Type::Plate: width = kNumPlateWindows; break;
      case Type::JokerBomb: width = 1; break;
      default: break;
    }
    require_range(key, 0, width - 1, "action key");
    a.key = static_cast<int8_t>(key);
  }
  return a;
}

py::tuple action_triple(const Action& a) {
  const auto cs = a.cards.to_vector();
  py::tuple cards(cs.size());
  for (size_t i = 0; i < cs.size(); ++i) cards[i] = py::int_(int(cs[i]));
  return py::make_tuple(py::str(type_name(a.type)),
                        key_object(a.type, a.key, a.bomb_size), cards);
}

int count_finished(const std::array<int8_t, 4>& order) {
  int n = 0;
  for (int8_t s : order) n += (s >= 0) ? 1 : 0;
  return n;
}

template <typename T>
py::array_t<T> view_of(const std::span<const T>& s, const DecisionBatch& batch) {
  // A read-only view that aliases the engine's own buffers, as DESIGN.md 5.3
  // requires. Valid until the next pending() or step().
  auto a = py::array_t<T>({static_cast<py::ssize_t>(s.size())},
                         {static_cast<py::ssize_t>(sizeof(T))}, s.data(),
                         py::cast(&batch, py::return_value_policy::reference));
  a.attr("setflags")(false);
  return a;
}

// ---- Borel 2 can_beat labels (train/history_aux.py) -------------------------

// The action an encoded candidate row (encode_action, kActDim floats) stands
// for: cards, type, key, bomb size and wilds. fh_pair_rank and the tribute
// flags are not encoded and not needed to compare plays.
Action action_from_encoded(const float* row) {
  Action a;
  for (int c = 0; c < kNumCardIds; ++c) {
    const uint64_t bit = uint64_t{1} << c;
    if (row[kActCards1 + c] > 0.5f) a.cards.has1 |= bit;
    if (row[kActCards2 + c] > 0.5f) a.cards.has2 |= bit;
  }
  auto argmax = [row](int offset, int width) {
    int best = -1;
    for (int i = 0; i < width; ++i)
      if (row[offset + i] > 0.5f) best = i;
    return best;
  };
  const int type = argmax(kActType, static_cast<int>(Type::kNumTypes));
  if (type < 0) throw py::value_error("encoded candidate without a type");
  a.type = static_cast<Type>(type);
  a.key = static_cast<int8_t>(std::max(0, argmax(kActKey, kNumPowers)));
  if (a.type == Type::Bomb) a.bomb_size = static_cast<int8_t>(argmax(kActBombSize, 7) + 4);
  a.wilds = static_cast<int8_t>(std::max(0, argmax(kActWilds, 3)));
  return a;
}

// Whether `hand` can answer `top` at `level`: 0 not at all, 1 only with a
// bomb-class play, 2 with an ordinary play; and whether one legal answer
// empties the hand. Every legal reading counts (ActionConfig{}: no pruning,
// no suit dedup, every use of the wild cards).
std::pair<int, int> can_beat_label(const Hand& hand, int level, const Action& top,
                                   const RuleConfig& rules, std::vector<Action>& scratch) {
  scratch.clear();
  generate_moves(hand, level, top, ActionConfig{}, rules, scratch);
  int cls = 0;
  int finish = 0;
  const int size = hand.size();
  for (const Action& a : scratch) {
    if (a.is_pass()) continue;
    cls = std::max(cls, is_bomb_class(a.type) ? 1 : 2);
    if (a.cards.size() == size) finish = 1;
  }
  return {cls, finish};
}

}  // namespace

PYBIND11_MODULE(_gd_core, m) {
  m.doc() = "Guandan rules engine. See docs/PY_API.md.";
  m.attr("OBS_DIM") = kObsDim;
  m.attr("ACT_DIM") = kActDim;
  m.attr("NUM_ABSTRACT") = kNumAbstract;
  // Layout constants, so that the golden tests pin the offsets from Python too.
  m.attr("ACT_CARDS1") = kActCards1;
  m.attr("ACT_CARDS2") = kActCards2;
  m.attr("ACT_TYPE") = kActType;
  m.attr("ACT_KEY") = kActKey;
  m.attr("ACT_BOMB_SIZE") = kActBombSize;
  m.attr("ACT_WILDS") = kActWilds;
  m.attr("ACT_TRIBUTE_FLAGS") = kActTributeFlags;
  m.attr("OBS_OWN_HAND") = kObsOwnHand;
  m.attr("OBS_UNSEEN") = kObsUnseen;
  m.attr("OBS_PLAYED") = kObsPlayed;
  m.attr("OBS_CARDS_LEFT") = kObsCardsLeft;
  m.attr("OBS_FINISH_STATUS") = kObsFinishStatus;
  m.attr("OBS_LEVELS") = kObsLevels;
  m.attr("OBS_WILD_HELD") = kObsWildHeld;
  m.attr("OBS_WILD_UNSEEN") = kObsWildUnseen;
  m.attr("OBS_WILD_FLAGS") = kObsWildFlags;
  m.attr("OBS_TRICK_TOP") = kObsTrickTop;
  m.attr("OBS_TRICK_HOLDER") = kObsTrickHolder;
  m.attr("OBS_TRICK_PASSES") = kObsTrickPasses;
  m.attr("OBS_TRICK_LEADING") = kObsTrickLeading;
  m.attr("OBS_LAST_ACTION") = kObsLastAction;
  m.attr("OBS_PHASE") = kObsPhase;
  m.attr("OBS_ROLES") = kObsRoles;
  m.attr("OBS_TRIBUTE") = kObsTribute;
  m.attr("OBS_KNOWN_HOLDINGS") = kObsKnownHoldings;

  // ---- configuration ------------------------------------------------------
  py::enum_<Phase>(m, "Phase")
      .value("Deal", Phase::Deal).value("Tribute", Phase::Tribute)
      .value("BackTribute", Phase::BackTribute).value("Play", Phase::Play)
      .value("RoundEnd", Phase::RoundEnd).value("MatchEnd", Phase::MatchEnd);

  py::enum_<TributeTie>(m, "TributeTie")
      .value("Upstream", TributeTie::Upstream)
      .value("LastFinisher", TributeTie::LastFinisher)
      .value("Downstream", TributeTie::Downstream);

  py::enum_<FirstLeader>(m, "FirstLeader")
      .value("Random", FirstLeader::Random)
      .value("Fixed", FirstLeader::Fixed);

  py::class_<RuleConfig>(m, "RuleConfig")
      .def(py::init<>())
      .def_static("house", &RuleConfig::house)
      .def_static("botzone", &RuleConfig::botzone)
      .def_static("ogd", &RuleConfig::ogd)
      .def_readwrite("tribute_tie", &RuleConfig::tribute_tie)
      .def_readwrite("pure_wild_declarations", &RuleConfig::pure_wild_declarations)
      .def_readwrite("back_tribute_level_cards", &RuleConfig::back_tribute_level_cards)
      .def_readwrite("back_tribute_fallback", &RuleConfig::back_tribute_fallback)
      .def_readwrite("full_house_joker_pair", &RuleConfig::full_house_joker_pair)
      .def_readwrite("a_fail_on_loss", &RuleConfig::a_fail_on_loss)
      .def_readwrite("a_fail_limit", &RuleConfig::a_fail_limit)
      .def_readwrite("a_fail_reset_level", &RuleConfig::a_fail_reset_level)
      .def_readwrite("tribute_between_partners", &RuleConfig::tribute_between_partners)
      .def_readwrite("first_leader", &RuleConfig::first_leader)
      .def_readwrite("fixed_first_leader", &RuleConfig::fixed_first_leader);

  py::enum_<WildUsage>(m, "WildUsage")
      .value("Minimal", WildUsage::Minimal)
      .value("All", WildUsage::All);

  py::class_<ActionConfig>(m, "ActionConfig")
      .def(py::init<>())
      .def_static("full", &ActionConfig::full)
      .def_readwrite("prune_dominated_readings", &ActionConfig::prune_dominated_readings)
      .def_readwrite("suit_dedup", &ActionConfig::suit_dedup)
      .def_readwrite("wild_usage", &ActionConfig::wild_usage);

  py::class_<Action>(m, "Action")
      .def(py::init<>())
      .def_property_readonly("type", [](const Action& a) { return std::string(type_name(a.type)); })
      .def_readonly("key", &Action::key)
      .def_readonly("bomb_size", &Action::bomb_size)
      .def_readonly("wilds", &Action::wilds)
      .def_readonly("fh_pair_rank", &Action::fh_pair_rank)
      .def_property_readonly("cards", [](const Action& a) { return ints(a.cards.to_vector()); })
      .def_property_readonly("abstract_id", [](const Action& a) { return abstract_id(a); })
      .def_property_readonly("is_pass", &Action::is_pass)
      .def("as_tuple", &action_triple)
      .def("__repr__", &Action::to_string);

  py::class_<DealSpec>(m, "DealSpec")
      .def(py::init<>())
      .def_property("hands",
          [](const DealSpec& d) {
            std::vector<std::vector<int>> out;
            for (const auto& h : d.hands) out.push_back(ints(h.to_vector()));
            return out;
          },
          [](DealSpec& d, const std::vector<std::vector<int>>& hs) {
            require_size(hs.size(), 4, "hands");
            std::array<Hand, 4> hands;
            for (size_t i = 0; i < 4; ++i) hands[i] = hand_from(hs[i]);
            d.hands = hands;
          })
      .def_property("level", [](const DealSpec& d) { return int(d.level); },
                    [](DealSpec& d, int v) { require_range(v, 0, 12, "level"); d.level = int8_t(v); })
      .def_property("team_levels",
          [](const DealSpec& d) { return ints(d.team_levels); },
          [](DealSpec& d, const std::vector<int>& v) {
            d.team_levels = team_values(v, kNumRanks - 1, "team_levels");
          })
      .def_property("fails",
          [](const DealSpec& d) { return ints(d.fails); },
          [](DealSpec& d, const std::vector<int>& v) {
            d.fails = team_values(v, 127, "fails");
          })
      .def_property("owner", [](const DealSpec& d) { return int(d.owner); },
                    [](DealSpec& d, int v) { require_range(v, -1, 1, "owner"); d.owner = int8_t(v); })
      .def_property("leader", [](const DealSpec& d) { return int(d.leader); },
                    [](DealSpec& d, int v) { require_range(v, -1, 3, "leader"); d.leader = int8_t(v); })
      .def_property("prev_order",
          [](const DealSpec& d) { return ints(d.prev_order); },
          [](DealSpec& d, const std::vector<int>& v) {
            d.prev_order = seat_order(v, "prev_order");
            d.has_prev = true;
          });

  py::class_<RoundResult>(m, "RoundResult")
      .def_readonly("env_id", &RoundResult::env_id)
      .def_readonly("match_id", &RoundResult::match_id)
      .def_readonly("round_index", &RoundResult::round_index)
      .def_property_readonly("order", [](const RoundResult& r) { return ints(r.order); })
      .def_property_readonly("num_finished_seats",
                             [](const RoundResult& r) { return int(r.num_out); })
      .def_property_readonly("winning_team", [](const RoundResult& r) { return int(r.winning_team); })
      .def_property_readonly("gain", [](const RoundResult& r) { return int(r.gain); })
      .def_property_readonly("levels", [](const RoundResult& r) { return ints(r.levels); })
      .def_property_readonly("fails", [](const RoundResult& r) { return ints(r.fails); })
      .def_property_readonly("next_owner", [](const RoundResult& r) { return int(r.next_owner); })
      .def_property_readonly("match_winner", [](const RoundResult& r) { return int(r.match_winner); })
      .def_property_readonly("round_level", [](const RoundResult& r) { return int(r.round_level); })
      .def_property_readonly("seat_return", [](const RoundResult& r) { return ints(r.seat_return); });

  py::class_<MatchState>(m, "MatchState")
      .def(py::init<>())
      .def_property_readonly("levels", [](const MatchState& s) { return ints(s.levels); })
      .def_property_readonly("fails", [](const MatchState& s) { return ints(s.fails); })
      .def_property_readonly("owner", [](const MatchState& s) { return int(s.owner); })
      .def_property_readonly("round_index", [](const MatchState& s) { return int(s.round_index); })
      .def_property_readonly("winner", [](const MatchState& s) { return int(s.winner); })
      .def_property_readonly("phase", [](const MatchState& s) { return s.round.phase; })
      .def_property_readonly("level", [](const MatchState& s) { return int(s.round.level); })
      .def_property_readonly("to_move", [](const MatchState& s) { return int(s.round.to_move); })
      .def_property_readonly("top_is_open",
                             [](const MatchState& s) { return s.round.top.is_pass(); })
      .def_property_readonly("at_deal_start", [](const MatchState& s) {
        const auto& r = s.round;
        // A simultaneous tribute can have one choice but no public moves yet.
        return (r.phase == Phase::Tribute || r.phase == Phase::Play) &&
               r.steps == 0 && r.tribute_step == 0 && r.num_tribute_moves == 0;
      })
      .def_property_readonly("order", [](const MatchState& s) { return ints(s.round.order); })
      .def("hand_size", [](const MatchState& s, int seat) {
        require_range(seat, 0, 3, "seat");
        return s.round.hands[seat].size();
      }, py::arg("seat"))
      .def("hand", [](const MatchState& s, int seat) {
        require_range(seat, 0, 3, "seat");
        return ints(s.round.hands[seat].to_vector());
      }, py::arg("seat"))
      .def("played", [](const MatchState& s, int seat) {
        require_range(seat, 0, 3, "seat");
        return ints(s.round.played[seat].to_vector());
      }, py::arg("seat"))
      // Settled public card movements of this round as (payer, receiver, card,
      // back) in engine order: tributes in pending-list order, then
      // back-tributes in the same order. A held exchange choice is not listed.
      .def_property_readonly("tribute_moves", [](const MatchState& s) {
        py::list out;
        for (int i = 0; i < s.round.num_tribute_moves; ++i) {
          const TributeMove& t = s.round.tribute_moves[i];
          out.append(py::make_tuple(int(t.payer), int(t.receiver), int(t.card), t.back));
        }
        return out;
      })
      .def("hash", [](const MatchState& s) { return s.hash(); })
      .def("serialize", [](const MatchState& s) {
        const auto bytes = state_bytes(s);
        return py::bytes(bytes.data(), bytes.size());
      })
      .def("determinize_uniform", &determinize_uniform,
           py::arg("observer"), py::arg("seed"))
      .def("determinize_weighted", [](const MatchState& s, int observer, uint64_t seed,
                                      const std::vector<float>& weights, bool conditional) {
        if (weights.size() != 3 * kNumCardIds)
          throw std::invalid_argument("weights must hold 3 x 54 entries (relative seat, card)");
        SeatWeights table{};
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < kNumCardIds; ++c) table[r][c] = weights[r * kNumCardIds + c];
        return determinize_weighted(s, observer, seed, table, conditional);
      }, py::arg("observer"), py::arg("seed"), py::arg("weights"),
         py::kw_only(), py::arg("conditional") = false,
         "Weighted hidden-hand sample: weights[(r - 1) * 54 + card] for the seat r "
         "places after the observer (r = 1, 2, 3); see gd/search.h.")
      .def_static("deserialize", [](const py::bytes& b) {
        MatchState s;
        const std::string str = b;
        if (str.size() != sizeof(MatchState))
          throw std::runtime_error("bad MatchState blob");
        std::memcpy(&s, str.data(), sizeof(MatchState));
        return s;
      }, py::arg("blob"))
      .def("observation", [](const MatchState& s, int seat, const RuleConfig& rules) {
        require_range(seat, 0, 3, "seat");
        py::array_t<float> out(kObsDim);
        encode_observation(s, seat, std::span<float>(out.mutable_data(), kObsDim), rules);
        return out;
      }, py::arg("seat"), py::arg("rules") = RuleConfig::house());

  py::class_<Engine>(m, "Engine")
      .def(py::init<RuleConfig, ActionConfig>(),
           py::arg("rules") = RuleConfig::house(), py::arg("actions") = ActionConfig{})
      .def("new_match", [](const Engine& e, MatchState& s, uint64_t seed) {
        e.new_match(s, seed);
      }, py::arg("state"), py::arg("seed"))
      .def("set_deal", &Engine::set_deal, py::arg("state"), py::arg("deal"))
      .def("begin_round", &Engine::begin_round, py::arg("state"))
      .def("legal_actions", [](const Engine& e, const MatchState& s) {
        std::vector<Action> out;
        e.legal_actions(s, out);
        return out;
      }, py::arg("state"))
      .def("apply", &Engine::apply, py::arg("state"), py::arg("action"))
      .def_property("auto_pass", &Engine::auto_pass, &Engine::set_auto_pass)
      .def("end_round", [](const Engine& e, MatchState& s) {
        RoundResult r;
        e.end_round(s, r);
        return r;
      }, py::arg("state"))
      .def("encode_action", [](const Engine& e, const Action& a, const MatchState& s, int seat) {
        require_range(seat, 0, 3, "seat");
        py::array_t<float> out(kActDim);
        encode_action(a, s.round, seat, std::span<float>(out.mutable_data(), kActDim), e.rules());
        return out;
      }, py::arg("action"), py::arg("state"), py::arg("seat"))
      .def("encode_actions", [](const Engine& e, const py::sequence& actions, const MatchState& s,
                                int seat) {
        require_range(seat, 0, 3, "seat");
        const py::ssize_t n = py::len(actions);
        py::array_t<float> out({n, py::ssize_t(kActDim)});
        for (py::ssize_t i = 0; i < n; ++i) {
          const auto item = actions[i];
          if (!py::isinstance<Action>(item))
            throw py::type_error("actions must contain Action objects");
          encode_action(item.cast<const Action&>(), s.round, seat,
                        std::span<float>(out.mutable_data(i, 0), kActDim), e.rules());
        }
        return out;
      }, py::arg("actions"), py::arg("state"), py::arg("seat"))
      .def("greedy", [](const Engine& e, const MatchState& s, uint64_t seed) {
        std::vector<Action> out;
        e.legal_actions(s, out);
        uint64_t rng = seed;
        return greedy_bot(s, out, rng);
      }, py::arg("state"), py::arg("seed") = 0);

  // ---- cards and orderings ------------------------------------------------
  m.def("card_id", [](const std::string& s) { return card_from_string(card_text(s)); }, py::arg("text"));
  m.def("card_str", [](int c) {
    require_range(c, 0, kNumCardIds - 1, "card id");
    return card_to_string(static_cast<CardId>(c));
  }, py::arg("card"));
  m.def("cards", [](const std::string& s) { return ints(cards_from_string(card_text(s))); }, py::arg("text"));
  m.def("power", [](int rank, int level) {
    require_range(rank, 0, kNumPowers - 1, "rank");
    require_range(level, 0, kNumRanks - 1, "level");
    return power(rank, level);
  }, py::arg("rank"), py::arg("level"));
  m.def("abstract_action_count", [] { return kNumAbstract; });

  // ---- readings -----------------------------------------------------------
  m.def("interpret", [](const std::vector<int>& cs, int level) {
    require_range(level, 0, kNumRanks - 1, "level");
    return readings_to_set(interpret(hand_from(cs), level));
  }, py::arg("cards"), py::arg("level"));
  m.def("best_readings", [](const std::vector<int>& cs, int level) {
    require_range(level, 0, kNumRanks - 1, "level");
    return readings_to_set(best_readings(hand_from(cs), level));
  }, py::arg("cards"), py::arg("level"));
  m.def("beats", [](const py::object& cand, const py::object& top) {
    const Action c = action_from_reading(cand);
    if (top.is_none()) return c.type != Type::Pass;
    return beats(c, action_from_reading(top));
  }, py::arg("cand"), py::arg("top"));

  m.def("abstract_id", [](const py::object& obj, std::optional<int> level) {
    if (py::isinstance<Action>(obj)) return abstract_id(obj.cast<const Action&>());
    const auto t = obj.cast<py::tuple>();
    Action a = action_from_reading(t);
    if (t.size() == 3) a.cards = hand_from(t[2].cast<std::vector<int>>());
    if (a.type == Type::FullHouse) {
      // The tuple drops the pair's power. Even a natural pair can be the
      // level rank. Use the generator's canonical pair for two wilds too.
      if (!level || a.cards.size() != 5)
        throw py::value_error("FullHouse needs a gd.Action or five cards and level");
      require_range(*level, 0, 12, "level");
      std::vector<Action> moves;
      generate_moves(a.cards, *level, Action{}, ActionConfig{}, RuleConfig::house(), moves);
      for (const Action& move : moves)
        if (move.type == a.type && move.key == a.key && move.cards == a.cards)
          return abstract_id(move);
      throw py::value_error("invalid FullHouse for this level");
    }
    if (a.type == Type::StraightFlush && a.cards.size() != 5)
      throw py::value_error("StraightFlush needs five cards to determine the suit");
    return abstract_id(a);
  }, py::arg("action"), py::arg("level") = py::none());

  // ---- move generation ----------------------------------------------------
  m.def("can_beat_labels", [](py::array_t<float, py::array::c_style | py::array::forcecast> cand,
                              py::array_t<uint8_t, py::array::c_style | py::array::forcecast> hands,
                              py::array_t<int32_t, py::array::c_style | py::array::forcecast> levels,
                              const RuleConfig& rules) {
    // One label per item: candidate row i (as the new top) against hand i.
    if (cand.ndim() != 2 || cand.shape(1) != kActDim)
      throw py::value_error("cand must be [items, ACT_DIM]");
    const py::ssize_t n = cand.shape(0);
    if (hands.ndim() != 2 || hands.shape(0) != n || hands.shape(1) != kNumCardIds)
      throw py::value_error("hands must be [items, 54] card counts");
    if (levels.ndim() != 1 || levels.shape(0) != n)
      throw py::value_error("levels must be [items]");
    std::vector<Action> tops(static_cast<size_t>(n));
    std::vector<Hand> held(static_cast<size_t>(n));
    const float* c = cand.data();
    const uint8_t* h = hands.data();
    const int32_t* lv = levels.data();
    for (py::ssize_t i = 0; i < n; ++i) {
      tops[i] = action_from_encoded(c + i * kActDim);
      if (tops[i].is_pass() || tops[i].type == Type::Tribute || tops[i].type == Type::BackTribute)
        throw py::value_error("can_beat labels need a played candidate, not a pass or exchange");
      require_range(lv[i], 0, 12, "level");
      for (int card = 0; card < kNumCardIds; ++card) {
        const int k = h[i * kNumCardIds + card];
        require_range(k, 0, 2, "card count");
        held[i].add_n(static_cast<CardId>(card), k);
      }
    }
    py::array_t<int8_t> out({n, py::ssize_t(2)});
    int8_t* o = out.mutable_data();
    {
      py::gil_scoped_release release;
      std::vector<Action> scratch;
      for (py::ssize_t i = 0; i < n; ++i) {
        const auto [cls, finish] = held[i].empty()
            ? std::pair<int, int>{0, 0}
            : can_beat_label(held[i], lv[i], tops[i], rules, scratch);
        o[2 * i] = static_cast<int8_t>(cls);
        o[2 * i + 1] = static_cast<int8_t>(finish);
      }
    }
    return out;
  }, py::arg("cand"), py::arg("hands"), py::arg("levels"),
     py::arg("rules") = RuleConfig::house(),
     "Borel 2 can_beat labels: per item [class, finish]; class 0 cannot answer the "
     "candidate, 1 only with a bomb, 2 with an ordinary play; finish 1 if one answer "
     "empties the hand.");

  m.def("legal_actions", [](const std::vector<int>& hand, int level, const py::object& top) {
    require_range(level, 0, kNumRanks - 1, "level");
    std::vector<Action> out;
    generate_moves(hand_from(hand), level, action_from_reading(top), ActionConfig{},
                   RuleConfig::house(), out);
    py::set result;
    for (const auto& a : out) result.add(action_triple(a));
    return result;
  }, py::arg("hand"), py::arg("level"), py::arg("top"));

  m.def("is_legal", [](const std::vector<int>& hand, int level,
                       const py::object& top, const py::object& action) {
    require_range(level, 0, kNumRanks - 1, "level");
    Action a;
    if (py::isinstance<Action>(action)) {
      a = action.cast<Action>();
    } else {
      const auto t = action.cast<py::tuple>();
      a = action_from_reading(t);
      if (t.size() == 3) a.cards = hand_from(t[2].cast<std::vector<int>>());
    }
    return is_legal(hand_from(hand), level, action_from_reading(top), a,
                    RuleConfig::house());
  }, py::arg("hand"), py::arg("level"), py::arg("top"), py::arg("action"));

  m.def("tribute_choices", [](const std::vector<int>& hand, int level) {
    require_range(level, 0, kNumRanks - 1, "level");
    std::vector<Action> out;
    generate_tribute(hand_from(hand), level, RuleConfig::house(), out);
    std::set<int> ids;
    for (const auto& a : out) ids.insert(int(a.cards.to_vector().front()));
    return ids;
  }, py::arg("hand"), py::arg("level"));
  m.def("back_tribute_choices", [](const std::vector<int>& hand, int level) {
    require_range(level, 0, kNumRanks - 1, "level");
    std::vector<Action> out;
    generate_back_tribute(hand_from(hand), level, RuleConfig::house(), out);
    std::set<int> ids;
    for (const auto& a : out) ids.insert(int(a.cards.to_vector().front()));
    return ids;
  }, py::arg("hand"), py::arg("level"));

  // Score a visible tribute prompt without fabricating the other three hands.
  m.def("choose_visible_tribute", [](const std::vector<int>& hand, int level,
                                     bool back, bool to_partner,
                                     const std::vector<int>& selectable) {
    require_range(level, 0, 12, "level");
    MatchState state{};
    auto& r = state.round;
    r.level = static_cast<int8_t>(level);
    r.to_move = 0;
    r.hands[0] = hand_from(hand);
    r.phase = back ? Phase::BackTribute : Phase::Tribute;
    if (back) {
      r.num_tribute_moves = 1;
      r.tribute_moves[0].payer = to_partner ? 2 : 1;
      r.tribute_moves[0].receiver = 0;
    }
    std::vector<Action> options;
    if (back) generate_back_tribute(r.hands[0], level, RuleConfig::house(), options);
    else generate_tribute(r.hands[0], level, RuleConfig::house(), options);
    const Hand allowed = hand_from(selectable);
    std::erase_if(options, [&](const Action& a) { return !allowed.contains(a.cards); });
    if (options.empty()) throw py::value_error("no selectable legal tribute card");
    uint64_t rng = 0;
    return int(options[tribute_bot(state, options, rng)].cards.to_vector().front());
  }, py::arg("hand"), py::arg("level"), py::arg("back"), py::arg("to_partner"),
     py::arg("selectable"));

  // ---- round bookkeeping --------------------------------------------------
  m.def("level_gain", [](const std::vector<int>& order) {
    const LevelGain g = level_gain(seat_order(order, "order"));
    return py::make_tuple(g.team, g.gain);
  }, py::arg("order"));
  m.def("promote", [](int level, int gain) {
    require_range(level, 0, kNumRanks - 1, "level");
    if (gain < 0) throw py::value_error("gain must be nonnegative");
    return promote(level, std::min(gain, kNumRanks - 1));
  }, py::arg("level"), py::arg("gain"));
  m.def("end_of_round", [](const std::vector<int>& levels, const std::vector<int>& fails,
                           const py::object& owner, int round_level,
                           const std::vector<int>& order, const RuleConfig& rules) {
    const auto lv = team_values(levels, kNumRanks - 1, "levels");
    const auto fl = team_values(fails, 127, "fails");
    const int team = owner.is_none() ? -1 : owner.cast<int>();
    require_range(team, -1, 1, "owner");
    require_range(round_level, 0, kNumRanks - 1, "round level");
    const EndOfRound r = end_of_round(lv, fl, team, round_level, seat_order(order, "order"), rules);
    py::object winner = r.match_winner < 0 ? py::none()
                                           : py::object(py::int_(int(r.match_winner)));
    return py::make_tuple(ints(r.levels), ints(r.fails), int(r.next_owner), winner);
  }, py::arg("levels"), py::arg("fails"), py::arg("owner"), py::arg("round_level"),
     py::arg("order"), py::arg("rules") = RuleConfig::house());

  // ---- vectorized environment --------------------------------------------
  py::class_<DecisionBatch>(m, "DecisionBatch")
      .def_readonly("rows", &DecisionBatch::rows)
      .def_property_readonly("obs", [](const DecisionBatch& b) {
        py::array_t<float> a = view_of(b.obs, b);
        a.resize({static_cast<int>(b.obs.size() / kObsDim), kObsDim});
        return a;
      })
      .def_property_readonly("cand", [](const DecisionBatch& b) {
        py::array_t<float> a = view_of(b.cand, b);
        a.resize({static_cast<py::ssize_t>(b.cand.size() / kActDim), py::ssize_t(kActDim)});
        return a;
      })
      .def_property_readonly("offsets", [](const DecisionBatch& b) { return view_of(b.offsets, b); })
      .def_property_readonly("env_id", [](const DecisionBatch& b) { return view_of(b.env_id, b); })
      .def_property_readonly("seat", [](const DecisionBatch& b) { return view_of(b.seat, b); })
      .def_property_readonly("phase", [](const DecisionBatch& b) { return view_of(b.phase, b); })
      .def_property_readonly("round_index", [](const DecisionBatch& b) { return view_of(b.round_index, b); })
      .def_property_readonly("match_id", [](const DecisionBatch& b) { return view_of(b.match_id, b); })
      .def_property_readonly("greedy_choice", [](const DecisionBatch& b) { return view_of(b.greedy_choice, b); })
      .def_property_readonly("hidden_counts", [](const DecisionBatch& b) {
        auto a = view_of(b.hidden_counts, b);
        a.resize({b.rows, 3, kNumCardIds});
        return a;
      });

  py::class_<PublicActionEvent>(m, "PublicActionEvent")
      .def_readonly("env_id", &PublicActionEvent::env_id)
      .def_readonly("match_id", &PublicActionEvent::match_id)
      .def_readonly("round_index", &PublicActionEvent::round_index)
      .def_readonly("step", &PublicActionEvent::step)
      .def_readonly("seat", &PublicActionEvent::seat)
      .def_readonly("phase", &PublicActionEvent::phase)
      .def_readonly("action", &PublicActionEvent::action)
      .def_readonly("forced", &PublicActionEvent::forced)
      .def_readonly("cards_left", &PublicActionEvent::cards_left)
      .def_property_readonly("encoded_action", [](const PublicActionEvent& event) {
        py::array_t<float> a(kActDim);
        std::memcpy(a.mutable_data(), event.encoded_action.data(), sizeof(float) * kActDim);
        return a;
      });

  py::class_<VecEnv>(m, "VecEnv")
      .def(py::init([](int num_envs, int num_threads, uint64_t seed,
                       RuleConfig rules, ActionConfig actions, bool encode,
                       bool log_public_actions, int log_env_limit) {
             EnvConfig cfg;
             cfg.rules = rules;
             cfg.actions = actions;
             cfg.encode = encode;
             cfg.log_public_actions = log_public_actions;
             cfg.log_env_limit = log_env_limit;
             return new VecEnv(num_envs, num_threads, cfg, seed);
           }),
           py::arg("num_envs"), py::arg("num_threads") = 1, py::arg("seed") = 0,
           py::arg("rules") = RuleConfig::house(), py::arg("actions") = ActionConfig{},
           py::arg("encode") = true, py::arg("log_public_actions") = false,
           py::arg("log_env_limit") = -1)
      .def("reset", [](VecEnv& e, const std::vector<DealSpec>& deals,
                       const std::vector<uint64_t>& match_seeds) {
        e.reset(std::span<const DealSpec>(deals.data(), deals.size()), match_seeds);
      }, py::arg("deals") = std::vector<DealSpec>{},
         py::arg("match_seeds") = std::vector<uint64_t>{})
      .def("pending", &VecEnv::pending, py::keep_alive<0, 1>())
      .def("step", [](VecEnv& e, py::array_t<int32_t, py::array::c_style> ch) {
        if (ch.ndim() != 1) throw py::value_error("choices must be a one-dimensional int32 array");
        e.step(std::span<const int32_t>(ch.data(), ch.size()));
      }, py::arg("choices").noconvert())
      .def("drain_finished_rounds", [](VecEnv& e) {
        const auto s = e.drain_finished_rounds();
        return std::vector<RoundResult>(s.begin(), s.end());
      })
      .def("drain_public_actions", [](VecEnv& e) {
        const auto events = e.drain_public_actions();
        return std::vector<PublicActionEvent>(events.begin(), events.end());
      })
      .def("drain_public_batch", [](VecEnv& e) {
        // The history actor needs only public token fields. Copy them once into
        // owned arrays instead of allocating a Python event and action array
        // for every play/pass. Keep the scalar event API for loggers and tools.
        const auto events = e.drain_public_actions();
        constexpr int kPublicTokenDim = 4 + kActDim + kHandSize + 1;
        const auto n = static_cast<py::ssize_t>(events.size());
        py::array_t<int64_t> env_id(n), match_id(n), round_index(n), phase(n);
        py::array_t<uint8_t> tokens({n, py::ssize_t(kPublicTokenDim)});
        auto* token_data = tokens.mutable_data();
        if (n) std::memset(token_data, 0, size_t(n) * kPublicTokenDim);
        for (py::ssize_t i = 0; i < n; ++i) {
          const auto& event = events[size_t(i)];
          env_id.mutable_data()[i] = event.env_id;
          match_id.mutable_data()[i] = event.match_id;
          round_index.mutable_data()[i] = event.round_index;
          phase.mutable_data()[i] = static_cast<int64_t>(event.phase);
          auto* token = token_data + size_t(i) * kPublicTokenDim;
          token[event.seat] = 1;
          // Do not expose the private tribute flags, even if an older event
          // producer populated them. No forced-pass flag or hidden state is read.
          for (int j = 0; j < kActTributeFlags; ++j)
            token[4 + j] = static_cast<uint8_t>(event.encoded_action[j]);
          // The token has kHandSize + 1 count slots, 0..27. A count outside
          // them means an event was encoded mid-exchange; never write past it.
          if (event.cards_left < 0 || event.cards_left > kHandSize)
            throw std::out_of_range("public event cards_left outside 0..27");
          token[4 + kActDim + event.cards_left] = 1;
        }
        py::dict batch;
        batch["env_id"] = std::move(env_id);
        batch["match_id"] = std::move(match_id);
        batch["round_index"] = std::move(round_index);
        batch["phase"] = std::move(phase);
        batch["tokens"] = std::move(tokens);
        return batch;
      })
      .def("row_state", &VecEnv::row_state, py::arg("row"),
           "Copy of the MatchState behind pending row `row` (privileged: all hands).")
      .def("row_actions", [](const VecEnv& e, int row) {
        const auto& actions = e.row_actions(row);
        return std::vector<Action>(actions.begin(), actions.end());
      }, py::arg("row"))
      .def_property_readonly("num_envs", &VecEnv::num_envs);
}
