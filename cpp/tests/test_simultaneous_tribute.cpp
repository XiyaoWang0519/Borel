// RULES.md 9.2 and T-FLOW-14: a double tribute and a double back-tribute are
// chosen simultaneously and revealed together. The first seat's choice must
// not reach the second seat's observation, candidates or public events, and
// nothing moves until both have chosen.
#include <array>
#include <type_traits>
#include <vector>

#include "gd/cards.h"
#include "gd/encoder.h"
#include "gd/env.h"
#include "gd/state.h"
#include "test_util.h"

using namespace gd;

namespace {

static_assert(std::is_trivially_copyable_v<RoundState>);
static_assert(std::is_trivially_copyable_v<MatchState>);

// Previous double win by 0 and 2: the Third (seat 1) and the Dweller (seat 3)
// pay. Seat 1 holds two tied kings, seat 3 a black joker, so seat 3's card
// goes to the Banker (0) and seat 1's king to the Follower (2) whichever king
// is chosen. The Follower moves first in the back-tribute and has three
// legal returns.
DealSpec double_deal() {
  DealSpec d;
  d.level = 12;
  d.team_levels = {12, 5};
  d.owner = 0;
  d.hands = {Hand::from_string("S3 D3 S4"), Hand::from_string("SK DK S6"),
             Hand::from_string("S7 D7 S8"), Hand::from_string("SB S9 D9")};
  d.has_prev = true;
  d.prev_order = {0, 2, 1, 3};
  return d;
}

Action find(const Engine& e, const MatchState& m, const char* card) {
  const Hand want = Hand::from_string(card);
  std::vector<Action> actions;
  e.legal_actions(m, actions);
  for (const Action& a : actions)
    if (a.cards == want) return a;
  CHECK(false);  // the scripted card must be legal
  return Action{};
}

std::array<float, kObsDim> obs_of(const MatchState& m, int seat) {
  std::array<float, kObsDim> out{};
  encode_observation(m, seat, out);
  return out;
}

std::vector<Action> legal(const Engine& e, const MatchState& m) {
  std::vector<Action> out;
  e.legal_actions(m, out);
  return out;
}

}  // namespace

TEST("T-FLOW-14 double tribute: the first payer's card is invisible to the second") {
  Engine e;
  MatchState start;
  e.set_deal(start, double_deal());
  CHECK(start.round.phase == Phase::Tribute);
  CHECK_EQ(int(start.round.to_move), 1);
  CHECK_EQ(legal(e, start).size(), size_t(2));

  MatchState a = start, b = start;
  e.apply(a, find(e, a, "SK"));
  e.apply(b, find(e, b, "DK"));
  CHECK_EQ(int(a.round.to_move), 3);
  CHECK(a.round.phase == Phase::Tribute);
  CHECK_EQ(int(a.round.num_tribute_moves), 0);
  CHECK(a.round.hands == b.round.hands);
  CHECK(a.round.hands == start.round.hands);
  for (int seat = 0; seat < 4; ++seat) CHECK(obs_of(a, seat) == obs_of(b, seat));
  CHECK(legal(e, a) == legal(e, b));
  CHECK(a.hash() != b.hash());  // the held card is state, only not public
}

TEST("T-FLOW-14 double back-tribute: held until both return, then settled together") {
  Engine e;
  MatchState m;
  e.set_deal(m, double_deal());
  e.apply(m, find(e, m, "SK"));
  e.apply(m, find(e, m, "SB"));
  CHECK(m.round.phase == Phase::BackTribute);
  CHECK_EQ(int(m.round.num_tribute_moves), 2);
  // Settled tribute order is pending-list order: payer index 0 (seat 1) first.
  CHECK_EQ(int(m.round.tribute_moves[0].payer), 1);
  CHECK_EQ(int(m.round.tribute_moves[0].receiver), 2);
  CHECK_EQ(int(m.round.tribute_moves[1].payer), 3);
  CHECK_EQ(int(m.round.tribute_moves[1].receiver), 0);
  CHECK_EQ(int(m.round.to_move), 2);
  CHECK_EQ(legal(e, m).size(), size_t(3));

  const MatchState before = m;
  std::vector<MatchState> branches;
  for (const char* card : {"S7", "D7", "S8"}) {
    MatchState x = before;
    e.apply(x, find(e, x, card));
    CHECK(x.round.phase == Phase::BackTribute);
    CHECK_EQ(int(x.round.to_move), 0);
    CHECK_EQ(int(x.round.num_tribute_moves), 2);
    CHECK(x.round.hands == before.round.hands);
    CHECK_EQ(int(x.round.back_tribute_cards[0]), card_from_string(card));
    branches.push_back(x);
  }
  for (size_t k = 1; k < branches.size(); ++k) {
    for (int seat = 0; seat < 4; ++seat)
      CHECK(obs_of(branches[k], seat) == obs_of(branches[0], seat));
    CHECK(legal(e, branches[k]) == legal(e, branches[0]));
    // Only back_tribute_cards differs, and the hash must see it.
    CHECK(branches[k].hash() != branches[0].hash());
  }

  MatchState& x = branches[1];  // seat 2 returned D7
  e.apply(x, find(e, x, "S3"));
  CHECK(x.round.phase == Phase::Play);
  CHECK_EQ(int(x.round.to_move), 3);  // payer of the higher card leads
  CHECK_EQ(int(x.round.num_tribute_moves), 4);
  const TributeMove& b0 = x.round.tribute_moves[2];
  const TributeMove& b1 = x.round.tribute_moves[3];
  CHECK(b0.back && b1.back);
  CHECK_EQ(int(b0.payer), 2);
  CHECK_EQ(int(b0.receiver), 1);
  CHECK_EQ(int(b0.card), card_from_string("D7"));
  CHECK_EQ(int(b1.payer), 0);
  CHECK_EQ(int(b1.receiver), 3);
  CHECK_EQ(int(b1.card), card_from_string("S3"));
  CHECK(x.round.hands[1] == Hand::from_string("DK S6 D7"));
  CHECK(x.round.hands[2] == Hand::from_string("SK S7 S8"));
  CHECK(x.round.hands[0] == Hand::from_string("D3 S4 SB"));
  CHECK(x.round.hands[3] == Hand::from_string("S9 D9 S3"));
}

TEST("tribute-phase to_partner bit: single to partner only") {
  Engine e;
  auto payer_bit = [&](std::array<int8_t, 4> prev) {
    DealSpec d;
    d.level = 12;
    d.hands = {Hand::from_string("S3 D3"), Hand::from_string("S5 SK"),
               Hand::from_string("S7 SQ"), Hand::from_string("S9 SJ")};
    d.has_prev = true;
    d.prev_order = prev;
    MatchState m;
    e.set_deal(m, d);
    CHECK(m.round.phase == Phase::Tribute);
    return obs_of(m, m.round.to_move)[kObsRoles + 5];
  };
  CHECK_EQ(payer_bit({0, 1, 3, 2}), 1.0f);  // Dweller 2 pays its partner 0
  CHECK_EQ(payer_bit({0, 1, 2, 3}), 0.0f);  // Dweller 3 pays an opponent
  CHECK_EQ(payer_bit({0, 2, 1, 3}), 0.0f);  // double tribute, first payer
  DealSpec d = double_deal();
  MatchState m;
  e.set_deal(m, d);
  e.apply(m, find(e, m, "SK"));
  const float second = obs_of(m, 3)[kObsRoles + 5];
  CHECK_EQ(second, 0.0f);  // double tribute, second payer
}

TEST("VecEnv publishes a double exchange only once it settles") {
  EnvConfig cfg;
  cfg.log_public_actions = true;
  VecEnv env(1, 1, cfg, 7);
  const DealSpec deal = double_deal();
  env.reset(std::span<const DealSpec>(&deal, 1), {});
  auto choose = [&](const char* card) {
    const DecisionBatch batch = env.pending();
    CHECK_EQ(batch.rows, 1);
    const auto& actions = env.row_actions(0);
    const Hand want = Hand::from_string(card);
    int32_t pick = -1;
    for (size_t k = 0; k < actions.size(); ++k)
      if (actions[k].cards == want) pick = static_cast<int32_t>(k);
    CHECK(pick >= 0);
    env.step(std::span<const int32_t>(&pick, 1));
  };
  choose("DK");
  CHECK(env.drain_public_actions().empty());
  choose("SB");
  {
    const auto events = env.drain_public_actions();
    CHECK_EQ(events.size(), size_t(2));
    CHECK_EQ(int(events[0].seat), 1);
    CHECK_EQ(int(events[1].seat), 3);
    for (const auto& ev : events) {
      CHECK(ev.phase == Phase::Tribute);
      CHECK_EQ(ev.cards_left, 2);  // both payers after the exchange
      for (int j = kActTributeFlags; j < kActDim; ++j) CHECK_EQ(ev.encoded_action[j], 0.0f);
    }
  }
  choose("S8");
  CHECK(env.drain_public_actions().empty());
  // A copy taken between the two returns inherits the held first return.
  const std::vector<int> forked = env.fork(0, 1);
  CHECK_EQ(forked.size(), size_t(1));
  {
    const DecisionBatch batch = env.pending();
    CHECK_EQ(batch.rows, 2);
    std::vector<int32_t> picks = {-1, -1};
    for (int row = 0; row < 2; ++row) {
      CHECK_EQ(batch.seat[row], 0);
      const auto& actions = env.row_actions(row);
      for (size_t k = 0; k < actions.size(); ++k)
        if (actions[k].cards == Hand::from_string("S3")) picks[row] = static_cast<int32_t>(k);
      CHECK(picks[row] >= 0);
    }
    env.step(picks);
  }
  const auto events = env.drain_public_actions();
  std::vector<PublicActionEvent> back[2];
  for (const auto& ev : events)
    if (ev.phase == Phase::BackTribute) back[ev.env_id].push_back(ev);
  for (int i = 0; i < 2; ++i) {
    CHECK_EQ(back[i].size(), size_t(2));
    if (back[i].size() != 2) continue;
    CHECK_EQ(int(back[i][0].seat), 2);
    CHECK_EQ(int(back[i][1].seat), 0);
    CHECK_EQ(back[i][0].cards_left, 3);
    CHECK_EQ(back[i][1].cards_left, 3);
  }
}
