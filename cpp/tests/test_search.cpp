#include "test_util.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "gd/bots.h"
#include "gd/search.h"

namespace {

void check_conservation(const gd::MatchState& state) {
  for (int c = 0; c < gd::kNumCardIds; ++c) {
    int count = 0;
    for (int seat = 0; seat < 4; ++seat) {
      count += state.round.hands[seat].count(static_cast<gd::CardId>(c));
      count += state.round.played[seat].count(static_cast<gd::CardId>(c));
    }
    CHECK_EQ(count, 2);
  }
}

// Audit counterexample: Python random.Random(7) shuffling two adjacent copies
// of each face, 27 cards per seat. Replay from a full legal deal.
gd::DealSpec tribute_deal() {
  gd::DealSpec d;
  d.hands = {
    gd::Hand::from_string("S2 S2 H3 D3 S4 D4 S5 S5 H5 S6 D6 H7 D7 S8 S9 H9 HT HJ DJ DQ DQ SK HK CK HA CA HR"),
    gd::Hand::from_string("H2 H2 C4 C4 C5 D5 S6 H6 H7 C7 S8 H8 C8 S9 H9 C9 C9 D9 D9 ST HT CJ CQ SK DK DA HR"),
    gd::Hand::from_string("C2 C3 S4 H4 D4 H6 C6 C6 D6 S7 C7 CT DT SJ CJ DJ SQ HQ CQ HK DK SA HA CA DA SB SB"),
    gd::Hand::from_string("C2 D2 D2 S3 S3 H3 C3 D3 H4 H5 C5 D5 S7 D7 H8 C8 D8 D8 ST CT DT SJ HJ SQ HQ CK SA")
  };
  d.has_prev = true;
  d.prev_order = {0, 1, 2, 3};
  return d;
}

gd::MatchState greedy_steps(const gd::DealSpec& d, int steps) {
  gd::Engine engine;
  gd::MatchState state;
  engine.set_deal(state, d);
  uint64_t rng = 0;
  for (int i = 0; i < steps; ++i) {
    std::vector<gd::Action> actions;
    engine.legal_actions(state, actions);
    engine.apply(state, actions.at(gd::greedy_bot(state, actions, rng)));
  }
  CHECK(state.round.phase == gd::Phase::Play);
  return state;
}

// Positive weights keep all legal assignments in the support.
gd::MatchState conditional_sample(const gd::MatchState& state, int seat, uint64_t seed) {
  gd::SeatWeights w{};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < gd::kNumCardIds; ++c)
      w[r][c] = static_cast<float>(1 + (17 * r + c) % 13);
  return gd::determinize_weighted(state, seat, seed, w, true);
}

}  // namespace

TEST("a payer of a natural level card cannot have kept a joker in a legal endgame") {
  const auto state = greedy_steps(tribute_deal(), 74);
  CHECK_EQ(state.round.tribute_moves[0].card, gd::card_from_string("C2"));
  CHECK_EQ(state.round.tribute_moves[1].card, gd::card_from_string("S8"));
  CHECK_EQ(state.round.to_move, 1);
  CHECK_EQ(state.round.hands[0].size() + state.round.hands[2].size() + state.round.hands[3].size(), 8);
  gd::SeatWeights biased{};
  biased[1][gd::kRJ] = 1;  // Only seat 3 has positive weight for the unseen red joker.
  auto alternate = state;
  // Swap two unseen cards without changing the public history.
  const auto king = gd::card_from_string("CK"), ten = gd::card_from_string("ST");
  alternate.round.hands[0].remove(king);
  alternate.round.hands[3].remove(ten);
  alternate.round.hands[0].add(ten);
  alternate.round.hands[3].add(king);
  alternate.round.held_red_joker.fill(false);
  for (int seed = 0; seed < 20; ++seed) {
    auto uniform = gd::determinize_uniform(state, 1, seed);
    auto weighted = gd::determinize_weighted(state, 1, seed, biased);
    CHECK(uniform.round.hands == gd::determinize_uniform(alternate, 1, seed).round.hands);
    CHECK(weighted.round.hands == gd::determinize_weighted(alternate, 1, seed, biased).round.hands);
    for (const auto& world : {uniform, weighted, conditional_sample(state, 1, seed)}) {
      check_conservation(world);
      CHECK(world.round.held_red_joker == alternate.round.held_red_joker);
      CHECK_EQ(world.round.hands[0].count(gd::kRJ), 1);
      CHECK_EQ(world.round.hands[3].count(gd::kRJ), 0);
      CHECK_EQ(world.round.hands[3].count(gd::kBJ), 0);
    }
  }
}

TEST("a lowest-card return constrains the returner even when beliefs favour lower cards") {
  gd::DealSpec d;
  d.has_prev = true;
  d.prev_order = {0, 1, 2, 3};
  for (int i = 0; i < gd::kDeckSize; ++i)
    d.hands[3 - i / gd::kHandSize].add(static_cast<gd::CardId>(i / 2));
  const auto state = greedy_steps(d, 2);
  CHECK_EQ(state.round.tribute_moves[1].card, gd::card_from_string("SQ"));
  const int minimum = gd::power(gd::rank_of(state.round.tribute_moves[1].card), d.level);
  gd::SeatWeights biased{};
  biased[1].fill(1);
  for (const auto& world : {gd::determinize_uniform(state, 2, 37),
                            gd::determinize_weighted(state, 2, 37, biased),
                            conditional_sample(state, 2, 37)}) {
    check_conservation(world);
    for (auto c : world.round.hands[0].to_vector())
      CHECK(gd::power(gd::rank_of(c), d.level) >= minimum);
  }
}

TEST("double tribute excludes a second red and higher naturals but permits kept wilds") {
  auto d = tribute_deal();
  d.prev_order = {0, 2, 1, 3};
  d.level = gd::rank_of(gd::card_from_string("S4"));
  const auto state = greedy_steps(d, 4);
  CHECK_EQ(state.round.tribute_moves[0].card, gd::kRJ);
  CHECK_EQ(state.round.tribute_moves[1].card, gd::card_from_string("SA"));
  gd::SeatWeights biased{};
  biased[0].fill(1);
  bool saw_wild = false;
  for (int seed = 0; seed < 32; ++seed) {
    for (const auto& world : {gd::determinize_uniform(state, 2, seed),
                              gd::determinize_weighted(state, 2, seed, biased),
                              conditional_sample(state, 2, seed)}) {
      check_conservation(world);
      CHECK_EQ(world.round.hands[0].count(gd::kRJ), 2);
      for (auto c : world.round.hands[3].to_vector()) {
        if (c == gd::wild_id(d.level)) saw_wild = true;
        else CHECK(gd::power(gd::rank_of(c), d.level) < gd::power(d.level, d.level));
      }
    }
  }
  CHECK(saw_wild);
}

TEST("a Botzone wild tribute requires a natural level card even under contrary weights") {
  auto d = tribute_deal();
  d.level = gd::rank_of(gd::card_from_string("S8"));
  gd::MatchState state;
  gd::Engine engine(gd::RuleConfig::botzone());
  engine.set_deal(state, d);
  for (const auto* text : {"H8", "S2"}) {
    std::vector<gd::Action> actions;
    engine.legal_actions(state, actions);
    const auto card = gd::Hand::from_string(text);
    auto chosen = std::find_if(actions.begin(), actions.end(),
                               [&](const auto& a) { return a.cards == card; });
    CHECK(chosen != actions.end());
    if (chosen == actions.end()) return;
    engine.apply(state, *chosen);
  }
  gd::SeatWeights biased{};
  biased[0].fill(1);
  for (int seed = 0; seed < 16; ++seed) {
    for (const auto& world : {gd::determinize_uniform(state, 1, seed),
                              gd::determinize_weighted(state, 1, seed, biased),
                              conditional_sample(state, 1, seed)}) {
      check_conservation(world);
      CHECK(gd::make_view(world.round.hands[3], d.level).rank_count[d.level] > 0);
    }
  }
}

TEST("uniform determinization conserves public counts and ignores true hidden cards") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 123);
  gd::MatchState changed = state;
  std::swap(changed.round.hands[1], changed.round.hands[2]);
  const auto first = gd::determinize_uniform(state, 0, 876);
  const auto second = gd::determinize_uniform(changed, 0, 876);
  CHECK(first.round.hands == second.round.hands);
  CHECK(first.round.hands[0] == state.round.hands[0]);
  CHECK(state.round.hands[1] != first.round.hands[1] ||
        state.round.hands[2] != first.round.hands[2]);
  check_conservation(first);
  for (int seat = 0; seat < 4; ++seat)
    CHECK_EQ(first.round.hands[seat].size(), state.round.hands[seat].size());
}

TEST("uniform determinization retains publicly known tribute card") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 456);
  const auto card = state.round.hands[1].to_vector().front();
  state.round.num_tribute_moves = 1;
  state.round.tribute_moves[0] = {3, 1, card, false};
  for (int seed = 0; seed < 30; ++seed) {
    const auto sample = gd::determinize_uniform(state, 0, seed);
    CHECK(sample.round.hands[1].count(card) >= 1);
    check_conservation(sample);
  }
}

TEST("uniform determinization respects anti-tribute red joker holders") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 457);
  state.round.anti_tribute = true;
  for (int seat = 0; seat < 4; ++seat)
    state.round.held_red_joker[seat] = state.round.hands[seat].count(gd::kRJ) > 0;
  gd::MatchState same_information = state;
  bool swapped = false;
  for (int a = 1; a < 4 && !swapped; ++a)
    for (int b = a + 1; b < 4; ++b)
      if (state.round.hands[a].count(gd::kRJ) == state.round.hands[b].count(gd::kRJ)) {
        std::swap(same_information.round.hands[a], same_information.round.hands[b]);
        swapped = true;
        break;
      }
  CHECK(swapped);
  for (int seed = 0; seed < 30; ++seed) {
    const auto sample = gd::determinize_uniform(state, 0, seed);
    const auto alternate = gd::determinize_uniform(same_information, 0, seed);
    const auto conditioned = conditional_sample(state, 0, seed);
    CHECK(conditioned.round.hands == conditional_sample(same_information, 0, seed).round.hands);
    for (int seat = 0; seat < 4; ++seat)
      CHECK_EQ(conditioned.round.hands[seat].count(gd::kRJ), state.round.hands[seat].count(gd::kRJ));
    CHECK(sample.round.hands == alternate.round.hands);
    for (int seat = 0; seat < 4; ++seat)
      CHECK_EQ(sample.round.hands[seat].count(gd::kRJ),
               state.round.hands[seat].count(gd::kRJ));
    check_conservation(sample);
  }
}

TEST("non-anti private red-joker flags cannot change determinization") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 458);
  gd::MatchState changed = state;
  changed.round.held_red_joker = {true, true, true, true};
  CHECK(!state.round.anti_tribute);
  for (int seed = 0; seed < 30; ++seed)
    CHECK(gd::determinize_uniform(state, 0, seed).round.hands ==
          gd::determinize_uniform(changed, 0, seed).round.hands);
}

TEST("weighted determinization with equal weights conserves counts and ignores hidden cards") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 321);
  gd::SeatWeights equal{};
  for (auto& row : equal) row.fill(1.0f);
  gd::MatchState changed = state;
  std::swap(changed.round.hands[1], changed.round.hands[3]);
  for (int seed = 0; seed < 20; ++seed) {
    const auto sample = gd::determinize_weighted(state, 0, seed, equal);
    CHECK(sample.round.hands == gd::determinize_weighted(changed, 0, seed, equal).round.hands);
    CHECK(sample.round.hands[0] == state.round.hands[0]);
    check_conservation(sample);
    for (int seat = 0; seat < 4; ++seat)
      CHECK_EQ(sample.round.hands[seat].size(), state.round.hands[seat].size());
  }
}

TEST("weighted determinization follows the weights until a seat is full") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 322);
  // All weight on the next seat (relative 1 of observer 2 is seat 3): it must
  // receive only cards it has room for; the rest fall back to the other seats.
  gd::SeatWeights next_only{};
  next_only[0].fill(1.0f);
  const auto sample = gd::determinize_weighted(state, 2, 9, next_only);
  check_conservation(sample);
  for (int seat = 0; seat < 4; ++seat)
    CHECK_EQ(sample.round.hands[seat].size(), state.round.hands[seat].size());
  // Partner weight only on one card, the other seats' weight on every other
  // card: both unseen copies of that card land with the partner (seat 0); the
  // partner's remaining room is filled by the fallback once the others are full.
  gd::SeatWeights partner_card{};
  partner_card[0].fill(1.0f);
  partner_card[2].fill(1.0f);
  const auto observer_hand = state.round.hands[2];
  int card = -1;
  for (int c = 0; c < gd::kNumCardIds && card < 0; ++c)
    if (observer_hand.count(static_cast<gd::CardId>(c)) == 0) card = c;
  CHECK(card >= 0);
  partner_card[0][card] = partner_card[2][card] = 0.0f;
  partner_card[1][card] = 1.0f;
  for (int seed = 0; seed < 10; ++seed) {
    const auto biased = gd::determinize_weighted(state, 2, seed, partner_card);
    CHECK_EQ(biased.round.hands[0].count(static_cast<gd::CardId>(card)), 2);
    check_conservation(biased);
  }
}

TEST("weighted determinization retains publicly known tribute card and rejects bad weights") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 456);
  const auto card = state.round.hands[1].to_vector().front();
  state.round.num_tribute_moves = 1;
  state.round.tribute_moves[0] = {3, 1, card, false};
  gd::SeatWeights equal{};
  for (auto& row : equal) row.fill(1.0f);
  for (int seed = 0; seed < 20; ++seed) {
    const auto sample = gd::determinize_weighted(state, 0, seed, equal);
    CHECK(sample.round.hands[1].count(card) >= 1);
    check_conservation(sample);
  }
  gd::SeatWeights negative = equal;
  negative[1][3] = -1.0f;
  bool threw = false;
  try { gd::determinize_weighted(state, 0, 1, negative); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw);
}

TEST("uniform determinized clone replays the same actions") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 789);
  uint64_t rng = 1;
  for (int i = 0; i < 10 && state.round.phase == gd::Phase::Play; ++i) {
    std::vector<gd::Action> actions;
    engine.legal_actions(state, actions);
    engine.apply(state, actions[gd::greedy_bot(state, actions, rng)]);
  }
  CHECK(state.round.phase == gd::Phase::Play);
  auto a = gd::determinize_uniform(state, state.round.to_move, 50);
  auto b = a;
  for (int i = 0; i < 100 && a.round.phase == gd::Phase::Play; ++i) {
    std::vector<gd::Action> actions;
    engine.legal_actions(a, actions);
    const auto action = actions.front();
    engine.apply(a, action);
    engine.apply(b, action);
    CHECK_EQ(a.hash(), b.hash());
  }
}

TEST("conditional sampling counts each unseen copy and its feasible suffix") {
  auto d = tribute_deal();
  d.has_prev = false;
  auto state = greedy_steps(d, 0);
  // Observer 1 holds one red joker. Of the other three seats, 0 holds
  // one card, 2 holds two and 3 has finished. Only BJ, BJ, RJ remain.
  for (int seat : {0, 2, 3}) {
    auto& hand = state.round.hands[seat];
    for (gd::CardId card : hand.to_vector()) {
      if (card == gd::kRJ || card == gd::kBJ) continue;
      hand.remove(card);
      state.round.played[seat].add(card);
    }
  }
  CHECK_EQ(state.round.hands[0].size(), 1);
  CHECK_EQ(state.round.hands[2].size(), 2);
  CHECK_EQ(state.round.hands[3].size(), 0);
  gd::SeatWeights weights{};
  weights[0][gd::kBJ] = weights[0][gd::kRJ] = weights[2][gd::kBJ] = 1;
  weights[2][gd::kRJ] = 3;
  int red = 0;
  for (int seed = 0; seed < 6000; ++seed) {
    const auto world = gd::determinize_weighted(state, 1, seed, weights, true);
    red += world.round.hands[0].count(gd::kRJ);
  }
  // Red has weight three. Either black copy has weight one.
  CHECK(3420 < red && red < 3780);
  weights[0][gd::kRJ] = 0;
  for (int seed = 0; seed < 64; ++seed) {
    const auto world = gd::determinize_weighted(state, 1, seed, weights, true);
    CHECK_EQ(world.round.hands[0].count(gd::kRJ), 1);
    check_conservation(world);
  }
  weights[2][gd::kRJ] = 0;
  bool threw = false;
  try {
    gd::determinize_weighted(state, 1, 7, weights, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

TEST("conditional sampling ignores private cards and common weight factors") {
  gd::Engine engine;
  gd::MatchState state;
  engine.new_match(state, 321);
  gd::MatchState alternate = state;
  std::swap(alternate.round.hands[1], alternate.round.hands[2]);
  gd::SeatWeights unit{}, scaled{};
  for (auto& row : unit) row.fill(1);
  // The product of the weights of any one deal would underflow even in FP64.
  scaled[0].fill(1e-30f);
  scaled[1].fill(1e-20f);
  scaled[2].fill(1e-10f);
  for (int seed = 0; seed < 8; ++seed) {
    auto a = gd::determinize_weighted(state, 0, seed, unit, true);
    auto b = gd::determinize_weighted(alternate, 0, seed, scaled, true);
    CHECK(a.round.hands == b.round.hands);
    CHECK(a.round.hands[0] == state.round.hands[0]);
    check_conservation(a);
  }
}
