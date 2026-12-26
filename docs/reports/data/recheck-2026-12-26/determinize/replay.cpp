// Build from the repository root after building gd_core, using a temporary directory:
// tmp=$(mktemp -d)
// git show db24f42:cpp/src/search.cpp > "$tmp/old.cpp"
// c++ -std=c++20 -O2 -Icpp/include -I"$tmp" docs/reports/data/recheck-2026-12-26/determinize/replay.cpp build/cpp/libgd_core.a -o "$tmp/check"
// "$tmp/check" > "$tmp/result.json"
// The old source is compiled with renamed entry points. Both versions use the
// same engine, platform shuffle and seeds. Assertions must stay enabled.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include "gd/bots.h"
#include "gd/encoder.h"
#include "gd/search.h"

#define determinize_uniform old_uniform
#define determinize_weighted old_weighted
#include "old.cpp"
#undef determinize_uniform
#undef determinize_weighted

using namespace gd;

bool replays(Engine engine, const MatchState& state) {
  engine.set_auto_pass(false);  // Only the exchange gets replayed.
  const auto& r = state.round;
  DealSpec d;
  d.has_prev = state.has_prev;
  d.prev_order = state.prev_order;
  d.level = r.level;
  d.leader = r.first_leader;
  for (int s = 0; s < 4; ++s) {
    d.hands[s] = r.hands[s];
    d.hands[s].add_all(r.played[s]);
    assert(d.hands[s].size() == 27);
  }
  const auto settled = d.hands;
  for (int i = r.num_tribute_moves - 1; i >= 0; --i) {
    auto t = r.tribute_moves[i];
    if (!d.hands[t.receiver].count(t.card)) return false;
    d.hands[t.receiver].remove(t.card);
    d.hands[t.payer].add(t.card);
  }
  MatchState replay;
  engine.set_deal(replay, d);
  if (replay.round.anti_tribute != r.anti_tribute) return false;
  if (r.anti_tribute && r.held_red_joker != replay.round.held_red_joker) return false;
  for (int i = 0; i < r.num_tribute_moves; ++i) {
    auto t = r.tribute_moves[i];
    if (replay.round.to_move != t.payer ||
        replay.round.phase != (t.back ? Phase::BackTribute : Phase::Tribute)) return false;
    std::vector<Action> options;
    engine.legal_actions(replay, options);
    auto choice = std::find_if(options.begin(), options.end(),
        [&](const Action& a) { return a.cards.count(t.card) != 0; });
    if (choice == options.end()) return false;
    engine.apply(replay, *choice);
  }
  return replay.round.phase == Phase::Play && replay.round.hands == settled &&
         replay.round.first_leader == r.first_leader;
}

int main() {
  constexpr int deals = 256, draws = 8;
  std::cout << "{\n  \"base\": \"db24f42\", \"deals_per_profile\": " << deals
            << ", \"stages\": 3, \"observers\": 4, \"draws_per_sampler\": " << draws
            << ",\n  \"checks\": [\n";
  bool comma = false;
  for (auto name : {std::string("house"), std::string("ogd"), std::string("botzone")}) {
    const auto rules = name == "house" ? RuleConfig::house() :
                       name == "ogd" ? RuleConfig::ogd() : RuleConfig::botzone();
    Engine engine(rules);
    int total[2]{}, before[2]{}, after[2]{}, no_transfer[2]{}, changed[2]{}, private_diff[2]{};
    int control = 0, single = 0, double_tribute = 0, anti = 0, wild = 0;
    for (int i = 0; i < deals; ++i) {
      MatchState m;
      engine.new_match(m, 2026122600 + i);
      DealSpec d;
      d.hands = m.round.hands;
      d.level = i % 13;
      d.has_prev = i % 4 != 0;
      d.prev_order = i % 4 == 1 ? std::array<int8_t, 4>{0,1,2,3} : std::array<int8_t, 4>{0,2,1,3};
      engine.set_deal(m, d);
      std::mt19937_64 rng(170000 + i);
      std::vector<MatchState> positions;
      while (m.round.phase != Phase::RoundEnd) {
        if (m.round.phase == Phase::Play) positions.push_back(m);
        std::vector<Action> options;
        engine.legal_actions(m, options);
        assert(!options.empty());
        engine.apply(m, options[rng() % options.size()]);
      }
      if (!d.has_prev) ++control;
      else if (m.round.anti_tribute) ++anti;
      else if (m.round.num_tribute_moves == 2) ++single;
      else ++double_tribute;
      for (int t = 0; t < m.round.num_tribute_moves; ++t) {
        auto move = m.round.tribute_moves[t];
        if (!move.back && move.card == wild_id(d.level)) ++wild;
      }
      for (const MatchState& root : {positions.front(), positions[positions.size()/2], positions.back()}) {
        assert(replays(engine, root));
        for (int seat = 0; seat < 4; ++seat) {
          auto other = determinize_uniform(root, seat, rng());
          assert(replays(engine, other));
          std::array<float, kObsDim> a{}, b{};
          encode_observation(root, seat, a, rules);
          encode_observation(other, seat, b, rules);
          assert(a == b);
          for (int j = 0; j < draws; ++j) {
            uint64_t seed = rng();
            SeatWeights w{};
            if (j == 1) w[0].fill(1);
            if (j > 1) for (auto& row : w) for (auto& v : row) v = int(rng() % 8);
            for (int k = 0; k < 2; ++k) {
              auto old = k ? old_weighted(root, seat, seed, w) : old_uniform(root, seat, seed);
              auto now = k ? determinize_weighted(root, seat, seed, w) : determinize_uniform(root, seat, seed);
              auto twin = k ? determinize_weighted(other, seat, seed, w) : determinize_uniform(other, seat, seed);
              ++total[k];
              before[k] += !replays(engine, old);
              after[k] += !replays(engine, now);
              assert(root.round.hands[seat] == now.round.hands[seat]);
              changed[k] += root.round.hands != other.round.hands;
              private_diff[k] += now.round.hands != twin.round.hands ||
                                 now.round.held_red_joker != twin.round.held_red_joker;
              if (!root.round.num_tribute_moves) {
                ++no_transfer[k];
                assert(now.round.hands == old.round.hands);
              }
            }
          }
        }
      }
    }
    for (int k = 0; k < 2; ++k) {
      assert(!after[k] && !private_diff[k]);
      if (comma) std::cout << ",\n";
      comma = true;
      std::cout << "    {\"profile\": \"" << name << "\", \"sampler\": \""
                << (k ? "weighted" : "uniform") << "\", \"no_tribute\": " << control
                << ", \"single\": " << single << ", \"double\": " << double_tribute
                << ", \"anti\": " << anti << ", \"wild_tributes\": " << wild
                << ", \"worlds\": " << total[k] << ", \"invalid_before\": " << before[k]
                << ", \"invalid_after\": " << after[k] << ", \"same_no_transfer\": " << no_transfer[k]
                << ", \"different_private_input\": " << changed[k]
                << ", \"different_sample_for_same_public_info\": " << private_diff[k] << "}";
    }
  }
  std::cout << "\n  ]\n}\n";
}
