// Compile against 8e78510 only. Reuse the archived public residual calculation,
// but replay the Mac shuffle explicitly, independently of the system STL.
#include "search.cpp"
#include "gd/encoder.h"
#include "gd/movegen.h"

#include <bit>
#include <cassert>
#include <iostream>

using namespace gd;

namespace {
MatchState draw(const MatchState& root, int observer, uint64_t seed) {
  auto [hands, pool] = residual_cards(root, observer);
  std::mt19937_64 rng(seed);
  for (size_t i = 0; i + 1 < pool.size(); ++i) {
    const unsigned n = pool.size() - i;
    const unsigned mask = std::bit_ceil(n) - 1;
    unsigned k;
    do { k = unsigned(rng()) & mask; } while (k >= n);
    std::swap(pool[i], pool[i + k]);
  }
  size_t i = 0;
  for (int s = 0; s < 4; ++s)
    while (hands[s].size() < root.round.hands[s].size()) hands[s].add(pool.at(i++));
  assert(i == pool.size());
  MatchState out = root;
  out.round.hands = hands;
  return out;
}

// Restore the four original 27-card hands and replay every public transfer
// using the old house engine. Condition on legality, not on policy likelihood.
bool compatible(const MatchState& m, const Engine& engine) {
  const auto& r = m.round;
  DealSpec d;
  d.level = r.level;
  d.has_prev = m.has_prev;
  d.prev_order = m.prev_order;
  d.hands = r.hands;
  for (int s = 0; s < 4; ++s) d.hands[s].add_all(r.played[s]);
  const auto after = d.hands;
  for (int i = r.num_tribute_moves - 1; i >= 0; --i) {
    const auto& t = r.tribute_moves[i];
    if (!d.hands[t.receiver].count(t.card) || d.hands[t.payer].count(t.card) == 2)
      return false;
    d.hands[t.receiver].remove(t.card);
    d.hands[t.payer].add(t.card);
  }
  for (const auto& hand : d.hands) if (hand.size() != 27) return false;
  MatchState start;
  engine.set_deal(start, d);
  auto& a = start.round;
  if (a.anti_tribute != r.anti_tribute ||
      (r.anti_tribute && a.held_red_joker != r.held_red_joker)) return false;
  std::vector<Action> moves;
  for (int i = 0; i < r.num_tribute_moves; ++i) {
    const auto& t = r.tribute_moves[i];
    if (a.to_move != t.payer || a.phase != (t.back ? Phase::BackTribute : Phase::Tribute))
      return false;
    moves.clear();
    engine.legal_actions(start, moves);
    const auto it = std::find_if(moves.begin(), moves.end(),
                                 [&](const Action& x) { return x.cards.count(t.card); });
    if (it == moves.end()) return false;
    engine.apply(start, *it);
  }
  if (a.phase != Phase::Play || a.first_leader != r.first_leader ||
      a.num_tribute_moves != r.num_tribute_moves || a.hands != after) return false;
  for (int i = 0; i < r.num_tribute_moves; ++i) {
    const auto& x = a.tribute_moves[i];
    const auto& y = r.tribute_moves[i];
    if (x.receiver != y.receiver || x.payer != y.payer || x.card != y.card || x.back != y.back)
      return false;
  }
  return true;
}

// Integrate over the other two unobserved seats, conditional on the target
// hand. In these specific roots all returns are ordinary qualifying cards.
// All pre-play restrictions on *free* residual copies are thus rank ceilings.
// Construct one feasible completion and verify it with full engine replay.
double completion_probability(const MatchState& m, int observer, const Engine& engine) {
  const auto& r = m.round;
  const int actor = r.to_move, a = (actor + 1) % 4, b = (actor + 2) % 4;
  auto [base, pool] = residual_cards(m, observer);
  int cap[4] = {15, 15, 15, 15};
  for (int i = 0; i < r.num_tribute_moves; ++i) {
    const auto& t = r.tribute_moves[i];
    if (t.back) {
      assert(rank_of(t.card) <= 8 && rank_of(t.card) != r.level);
    } else {
      // After paying a red joker, the second one would have forced anti-tribute.
      cap[t.payer] = std::min(kRankBJ, power(rank_of(t.card), r.level));
    }
  }
  auto allowed = [&](int seat, CardId c) {
    return c == wild_id(r.level) || power(rank_of(c), r.level) <= cap[seat];
  };
  Hand target = r.hands[actor];
  target.remove_all(base[actor]);
  const int slots = r.hands[a].size() - base[a].size();
  const int n = pool.size() - target.size();
  base[actor] = r.hands[actor];
  std::vector<CardId> free;
  for (auto c : pool) {
    if (target.count(c)) {
      if (!allowed(actor, c)) return 0;
      target.remove(c);
    } else if (!allowed(a, c) && !allowed(b, c)) {
      return 0;
    } else if (!allowed(a, c)) {
      base[b].add(c);
    } else if (!allowed(b, c)) {
      base[a].add(c);
    } else {
      free.push_back(c);
    }
  }
  assert(target.empty());
  const int k = r.hands[a].size() - base[a].size();
  if (k < 0 || k > int(free.size())) return 0;
  for (int i = 0; i < int(free.size()); ++i) base[i < k ? a : b].add(free[i]);
  MatchState witness = m;
  witness.round.hands = base;
  assert(compatible(witness, engine));
  std::array<float, kObsDim> x, y;
  encode_observation(m, actor, x);
  encode_observation(witness, actor, y);
  assert(x == y);
  auto choose = [](int total, int pick) {
    double result = 1;
    for (int i = 1; i <= pick; ++i) result *= double(total - i + 1) / i;
    return result;
  };
  return choose(free.size(), k) / choose(n, slots);
}
}  // namespace

int main() {
  static_assert(sizeof(MatchState) == 344 && std::endian::native == std::endian::little);
  Engine engine;
  engine.set_auto_pass(false);
  for (uint64_t index = 0; index < 192; ++index) {
    MatchState root;
    std::cin.read(reinterpret_cast<char*>(&root), sizeof root);
    assert(std::cin && root.round_index == 3 && root.round.phase == Phase::Play);
    assert(compatible(root, engine));
    const int observer = (root.round.to_move + 3) % 4;
    std::array<float, kObsDim> obs, check;
    encode_observation(root, observer, obs);
    for (uint64_t slot = 0; slot < 256; ++slot) {
      uint64_t seed;
      std::cin.read(reinterpret_cast<char*>(&seed), sizeof seed);
      assert(std::cin && seed < (1ULL << 62));
      auto m = draw(root, observer, seed);
      std::vector<Action> actions;
      engine.legal_actions(m, actions);
      int32_t support = 0;
      for (const auto& x : actions) support |= 1 << int(x.type);
      std::cout.write(reinterpret_cast<const char*>(&m), sizeof m);
      const double p = completion_probability(m, observer, engine);
      int32_t trials = 0;
      while (!compatible(m, engine)) {
        if (++trials > 1000000) throw std::runtime_error("rejection budget exhausted");
        seed = (1ULL << 63) | (index << 40) | (slot << 32) | uint64_t(trials);
        m = draw(root, observer, seed);
      }
      assert((p > 0 || trials > 0) && (p < 1 || trials == 0));
      encode_observation(m, observer, check);
      assert(check == obs && m.round.hands[observer] == root.round.hands[observer]);
      const auto again = draw(m, observer, seed);
      assert(again.round.hands == m.round.hands);
      const int32_t old_size = actions.size();
      actions.clear();
      engine.legal_actions(m, actions);
      const int32_t out[] = {old_size, support, trials, int32_t(actions.size())};
      std::cout.write(reinterpret_cast<const char*>(out), sizeof out);
      std::cout.write(reinterpret_cast<const char*>(&p), sizeof p);
      std::cout.write(reinterpret_cast<const char*>(&m), sizeof m);
    }
  }
}
