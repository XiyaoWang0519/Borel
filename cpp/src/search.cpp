#include "gd/search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace gd {

namespace {

struct Residual {
  std::array<Hand, 4> sampled;         // observer's hand and publicly known holdings
  std::vector<CardId> pool;            // unseen copies still to deal
};

// Public constraints shared by every sampler: the observer's own hand, played
// cards, public tribute transfers and anti-tribute red-joker holders. Reads no
// other seat's current cards.
Residual residual_cards(const MatchState& source, int observer) {
  if (source.round.phase != Phase::Play)
    throw std::invalid_argument("determinization requires the play phase");
  if (observer < 0 || observer >= 4)
    throw std::out_of_range("observer outside seats");

  const RoundState& round = source.round;
  std::array<int, kNumCardIds> remaining{};
  for (int c = 0; c < kNumCardIds; ++c) {
    remaining[c] = 2 - round.hands[observer].count(static_cast<CardId>(c));
    for (const Hand& played : round.played)
      remaining[c] -= played.count(static_cast<CardId>(c));
    if (remaining[c] < 0) throw std::invalid_argument("invalid public card multiplicity");
  }

  std::array<Hand, 4> sampled{};
  sampled[observer] = round.hands[observer];
  const int red_joker_holders = round.anti_tribute
      ? std::count(round.held_red_joker.begin(), round.held_red_joker.end(), true) : 0;
  // Public transfers give each receiver a lower bound until those copies are
  // publicly played. Match the observation encoder's ordered transfer rule.
  for (int seat = 0; seat < 4; ++seat) {
    if (seat == observer) continue;
    std::array<int, kNumCardIds> known{};
    for (int i = 0; i < round.num_tribute_moves; ++i) {
      const TributeMove& move = round.tribute_moves[i];
      if (move.payer == seat) known[move.card] = std::max(0, known[move.card] - 1);
      if (move.receiver == seat) ++known[move.card];
    }
    if (round.anti_tribute && round.held_red_joker[seat])
      known[kRJ] = std::max(known[kRJ], red_joker_holders == 1 ? 2 : 1);
    for (int c = 0; c < kNumCardIds; ++c) {
      const int count = std::max(0, known[c] - round.played[seat].count(static_cast<CardId>(c)));
      if (count > remaining[c])
        throw std::invalid_argument("public known holdings exceed unseen copies");
      sampled[seat].add_n(static_cast<CardId>(c), count);
      remaining[c] -= count;
    }
    if (sampled[seat].size() > round.hands[seat].size())
      throw std::invalid_argument("public known holdings exceed seat size");
  }
  // Anti-tribute announces exactly which seats held the red jokers. No cards
  // are exchanged, so none may be assigned to an unannounced seat.
  if (round.anti_tribute && remaining[kRJ] != 0)
    throw std::invalid_argument("anti-tribute red jokers conflict with public holders");

  std::vector<CardId> pool;
  for (int c = 0; c < kNumCardIds; ++c)
    for (int i = 0; i < remaining[c]; ++i) pool.push_back(static_cast<CardId>(c));
  int needed = 0;
  for (int seat = 0; seat < 4; ++seat)
    if (seat != observer) needed += round.hands[seat].size() - sampled[seat].size();
  if (needed != static_cast<int>(pool.size()))
    throw std::invalid_argument("public hand sizes do not match unseen cards");
  return Residual{sampled, std::move(pool)};
}

using Room = std::array<int, 3>;
using Odds = std::array<double, 3>;

// Draw only among seats admitting a completion, even with a zero belief floor.
int draw_seat(CardId card, const Odds& base, const SeatWeights* weights, std::mt19937_64& rng) {
  Odds w = base;
  if (weights) {
    for (int r = 0; r < 3; ++r) w[r] *= (*weights)[r][card];
    if (w[0] + w[1] + w[2] == 0) w = base;
  }
  const double total = w[0] + w[1] + w[2];
  if (total == 0) throw std::invalid_argument("no deal consistent with public tribute");
  double draw = std::uniform_real_distribution<double>(0, 1)(rng) * total;
  int chosen = -1;
  for (int r = 0; r < 3; ++r) {
    if (w[r] <= 0) continue;
    chosen = r;
    draw -= w[r];
    if (draw < 0) break;
  }
  return chosen;
}

// RULES 9. The returned card is already fixed (or publicly played). Every
// residual copy for a payer must have been in its hand *before* the exchange.
int deal_restricted(Residual& residual, const RoundState& round, int observer, Room& room,
                    const SeatWeights* weights, std::mt19937_64& rng) {
  if (!round.num_tribute_moves) return 0;
  const auto wild = wild_id(round.level);
  auto natural_level = [&](CardId c) { return c != wild && rank_of(c) == round.level; };
  std::array<int, kNumCardIds> forbidden{};  // bits by relative seat
  int needs_level = 0;
  for (int i = 0; i < round.num_tribute_moves; ++i) {
    const auto& t = round.tribute_moves[i];
    if (t.payer == observer) continue;
    const int r = (t.payer - observer + 3) % 4;
    if (!room[r]) continue;
    const int offered = power(rank_of(t.card), round.level);
    // Of the built-in profiles, only a lowest-card fallback can return above ten.
    if (t.back && rank_of(t.card) <= RuleConfig::house().back_tribute_max_rank) continue;
    if (!t.back && t.card == wild) {
      // Botzone permits a wild tribute only alongside a natural level card.
      if (!make_view(round.played[t.payer], round.level).rank_count[round.level])
        needs_level |= 1 << r;
    }
    for (CardId c = 0; c < kNumCardIds; ++c) {
      const int p = power(rank_of(c), round.level);
      // Paying a red joker excludes the other copy too: two force anti-tribute.
      if (t.back ? p < offered : (c != wild && (p > offered || c == kRJ)))
        forbidden[c] |= 1 << r;
    }
  }

  auto& pool = residual.pool;
  auto levels_end = pool.begin();
  if (needs_level) levels_end = std::partition(pool.begin(), pool.end(), natural_level);
  const int levels = static_cast<int>(levels_end - pool.begin());
  const auto end = std::partition(levels_end, pool.end(), [&](CardId c) { return forbidden[c]; });
  const int count = static_cast<int>(end - pool.begin());
  if (needs_level && !levels) throw std::invalid_argument("wild tribute without natural level");
  if (!count) return 0;

  // Count placements of the restricted copies in labelled slots. All placements
  // leave the same number of permutations of the unrestricted tail. Dealing the
  // natural levels first lets the room counts also prove a required level was
  // assigned. Memoize by slots used (at most 28^3 states, usually far fewer).
  const Room initial = room;
  int size = 1;
  for (int n : initial) size *= 1 + std::min(n, count);
  std::vector<double> cache(size, -1);
  auto ways = [&](auto&& self, int i, Room left) -> double {
    if (i == levels && needs_level) {
      for (int r = 0; r < 3; ++r)
        if ((needs_level & (1 << r)) && left[r] == initial[r]) return 0;
    }
    if (i == count) return 1;
    int key = 0;
    for (int r = 0; r < 3; ++r)
      key = key * (1 + std::min(initial[r], count)) + initial[r] - left[r];
    double& total = cache[key];
    if (total < 0) {
      total = 0;
      for (int r = 0; r < 3; ++r) {
        if (!left[r] || (forbidden[pool[i]] & (1 << r))) continue;
        Room next = left;
        --next[r];
        total += left[r] * self(self, i + 1, next);
      }
    }
    return total;
  };
  for (int i = 0; i < count; ++i) {
    Odds base{};
    for (int r = 0; r < 3; ++r) {
      if (!room[r] || (forbidden[pool[i]] & (1 << r))) continue;
      Room next = room;
      --next[r];
      base[r] = room[r] * ways(ways, i + 1, next);
    }
    const int r = draw_seat(pool[i], base, weights, rng);
    residual.sampled[(observer + r + 1) % 4].add(pool[i]);
    --room[r];
  }
  return count;
}

MatchState determinize(const MatchState& source, int observer, uint64_t seed,
                       const SeatWeights* weights) {
  Residual residual = residual_cards(source, observer);
  auto& [sampled, pool] = residual;
  Room room{};
  for (int r = 0; r < 3; ++r) {
    const int seat = (observer + r + 1) % 4;
    room[r] = source.round.hands[seat].size() - sampled[seat].size();
  }
  std::mt19937_64 rng(seed);
  std::shuffle(pool.begin(), pool.end(), rng);
  size_t at = deal_restricted(residual, source.round, observer, room, weights, rng);
  // Keep the existing seed-to-deal mapping when no restrictions apply.
  if (weights) {
    for (; at < pool.size(); ++at) {
      Odds base{};
      for (int r = 0; r < 3; ++r) base[r] = room[r] > 0 ? 1.0 : 0.0;
      const int r = draw_seat(pool[at], base, weights, rng);
      sampled[(observer + r + 1) % 4].add(pool[at]);
      --room[r];
    }
  } else {
    for (int seat = 0; seat < 4; ++seat) {
      if (seat == observer) continue;
      const int count = source.round.hands[seat].size() - sampled[seat].size();
      for (int i = 0; i < count; ++i) sampled[seat].add(pool[at++]);
    }
  }

  MatchState result = source;
  result.round.hands = sampled;
  // open_tribute stores private holder flags even when no anti-tribute occurred.
  if (!result.round.anti_tribute) result.round.held_red_joker.fill(false);
  return result;
}

}  // namespace

MatchState determinize_uniform(const MatchState& source, int observer, uint64_t seed) {
  return determinize(source, observer, seed, nullptr);
}

MatchState determinize_weighted(const MatchState& source, int observer, uint64_t seed,
                                const SeatWeights& weights) {
  for (const auto& row : weights)
    for (const float w : row)
      if (!(w >= 0.0f) || !std::isfinite(w))
        throw std::invalid_argument("seat weights must be finite and nonnegative");
  return determinize(source, observer, seed, &weights);
}

}  // namespace gd
