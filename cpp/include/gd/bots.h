// In-engine heuristic players: the greedy evaluation opponent, the tribute rule
// of training (DESIGN.md 8.3 item 1) and the fuzzer's greedy driver.
#pragma once

#include <cstdint>
#include <vector>

#include "gd/action.h"
#include "gd/state.h"

namespace gd {

// A greedy player. Leads its cheapest play, follows with the cheapest play that
// beats the top, never spends a bomb unless it is the only option or an
// opponent is about to finish, and never overtakes its own partner.
int greedy_bot(const MatchState& m, const std::vector<Action>& cands, uint64_t& rng);

// Tribute and back-tribute heuristics of DESIGN.md 8.3 item 1.
int tribute_bot(const MatchState& m, const std::vector<Action>& cands, uint64_t& rng);

}  // namespace gd
