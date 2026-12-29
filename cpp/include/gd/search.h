// Information-set sampling for bounded endgame search.
#pragma once

#include <array>
#include <cstdint>

#include "gd/state.h"

namespace gd {

// Clone a play state and shuffle residual unseen cards into other seats.
// The sampler reads only the observer's hand and public state from `source`:
// played cards, hand sizes, and public tribute/anti-tribute records. It never
// reads the identities of another seat's current cards. Each permutation of
// the residual copies satisfying the public constraints is equally likely.
// The sampler does not infer a policy from the play history.
MatchState determinize_uniform(const MatchState& source, int observer, uint64_t seed);

// Per-card seat weights for the weighted sampler: weights[r - 1][card] is the
// (unnormalised, nonnegative) weight that an unseen copy of `card` sits with
// the seat r places after the observer (r = 1 next to play, 2 partner, 3
// previous). The layout matches the actor's hidden-hand belief head.
using SeatWeights = std::array<std::array<float, kNumCardIds>, 3>;

// Like determinize_uniform (same public constraints, same information
// boundary). For tribute-restricted copies, multiply each seat's weight by
// the number of compatible placements starting there. Then deal unrestricted
// copies in random order by weight among seats with room. With no positive
// weight on a feasible seat, ignore the weights for that copy.
//
// With conditional=true, instead weight each complete legal allocation of
// unseen physical copies by the product of its weights. A zero total mass
// is an error. Both modes require finite nonnegative weights.
MatchState determinize_weighted(const MatchState& source, int observer, uint64_t seed,
                                const SeatWeights& weights, bool conditional = false);

}  // namespace gd
