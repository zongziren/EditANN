#pragma once
// edit_distance.h -- Levenshtein distance over code points.
// Unit-cost insertion, deletion and substitution only (no transposition).

#include "common.h"

namespace editann {

// Full O(|a||b|) dynamic program; returns the exact distance.
uint32_t edit_distance(const U32& a, const U32& b);

// Threshold (banded) dynamic program. Returns the exact distance when it
// is <= tau, otherwise returns tau + 1, which only means "> tau": callers
// must never treat that value as the true distance.
uint32_t edit_distance_within(const U32& a, const U32& b, uint32_t tau);

}  // namespace editann
