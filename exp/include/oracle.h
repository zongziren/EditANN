#pragma once
// oracle.h -- independent ground truth.
//
// Deliberately shares no filtering logic with the index: it has its own
// naive full-matrix edit-distance implementation, checks every object, and
// sorts every feasible object by (vector distance, id). It shares only the
// definitions that must be identical for results to be comparable: the
// code-point string representation and vector_score().

#include <vector>

#include "dataset.h"

namespace editann {
namespace oracle {

// Naive (n+1)x(m+1) table Levenshtein distance, written independently of
// edit_distance.cpp.
uint32_t naive_edit_distance(const U32& a, const U32& b);

// F_Q sorted by (distance, id), with the query's exclude_id removed.
std::vector<Hit> feasible_sorted(const Dataset& ds, const Query& q);

// First min(k, |F_Q|) entries of feasible_sorted().
std::vector<Hit> topk(const Dataset& ds, const Query& q);

}  // namespace oracle
}  // namespace editann
