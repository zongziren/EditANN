#pragma once
// eval.h -- answer quality against ground truth (recall: paper Section 5.1).
//
//   k_Q    = min(k, |F_Q|)  (= number of ground-truth ids, after truncation to k)
//   Recall = |R_Q ∩ N*(Q)| / k_Q, only defined when F_Q is nonempty.
//   Queries with F_Q empty are counted separately and excluded from recall.
//   invalid   : returned ids that are not eligible (ED > tau, the excluded
//               source id, out of range, or duplicates) -- verified with the
//               full edit-distance DP, independent of the method.
//   shortfall : max(0, k_Q - number of valid returned ids).
//   outside_gt: valid returned ids missing from a ground-truth line with fewer than k ids. Such a
//               line claims |F_Q| < k, so any eligible object outside it proves the line incomplete;
//               the benchmarks stop with an error when it is nonzero.

#include <vector>

#include "dataset.h"

namespace editann {

struct QueryEval {
    bool empty_fq = false;
    uint32_t kq = 0;
    uint32_t hits = 0;
    uint32_t invalid = 0;
    uint32_t shortfall = 0;
    uint32_t outside_gt = 0;
    double recall = 0;  // meaningless when empty_fq
};

QueryEval evaluate(const Dataset& ds, const Query& q, const std::vector<Hit>& result,
                   const std::vector<ObjectId>& gt);

struct EvalSummary {
    uint64_t queries = 0, empty_fq = 0, invalid = 0, shortfall = 0, shortfall_queries = 0, exact_match = 0;
    double recall_sum = 0;
    double mean_recall() const {
        return queries > empty_fq ? recall_sum / static_cast<double>(queries - empty_fq) : 0.0;
    }
    void add(const QueryEval& e, bool identical_to_gt);
};

}  // namespace editann
