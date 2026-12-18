#pragma once
// ed_pre.h -- ED-Pre baseline (paper Sections 2.2 and 5.1): pre-filtering with a
// Pass-Join-style partition index adapted to single-query lookup.
//
// Index for one threshold tau (m = tau + 1 segments):
//   * every string with |s| >= m is split into m non-empty, non-overlapping
//     segments with the Pass-Join even partition (the first m - |s| mod m
//     segments have length floor(|s|/m), the rest one more); segment i of a
//     string of length l is indexed under the key (l, i, content);
//   * strings with |s| < m cannot be split and are kept in buckets by length.
// Query (q.tau must equal the index tau):
//   1. for every length l in [|s_q| - tau, |s_q| + tau] (length filter, Eq. 2):
//      if l < m, take the whole length bucket as candidates; otherwise, for each
//      segment i, look up the substrings of s_q selected by the Pass-Join
//      multi-match-aware rule (start positions in
//      [max(p_i - i, p_i + D - (tau - i)), min(p_i + i, p_i + D + (tau - i))],
//      0-based i, D = |s_q| - l) in the (l, i) inverted list;
//   2. deduplicate candidates; verify each exactly with the threshold DP;
//   3. score every feasible object and return the top-k by (score, id).
// If ED(s_x, s_q) <= tau and |s_x| >= m, at least one segment of s_x occurs
// unchanged in s_q at a selected position (Pass-Join), so the answer equals Exact.

#include <unordered_map>
#include <vector>

#include "dataset.h"
#include "query.h"

namespace editann {

struct EdPreIndex {
    uint32_t tau = 0;
    std::vector<std::vector<ObjectId>> small_by_len;  // |s| < tau + 1, by length
    // seg[l][i]: segment i of the strings of length l (l >= tau + 1), content -> ascending ids
    std::vector<std::vector<std::unordered_map<U32, std::vector<ObjectId>>>> seg;
    uint64_t keys = 0, postings = 0;
    double build_seconds = 0;
    // logical bytes: 4 per posting id + per key (4 per code point + 8 for the list header)
    // + 4 per id in the small buckets
    uint64_t bytes = 0;
};

EdPreIndex build_ed_pre(const Dataset& ds, uint32_t tau);

// QueryStats fields used: scan_candidates (distinct candidates from the segment
// lists), short_candidates / short_ed_calls (strings shorter than tau + 1),
// ed_calls (threshold DPs on segment candidates), long_feasible (all feasible
// objects), active_keys (segment lookups); t_activation = candidate generation,
// t_search = verification + scoring; with detailed timing, t_predicate =
// verification and t_score_queue = scoring + ranking (both inside t_search).
std::vector<Hit> ed_pre_search(const EdPreIndex& idx, const Dataset& ds, const Query& q, QueryStats* st,
                               bool detailed_timing = false);

// ED-Pre-T (our variant, not a published method): ONE index built with
// build_ed_pre(ds, T) (m = T + 1 segments) serves every query with q.tau <= T.
// Query with t = q.tau:
//   * l < m: the whole length bucket is a candidate set (verified exactly);
//   * l >= m: segment i (start p_i, length len_i) of a length-l string is looked up
//     at every start position st of s_q with |d| + |D - d| <= t, d = st - p_i,
//     D = |s_q| - l (position-aware selection: the prefix before and the suffix
//     after an unchanged segment cost at least |d| and |D - d| edits);
//   * count filter: an optimal alignment with <= t edits touches at most t of the
//     m segments, so a feasible object matches at least m - t distinct segments;
//     objects matching fewer are discarded without a DP.
// Survivors are verified with the threshold DP, scored, and the top-k by (score, id)
// is returned, so the answer equals Exact. For t = T the selection is weaker than
// the multi-match-aware rule of ed_pre (more candidates, same answer).
// Stats as in ed_pre_search; scan_candidates = distinct objects hit by a lookup,
// ed_calls = DPs after the count filter.
std::vector<Hit> ed_pre_T_search(const EdPreIndex& idx, const Dataset& ds, const Query& q, QueryStats* st,
                                 bool detailed_timing = false);

}  // namespace editann
