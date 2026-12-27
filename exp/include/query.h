#pragma once
// query.h -- query processing.
//
//   editann_search : Algorithm 2 of the paper (witness-guided best-first
//                    search over the shared labeled graph).
//   witness_scan   : Witness-Scan baseline (Section 5.1): same witness
//                    assignment; enumerate the union of the postings of all
//                    active groups, deduplicate, verify, score feasible ones.
//   witness_scan_cf: Witness-Scan plus EditANN's length and count tests before the
//                    threshold test (no graph).
//   witness_sort   : same candidates as witness_scan_cf, scored and sorted by
//                    (vector score, id), verified in that order until the k-th
//                    answer ranks before the next candidate (no graph).
//   witness_sort_budget: graph-free control with a budget: the candidates of witness_sort,
//                    scored with the queue score of editann_search (SearchParams::nav if set);
//                    the best SearchParams::budget of them are selected (partial sort) and
//                    verified in that order with the same stop. B = inf returns the exact answer.
//   exact_scan     : Exact baseline: scan every object, verify, rank.
//
// All of them return the answer sorted by (vector score, id) and never return
// an object whose edit distance exceeds tau or the query's exclude_id.
// tau > T is answered by a full exact scan (the witness argument needs
// tau <= T). Short-string objects (|s| < b*ell) are always handled by an
// exact scan of the length buckets [|s_q| - tau, |s_q| + tau].

#include <vector>

#include "index.h"
#include "string_ids.h"

namespace editann {

class GeEntry;  // ge_entry.h (global-entry start vertices)
class NavVectors;  // nav_dist.h (navigation distance)

// Diagnostics only: when SearchParams::trace is set, editann_search
// appends every discovered long object (in discovery order) and every popped object
// with its feasibility (in pop order). The hook only records; it never changes the
// traversal or the answer.
struct SearchTrace {
    std::vector<ObjectId> discovered;
    std::vector<ObjectId> popped;
    std::vector<uint8_t> popped_feasible;
    void clear() { discovered.clear(); popped.clear(); popped_feasible.clear(); }
};

struct SearchParams {
    const StringIds* strings = nullptr;  // identical strings share one threshold test (string_ids.h)
    uint64_t budget = kUnlimited;  // B: maximum number of expanded (popped) long objects
    bool use_certificates = true;  // use delta_uv when the index stores them
    // Test-only: compute the true distance for every interval the search
    // holds (at Discover and after every update) and throw ConsistencyError
    // if it is not contained. Very slow.
    bool check_intervals = false;
    // Measure per-stage times inside the long-string search (adds two
    // clock reads per expansion and per discovery).
    bool detailed_timing = false;
    SearchTrace* trace = nullptr;  // diagnostics only, see SearchTrace
    // Additional start vertices (ge_entry.h): when ge != nullptr and entry_k = S > 0, the top-S long
    // objects of the global-entry HNSW whose witness groups intersect A_Q are added as start
    // vertices. Default: portals only.
    const GeEntry* ge = nullptr;
    uint32_t entry_k = 0;
    // Candidate test (answers unchanged): before the threshold DP of a popped long object u with
    // tau <= T, count the occurrences of u whose value is in A_Q. Each edit destroys at most one of
    // the T+1 disjoint occurrences and every surviving occurrence is an ell-substring of s_q, so
    // fewer than T+1-tau active occurrences prove ED(u,q) > tau.
    bool count_filter = false;
    // Candidate-first order and preloading (default 0 = off). With count_seed_ratio = rho > 0, a
    // discovered object that can still be feasible by length and by the candidate test above goes
    // into a first queue H1 that is always popped before the ordinary queue H; both are ordered by
    // (score, id) and B counts all pops. If the active postings hold P <= rho * B entries (always
    // when B = inf), every object of the active postings is tested at activation and the
    // candidates are discovered into H1 (preloading). All long objects that can be feasible are
    // then in H1, so the search ends exactly when H1 is empty or its best entry ranks after the
    // k-th answer (both provably final).
    double count_seed_ratio = 0;
    // Navigation distance (default nullptr = queues ordered by the shared
    // vector score): queues are ordered by HNSW-PF's hnswlib distance (nav_dist.h); feasible popped
    // objects are re-scored with the shared scorer before they enter the top-k, and the count
    // preloading stop compares with NavVectors::exact_lower. B = inf stays exact.
    const NavVectors* nav = nullptr;
    // Per-group edge layout (used by the ablation; default nullptr = the shared labeled graph):
    // expand through the per-group lists of graph.h's PerGroupAdjacency (built from this index).
    // Same neighbors and certificate updates, so answers are unchanged; adj_scanned = adj_active =
    // per-group entries read.
    const PerGroupAdjacency* per_group = nullptr;
};

struct QueryStats {
    bool fallback_full_scan = false;  // tau > T
    bool budget_exhausted = false;    // stopped because j reached B with a nonempty queue
    uint64_t active_keys = 0;         // |A_Q|
    uint64_t distinct_portals = 0;
    uint64_t discovered = 0;          // |S_Q|: scored and enqueued long objects
    uint64_t expanded = 0;            // popped objects (j)
    uint64_t adj_scanned = 0;         // physical adjacency entries read
    uint64_t adj_active = 0;          // ... whose label set intersects A_Q
    uint64_t ed_calls = 0;            // threshold-DP calls on long objects (or all objects in a fallback/scan)
    uint64_t interval_feasible = 0;   // feasibility decided by U <= tau without a DP
    uint64_t interval_infeasible = 0; // decided by L > tau without a DP
    uint64_t count_infeasible = 0;    // decided by the count filter without a DP (count_filter only)
    uint64_t tier1_pushed = 0;        // candidate-first order: discovered objects put in H1
    uint64_t seed_postings = 0;       // preloading: postings entries read (0 if not preloaded)
    uint64_t seeded_queries = 0;      // preloading: 1 if this query was preloaded
    uint64_t cert_updates = 0;        // certificate updates applied
    uint64_t long_feasible = 0;       // feasible long objects found
    uint64_t short_candidates = 0;    // objects in the scanned short buckets
    uint64_t short_ed_calls = 0;
    uint64_t short_feasible = 0;
    uint64_t scan_candidates = 0;     // witness_scan(_cf) / witness_sort: distinct objects in the active postings
    uint64_t scored_candidates = 0;   // witness_sort(_budget): candidates after the length and count tests, scored by vector distance
    uint64_t returned = 0;
    uint64_t pf_rounds = 0;           // hnsw_pf: overfetch rounds
    uint64_t ge_dist = 0;             // global entry: distance computations of the entry HNSW search
    uint64_t ge_seeds = 0;            // global entry: neighbors added as start vertices (in an active group, new)
    uint64_t nav_rescored = 0;        // navigation distance: feasible popped objects re-scored exactly
    uint64_t nav_skipped = 0;         // navigation distance + preloading: H1 entries dropped (score >= k-th)
    // seconds; stages are disjoint, t_total covers everything
    double t_activation = 0;  // A_Q + portal discovery (+ global-entry search and seed discovery)
    double t_short = 0;       // short-string buckets (verification + merge)
    double t_search = 0;      // long-string search loop (or the scan / fallback)
    // Disjoint parts of t_search for editann_search, only with detailed_timing
    // (paper Section 5.4); the rest of t_search is loop/clock overhead.
    double t_score_queue = 0; // vector scoring at discovery, queue push/pop, merging into R_Q
    double t_adjacency = 0;   // physical adjacency scan + label tests (excluding nested discovery / certificate updates)
    double t_predicate = 0;   // feasibility (interval test + threshold DP) and certificate updates
    double t_finalize = 0;    // sorting the answer
    // Disjoint parts of t_activation for editann_search, only with detailed_timing:
    // active-key lookup (+ scratch reset), portal discovery, global-entry search + seed
    // checks, and the batched vector scoring of portals and seeds.
    double t_act_keys = 0, t_act_portal = 0, t_act_ge = 0, t_act_score = 0;
    double t_total = 0;

    void add(const QueryStats& o);
};

std::vector<Hit> editann_search(const Index& idx, const Dataset& ds, const Query& q, const SearchParams& sp,
                                QueryStats* st);
std::vector<Hit> witness_scan(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st);
std::vector<Hit> witness_scan_cf(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st);
std::vector<Hit> witness_sort(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st);
std::vector<Hit> witness_sort_budget(const Index& idx, const Dataset& ds, const Query& q, const SearchParams& sp,
                                     QueryStats* st);
std::vector<Hit> exact_scan(const Dataset& ds, const Query& q, QueryStats* st);

// A_Q: group ids of the distinct length-ell substrings of s_q present in the
// witness dictionary, ascending.
std::vector<ValueId> active_keys(const Index& idx, const U32& s);

// P_Q: total size of the postings of A_Q (entries, an object counted once per active group).
// Preloading (SearchParams::count_seed_ratio = rho > 0) runs iff tau <= T and (B = inf or P_Q <= rho * B).
uint64_t active_postings(const Index& idx, const U32& s);

}  // namespace editann
