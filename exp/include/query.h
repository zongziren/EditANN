#pragma once
// query.h -- query processing.
//
//   editann_search : Algorithm 3 of the paper (witness-guided best-first
//                    search over the shared labeled graph).
//   witness_scan   : Witness-Scan baseline (Section 5.1): same witness
//                    assignment; enumerate the union of the postings of all
//                    active groups, deduplicate, verify, score feasible ones.
//   exact_scan     : Exact baseline: scan every object, verify, rank.
//
// All three return the answer sorted by (vector score, id) and never return
// an object whose edit distance exceeds tau or the query's exclude_id.
// tau > T is answered by a full exact scan (the witness argument needs
// tau <= T). Short-string objects (|s| < b*ell) are always handled by an
// exact scan of the length buckets [|s_q| - tau, |s_q| + tau].

#include <vector>

#include "index.h"

namespace editann {

class GeEntry;  // ge_entry.h (EditANN-GE variant only)
class NavVectors;  // nav_dist.h (navigation distance, engineering option)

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
    // Global-entry start vertices (implementation optimization of the experiments, Section 5.1; ge_entry.h): when ge != nullptr and
    // entry_k > 0, the top-entry_k long objects of the global-entry HNSW whose witness
    // groups intersect A_Q are added as extra start vertices. Default: portals only.
    const GeEntry* ge = nullptr;
    uint32_t entry_k = 0;
    // Count filter (engineering option, answers unchanged): before the threshold DP of a popped
    // long object u with tau <= T, count the occurrences of u whose value is in A_Q. Each edit
    // destroys at most one of the T+1 disjoint occurrences and every surviving occurrence is an
    // ell-substring of s_q, so fewer than T+1-tau active occurrences prove ED(u,q) > tau.
    bool count_filter = false;
    // Count priority (search-changing variant, not the paper's method; default off): a discovered
    // object that can still be feasible by length and by the count test above (at least T+1-tau
    // active occurrences) goes into a first-tier queue that is always popped before the
    // ordinary queue; both are ordered by (score, id). B counts all pops. Every reachable object
    // is still popped when B = inf, so B = inf stays exact.
    bool count_priority = false;
    // Count seeding (implementation optimization of the experiments, Section 5.1; default 0 = off; implies
    // count_priority): if the active postings hold P <= count_seed_ratio * B entries (always when
    // B = inf), every object of the active postings is tested with the count test at activation
    // and the ones that pass are discovered into the first tier. All long objects that can be
    // feasible are then in the first tier, so the search ends exactly when the first tier is
    // empty or its best entry is worse than the k-th answer (both provably final).
    double count_seed_ratio = 0;
    // Navigation distance (engineering option, default nullptr = queues ordered by the shared
    // vector score): queues are ordered by HNSW-PF's hnswlib distance (nav_dist.h); feasible popped
    // objects are re-scored with the shared scorer before they enter the top-k, and the count
    // seeding stop compares with NavVectors::exact_lower. B = inf stays exact.
    const NavVectors* nav = nullptr;
    // Edge layout ablation (Section 5.6; default nullptr = the shared labeled graph):
    // expand through the per-group lists of graph.h's PerGroupAdjacency (built from this index).
    // Same neighbors and Eq. (15) updates, so answers are unchanged; adj_scanned = adj_active =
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
    uint64_t tier1_pushed = 0;        // count_priority: discovered objects put in the first-tier queue
    uint64_t seed_postings = 0;       // count seeding: postings entries read (0 if not seeded)
    uint64_t seeded_queries = 0;      // count seeding: 1 if this query was seeded
    uint64_t cert_updates = 0;        // Eq. (15) applications
    uint64_t long_feasible = 0;       // feasible long objects found
    uint64_t short_candidates = 0;    // objects in the scanned short buckets
    uint64_t short_ed_calls = 0;
    uint64_t short_feasible = 0;
    uint64_t scan_candidates = 0;     // witness_scan: distinct objects in the active postings
    uint64_t returned = 0;
    uint64_t pf_rounds = 0;           // hnsw_pf: overfetch rounds
    uint64_t ge_dist = 0;             // EditANN-GE: distance computations of the entry HNSW search
    uint64_t ge_seeds = 0;            // EditANN-GE: neighbors added as start vertices (in an active group, new)
    uint64_t nav_rescored = 0;        // navigation distance: feasible popped objects re-scored exactly
    uint64_t nav_skipped = 0;         // navigation distance + seeding: H1 entries dropped (score >= k-th)
    // seconds; stages are disjoint, t_total covers everything
    double t_activation = 0;  // A_Q + portal discovery (+ EditANN-GE entry search and seed discovery)
    double t_short = 0;       // short-string buckets (verification + merge)
    double t_search = 0;      // long-string search loop (or the scan / fallback)
    // Disjoint parts of t_search for editann_search, only with detailed_timing
    // (paper Section 5.4); the rest of t_search is loop/clock overhead.
    double t_score_queue = 0; // vector scoring at discovery, queue push/pop, merging into R_Q
    double t_adjacency = 0;   // physical adjacency scan + label tests (excluding nested discovery / Eq. 15)
    double t_predicate = 0;   // feasibility (interval test + threshold DP) and Eq. (15) updates
    double t_finalize = 0;    // sorting the answer
    // Disjoint parts of t_activation for editann_search, only with detailed_timing:
    // active-key lookup (+ scratch reset), portal discovery, EditANN-GE entry search + seed
    // checks, and the batched vector scoring of portals and seeds.
    double t_act_keys = 0, t_act_portal = 0, t_act_ge = 0, t_act_score = 0;
    double t_total = 0;

    void add(const QueryStats& o);
};

std::vector<Hit> editann_search(const Index& idx, const Dataset& ds, const Query& q, const SearchParams& sp,
                                QueryStats* st);
std::vector<Hit> witness_scan(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st);
std::vector<Hit> exact_scan(const Dataset& ds, const Query& q, QueryStats* st);

// A_Q: group ids of the distinct length-ell substrings of s_q present in the
// witness dictionary, ascending.
std::vector<ValueId> active_keys(const Index& idx, const U32& s);

}  // namespace editann
