#pragma once
// hnsw_pf.h -- HNSW-PF baseline (paper Section 5.1): HNSW search over the whole
// database with increasing candidate overfetch and exact edit-distance
// post-filtering within an exploration budget.
//
// Index: hnswlib HierarchicalNSW (exp/third_party/hnswlib, v0.8.0) over all n
// vectors (L2: squared L2 space; cosine: inner product on normalized copies).
// Query with budget K_max:
//   round r = 0, 1, ...: K_r = min(k * 2^r, K_max, n); searchKnn(q, K_r) with
//   ef = K_r (a fresh search per round); every candidate not verified in an
//   earlier round is checked with the threshold DP (the source id is skipped);
//   feasible objects are scored with the shared vector_score;
//   stop when at least k feasible objects were found, or K_r reached K_max or n.
// The answer is the top-k feasible objects by (score, id). Only verified
// objects are returned, so the answer is always legal; it may miss objects or
// return fewer than min(k, |F_Q|) of them (shortfall).

#include <memory>
#include <string>
#include <vector>

#include "dataset.h"
#include "query.h"
#include "string_ids.h"

namespace editann {

struct HnswPfParams {
    uint32_t M = 16;
    uint32_t ef_construction = 200;
    uint64_t seed = 100;  // hnswlib level generator seed
};

// Query-time settings. Default: rounds with K_r = min(k * 2^r, K_max) candidates and efSearch = K_r.
struct HnswPfQuery {
    uint32_t ef_mult = 1;                // efSearch = max(ef_mult * K_r, ef_min)
    bool one_round = false;              // a single round with K = K_max candidates (no doubling, no early stop)
    uint32_t ef_min = 0;
    const StringIds* strings = nullptr;  // identical strings share one threshold test (string_ids.h)
};

class HnswPf {
public:
    HnswPf();
    ~HnswPf();
    HnswPf(HnswPf&&) noexcept;
    HnswPf& operator=(HnswPf&&) noexcept;

    // Builds over all objects of ds (parallel insertion when OpenMP is available;
    // the graph then depends on the thread schedule -- save it for reproducible runs).
    void build(const Dataset& ds, const HnswPfParams& p);
    void save(const std::string& path) const;
    void load(const std::string& path, const Dataset& ds);
    bool ready() const;

    double build_seconds = 0;
    HnswPfParams params;
    // logical bytes of the HNSW structure excluding the stored vector copies:
    // level-0 links + labels + upper-level link lists
    uint64_t bytes() const;

    // QueryStats fields used: pf_rounds, scan_candidates (distinct candidates
    // returned by HNSW over all rounds), ed_calls (verifications), long_feasible,
    // budget_exhausted (stopped by K_max or n with fewer than k feasible);
    // t_search = everything; with detailed timing t_adjacency = HNSW searches,
    // t_predicate = verification, t_score_queue = scoring + ranking.
    std::vector<Hit> search(const Dataset& ds, const Query& q, uint64_t budget, QueryStats* st,
                            bool detailed_timing = false, const HnswPfQuery& opt = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace editann
