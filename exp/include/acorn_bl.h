#pragma once
// acorn_bl.h -- ACORN-1 / ACORN-gamma baselines (paper Section 5.1) through the official
// implementation (github.com/stanford-futuredata/ACORN, a FAISS fork, MIT license),
// compiled only when CMake is given -DEDITANN_ACORN_DIR=<ACORN source tree with build/>.
//
// Predicate (answer Q3 (a), predicate-agnostic): for every query, a bitmap over all n
// objects is built with the same length bound + threshold DP as Exact (the source id is
// set to 0); ACORN then searches with filter_id_map = bitmap. The bitmap time is part of
// the query time and is reported separately (QueryStats::t_predicate; ACORN's graph search
// is t_adjacency); t_search covers both.
// Index: faiss::IndexACORNFlat(d, M, gamma, metadata, M_beta, metric); L2 = METRIC_L2,
// cosine = METRIC_INNER_PRODUCT on normalized copies (same ranking). The metadata array
// required by the constructor is only used by ACORN's debug printing; it is all zeros.
// Search: one query at a time, efSearch = the budget column (set on the index, as in the
// official demo, and in SearchParametersACORN), OpenMP threads set to 1
// for the call; SearchParametersACORN::sel is an IDSelector equal to the bitmap (ACORN
// checks only sel, not filter_map, when it seeds the result heap with the entry point,
// so without it a non-matching entry point could be returned; sel never affects navigation). Returned labels are re-scored with the shared vector_score and ordered
// by (score, id); label -1 (fewer than k found) is dropped.

#include <memory>
#include <string>
#include <vector>

#include "dataset.h"
#include "query.h"

namespace editann {

struct AcornParams {
    int M = 32;
    int gamma = 12;
    int M_beta = 32;
};

class AcornBl {
public:
    AcornBl();
    ~AcornBl();
    AcornBl(AcornBl&&) noexcept;
    AcornBl& operator=(AcornBl&&) noexcept;
    static bool available();  // false when compiled without ACORN
    void build(const Dataset& ds, const AcornParams& p);
    // faiss::write_index / read_index of the ACORN fork; load() checks n and dim and
    // re-points ACORN's (debug-only) metadata pointer to an owned zero array.
    void save(const std::string& path) const;
    void load(const std::string& path, const Dataset& ds);
    bool ready() const;
    double build_seconds = 0;
    AcornParams params;
    // QueryStats fields used: ed_calls (bitmap DPs), long_feasible (bitmap ones),
    // returned; t_predicate = bitmap, t_adjacency = ACORN search, t_search = both.
    std::vector<Hit> search(const Dataset& ds, const Query& q, uint64_t ef, QueryStats* st) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace editann
