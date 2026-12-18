#pragma once
// scaffold.h -- the undirected vector scaffold G_v = (D_L, E_v) of paper
// Section 3.2.1, obtained by symmetrizing approximate neighbor lists, with
// the per-pair weight and compatibility bit of Equation (7):
//     w_xy = exp(-d(v_x, v_y) / beta),   h_xy = 1[ED(s_x, s_y) <= T].
// h_xy is a construction-time pair-compatibility bit only; it is never used
// to decide query eligibility.

#include <vector>

#include "dataset.h"

namespace editann {

struct ScaffoldEdge {
    ObjectId nb;
    float d;   // vector score d(v_x, v_y)
    float w;   // exp(-d / beta)
    uint8_t h; // 1 iff ED(s_x, s_y) <= T
};

struct Scaffold {
    // Indexed by global object id; only long-string objects have entries.
    // Each list is sorted by neighbor id and contains no duplicates/self.
    std::vector<std::vector<ScaffoldEdge>> adj;
    float beta = 1.0f;
    double t_compat = 0;  // wall seconds spent on the h_xy compatibility tests (build_scaffold only)
    size_t num_edges() const;  // undirected
};

struct ScaffoldParams {
    uint32_t knn = 16;              // neighbors per object before symmetrization
    std::string knn_method = "auto"; // "exact", "nsw", "hnsw", or "auto" (exact if |D_L| <= exact_limit, else nsw)
    // nsw_M / nsw_ef_*: graph degree and beam widths of the approximate builder
    // (the single-threaded flat NSW for "nsw"; hnswlib's M, ef_construction, ef for "hnsw")
    size_t exact_limit = 5000;
    uint32_t nsw_M = 16;
    uint32_t nsw_ef_construction = 100;
    uint32_t nsw_ef_search = 100;
    float beta = 0.0f;              // <= 0: use the median scaffold edge score
    uint64_t seed = 42;
};

// Approximate (or exact) neighbor lists restricted to `ids`.
// Returns one list per entry of ids, holding global ids, sorted by (score, id).
std::vector<std::vector<ObjectId>> knn_lists(const Dataset& ds, const std::vector<ObjectId>& ids,
                                             const ScaffoldParams& p, std::string* method_used);

Scaffold build_scaffold(const Dataset& ds, const std::vector<ObjectId>& long_ids, uint32_t T,
                        const ScaffoldParams& p, std::string* method_used);

// Builds a scaffold from an explicit undirected edge list (used by tests to
// reproduce hand-made examples such as the paper's Figure 3).
struct ManualEdge {
    ObjectId a, b;
    float w;
    uint8_t h;
};
Scaffold scaffold_from_edges(size_t n, const std::vector<ManualEdge>& edges);

}  // namespace editann
