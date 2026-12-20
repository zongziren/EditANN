#pragma once
// nav_dist.h -- navigation distance for the EditANN search (default off; --nav-dist hnswlib).
//
// With SearchParams::nav != nullptr, editann_search orders its queues (portals, global-entry
// seeds, preloaded candidates, every discovered object) by the distance function that HNSW-PF navigates
// with: the function returned by hnswlib's space->get_dist_func() for the same dimension, i.e.
// the same SIMD level under the same compile options, on vectors transformed exactly as in
// HNSW-PF (L2: raw vectors, squared L2; cosine: copies normalized with a double-precision norm,
// distance 1 - inner product).
//
// Answers always carry the shared vector score: every feasible object the search pops is
// re-scored with QueryScorer (bit-identical to vector_score) before it enters the top-k, so
// returned scores equal the ground truth bit for bit and the top-k is taken under (score, id).
// The only place where a navigation distance is compared with a vector score is the early stop
// of preloading; it uses exact_lower(), a proven lower bound of the vector score, so the stop
// stays final and B = inf still returns exactly the answer of Exact.

#include <memory>
#include <string>
#include <vector>

#include "dataset.h"

namespace editann {

class NavVectors {
public:
    NavVectors();
    ~NavVectors();
    NavVectors(const NavVectors&) = delete;
    NavVectors& operator=(const NavVectors&) = delete;

    // Prepares the navigation copy of ds (cosine: normalized copy; L2: uses ds.vec directly,
    // so ds must outlive this object).
    void build(const Dataset& ds);
    bool ready() const { return ready_; }
    size_t dim() const { return dim_; }
    Metric metric() const { return metric_; }
    uint64_t bytes() const { return static_cast<uint64_t>(copy_.size()) * sizeof(float); }

    // Query vector as used by the distance function (cosine: normalized as in HNSW-PF).
    void prepare_query(const float* q, std::vector<float>& out) const;
    // Navigation distance of object x to a prepared query.
    float dist(const float* pq, ObjectId x) const;
    // out[i] = dist(pq, ids[i]), i < m
    void batch(const float* pq, const ObjectId* ids, size_t m, float* out) const;
    // A value <= vector_score(ds.v(x), q, dim, metric) for every object x whose navigation
    // distance to the prepared q is nav (float rounding bound, see nav_dist.cpp); -inf when no
    // useful bound exists.
    float exact_lower(float nav) const;
    // Name of the SIMD routine hnswlib selected for this dimension (for the manifest).
    const char* simd_name() const { return simd_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    size_t dim_ = 0;
    Metric metric_ = Metric::L2;
    std::vector<float> copy_;      // cosine only
    const float* data_ = nullptr;  // n * dim navigation vectors
    double rel_ = 0;               // rounding bound used by exact_lower
    const char* simd_ = "none";
    bool ready_ = false;
};

}  // namespace editann
