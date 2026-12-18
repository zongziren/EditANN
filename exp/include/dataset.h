#pragma once
// dataset.h -- objects (id, vector, string), queries, and the vector score
// shared by every method and by the ground truth (paper Section 2.1).

#include <cmath>
#include <vector>

#include "common.h"

namespace editann {

// Vector score d (nonnegative, symmetric, smaller is better).
//   L2     : Euclidean distance, sqrt of a float sum accumulated in
//            component order.
//   Cosine : 1 - <a,b> / (|a| |b|), float accumulation in component order;
//            a zero vector scores 1 against everything.
// Every method and the oracle call the same function, so equal scores are
// bit-identical and ties are broken the same way (by object id).
enum class Metric : uint32_t { L2 = 0, Cosine = 1 };

inline float vector_score(const float* a, const float* b, size_t dim, Metric m) {
    if (m == Metric::L2) {
        float s = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            float d = a[i] - b[i];
            s += d * d;
        }
        return std::sqrt(s);
    }
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0f || nb == 0.0f) return 1.0f;
    float c = 1.0f - dot / (std::sqrt(na) * std::sqrt(nb));
    return c < 0.0f ? 0.0f : c;
}

const char* metric_name(Metric m);
Metric parse_metric(const std::string& s);

struct Dataset {
    size_t dim = 0;
    Metric metric = Metric::L2;
    std::vector<float> vec;  // size() * dim, row-major; object id = row index
    std::vector<U32> str;

    size_t size() const { return str.size(); }
    const float* v(ObjectId id) const { return vec.data() + static_cast<size_t>(id) * dim; }
    float score(ObjectId a, ObjectId b) const { return vector_score(v(a), v(b), dim, metric); }
    float score_to(ObjectId a, const float* q) const { return vector_score(v(a), q, dim, metric); }
    void add(const std::vector<float>& x, const U32& s);
    uint64_t fingerprint() const;
};

// Batched scoring against one query vector, bit-identical to
// vector_score(ds.v(x), q, dim, metric) == ds.score_to(x, q) for every object x:
// every object's accumulators see exactly the same float operations in the same
// component order; the query's squared norm (recomputed for every pair by
// vector_score) is accumulated once with the same loop; several objects are
// scored in an interleaved loop, which only hides the latency of the dependent
// additions. Used by every method except the independent oracle.
class QueryScorer {
public:
    QueryScorer(const Dataset& ds, const float* q);
    float one(ObjectId x) const;
    // out[i] = score of ids[i], i < m
    void batch(const ObjectId* ids, size_t m, float* out) const;

private:
    template <int K>
    void block(const ObjectId* ids, float* out) const;
    const Dataset& ds_;
    const float* q_;
    float qn2_ = 0.0f;  // cosine only
};

struct Query {
    std::vector<float> v;
    U32 s;
    uint32_t tau = 0;
    uint32_t k = 10;
    // If >= 0, this object is never returned (it may still be traversed).
    // The same rule must be used by every method and by the ground truth.
    int64_t exclude_id = -1;
};

struct Hit {
    float dist;
    ObjectId id;
};

// Result order: ascending vector score, ties by ascending object id.
inline bool hit_less(const Hit& a, const Hit& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
}

}  // namespace editann
