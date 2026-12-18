#include "nav_dist.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <hnswlib/hnswlib.h>  // third_party, included as a system header

namespace editann {

struct NavVectors::Impl {
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    hnswlib::DISTFUNC<float> f = nullptr;
    void* param = nullptr;
};

NavVectors::NavVectors() : impl_(new Impl) {}
NavVectors::~NavVectors() = default;

namespace {
// Same transform as HnswPf::Impl::prepare (hnsw_pf.cpp): squared norm accumulated in double,
// one float reciprocal, componentwise float product.
void normalize_like_hnsw_pf(const float* v, size_t dim, float* out) {
    double s = 0;
    for (size_t i = 0; i < dim; ++i) {
        out[i] = v[i];
        s += static_cast<double>(v[i]) * v[i];
    }
    if (s > 0) {
        const float inv = static_cast<float>(1.0 / std::sqrt(s));
        for (size_t i = 0; i < dim; ++i) out[i] *= inv;
    }
}

const char* simd_routine(Metric m, size_t dim) {
    // Mirrors the selection in hnswlib's L2Space / InnerProductSpace constructors under the
    // macros of this translation unit (the same compile options as hnsw_pf.cpp).
#if defined(USE_AVX512)
    const char* lvl = "avx512/avx/sse (runtime)";
#elif defined(USE_AVX)
    const char* lvl = "avx/sse (runtime)";
#elif defined(USE_SSE)
    const char* lvl = "sse";
#else
    const char* lvl = nullptr;
#endif
    if (!lvl) return m == Metric::L2 ? "L2Sqr (scalar)" : "InnerProductDistance (scalar)";
    static thread_local std::string s;
    std::string kind;
    if (dim % 16 == 0) kind = "SIMD16Ext";
    else if (dim % 4 == 0) kind = "SIMD4Ext";
    else if (dim > 16) kind = "SIMD16ExtResiduals";
    else if (dim > 4) kind = "SIMD4ExtResiduals";
    else return m == Metric::L2 ? "L2Sqr (scalar, dim <= 4)" : "InnerProductDistance (scalar, dim <= 4)";
    s = std::string(m == Metric::L2 ? "L2Sqr" : "InnerProductDistance") + kind + " [" + lvl + "]";
    return s.c_str();
}
}  // namespace

void NavVectors::build(const Dataset& ds) {
    dim_ = ds.dim;
    metric_ = ds.metric;
    if (metric_ == Metric::L2) impl_->space.reset(new hnswlib::L2Space(dim_));
    else impl_->space.reset(new hnswlib::InnerProductSpace(dim_));
    impl_->f = impl_->space->get_dist_func();
    impl_->param = impl_->space->get_dist_func_param();
    if (metric_ == Metric::Cosine) {
        copy_.resize(ds.size() * dim_);
        for (size_t x = 0; x < ds.size(); ++x)
            normalize_like_hnsw_pf(ds.v(static_cast<ObjectId>(x)), dim_, copy_.data() + x * dim_);
        data_ = copy_.data();
    } else {
        copy_.clear();
        data_ = ds.vec.data();
    }
    ready_ = true;
    // Rounding bound (u = 2^-24, gamma_n = n u / (1 - n u)). Any float summation of n products
    // has absolute error at most gamma_n * sum |a_i b_i|, whatever the order (SIMD lanes included).
    // Cosine, navigation side: the normalized copies are a_i / |a| (1 + d_i) with |d_i| <= 2u + O(u^2)
    // (norm in double, one float reciprocal, one float product), so the exact inner product of the
    // copies is within 4u (+ O(u^2)) of the true cosine, the float summation adds gamma_dim, and
    // 1 - ip adds 2u: |nav - cos_dist| <= gamma_dim + 7u. Vector score side (vector_score): dot within
    // gamma_dim |a||b|, both squared norms within relative gamma_dim, two square roots, a product and
    // a division (4u), 1 - ratio (2u): |score - cos_dist| <= 2 gamma_dim + 7u (the clamp at 0 only
    // raises the score). So |nav - score| <= 3 gamma_dim + 14u <= (3.1 dim + 32) u for dim < 2^17.
    // L2: nav = s (1 + e1), score = sqrt(s (1 + e2)) (1 + e3) with |e1|, |e2| <= gamma_{dim+3} and
    // |e3| <= u, so score >= sqrt(nav / (1 + c)) (1 - c) with c = (2 dim + 16) u > gamma_{dim+3} + u.
    const double u = std::ldexp(1.0, -24);
    rel_ = metric_ == Metric::Cosine ? (3.1 * static_cast<double>(dim_) + 32.0) * u
                                     : (2.0 * static_cast<double>(dim_) + 16.0) * u;
    if (dim_ >= (size_t(1) << 17)) rel_ = 1.0;  // no useful bound: exact_lower returns -inf
    simd_ = simd_routine(metric_, dim_);
}

void NavVectors::prepare_query(const float* q, std::vector<float>& out) const {
    out.resize(dim_);
    if (metric_ == Metric::Cosine) normalize_like_hnsw_pf(q, dim_, out.data());
    else out.assign(q, q + dim_);
}

float NavVectors::dist(const float* pq, ObjectId x) const {
    return impl_->f(pq, data_ + static_cast<size_t>(x) * dim_, impl_->param);
}

void NavVectors::batch(const float* pq, const ObjectId* ids, size_t m, float* out) const {
    const hnswlib::DISTFUNC<float> f = impl_->f;
    void* const p = impl_->param;
    for (size_t i = 0; i < m; ++i) out[i] = f(pq, data_ + static_cast<size_t>(ids[i]) * dim_, p);
}

float NavVectors::exact_lower(float nav) const {
    const float ninf = -std::numeric_limits<float>::infinity();
    if (!(rel_ < 0.25) || std::isnan(nav)) return ninf;
    double lo;
    if (metric_ == Metric::Cosine) {
        lo = static_cast<double>(nav) - rel_;
    } else {
        if (nav <= 0) return ninf;
        lo = std::sqrt(static_cast<double>(nav) / (1.0 + rel_)) * (1.0 - rel_);
    }
    float f = static_cast<float>(lo);
    if (static_cast<double>(f) > lo) f = std::nextafter(f, ninf);  // round toward -inf
    return f;
}

}  // namespace editann
