#include "dataset.h"

#include <unordered_map>

#include "string_ids.h"

namespace editann {

StringIds build_string_ids(const Dataset& ds) {
    StringIds r;
    r.id.resize(ds.size());
    std::unordered_map<U32, uint32_t> m;
    m.reserve(ds.size());
    for (size_t x = 0; x < ds.size(); ++x) {
        const auto it = m.emplace(ds.str[x], r.count);
        if (it.second) ++r.count;
        r.id[x] = it.first->second;
    }
    return r;
}

const char* metric_name(Metric m) { return m == Metric::L2 ? "l2" : "cosine"; }

Metric parse_metric(const std::string& s) {
    if (s == "l2") return Metric::L2;
    if (s == "cosine") return Metric::Cosine;
    throw std::runtime_error("unknown metric '" + s + "' (expected l2 or cosine)");
}

void Dataset::add(const std::vector<float>& x, const U32& s) {
    if (str.empty()) dim = x.size();
    if (x.size() != dim) throw std::runtime_error("vector dimension mismatch in Dataset::add");
    vec.insert(vec.end(), x.begin(), x.end());
    str.push_back(s);
}

uint64_t Dataset::fingerprint() const {
    Fnv64 f;
    uint64_t n = size(), d = dim;
    uint32_t m = static_cast<uint32_t>(metric);
    f.add_pod(n);
    f.add_pod(d);
    f.add_pod(m);
    if (!vec.empty()) f.add(vec.data(), vec.size() * sizeof(float));
    for (const auto& s : str) {
        uint64_t len = s.size();
        f.add_pod(len);
        if (len) f.add(s.data(), len * sizeof(char32_t));
    }
    return f.h;
}

QueryScorer::QueryScorer(const Dataset& ds, const float* q) : ds_(ds), q_(q) {
    if (ds.metric == Metric::Cosine) {
        float nb = 0.0f;
        for (size_t i = 0; i < ds.dim; ++i) nb += q[i] * q[i];
        qn2_ = nb;
    }
}

float QueryScorer::one(ObjectId x) const {
    float r;
    block<1>(&x, &r);
    return r;
}

template <int K>
void QueryScorer::block(const ObjectId* ids, float* out) const {
    const size_t dim = ds_.dim;
    const float* a[K];
    for (int k = 0; k < K; ++k) a[k] = ds_.v(ids[k]);
    const float* b = q_;
    if (ds_.metric == Metric::L2) {
        float s[K];
        for (int k = 0; k < K; ++k) s[k] = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            const float bi = b[i];
            for (int k = 0; k < K; ++k) {
                const float d = a[k][i] - bi;
                s[k] += d * d;
            }
        }
        for (int k = 0; k < K; ++k) out[k] = std::sqrt(s[k]);
        return;
    }
    float dot[K], na[K];
    for (int k = 0; k < K; ++k) dot[k] = na[k] = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float bi = b[i];
        for (int k = 0; k < K; ++k) {
            const float ai = a[k][i];
            dot[k] += ai * bi;
            na[k] += ai * ai;
        }
    }
    const float nb = qn2_;
    for (int k = 0; k < K; ++k) {
        if (na[k] == 0.0f || nb == 0.0f) {
            out[k] = 1.0f;
            continue;
        }
        const float c = 1.0f - dot[k] / (std::sqrt(na[k]) * std::sqrt(nb));
        out[k] = c < 0.0f ? 0.0f : c;
    }
}

void QueryScorer::batch(const ObjectId* ids, size_t m, float* out) const {
    size_t i = 0;
    for (; i + 8 <= m; i += 8) block<8>(ids + i, out + i);
    for (; i + 4 <= m; i += 4) block<4>(ids + i, out + i);
    for (; i < m; ++i) block<1>(ids + i, out + i);
}

}  // namespace editann
