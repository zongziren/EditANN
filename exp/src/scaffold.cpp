#include "scaffold.h"

#include <chrono>

#include <algorithm>
#include <cmath>
#include <memory>
#include <queue>
#include <random>

#include <hnswlib/hnswlib.h>  // third_party, included as a system header
#include "edit_distance.h"

namespace editann {

size_t Scaffold::num_edges() const {
    size_t s = 0;
    for (const auto& a : adj) s += a.size();
    return s / 2;
}

namespace {

struct Cand {
    float d;
    uint32_t local;
};
struct CandFar {  // max-heap: worst on top
    bool operator()(const Cand& a, const Cand& b) const { return a.d < b.d || (a.d == b.d && a.local < b.local); }
};
struct CandNear {  // min-heap: best on top
    bool operator()(const Cand& a, const Cand& b) const { return a.d > b.d || (a.d == b.d && a.local > b.local); }
};

// Flat navigable-small-world graph over the given points (local indices).
class Nsw {
public:
    Nsw(const Dataset& ds, const std::vector<ObjectId>& ids, uint32_t M, uint32_t efc, uint64_t seed)
        : ds_(ds), ids_(ids), M_(M), efc_(efc), rng_(seed), adj_(ids.size()) {}

    void build() {
        for (uint32_t i = 0; i < ids_.size(); ++i) insert(i);
    }

    std::vector<Cand> search(const float* q, uint32_t ef, uint32_t entry) const {
        // visited marks via epoch stamps (one array per thread), so a search
        // costs O(visited) rather than O(n)
        thread_local std::vector<uint32_t> stamp;
        thread_local uint32_t epoch = 0;
        if (stamp.size() < ids_.size()) {
            stamp.assign(ids_.size(), 0);
            epoch = 0;
        }
        if (++epoch == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            epoch = 1;
        }
        struct Seen {
            std::vector<uint32_t>& s;
            uint32_t e;
            char operator[](uint32_t i) const { return s[i] == e; }
        } seen{stamp, epoch};
        auto mark = [&](uint32_t i) { stamp[i] = epoch; };
        std::priority_queue<Cand, std::vector<Cand>, CandNear> cand;
        std::priority_queue<Cand, std::vector<Cand>, CandFar> best;
        Cand e{score(entry, q), entry};
        cand.push(e);
        best.push(e);
        mark(entry);
        while (!cand.empty()) {
            Cand c = cand.top();
            cand.pop();
            if (best.size() >= ef && CandFar()(best.top(), c)) break;
            for (uint32_t nb : adj_[c.local]) {
                if (seen[nb]) continue;
                mark(nb);
                Cand n{score(nb, q), nb};
                if (best.size() < ef || CandFar()(n, best.top())) {
                    cand.push(n);
                    best.push(n);
                    if (best.size() > ef) best.pop();
                }
            }
        }
        std::vector<Cand> out;
        while (!best.empty()) {
            out.push_back(best.top());
            best.pop();
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

    uint32_t entry() const { return 0; }

private:
    float score(uint32_t local, const float* q) const { return ds_.score_to(ids_[local], q); }

    void insert(uint32_t i) {
        if (i == 0) return;
        std::uniform_int_distribution<uint32_t> pick(0, i - 1);
        uint32_t ep = pick(rng_);
        auto c = search_upto(ds_.v(ids_[i]), efc_, ep, i);
        size_t take = std::min<size_t>(M_, c.size());
        for (size_t t = 0; t < take; ++t) {
            adj_[i].push_back(c[t].local);
            adj_[c[t].local].push_back(i);
            shrink(c[t].local);
        }
    }

    std::vector<Cand> search_upto(const float* q, uint32_t ef, uint32_t entry, uint32_t limit) const {
        (void)limit;  // only points < limit have edges yet
        return search(q, ef, entry);
    }

    void shrink(uint32_t u) {
        if (adj_[u].size() <= 2 * M_) return;
        const float* x = ds_.v(ids_[u]);
        std::vector<Cand> c;
        for (uint32_t nb : adj_[u]) c.push_back(Cand{score(nb, x), nb});
        std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return CandFar()(a, b); });
        adj_[u].clear();
        for (size_t t = 0; t < 2 * M_; ++t) adj_[u].push_back(c[t].local);
    }

    const Dataset& ds_;
    const std::vector<ObjectId>& ids_;
    uint32_t M_, efc_;
    std::mt19937_64 rng_;
    std::vector<std::vector<uint32_t>> adj_;
};

}  // namespace

std::vector<std::vector<ObjectId>> knn_lists(const Dataset& ds, const std::vector<ObjectId>& ids,
                                             const ScaffoldParams& p, std::string* method_used) {
    const size_t n = ids.size();
    std::vector<std::vector<ObjectId>> out(n);
    if (n <= 1) {
        if (method_used) *method_used = "exact";
        return out;
    }
    const uint32_t k = static_cast<uint32_t>(std::min<size_t>(p.knn, n - 1));
    bool exact = p.knn_method == "exact" || (p.knn_method == "auto" && n <= p.exact_limit);
    if (p.knn_method != "exact" && p.knn_method != "nsw" && p.knn_method != "hnsw" && p.knn_method != "auto")
        throw std::runtime_error("unknown knn method " + p.knn_method);
    const bool hnsw = !exact && p.knn_method == "hnsw";
    if (method_used) *method_used = exact ? "exact" : (hnsw ? "hnsw" : "nsw");

    if (exact) {
#pragma omp parallel for schedule(dynamic, 64)
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            std::vector<Cand> c;
            c.reserve(n - 1);
            for (uint32_t j = 0; j < n; ++j) {
                if (j == static_cast<uint32_t>(i)) continue;
                c.push_back(Cand{ds.score(ids[i], ids[j]), j});
            }
            auto cmp = [&](const Cand& a, const Cand& b) {
                return a.d < b.d || (a.d == b.d && ids[a.local] < ids[b.local]);
            };
            std::partial_sort(c.begin(), c.begin() + k, c.end(), cmp);
            for (uint32_t t = 0; t < k; ++t) out[i].push_back(ids[c[t].local]);
        }
        return out;
    }

    if (hnsw) {
        // Engineering convention (README): hnswlib (third_party, v0.8.0) built with all
        // OpenMP threads over the points in `ids`; M = nsw_M, ef_construction =
        // nsw_ef_construction, ef = max(nsw_ef_search, k + 1); level seed = p.seed.
        // L2 uses squared L2, cosine uses normalized vectors + inner product (same
        // ranking). The multi-threaded insertion order depends on thread scheduling, so
        // the lists (not their correctness) can differ between runs; save the index to
        // reproduce an experiment. Each list is re-ranked by (ds.score, id).
        const size_t dim = ds.dim;
        std::unique_ptr<hnswlib::SpaceInterface<float>> space;
        if (ds.metric == Metric::L2) space.reset(new hnswlib::L2Space(dim));
        else space.reset(new hnswlib::InnerProductSpace(dim));
        auto prep = [&](ObjectId x, std::vector<float>& buf) {
            const float* v = ds.v(x);
            buf.assign(v, v + dim);
            if (ds.metric != Metric::L2) {
                double sq = 0;
                for (float f : buf) sq += static_cast<double>(f) * f;
                if (sq > 0) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(sq));
                    for (float& f : buf) f *= inv;
                }
            }
        };
        hnswlib::HierarchicalNSW<float> h(space.get(), n, p.nsw_M, p.nsw_ef_construction, p.seed);
        {
            std::vector<float> buf;
            prep(ids[0], buf);
            h.addPoint(buf.data(), 0);
        }
#pragma omp parallel for schedule(dynamic, 256)
        for (long long i = 1; i < static_cast<long long>(n); ++i) {
            std::vector<float> buf;
            prep(ids[i], buf);
            h.addPoint(buf.data(), static_cast<hnswlib::labeltype>(i));
        }
        h.setEf(std::max<size_t>(p.nsw_ef_search, k + 1));
#pragma omp parallel for schedule(dynamic, 64)
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            std::vector<float> buf;
            prep(ids[i], buf);
            auto pq = h.searchKnn(buf.data(), k + 1);
            std::vector<Cand> c;
            while (!pq.empty()) {
                const uint32_t j = static_cast<uint32_t>(pq.top().second);
                pq.pop();
                if (j == static_cast<uint32_t>(i)) continue;
                c.push_back(Cand{ds.score(ids[i], ids[j]), j});
            }
            std::sort(c.begin(), c.end(), [&](const Cand& a, const Cand& b) {
                return a.d < b.d || (a.d == b.d && ids[a.local] < ids[b.local]);
            });
            for (size_t t = 0; t < c.size() && t < k; ++t) out[i].push_back(ids[c[t].local]);
        }
        return out;
    }

    Nsw nsw(ds, ids, p.nsw_M, p.nsw_ef_construction, p.seed);
    nsw.build();
    const uint32_t ef = std::max<uint32_t>(p.nsw_ef_search, k + 1);
#pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        auto c = nsw.search(ds.v(ids[i]), ef, nsw.entry());
        for (const auto& x : c) {
            if (x.local == static_cast<uint32_t>(i)) continue;
            out[i].push_back(ids[x.local]);
            if (out[i].size() == k) break;
        }
    }
    return out;
}

Scaffold build_scaffold(const Dataset& ds, const std::vector<ObjectId>& long_ids, uint32_t T,
                        const ScaffoldParams& p, std::string* method_used) {
    Scaffold sc;
    sc.adj.assign(ds.size(), {});
    auto lists = knn_lists(ds, long_ids, p, method_used);

    // symmetrize
    std::vector<std::vector<ObjectId>> nb(ds.size());
    for (size_t i = 0; i < long_ids.size(); ++i) {
        ObjectId x = long_ids[i];
        for (ObjectId y : lists[i]) {
            nb[x].push_back(y);
            nb[y].push_back(x);
        }
    }
    std::vector<float> all_d;
    for (ObjectId x : long_ids) {
        auto& v = nb[x];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        for (ObjectId y : v)
            if (y > x) all_d.push_back(ds.score(x, y));
    }
    if (p.beta > 0) {
        sc.beta = p.beta;
    } else if (!all_d.empty()) {
        std::vector<float> tmp = all_d;
        std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
        sc.beta = tmp[tmp.size() / 2] > 0 ? tmp[tmp.size() / 2] : 1.0f;
    }

#pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < static_cast<long long>(long_ids.size()); ++i) {
        ObjectId x = long_ids[i];
        auto& out = sc.adj[x];
        out.reserve(nb[x].size());
        for (ObjectId y : nb[x]) {
            float d = ds.score(x, y);
            float w = std::exp(-d / sc.beta);
            out.push_back(ScaffoldEdge{y, d, w, 0});
        }
    }
    // compatibility indicator h_xy (Eq. 7), timed separately (paper Section 5.5)
    const auto tc = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < static_cast<long long>(long_ids.size()); ++i) {
        ObjectId x = long_ids[i];
        for (auto& e : sc.adj[x]) e.h = edit_distance_within(ds.str[x], ds.str[e.nb], T) <= T ? 1 : 0;
    }
    sc.t_compat = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
    return sc;
}

Scaffold scaffold_from_edges(size_t n, const std::vector<ManualEdge>& edges) {
    Scaffold sc;
    sc.adj.assign(n, {});
    for (const auto& e : edges) {
        sc.adj[e.a].push_back(ScaffoldEdge{e.b, 0.0f, e.w, e.h});
        sc.adj[e.b].push_back(ScaffoldEdge{e.a, 0.0f, e.w, e.h});
    }
    for (auto& a : sc.adj)
        std::sort(a.begin(), a.end(), [](const ScaffoldEdge& x, const ScaffoldEdge& y) { return x.nb < y.nb; });
    return sc;
}

}  // namespace editann
