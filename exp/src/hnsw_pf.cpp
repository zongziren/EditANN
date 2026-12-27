#include "hnsw_pf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_set>

#include <hnswlib/hnswlib.h>  // third_party, included as a system header
#include "edit_distance.h"

namespace editann {

namespace {
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
}  // namespace

struct HnswPf::Impl {
    size_t dim = 0, n = 0;
    Metric metric = Metric::L2;
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;

    void make_space() {
        if (metric == Metric::L2) space.reset(new hnswlib::L2Space(dim));
        else space.reset(new hnswlib::InnerProductSpace(dim));
    }
    // vector as stored / queried in the HNSW space
    void prepare(const float* v, std::vector<float>& out) const {
        out.assign(v, v + dim);
        if (metric == Metric::Cosine) {
            double s = 0;
            for (float x : out) s += static_cast<double>(x) * x;
            if (s > 0) {
                const float inv = static_cast<float>(1.0 / std::sqrt(s));
                for (float& x : out) x *= inv;
            }
        }
    }
};

HnswPf::HnswPf() : impl_(new Impl) {}
HnswPf::~HnswPf() = default;
HnswPf::HnswPf(HnswPf&&) noexcept = default;
HnswPf& HnswPf::operator=(HnswPf&&) noexcept = default;

bool HnswPf::ready() const { return impl_ && impl_->hnsw != nullptr; }

void HnswPf::build(const Dataset& ds, const HnswPfParams& p) {
    const auto t0 = Clock::now();
    params = p;
    Impl& I = *impl_;
    I.dim = ds.dim;
    I.n = ds.size();
    I.metric = ds.metric;
    I.make_space();
    I.hnsw.reset(new hnswlib::HierarchicalNSW<float>(I.space.get(), std::max<size_t>(1, I.n), p.M, p.ef_construction,
                                                     p.seed));
    if (I.n > 0) {
        std::vector<float> buf;
        I.prepare(ds.v(0), buf);
        I.hnsw->addPoint(buf.data(), 0);  // the first point serially (entry point)
    }
#pragma omp parallel for schedule(dynamic, 256)
    for (long long i = 1; i < static_cast<long long>(I.n); ++i) {
        std::vector<float> buf;
        I.prepare(ds.v(static_cast<ObjectId>(i)), buf);
        I.hnsw->addPoint(buf.data(), static_cast<hnswlib::labeltype>(i));
    }
    build_seconds = since(t0);
}

void HnswPf::save(const std::string& path) const {
    if (!ready()) throw std::runtime_error("hnsw_pf: save before build");
    impl_->hnsw->saveIndex(path);
}

void HnswPf::load(const std::string& path, const Dataset& ds) {
    const auto t0 = Clock::now();
    Impl& I = *impl_;
    I.dim = ds.dim;
    I.n = ds.size();
    I.metric = ds.metric;
    I.make_space();
    I.hnsw.reset(new hnswlib::HierarchicalNSW<float>(I.space.get(), path, false, std::max<size_t>(1, I.n)));
    if (I.hnsw->getCurrentElementCount() != I.n)
        throw std::runtime_error("hnsw_pf: " + path + " holds " + std::to_string(I.hnsw->getCurrentElementCount()) +
                                 " elements, dataset has " + std::to_string(I.n));
    // the stored vectors must be the dataset's (check a sample of labels)
    std::vector<float> buf;
    for (size_t t = 0; t < std::min<size_t>(I.n, 64); ++t) {
        const size_t x = (t * 7919) % I.n;
        auto stored = I.hnsw->getDataByLabel<float>(static_cast<hnswlib::labeltype>(x));
        I.prepare(ds.v(static_cast<ObjectId>(x)), buf);
        if (stored != buf) throw std::runtime_error("hnsw_pf: " + path + " was built for different vectors");
    }
    params.M = static_cast<uint32_t>(I.hnsw->M_);
    params.ef_construction = static_cast<uint32_t>(I.hnsw->ef_construction_);
    build_seconds = since(t0);
}

uint64_t HnswPf::bytes() const {
    if (!ready()) return 0;
    const auto& H = *impl_->hnsw;
    const uint64_t n = H.cur_element_count.load();
    uint64_t b = n * (H.size_data_per_element_ - H.data_size_);  // level-0 links + label
    for (uint64_t i = 0; i < n; ++i)
        if (H.element_levels_[i] > 0) b += H.size_links_per_element_ * static_cast<uint64_t>(H.element_levels_[i]);
    return b;
}

std::vector<Hit> HnswPf::search(const Dataset& ds, const Query& q, uint64_t budget, QueryStats* stp,
                                bool timing, const HnswPfQuery& opt) const {
    if (!ready()) throw std::runtime_error("hnsw_pf: index not built");
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    const Impl& I = *impl_;
    std::vector<Hit> feas;
    if (I.n == 0 || q.k == 0 || budget == 0) {
        st.t_total = since(t_start);
        return feas;
    }
    std::vector<float> qv;
    I.prepare(q.v.data(), qv);
    std::unordered_set<ObjectId> verified;
    const QueryScorer qsc(ds, q.v.data());
    const uint64_t cap = std::min<uint64_t>(budget, I.n);
    thread_local VerifyMemo memo;
    memo.begin(opt.strings);
    uint64_t K = opt.one_round ? cap : std::min<uint64_t>(q.k, cap);
    const auto t0 = Clock::now();
    while (true) {
        ++st.pf_rounds;
        Clock::time_point ta;
        if (timing) ta = Clock::now();
        I.hnsw->setEf(std::max<uint64_t>(K * std::max<uint32_t>(1, opt.ef_mult), opt.ef_min));
        auto pq = I.hnsw->searchKnn(qv.data(), K);
        std::vector<ObjectId> cand;
        cand.reserve(pq.size());
        while (!pq.empty()) {
            cand.push_back(static_cast<ObjectId>(pq.top().second));
            pq.pop();
        }
        if (timing) {
            const auto t1 = Clock::now();
            st.t_adjacency += std::chrono::duration<double>(t1 - ta).count();
            ta = t1;
        }
        std::vector<ObjectId> newly;
        for (ObjectId x : cand) {
            if (!verified.insert(x).second) continue;
            ++st.scan_candidates;
            if (static_cast<int64_t>(x) == q.exclude_id) continue;
            if (memo.within(ds, x, q.s, q.tau, st.ed_calls) <= q.tau) newly.push_back(x);
        }
        if (timing) {
            const auto t1 = Clock::now();
            st.t_predicate += std::chrono::duration<double>(t1 - ta).count();
            ta = t1;
        }
        st.long_feasible += newly.size();
        {
            std::vector<float> sc(newly.size());
            qsc.batch(newly.data(), newly.size(), sc.data());
            for (size_t i = 0; i < newly.size(); ++i) feas.push_back(Hit{sc[i], newly[i]});
        }
        if (timing) st.t_score_queue += since(ta);
        if (feas.size() >= q.k) break;
        if (K >= cap) {
            st.budget_exhausted = true;
            break;
        }
        K = std::min<uint64_t>(2 * K, cap);
    }
    Clock::time_point ts;
    if (timing) ts = Clock::now();
    const size_t kk = std::min<size_t>(q.k, feas.size());
    std::partial_sort(feas.begin(), feas.begin() + kk, feas.end(), hit_less);
    feas.resize(kk);
    if (timing) st.t_score_queue += since(ts);
    st.t_search = since(t0);
    st.returned = feas.size();
    st.t_total = since(t_start);
    return feas;
}

}  // namespace editann
