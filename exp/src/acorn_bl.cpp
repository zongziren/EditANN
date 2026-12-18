#include "acorn_bl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "edit_distance.h"

#ifdef EDITANN_WITH_ACORN
#include <faiss/IndexACORN.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/index_io.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace editann {

namespace {
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
#ifdef EDITANN_WITH_ACORN
// Result-heap selector mirroring the predicate bitmap. ACORN's
// hybrid_search_from_candidates inserts the initial candidates (the entry point found by
// the upper-level greedy pass) into the result heap checking only params->sel, not
// filter_map; without this selector an entry point that fails the predicate can be
// returned. sel is only consulted for result insertion, never for navigation.
struct BitmapSelector : faiss::IDSelector {
    const char* bits;
    explicit BitmapSelector(const char* b) : bits(b) {}
    bool is_member(faiss::idx_t id) const override { return bits[id] != 0; }
};
#endif
}  // namespace

struct AcornBl::Impl {
    size_t dim = 0, n = 0;
    Metric metric = Metric::L2;
    std::vector<int> metadata;  // must outlive the index (ACORN keeps a pointer)
    std::vector<std::vector<ObjectId>> by_len;
#ifdef EDITANN_WITH_ACORN
    std::unique_ptr<faiss::IndexACORN> index;
#endif
    void index_strings(const Dataset& ds) {
        by_len.clear();
        for (size_t x = 0; x < ds.size(); ++x) {
            if (ds.str[x].size() >= by_len.size()) by_len.resize(ds.str[x].size() + 1);
            by_len[ds.str[x].size()].push_back(static_cast<ObjectId>(x));
        }
    }
    void prepare(const float* v, float* out) const {
        std::copy(v, v + dim, out);
        if (metric == Metric::Cosine) {
            double s = 0;
            for (size_t i = 0; i < dim; ++i) s += static_cast<double>(out[i]) * out[i];
            if (s > 0) {
                const float inv = static_cast<float>(1.0 / std::sqrt(s));
                for (size_t i = 0; i < dim; ++i) out[i] *= inv;
            }
        }
    }
};

AcornBl::AcornBl() : impl_(new Impl) {}
AcornBl::~AcornBl() = default;
AcornBl::AcornBl(AcornBl&&) noexcept = default;
AcornBl& AcornBl::operator=(AcornBl&&) noexcept = default;

#ifdef EDITANN_WITH_ACORN
bool AcornBl::available() { return true; }
bool AcornBl::ready() const { return impl_ && impl_->index != nullptr; }

void AcornBl::build(const Dataset& ds, const AcornParams& p) {
    const auto t0 = Clock::now();
    params = p;
    Impl& I = *impl_;
    I.dim = ds.dim;
    I.n = ds.size();
    I.metric = ds.metric;
    I.metadata.assign(I.n, 0);
    I.index_strings(ds);
    I.index.reset(new faiss::IndexACORNFlat(static_cast<int>(I.dim), p.M, p.gamma, I.metadata, p.M_beta,
                                            I.metric == Metric::L2 ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT));
    std::vector<float> buf(I.n * I.dim);
    for (size_t x = 0; x < I.n; ++x) I.prepare(ds.v(static_cast<ObjectId>(x)), buf.data() + x * I.dim);
    if (I.n) I.index->add(static_cast<faiss::idx_t>(I.n), buf.data());
    build_seconds = since(t0);
}

void AcornBl::save(const std::string& path) const {
    if (!ready()) throw std::runtime_error("acorn: save before build");
    faiss::write_index(impl_->index.get(), path.c_str());
}

void AcornBl::load(const std::string& path, const Dataset& ds) {
    const auto t0 = Clock::now();
    Impl& I = *impl_;
    std::unique_ptr<faiss::Index> raw(faiss::read_index(path.c_str()));
    auto* ac = dynamic_cast<faiss::IndexACORN*>(raw.get());
    if (!ac) throw std::runtime_error(path + ": not an ACORN index");
    if (static_cast<size_t>(ac->ntotal) != ds.size() || static_cast<size_t>(ac->d) != ds.dim)
        throw std::runtime_error(path + ": ACORN index does not match the dataset (n or dim)");
    raw.release();
    I.index.reset(ac);
    I.dim = ds.dim;
    I.n = ds.size();
    I.metric = ds.metric;
    if ((I.metric == Metric::L2) != (ac->metric_type == faiss::METRIC_L2))
        throw std::runtime_error(path + ": ACORN index metric does not match --metric");
    I.metadata.assign(I.n, 0);
    ac->acorn.metadata = I.metadata.data();
    I.index_strings(ds);
    params.M = ac->acorn.M;
    params.gamma = ac->acorn.gamma;
    params.M_beta = ac->acorn.M_beta;
    build_seconds = since(t0);
}

std::vector<Hit> AcornBl::search(const Dataset& ds, const Query& q, uint64_t ef, QueryStats* stp) const {
    if (!ready()) throw std::runtime_error("acorn: search before build");
    const Impl& I = *impl_;
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    std::vector<Hit> hits;
    if (I.n == 0) {
        st.t_total = since(t_start);
        return hits;
    }
    // (1) predicate bitmap over all objects (length bound + threshold DP, source excluded)
    auto t0 = Clock::now();
    std::vector<char> bitmap(I.n, 0);
    const size_t ls = q.s.size(), lo = ls > q.tau ? ls - q.tau : 0, hi = ls + q.tau;
    for (size_t l = lo; l <= hi && l < I.by_len.size(); ++l)
        for (ObjectId x : I.by_len[l]) {
            if (static_cast<int64_t>(x) == q.exclude_id) continue;
            ++st.ed_calls;
            if (edit_distance_within(ds.str[x], q.s, q.tau) <= q.tau) {
                bitmap[x] = 1;
                ++st.long_feasible;
            }
        }
    st.t_predicate = since(t0);
    // (2) ACORN filtered search
    t0 = Clock::now();
    std::vector<float> qv(I.dim), dist(q.k);
    std::vector<faiss::idx_t> lab(q.k, -1);
    I.prepare(q.v.data(), qv.data());
    faiss::SearchParametersACORN sp;
    BitmapSelector sel(bitmap.data());
    sp.sel = &sel;
    sp.efSearch = static_cast<int>(std::min<uint64_t>(ef, static_cast<uint64_t>(1) << 30));
    // As in the official demo (demos/test_acorn.cpp: index.acorn.efSearch = efs): ACORN's
    // hybrid_search sizes its candidate heap from the member efSearch, the params value only
    // bounds the expansion loop, so both are set to the same value.
    I.index->acorn.efSearch = sp.efSearch;
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    if (q.k > 0) I.index->search(1, qv.data(), static_cast<faiss::idx_t>(q.k), dist.data(), lab.data(), bitmap.data(), &sp);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    st.t_adjacency = since(t0);
    {
        std::vector<ObjectId> ids;
        for (faiss::idx_t id : lab)
            if (id >= 0) ids.push_back(static_cast<ObjectId>(id));
        std::vector<float> sc(ids.size());
        QueryScorer(ds, q.v.data()).batch(ids.data(), ids.size(), sc.data());
        for (size_t i = 0; i < ids.size(); ++i) hits.push_back(Hit{sc[i], ids[i]});
    }
    std::sort(hits.begin(), hits.end(), hit_less);
    hits.erase(std::unique(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.id == b.id; }), hits.end());
    st.returned = hits.size();
    st.t_search = st.t_predicate + st.t_adjacency;
    st.t_total = since(t_start);
    return hits;
}
#else
bool AcornBl::available() { return false; }
bool AcornBl::ready() const { return false; }
void AcornBl::build(const Dataset&, const AcornParams&) {
    throw std::runtime_error("acorn: not compiled in (configure with -DEDITANN_ACORN_DIR=...)");
}
void AcornBl::save(const std::string&) const {
    throw std::runtime_error("acorn: not compiled in (configure with -DEDITANN_ACORN_DIR=...)");
}
void AcornBl::load(const std::string&, const Dataset&) {
    throw std::runtime_error("acorn: not compiled in (configure with -DEDITANN_ACORN_DIR=...)");
}
std::vector<Hit> AcornBl::search(const Dataset&, const Query&, uint64_t, QueryStats*) const {
    throw std::runtime_error("acorn: not compiled in (configure with -DEDITANN_ACORN_DIR=...)");
}
#endif

}  // namespace editann
