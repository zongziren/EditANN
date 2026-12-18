#include "ge_entry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sys/stat.h>

#include <hnswlib/hnswlib.h>  // third_party, included as a system header

namespace editann {

namespace {
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

constexpr char kMagic[8] = {'E', 'A', 'N', 'N', 'G', 'E', '0', '1'};

// Distance computations of the calling thread (the wrapper below counts every call
// hnswlib makes through the space's distance function).
thread_local uint64_t tl_ndist = 0;

// dim must be the first member: hnswlib reads dist_func_param_ as size_t* (dimension)
// in getDataByLabel.
struct CountingParam {
    size_t dim = 0;
    hnswlib::DISTFUNC<float> inner = nullptr;
    void* inner_param = nullptr;
};
float counted_dist(const void* a, const void* b, const void* p) {
    ++tl_ndist;
    const CountingParam* w = static_cast<const CountingParam*>(p);
    return w->inner(a, b, w->inner_param);
}

// Wraps an hnswlib space so every distance evaluation is counted.
class CountingSpace : public hnswlib::SpaceInterface<float> {
public:
    CountingSpace(std::unique_ptr<hnswlib::SpaceInterface<float>> inner, size_t dim) : inner_(std::move(inner)) {
        cp_.dim = dim;
        cp_.inner = inner_->get_dist_func();
        cp_.inner_param = inner_->get_dist_func_param();
    }
    size_t get_data_size() override { return inner_->get_data_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return &counted_dist; }
    void* get_dist_func_param() override { return &cp_; }

private:
    std::unique_ptr<hnswlib::SpaceInterface<float>> inner_;
    CountingParam cp_;
};

uint64_t file_size(const std::string& p) {
    struct stat s;
    if (stat(p.c_str(), &s) != 0) return 0;
    return static_cast<uint64_t>(s.st_size);
}
}  // namespace

uint64_t index_fingerprint(const Index& idx) {
    Fnv64 f;
    f.add_pod(idx.dataset_fingerprint);
    f.add(idx.version.data(), idx.version.size());
    f.add_pod(idx.n);
    f.add_pod(idx.dim);
    f.add_pod(static_cast<uint32_t>(idx.metric));
    f.add_pod(idx.params.T);
    f.add_pod(idx.params.ell);
    f.add_pod(idx.params.graph.R);
    f.add_pod(idx.params.graph.alpha);
    if (idx.params.graph.nav_local) {  // absent for the paper's navigation rule (earlier sidecars stay valid)
        f.add_pod(idx.params.graph.nav_k);
        f.add_pod(idx.params.graph.nav_exact_limit);
    }
    if (!idx.is_long.empty()) f.add(idx.is_long.data(), idx.is_long.size());
    const uint64_t ng = idx.groups.values.size();
    f.add_pod(ng);
    for (const auto& v : idx.groups.values) {
        const uint64_t l = v.size();
        f.add_pod(l);
        if (l) f.add(v.data(), l * sizeof(char32_t));
    }
    if (!idx.groups.portal.empty()) f.add(idx.groups.portal.data(), idx.groups.portal.size() * sizeof(ObjectId));
    for (const auto& p : idx.groups.postings) {
        const uint64_t l = p.size();
        f.add_pod(l);
    }
    const uint64_t ne = idx.graph.num_edges(), nl = idx.graph.num_label_incidences();
    f.add_pod(ne);
    f.add_pod(nl);
    return f.h;
}

struct GeEntry::Impl {
    size_t dim = 0;
    Metric metric = Metric::L2;
    std::unique_ptr<CountingSpace> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;
    std::string path;

    void make_space() {
        std::unique_ptr<hnswlib::SpaceInterface<float>> in;
        if (metric == Metric::L2) in.reset(new hnswlib::L2Space(dim));
        else in.reset(new hnswlib::InnerProductSpace(dim));
        space.reset(new CountingSpace(std::move(in), dim));
    }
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

GeEntry::GeEntry() : impl_(new Impl) {}
GeEntry::~GeEntry() = default;
GeEntry::GeEntry(GeEntry&&) noexcept = default;
GeEntry& GeEntry::operator=(GeEntry&&) noexcept = default;

bool GeEntry::ready() const { return impl_ && impl_->hnsw != nullptr; }

void GeEntry::build(const Index& idx, const Dataset& ds, const GeEntryParams& p) {
    const auto t0 = Clock::now();
    params = p;
    Impl& I = *impl_;
    I.dim = ds.dim;
    I.metric = ds.metric;
    I.make_space();
    std::vector<ObjectId> longs;
    for (size_t x = 0; x < idx.is_long.size(); ++x)
        if (idx.is_long[x]) longs.push_back(static_cast<ObjectId>(x));
    n_long = longs.size();
    fingerprint = index_fingerprint(idx);
    I.hnsw.reset(new hnswlib::HierarchicalNSW<float>(I.space.get(), std::max<size_t>(1, n_long), p.M,
                                                     p.ef_construction, p.seed));
    if (!longs.empty()) {
        std::vector<float> buf;
        I.prepare(ds.v(longs[0]), buf);
        I.hnsw->addPoint(buf.data(), static_cast<hnswlib::labeltype>(longs[0]));  // entry point, serially
    }
#pragma omp parallel for schedule(dynamic, 256)
    for (long long i = 1; i < static_cast<long long>(longs.size()); ++i) {
        std::vector<float> buf;
        I.prepare(ds.v(longs[i]), buf);
        I.hnsw->addPoint(buf.data(), static_cast<hnswlib::labeltype>(longs[i]));
    }
    build_seconds = since(t0);
}

void GeEntry::save(const std::string& path) const {
    if (!ready()) throw std::runtime_error("ge_entry: save before build");
    impl_->hnsw->saveIndex(path);
    impl_->path = path;
    const uint64_t payload = file_size(path);
    std::ofstream m(path + ".meta", std::ios::binary | std::ios::trunc);
    if (!m) throw std::runtime_error("ge_entry: cannot write " + path + ".meta");
    m.write(kMagic, 8);
    auto pod = [&](const auto& v) { m.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    pod(fingerprint);
    pod(n_long);
    pod(payload);
    pod(params.M);
    pod(params.ef_construction);
    pod(params.seed);
    pod(build_seconds);
    if (!m) throw std::runtime_error("ge_entry: write error on " + path + ".meta");
}

void GeEntry::load(const std::string& path, const Index& idx, const Dataset& ds) {
    const auto t0 = Clock::now();
    std::ifstream m(path + ".meta", std::ios::binary);
    if (!m) throw std::runtime_error("ge_entry: cannot read " + path + ".meta");
    char magic[8];
    m.read(magic, 8);
    if (!m || std::memcmp(magic, kMagic, 8) != 0) throw std::runtime_error("ge_entry: " + path + ".meta: bad magic");
    auto pod = [&](auto& v) { m.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    uint64_t fp = 0, nl = 0, payload = 0;
    pod(fp);
    pod(nl);
    pod(payload);
    pod(params.M);
    pod(params.ef_construction);
    pod(params.seed);
    pod(build_seconds);
    if (!m) throw std::runtime_error("ge_entry: " + path + ".meta is truncated");
    const uint64_t want_fp = index_fingerprint(idx);
    uint64_t want_nl = 0;
    for (uint8_t b : idx.is_long) want_nl += b ? 1 : 0;
    if (fp != want_fp)
        throw std::runtime_error("ge_entry: " + path + " was built for a different main index (fingerprint mismatch)");
    if (nl != want_nl)
        throw std::runtime_error("ge_entry: " + path + " holds " + std::to_string(nl) + " long objects, index has " +
                                 std::to_string(want_nl));
    if (file_size(path) != payload) throw std::runtime_error("ge_entry: " + path + " has an unexpected size");
    fingerprint = fp;
    n_long = nl;
    Impl& I = *impl_;
    I.dim = ds.dim;
    I.metric = ds.metric;
    I.make_space();
    I.hnsw.reset(new hnswlib::HierarchicalNSW<float>(I.space.get(), path, false, std::max<size_t>(1, n_long)));
    I.path = path;
    if (I.hnsw->getCurrentElementCount() != n_long)
        throw std::runtime_error("ge_entry: " + path + " element count mismatch");
    // every label must be a long object; the stored vectors must be the dataset's (sample)
    std::vector<float> buf;
    const size_t cnt = I.hnsw->getCurrentElementCount();
    for (size_t t = 0; t < std::min<size_t>(cnt, 64); ++t) {
        const size_t internal = (t * 7919) % cnt;
        const hnswlib::labeltype lab = I.hnsw->getExternalLabel(static_cast<hnswlib::tableint>(internal));
        if (lab >= idx.is_long.size() || !idx.is_long[lab])
            throw std::runtime_error("ge_entry: " + path + " contains a non-long object label");
        auto stored = I.hnsw->getDataByLabel<float>(lab);
        I.prepare(ds.v(static_cast<ObjectId>(lab)), buf);
        if (stored != buf) throw std::runtime_error("ge_entry: " + path + " was built for different vectors");
    }
    load_seconds = since(t0);
}

void GeEntry::search(const float* q, uint32_t S, std::vector<ObjectId>* out, uint64_t* ndist) const {
    out->clear();
    if (!ready() || S == 0 || n_long == 0) return;
    const Impl& I = *impl_;
    thread_local std::vector<float> qv;
    I.prepare(q, qv);
    const uint64_t before = tl_ndist;
    // hnswlib's searchKnn uses max(ef_, k); ef_ is shared state, so set it per call
    // through the k argument: ef = max(64, S) results are searched, the first S kept.
    const size_t ef = std::max<size_t>(64, S);
    auto pq = I.hnsw->searchKnn(qv.data(), ef);
    std::vector<std::pair<float, hnswlib::labeltype>> r;
    r.reserve(pq.size());
    while (!pq.empty()) {
        r.push_back(pq.top());
        pq.pop();
    }
    std::reverse(r.begin(), r.end());  // nearest first
    if (r.size() > S) r.resize(S);
    for (const auto& e : r) out->push_back(static_cast<ObjectId>(e.second));
    if (ndist) *ndist += tl_ndist - before;
}

uint64_t GeEntry::bytes() const {
    if (!ready()) return 0;
    const auto& H = *impl_->hnsw;
    const uint64_t n = H.cur_element_count.load();
    uint64_t b = n * (H.size_data_per_element_ - H.data_size_);
    for (uint64_t i = 0; i < n; ++i)
        if (H.element_levels_[i] > 0) b += H.size_links_per_element_ * static_cast<uint64_t>(H.element_levels_[i]);
    return b;
}

uint64_t GeEntry::file_bytes() const { return impl_ && !impl_->path.empty() ? file_size(impl_->path) : 0; }

}  // namespace editann
