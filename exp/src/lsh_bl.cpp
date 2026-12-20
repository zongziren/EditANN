#include "lsh_bl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

#include "edit_distance.h"

namespace editann {

namespace {

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

inline uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

constexpr char32_t kPad = 0x110000;  // outside Unicode: the CGK pad symbol

struct Scratch {
    std::vector<uint32_t> seen;
    uint32_t epoch = 0;
    void prepare(size_t n) {
        if (seen.size() < n) {
            seen.assign(n, 0);
            epoch = 0;
        }
        if (++epoch == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            epoch = 1;
        }
    }
};
thread_local Scratch tls;

double avg_len(const Dataset& ds) {
    double s = 0;
    for (const auto& x : ds.str) s += static_cast<double>(x.size());
    return ds.size() ? s / static_cast<double>(ds.size()) : 1.0;
}

// keys[t][x] -> per-table sorted (key, id) arrays
LshTables make_tables(std::vector<std::vector<uint64_t>>& keys) {
    LshTables T;
    const size_t nt = keys.size();
    T.keys.resize(nt);
    T.ids.resize(nt);
#pragma omp parallel for schedule(dynamic, 1)
    for (long long t = 0; t < static_cast<long long>(nt); ++t) {
        auto& k = keys[t];
        std::vector<ObjectId> ord(k.size());
        std::iota(ord.begin(), ord.end(), 0u);
        std::sort(ord.begin(), ord.end(), [&](ObjectId a, ObjectId b) { return k[a] != k[b] ? k[a] < k[b] : a < b; });
        T.keys[t].resize(ord.size());
        T.ids[t] = ord;
        for (size_t i = 0; i < ord.size(); ++i) T.keys[t][i] = k[ord[i]];
        std::vector<uint64_t>().swap(k);
    }
    return T;
}

// shared verification / scoring / ranking of a candidate list
std::vector<Hit> finish(const Dataset& ds, const Query& q, const std::vector<ObjectId>& cand, QueryStats& st,
                        bool detailed_timing, Clock::time_point t_start) {
    const auto t0 = Clock::now();
    Clock::time_point tp = t0;
    const size_t ls = q.s.size();
    std::vector<ObjectId> feas;
    for (ObjectId x : cand) {
        if (static_cast<int64_t>(x) == q.exclude_id) continue;
        const size_t lx = ds.str[x].size();
        if ((lx > ls ? lx - ls : ls - lx) > q.tau) continue;
        ++st.ed_calls;
        if (edit_distance_within(ds.str[x], q.s, q.tau) <= q.tau) feas.push_back(x);
    }
    if (detailed_timing) {
        const auto t1 = Clock::now();
        st.t_predicate = std::chrono::duration<double>(t1 - tp).count();
        tp = t1;
    }
    st.long_feasible = feas.size();
    std::vector<Hit> hits;
    hits.reserve(feas.size());
    {
        const QueryScorer qsc(ds, q.v.data());
        std::vector<float> sc(feas.size());
        qsc.batch(feas.data(), feas.size(), sc.data());
        for (size_t i = 0; i < feas.size(); ++i) hits.push_back(Hit{sc[i], feas[i]});
    }
    const size_t kk = std::min<size_t>(q.k, hits.size());
    std::partial_sort(hits.begin(), hits.begin() + kk, hits.end(), hit_less);
    hits.resize(kk);
    if (detailed_timing) st.t_score_queue = since(tp);
    st.t_search = since(t0);
    st.returned = hits.size();
    st.t_total = since(t_start);
    return hits;
}

void probe(const LshTables& T, size_t t, uint64_t key, Scratch& sc, std::vector<ObjectId>& cand, QueryStats& st) {
    ++st.active_keys;
    const auto& k = T.keys[t];
    auto lo = std::lower_bound(k.begin(), k.end(), key);
    for (auto it = lo; it != k.end() && *it == key; ++it) {
        const ObjectId x = T.ids[t][static_cast<size_t>(it - k.begin())];
        if (sc.seen[x] != sc.epoch) {
            sc.seen[x] = sc.epoch;
            cand.push_back(x);
        }
    }
}

// CGK: bit pi_j(c) of embedding `seed`
inline uint32_t cgk_bit(uint64_t seed, uint32_t j, char32_t c) {
    return static_cast<uint32_t>(mix64(seed ^ (static_cast<uint64_t>(j) << 32) ^ static_cast<uint64_t>(c)) & 1u);
}

inline uint64_t cgk_key(const U32& e, const std::vector<uint32_t>& pos, uint64_t salt) {
    uint64_t h = mix64(salt);
    for (uint32_t p : pos) h = mix64(h ^ static_cast<uint64_t>(e[p]));
    return h;
}

inline uint64_t gram_hash(const U32& s, size_t i, size_t q) {
    uint64_t h = 0x51ed270b27a4c3d1ull;
    for (size_t j = 0; j < q; ++j) h = mix64(h ^ static_cast<uint64_t>(s[i + j]));
    return h;
}

void gram_set(const U32& s, uint32_t q, std::vector<uint64_t>& g) {
    g.clear();
    if (s.size() < q) {
        g.push_back(gram_hash(s, 0, s.size()));
        return;
    }
    for (size_t i = 0; i + q <= s.size(); ++i) g.push_back(gram_hash(s, i, q));
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());
}

inline uint64_t band_key(const std::vector<uint64_t>& g, const std::vector<uint64_t>& row_seed, size_t band,
                         uint32_t r) {
    uint64_t h = mix64(0x6a09e667f3bcc909ull ^ band);
    for (uint32_t j = 0; j < r; ++j) {
        const uint64_t sd = row_seed[band * r + j];
        uint64_t mn = ~0ull;
        for (uint64_t x : g) mn = std::min(mn, mix64(x ^ sd));
        h = mix64(h ^ mn);
    }
    return h;
}

}  // namespace

uint64_t LshTables::bytes() const {
    uint64_t b = 0;
    for (size_t t = 0; t < keys.size(); ++t) b += keys[t].size() * sizeof(uint64_t) + ids[t].size() * sizeof(ObjectId);
    return b;
}

uint64_t CgkLshIndex::bytes() const {
    uint64_t b = t.bytes() + emb_seed.size() * 8;
    for (const auto& p : pos) b += p.size() * 4;
    return b;
}

uint64_t MinHashLshIndex::bytes() const { return t.bytes() + row_seed.size() * 8; }

U32 cgk_embed(const U32& s, uint64_t seed, uint32_t L) {
    U32 e(L, kPad);
    size_t i = 0;
    for (uint32_t j = 0; j < L; ++j) {
        if (i < s.size()) {
            e[j] = s[i];
            i += cgk_bit(seed, j, s[i]);
        } else {
            break;  // the rest stays pad
        }
    }
    return e;
}

CgkLshIndex build_cgk_lsh(const Dataset& ds, uint32_t tau, const CgkLshParams& p) {
    const auto t0 = Clock::now();
    CgkLshIndex idx;
    idx.params = p;
    idx.tau = tau;
    const double N = std::max(1.0, avg_len(ds));
    if (idx.params.L == 0) idx.params.L = static_cast<uint32_t>(std::max(1.0, std::round(N)));
    if (idx.params.m == 0) {
        const double x = std::max(1e-9, 100.0 * std::max<uint32_t>(tau, 1) / N);
        const double m = std::round(std::log2(N) - std::floor(std::log2(x)));
        idx.params.m = static_cast<uint32_t>(std::min(32.0, std::max(4.0, m)));
    }
    const uint32_t r = idx.params.r, zm = idx.params.z_max, m = idx.params.m, L = idx.params.L;
    if (r == 0 || zm == 0) throw std::runtime_error("cgk_lsh: r and z_max must be >= 1");
    std::mt19937_64 rng(p.seed);
    idx.emb_seed.resize(r);
    for (auto& s : idx.emb_seed) s = rng();
    idx.pos.resize(static_cast<size_t>(r) * zm);
    std::uniform_int_distribution<uint32_t> U(0, L - 1);
    for (auto& ps : idx.pos) {
        ps.resize(m);
        for (auto& x : ps) x = U(rng);
    }
    const size_t n = ds.size(), nt = idx.pos.size();
    std::vector<std::vector<uint64_t>> keys(nt, std::vector<uint64_t>(n));
#pragma omp parallel for schedule(dynamic, 1024)
    for (long long xi = 0; xi < static_cast<long long>(n); ++xi) {
        for (uint32_t e = 0; e < r; ++e) {
            const U32 em = cgk_embed(ds.str[xi], idx.emb_seed[e], L);
            for (uint32_t h = 0; h < zm; ++h) {
                const size_t t = static_cast<size_t>(e) * zm + h;
                keys[t][xi] = cgk_key(em, idx.pos[t], t);
            }
        }
    }
    idx.t = make_tables(keys);
    idx.build_seconds = since(t0);
    return idx;
}

std::vector<Hit> cgk_lsh_search(const CgkLshIndex& idx, const Dataset& ds, const Query& q, uint32_t z,
                                QueryStats* stp, bool detailed_timing) {
    if (q.tau != idx.tau)
        throw std::runtime_error("cgk_lsh: index built for tau=" + std::to_string(idx.tau) + ", query has tau=" +
                                 std::to_string(q.tau));
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    const uint32_t zm = idx.params.z_max, zz = std::min(z, zm);
    Scratch& sc = tls;
    sc.prepare(ds.size());
    std::vector<ObjectId> cand;
    for (uint32_t e = 0; e < idx.params.r; ++e) {
        const U32 em = cgk_embed(q.s, idx.emb_seed[e], idx.params.L);
        for (uint32_t h = 0; h < zz; ++h) {
            const size_t t = static_cast<size_t>(e) * zm + h;
            probe(idx.t, t, cgk_key(em, idx.pos[t], t), sc, cand, st);
        }
    }
    st.scan_candidates = cand.size();
    st.t_activation = since(t_start);
    return finish(ds, q, cand, st, detailed_timing, t_start);
}

MinHashLshIndex build_minhash_lsh(const Dataset& ds, uint32_t tau, const MinHashLshParams& p) {
    const auto t0 = Clock::now();
    MinHashLshIndex idx;
    idx.params = p;
    idx.tau = tau;
    const double N = std::max(1.0, avg_len(ds));
    if (idx.params.q == 0) {
        std::unordered_set<char32_t> alpha;
        for (const auto& s : ds.str)
            for (char32_t c : s) alpha.insert(c);
        const double A = std::max<double>(2.0, static_cast<double>(alpha.size()));
        idx.params.q = static_cast<uint32_t>(std::max(2.0, std::ceil(std::log(N) / std::log(A)) + 1.0));
    }
    if (idx.params.r == 0) {
        const double qd = idx.params.q, G = std::max(1.0, N - qd + 1.0);
        const double J = (G - qd * tau) / (G + qd * tau);
        uint32_t r = 1;
        if (J > 0 && J < 1) r = static_cast<uint32_t>(std::floor(std::log(0.1) / std::log(J)));
        else if (J >= 1) r = 16;
        idx.params.r = std::min<uint32_t>(16, std::max<uint32_t>(1, r));
    }
    const uint32_t r = idx.params.r, B = idx.params.b_max;
    if (B == 0) throw std::runtime_error("minhash_lsh: b_max must be >= 1");
    std::mt19937_64 rng(p.seed);
    idx.row_seed.resize(static_cast<size_t>(B) * r);
    for (auto& s : idx.row_seed) s = rng();
    const size_t n = ds.size();
    std::vector<std::vector<uint64_t>> keys(B, std::vector<uint64_t>(n));
#pragma omp parallel
    {
        std::vector<uint64_t> g;
#pragma omp for schedule(dynamic, 1024)
        for (long long xi = 0; xi < static_cast<long long>(n); ++xi) {
            gram_set(ds.str[xi], idx.params.q, g);
            for (uint32_t b = 0; b < B; ++b) keys[b][xi] = band_key(g, idx.row_seed, b, r);
        }
    }
    idx.t = make_tables(keys);
    idx.build_seconds = since(t0);
    return idx;
}

std::vector<Hit> minhash_lsh_search(const MinHashLshIndex& idx, const Dataset& ds, const Query& q, uint32_t b,
                                    QueryStats* stp, bool detailed_timing) {
    if (q.tau != idx.tau)
        throw std::runtime_error("minhash_lsh: index built for tau=" + std::to_string(idx.tau) + ", query has tau=" +
                                 std::to_string(q.tau));
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    const uint32_t bb = std::min(b, idx.params.b_max);
    Scratch& sc = tls;
    sc.prepare(ds.size());
    std::vector<uint64_t> g;
    gram_set(q.s, idx.params.q, g);
    std::vector<ObjectId> cand;
    for (uint32_t band = 0; band < bb; ++band) probe(idx.t, band, band_key(g, idx.row_seed, band, idx.params.r), sc, cand, st);
    st.scan_candidates = cand.size();
    st.t_activation = since(t_start);
    return finish(ds, q, cand, st, detailed_timing, t_start);
}

}  // namespace editann
