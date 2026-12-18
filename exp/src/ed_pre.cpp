#include "ed_pre.h"

#include <algorithm>
#include <chrono>

#include "edit_distance.h"

namespace editann {

namespace {

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

// Pass-Join even partition of a length-l string into m segments: start and length of segment i.
inline void segment(size_t l, size_t m, size_t i, size_t* start, size_t* len) {
    const size_t base = l / m, rem = l % m, nshort = m - rem;
    if (i < nshort) {
        *start = i * base;
        *len = base;
    } else {
        *start = nshort * base + (i - nshort) * (base + 1);
        *len = base + 1;
    }
}

struct Scratch {
    std::vector<uint32_t> seen;
    std::vector<uint32_t> last_seg;  // ed_pre_T: 1 + last segment counted for x (valid when seen[x] == epoch)
    std::vector<uint32_t> count;     // ed_pre_T: distinct segments matched by x
    uint32_t epoch = 0;
    void prepare(size_t n) {
        if (seen.size() < n) {
            seen.assign(n, 0);
            last_seg.assign(n, 0);
            count.assign(n, 0);
            epoch = 0;
        }
        if (++epoch == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            epoch = 1;
        }
    }
};
thread_local Scratch tls;

}  // namespace

EdPreIndex build_ed_pre(const Dataset& ds, uint32_t tau) {
    const auto t0 = Clock::now();
    EdPreIndex idx;
    idx.tau = tau;
    const size_t m = static_cast<size_t>(tau) + 1;
    idx.small_by_len.assign(m, {});
    size_t maxlen = 0;
    for (size_t x = 0; x < ds.size(); ++x) maxlen = std::max(maxlen, ds.str[x].size());
    idx.seg.assign(maxlen + 1, {});
    for (size_t xi = 0; xi < ds.size(); ++xi) {  // ascending ids -> ascending posting lists
        const ObjectId x = static_cast<ObjectId>(xi);
        const U32& s = ds.str[x];
        const size_t l = s.size();
        if (l < m) {
            idx.small_by_len[l].push_back(x);
            continue;
        }
        auto& per = idx.seg[l];
        if (per.empty()) per.resize(m);
        for (size_t i = 0; i < m; ++i) {
            size_t p, len;
            segment(l, m, i, &p, &len);
            per[i][s.substr(p, len)].push_back(x);
        }
    }
    for (const auto& b : idx.small_by_len) idx.bytes += 4 * b.size();
    for (const auto& per : idx.seg)
        for (const auto& mp : per)
            for (const auto& kv : mp) {
                ++idx.keys;
                idx.postings += kv.second.size();
                idx.bytes += 4 * kv.first.size() + 8 + 4 * kv.second.size();
            }
    idx.build_seconds = since(t0);
    return idx;
}

std::vector<Hit> ed_pre_search(const EdPreIndex& idx, const Dataset& ds, const Query& q, QueryStats* stp,
                               bool detailed_timing) {
    if (q.tau != idx.tau)
        throw std::runtime_error("ed_pre: index built for tau=" + std::to_string(idx.tau) + ", query has tau=" +
                                 std::to_string(q.tau));
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    const uint32_t tau = q.tau;
    const size_t m = static_cast<size_t>(tau) + 1;
    const U32& s = q.s;
    const size_t ls = s.size();
    const size_t lo = ls > tau ? ls - tau : 0, hi = ls + tau;

    // (1) candidate generation
    auto t0 = Clock::now();
    Scratch& sc = tls;
    sc.prepare(ds.size());
    std::vector<ObjectId> cand, small;
    for (size_t l = lo; l <= hi; ++l) {
        if (l < m) {
            for (ObjectId x : idx.small_by_len[l]) small.push_back(x);
            continue;
        }
        if (l >= idx.seg.size() || idx.seg[l].empty()) continue;
        const long long D = static_cast<long long>(ls) - static_cast<long long>(l);
        for (size_t i = 0; i < m; ++i) {
            size_t p, len;
            segment(l, m, i, &p, &len);
            const long long P = static_cast<long long>(p), I = static_cast<long long>(i);
            const long long right = static_cast<long long>(tau) - I;
            long long a = std::max(P - I, P + D - right);
            long long b = std::min(P + I, P + D + right);
            a = std::max<long long>(a, 0);
            b = std::min<long long>(b, static_cast<long long>(ls) - static_cast<long long>(len));
            if (a > b) continue;
            const auto& mp = idx.seg[l][i];
            for (long long st0 = a; st0 <= b; ++st0) {
                ++st.active_keys;
                auto it = mp.find(s.substr(static_cast<size_t>(st0), len));
                if (it == mp.end()) continue;
                for (ObjectId x : it->second) {
                    if (sc.seen[x] == sc.epoch) continue;
                    sc.seen[x] = sc.epoch;
                    cand.push_back(x);
                }
            }
        }
    }
    st.scan_candidates = cand.size();
    st.short_candidates = small.size();
    st.t_activation = since(t0);

    // (2) exact verification, (3) scoring of every feasible object
    t0 = Clock::now();
    std::vector<ObjectId> feas;
    Clock::time_point tp;
    if (detailed_timing) tp = Clock::now();
    for (ObjectId x : cand) {
        if (static_cast<int64_t>(x) == q.exclude_id) continue;
        ++st.ed_calls;
        if (edit_distance_within(ds.str[x], s, tau) <= tau) feas.push_back(x);
    }
    for (ObjectId x : small) {
        if (static_cast<int64_t>(x) == q.exclude_id) continue;
        ++st.short_ed_calls;
        if (edit_distance_within(ds.str[x], s, tau) <= tau) feas.push_back(x);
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

std::vector<Hit> ed_pre_T_search(const EdPreIndex& idx, const Dataset& ds, const Query& q, QueryStats* stp,
                                 bool detailed_timing) {
    if (q.tau > idx.tau)
        throw std::runtime_error("ed_pre_T: index built for T=" + std::to_string(idx.tau) + ", query has tau=" +
                                 std::to_string(q.tau));
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    const uint32_t tau = q.tau;
    const size_t m = static_cast<size_t>(idx.tau) + 1;
    const uint32_t need = static_cast<uint32_t>(m - tau);  // >= 1
    const U32& s = q.s;
    const size_t ls = s.size();
    const size_t lo = ls > tau ? ls - tau : 0, hi = ls + tau;

    // (1) candidate generation with position-aware selection and the count filter
    auto t0 = Clock::now();
    Scratch& sc = tls;
    sc.prepare(ds.size());
    std::vector<ObjectId> touched, small;
    for (size_t l = lo; l <= hi; ++l) {
        if (l < m) {
            if (l < idx.small_by_len.size())
                for (ObjectId x : idx.small_by_len[l]) small.push_back(x);
            continue;
        }
        if (l >= idx.seg.size() || idx.seg[l].empty()) continue;
        const long long D = static_cast<long long>(ls) - static_cast<long long>(l);
        const long long t = static_cast<long long>(tau);
        // |d| + |D - d| <= t  <=>  d in [(D - t) / 2, (D + t) / 2] (and |D| <= t, guaranteed by the length range)
        const long long dlo = (D - t) >= 0 ? (D - t + 1) / 2 : -((t - D) / 2);
        const long long dhi = (D + t) >= 0 ? (D + t) / 2 : -((-(D + t) + 1) / 2);
        for (size_t i = 0; i < m; ++i) {
            size_t p, len;
            segment(l, m, i, &p, &len);
            const long long P = static_cast<long long>(p);
            const long long a = std::max<long long>(P + dlo, 0);
            const long long b = std::min<long long>(P + dhi, static_cast<long long>(ls) - static_cast<long long>(len));
            if (a > b) continue;
            const auto& mp = idx.seg[l][i];
            for (long long st0 = a; st0 <= b; ++st0) {
                ++st.active_keys;
                auto it = mp.find(s.substr(static_cast<size_t>(st0), len));
                if (it == mp.end()) continue;
                for (ObjectId x : it->second) {
                    if (sc.seen[x] != sc.epoch) {
                        sc.seen[x] = sc.epoch;
                        sc.last_seg[x] = static_cast<uint32_t>(i) + 1;
                        sc.count[x] = 1;
                        touched.push_back(x);
                    } else if (sc.last_seg[x] != static_cast<uint32_t>(i) + 1) {
                        sc.last_seg[x] = static_cast<uint32_t>(i) + 1;
                        ++sc.count[x];
                    }
                }
            }
        }
    }
    st.scan_candidates = touched.size();
    st.short_candidates = small.size();
    st.t_activation = since(t0);

    // (2) exact verification of the survivors, (3) scoring of every feasible object
    t0 = Clock::now();
    std::vector<ObjectId> feas;
    Clock::time_point tp;
    if (detailed_timing) tp = Clock::now();
    for (ObjectId x : touched) {
        if (sc.count[x] < need || static_cast<int64_t>(x) == q.exclude_id) continue;
        ++st.ed_calls;
        if (edit_distance_within(ds.str[x], s, tau) <= tau) feas.push_back(x);
    }
    for (ObjectId x : small) {
        if (static_cast<int64_t>(x) == q.exclude_id) continue;
        ++st.short_ed_calls;
        if (edit_distance_within(ds.str[x], s, tau) <= tau) feas.push_back(x);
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

}  // namespace editann
