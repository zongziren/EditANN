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

}  // namespace

EdPreIndex build_ed_pre(const Dataset& ds, uint32_t tau, const StringIds* ids) {
    const auto t0 = Clock::now();
    EdPreIndex idx;
    idx.tau = tau;
    const size_t m = static_cast<size_t>(tau) + 1;
    idx.small_by_len.assign(m, {});
    size_t maxlen = 0;
    for (size_t x = 0; x < ds.size(); ++x) maxlen = std::max(maxlen, ds.str[x].size());
    idx.seg.assign(maxlen + 1, {});
    if (ids) {
        idx.string_of = ids->id;
        idx.member_off.assign(static_cast<size_t>(ids->count) + 1, 0);
        for (uint32_t i : ids->id) ++idx.member_off[i + 1];
        for (size_t i = 0; i < ids->count; ++i) idx.member_off[i + 1] += idx.member_off[i];
        idx.members.resize(ds.size());
        auto pos = idx.member_off;
        for (size_t x = 0; x < ds.size(); ++x) idx.members[pos[ids->id[x]]++] = static_cast<ObjectId>(x);
        idx.bytes += 4 * ds.size() + 8 * idx.member_off.size() + 4 * ids->id.size();
    }
    for (size_t xi = 0; xi < ds.size(); ++xi) {  // ascending ids -> ascending posting lists
        const ObjectId x = static_cast<ObjectId>(xi);
        if (ids && idx.members[idx.member_off[ids->id[xi]]] != x) continue;  // not the first with this string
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
    const bool distinct = !idx.string_of.empty();
    auto verify = [&](ObjectId x, uint64_t& calls) {
        if (!distinct) {
            if (static_cast<int64_t>(x) == q.exclude_id) return;
            ++calls;
            if (edit_distance_within(ds.str[x], s, tau) <= tau) feas.push_back(x);
            return;
        }
        ++calls;
        if (edit_distance_within(ds.str[x], s, tau) > tau) return;
        const uint32_t i = idx.string_of[x];
        for (uint64_t a = idx.member_off[i]; a < idx.member_off[i + 1]; ++a)
            if (static_cast<int64_t>(idx.members[a]) != q.exclude_id) feas.push_back(idx.members[a]);
    };
    for (ObjectId x : cand) verify(x, st.ed_calls);
    for (ObjectId x : small) verify(x, st.short_ed_calls);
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
