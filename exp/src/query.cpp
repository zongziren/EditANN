#include "query.h"

#include <algorithm>
#include <chrono>
#include <queue>
#include <stdexcept>

#include "edit_distance.h"
#include "ge_entry.h"
#include "nav_dist.h"

namespace editann {

namespace {

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct WorseFirst {  // max-heap on (dist, id): top() is the current k-th answer
    bool operator()(const Hit& a, const Hit& b) const { return hit_less(a, b); }
};
struct BetterFirst {  // min-heap on (dist, id)
    bool operator()(const Hit& a, const Hit& b) const { return hit_less(b, a); }
};

class Answer {
public:
    explicit Answer(uint32_t k) : k_(k) {}
    void offer(const Hit& h) {
        if (k_ == 0) return;
        if (heap_.size() < k_) heap_.push(h);
        else if (hit_less(h, heap_.top())) {
            heap_.pop();
            heap_.push(h);
        }
    }
    std::vector<Hit> sorted() {
        std::vector<Hit> out;
        out.reserve(heap_.size());
        while (!heap_.empty()) {
            out.push_back(heap_.top());
            heap_.pop();
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
    bool full() const { return k_ > 0 && heap_.size() == k_; }
    const Hit& worst() const { return heap_.top(); }

private:
    uint32_t k_;
    std::priority_queue<Hit, std::vector<Hit>, WorseFirst> heap_;
};

// Per-thread scratch space with epoch stamps so a query costs O(work), not O(n).
struct Scratch {
    std::vector<uint32_t> seen;    // object -> epoch when discovered
    std::vector<uint32_t> active;  // group -> epoch when active
    std::vector<uint32_t> L, U;    // query-local intervals for discovered objects
    uint32_t epoch = 0;
    void prepare(size_t n, size_t groups) {
        if (seen.size() < n || active.size() < groups) {  // any resize invalidates all stamps
            seen.assign(std::max(seen.size(), n), 0);
            L.assign(seen.size(), 0);
            U.assign(seen.size(), 0);
            active.assign(std::max(active.size(), groups), 0);
            epoch = 0;
        }
        if (++epoch == 0) {  // wrapped
            std::fill(seen.begin(), seen.end(), 0);
            std::fill(active.begin(), active.end(), 0);
            epoch = 1;
        }
    }
};
thread_local Scratch tls;
thread_local VerifyMemo tls_memo;

inline uint32_t absdiff(size_t a, size_t b) { return static_cast<uint32_t>(a > b ? a - b : b - a); }

// Scores ids with the batched scorer and offers them to the answer (the answer is a
// top-k under the strict total order (score, id), so the offer order is irrelevant).
void offer_all(const QueryScorer& qs, const std::vector<ObjectId>& ids, Answer& ans) {
    std::vector<float> sc(ids.size());
    qs.batch(ids.data(), ids.size(), sc.data());
    for (size_t i = 0; i < ids.size(); ++i) ans.offer(Hit{sc[i], ids[i]});
}

// Exact verification of the short-string objects whose length lies in
// [|s_q| - tau, |s_q| + tau]; merges feasible ones into the answer.
void short_path(const Index& idx, const Dataset& ds, const Query& q, const QueryScorer& qsc, Answer& ans,
                QueryStats& st, VerifyMemo& memo) {
    const auto t0 = Clock::now();
    std::vector<ObjectId> feas;
    const size_t ls = q.s.size();
    const size_t lo = ls > q.tau ? ls - q.tau : 0;
    const size_t hi = ls + q.tau;
    for (size_t len = lo; len <= hi && len < idx.short_buckets.size(); ++len) {
        for (ObjectId x : idx.short_buckets[len]) {
            ++st.short_candidates;
            if (static_cast<int64_t>(x) == q.exclude_id) continue;
            if (memo.within(ds, x, q.s, q.tau, st.short_ed_calls) <= q.tau) {
                ++st.short_feasible;
                feas.push_back(x);
            }
        }
    }
    offer_all(qsc, feas, ans);
    st.t_short += since(t0);
}

std::vector<Hit> finish(Answer& ans, QueryStats& st, Clock::time_point t_start) {
    const auto t0 = Clock::now();
    auto out = ans.sorted();
    st.t_finalize += since(t0);
    st.returned = out.size();
    st.t_total = since(t_start);
    return out;
}

void check_interval(const Dataset& ds, const Query& q, ObjectId x, uint32_t L, uint32_t U) {
    const uint32_t e = edit_distance(ds.str[x], q.s);
    if (L > e || e > U)
        throw ConsistencyError("certificate interval [" + std::to_string(L) + "," + std::to_string(U) +
                               "] does not contain ED=" + std::to_string(e) + " for object " + std::to_string(x));
}

}  // namespace

void QueryStats::add(const QueryStats& o) {
    fallback_full_scan |= o.fallback_full_scan;
    budget_exhausted |= o.budget_exhausted;
    active_keys += o.active_keys; distinct_portals += o.distinct_portals; discovered += o.discovered;
    expanded += o.expanded; adj_scanned += o.adj_scanned; adj_active += o.adj_active; ed_calls += o.ed_calls;
    interval_feasible += o.interval_feasible; interval_infeasible += o.interval_infeasible;
    count_infeasible += o.count_infeasible; tier1_pushed += o.tier1_pushed;
    seed_postings += o.seed_postings; seeded_queries += o.seeded_queries;
    cert_updates += o.cert_updates; long_feasible += o.long_feasible; short_candidates += o.short_candidates;
    short_ed_calls += o.short_ed_calls; short_feasible += o.short_feasible; scan_candidates += o.scan_candidates;
    scored_candidates += o.scored_candidates;
    returned += o.returned; pf_rounds += o.pf_rounds; ge_dist += o.ge_dist; ge_seeds += o.ge_seeds;
    nav_rescored += o.nav_rescored; nav_skipped += o.nav_skipped;
    t_act_keys += o.t_act_keys; t_act_portal += o.t_act_portal; t_act_ge += o.t_act_ge; t_act_score += o.t_act_score;
    t_activation += o.t_activation; t_short += o.t_short; t_search += o.t_search; t_predicate += o.t_predicate;
    t_score_queue += o.t_score_queue; t_adjacency += o.t_adjacency; t_finalize += o.t_finalize; t_total += o.t_total;
}

// Count filter: true if fewer than |occ| - tau occurrences have an active value, i.e. the
// object cannot be within distance tau (see SearchParams::count_filter).
static inline bool count_rejects(const std::vector<Occurrence>& occ, const std::vector<uint32_t>& active,
                                 uint32_t ep, uint32_t tau) {
    if (occ.size() <= tau) return false;
    const size_t need = occ.size() - tau;
    size_t have = 0, left = occ.size();
    for (const Occurrence& o : occ) {
        if (active[o.value] == ep && ++have >= need) return false;
        if (have + --left < need) return true;
    }
    return have < need;
}

std::vector<ValueId> active_keys(const Index& idx, const U32& s) {
    std::vector<ValueId> a;
    const size_t l = idx.ell();
    if (s.size() < l) return a;
    for (size_t p = 0; p + l <= s.size(); ++p) {
        const ValueId g = idx.keys.find(idx.groups.values, s.data() + p, l);
        if (g != kNoValue) a.push_back(g);
    }
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
    return a;
}

uint64_t active_postings(const Index& idx, const U32& s) {
    uint64_t P = 0;
    for (ValueId g : active_keys(idx, s)) P += idx.groups.postings[g].size();
    return P;
}

std::vector<Hit> exact_scan(const Dataset& ds, const Query& q, QueryStats* stp) {
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    Answer ans(q.k);
    const auto t0 = Clock::now();
    const QueryScorer qsc(ds, q.v.data());
    std::vector<ObjectId> feas;
    for (size_t xi = 0; xi < ds.size(); ++xi) {
        const ObjectId x = static_cast<ObjectId>(xi);
        if (static_cast<int64_t>(x) == q.exclude_id) continue;
        if (absdiff(ds.str[x].size(), q.s.size()) > q.tau) continue;  // length bound
        ++st.ed_calls;
        if (edit_distance_within(ds.str[x], q.s, q.tau) <= q.tau) {
            ++st.long_feasible;
            feas.push_back(x);
        }
    }
    offer_all(qsc, feas, ans);
    st.t_search = since(t0);
    return finish(ans, st, t_start);
}

std::vector<Hit> witness_scan(const Index& idx, const Dataset& ds, const Query& q, QueryStats* stp) {
    if (q.tau > idx.T()) {
        auto r = exact_scan(ds, q, stp);
        if (stp) stp->fallback_full_scan = true;
        return r;
    }
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    Answer ans(q.k);
    const QueryScorer qsc(ds, q.v.data());
    tls_memo.begin(nullptr);
    short_path(idx, ds, q, qsc, ans, st, tls_memo);

    auto t0 = Clock::now();
    const auto A = active_keys(idx, q.s);
    st.active_keys = A.size();
    Scratch& sc = tls;
    sc.prepare(ds.size(), idx.groups.values.size());
    st.t_activation = since(t0);
    std::vector<ObjectId> feas;

    t0 = Clock::now();
    for (ValueId g : A) {
        for (ObjectId x : idx.groups.postings[g]) {
            if (sc.seen[x] == sc.epoch) continue;
            sc.seen[x] = sc.epoch;
            ++st.scan_candidates;
            if (static_cast<int64_t>(x) == q.exclude_id) continue;
            ++st.ed_calls;
            if (edit_distance_within(ds.str[x], q.s, q.tau) <= q.tau) {
                ++st.long_feasible;
                feas.push_back(x);
            }
        }
    }
    offer_all(qsc, feas, ans);
    st.t_search = since(t0);
    return finish(ans, st, t_start);
}

// Witness-Scan with EditANN's length and count tests (no graph). The candidates are the
// distinct objects of the active postings that pass |len(s_x) - len(s_q)| <= tau and the
// count test (at least |occ| - tau active occurrences). Both tests are necessary conditions
// for ED <= tau, so no feasible long object is dropped.
//   ordered = false (witness_scan_cf): verify every candidate, rank the feasible ones.
//   ordered = true  (witness_sort): score every candidate, sort by (score, id) and verify
//     in that order; stop when the answer holds k objects and the next candidate does not
//     rank before the k-th (every later candidate ranks after it as well).
//   budget / nav (witness_sort_budget): only the best `budget` candidates by the queue score are
//     verified (partial sort); with nav the order is the navigation distance, admitted objects are
//     re-scored with the shared scorer, and the stop uses NavVectors::exact_lower as in editann_search.
static std::vector<Hit> witness_scan_filtered(const Index& idx, const Dataset& ds, const Query& q, bool ordered,
                                              QueryStats* stp, uint64_t budget = kUnlimited,
                                              const NavVectors* nav = nullptr) {
    if (q.tau > idx.T()) {
        auto r = exact_scan(ds, q, stp);
        if (stp) stp->fallback_full_scan = true;
        return r;
    }
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    Answer ans(q.k);
    const QueryScorer qsc(ds, q.v.data());
    tls_memo.begin(nullptr);
    short_path(idx, ds, q, qsc, ans, st, tls_memo);

    auto t0 = Clock::now();
    const auto A = active_keys(idx, q.s);
    st.active_keys = A.size();
    Scratch& sc = tls;
    sc.prepare(ds.size(), idx.groups.values.size());
    const uint32_t ep = sc.epoch;
    for (ValueId g : A) sc.active[g] = ep;
    st.t_activation = since(t0);

    t0 = Clock::now();
    const size_t lq = q.s.size();
    std::vector<ObjectId> cand;
    for (ValueId g : A) {
        for (ObjectId x : idx.groups.postings[g]) {
            if (sc.seen[x] == ep) continue;
            sc.seen[x] = ep;
            ++st.scan_candidates;
            if (static_cast<int64_t>(x) == q.exclude_id) continue;
            if (absdiff(ds.str[x].size(), lq) > q.tau) continue;
            if (count_rejects(idx.groups.occ[x], sc.active, ep, q.tau)) {
                ++st.count_infeasible;
                continue;
            }
            cand.push_back(x);
        }
    }
    if (!ordered) {
        std::vector<ObjectId> feas;
        for (ObjectId x : cand) {
            ++st.ed_calls;
            if (edit_distance_within(ds.str[x], q.s, q.tau) <= q.tau) {
                ++st.long_feasible;
                feas.push_back(x);
            }
        }
        offer_all(qsc, feas, ans);
    } else {
        st.scored_candidates += cand.size();
        std::vector<float> score(cand.size());
        if (nav) {
            if (nav->dim() != ds.dim || nav->metric() != ds.metric)
                throw std::runtime_error("navigation vectors do not match the dataset");
            thread_local std::vector<float> nav_q;
            nav->prepare_query(q.v.data(), nav_q);
            nav->batch(nav_q.data(), cand.data(), cand.size(), score.data());
        } else {
            qsc.batch(cand.data(), cand.size(), score.data());
        }
        std::vector<Hit> hits(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) hits[i] = Hit{score[i], cand[i]};
        const size_t L = budget < hits.size() ? static_cast<size_t>(budget) : hits.size();
        if (L < hits.size()) std::partial_sort(hits.begin(), hits.begin() + L, hits.end(), hit_less);
        else std::sort(hits.begin(), hits.end(), hit_less);
        for (size_t i = 0; i < L; ++i) {
            const Hit& h = hits[i];
            if (ans.full() && (nav ? nav->exact_lower(h.dist) > ans.worst().dist : !hit_less(h, ans.worst()))) break;
            ++st.expanded;
            ++st.ed_calls;
            if (edit_distance_within(ds.str[h.id], q.s, q.tau) <= q.tau) {
                ++st.long_feasible;
                if (nav) {
                    ans.offer(Hit{qsc.one(h.id), h.id});
                    ++st.nav_rescored;
                } else {
                    ans.offer(h);
                }
            }
            if (i + 1 == L && L < hits.size()) st.budget_exhausted = true;
        }
    }
    st.t_search = since(t0);
    return finish(ans, st, t_start);
}

std::vector<Hit> witness_scan_cf(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st) {
    return witness_scan_filtered(idx, ds, q, false, st);
}

std::vector<Hit> witness_sort(const Index& idx, const Dataset& ds, const Query& q, QueryStats* st) {
    return witness_scan_filtered(idx, ds, q, true, st);
}

std::vector<Hit> witness_sort_budget(const Index& idx, const Dataset& ds, const Query& q, const SearchParams& sp,
                                     QueryStats* st) {
    return witness_scan_filtered(idx, ds, q, true, st, sp.budget, sp.nav);
}

std::vector<Hit> editann_search(const Index& idx, const Dataset& ds, const Query& q, const SearchParams& sp,
                                QueryStats* stp) {
    if (sp.trace) sp.trace->clear();
    if (q.tau > idx.T()) {  // Section 4: tau > T is outside the witness guarantee
        auto r = exact_scan(ds, q, stp);
        if (stp) stp->fallback_full_scan = true;
        return r;
    }
    QueryStats local;
    QueryStats& st = stp ? *stp : local;
    st = QueryStats{};
    const auto t_start = Clock::now();
    Answer ans(q.k);
    const QueryScorer qsc(ds, q.v.data());

    // (1) short-string objects: exact verification of the eligible length buckets
    VerifyMemo& memo = tls_memo;
    memo.begin(sp.strings);
    short_path(idx, ds, q, qsc, ans, st, memo);

    // (2) activation
    auto t0 = Clock::now();
    const NavVectors* const nav = sp.nav;
    thread_local std::vector<float> nav_q;  // query prepared for the navigation distance
    if (nav) {
        if (nav->dim() != ds.dim || nav->metric() != ds.metric)
            throw std::invalid_argument("editann_search: navigation vectors do not match the dataset");
        nav->prepare_query(q.v.data(), nav_q);
    }
    const auto A = active_keys(idx, q.s);
    st.active_keys = A.size();
    Scratch& sc = tls;
    sc.prepare(ds.size(), idx.groups.values.size());
    const uint32_t ep = sc.epoch;
    for (ValueId g : A) sc.active[g] = ep;
    Clock::time_point ta;  // [detailed_timing] activation sub-stages
    if (sp.detailed_timing) {
        ta = Clock::now();
        st.t_act_keys = std::chrono::duration<double>(ta - t0).count();
    }

    const SharedGraph& G = idx.graph;
    const bool certs = sp.use_certificates && G.has_certificates;
    const PerGroupAdjacency* const pg = sp.per_group;
    if (pg && (pg->obj_off.size() != G.adj_off.size() || (certs && !pg->has_certificates)))
        throw std::runtime_error("per-group adjacency does not match the index");
    const uint32_t tau = q.tau;
    const size_t lq = q.s.size();
    const bool timing = sp.detailed_timing;
    SearchTrace* const trace = sp.trace;
    std::priority_queue<Hit, std::vector<Hit>, BetterFirst> H;  // untruncated frontier
    std::priority_queue<Hit, std::vector<Hit>, BetterFirst> H1;  // candidate-first order: candidates
    const bool prio = sp.count_seed_ratio > 0;
    bool seeded = false;  // preloading ran: every long object that can be feasible is in H1
    double nested = 0;  // [detailed_timing] time of discovery / certificate updates inside the current adjacency scan
    bool in_loop = false;

    // Discovery marks x and initializes its interval; its vector score is computed once
    // (at first discovery) by flush(), which scores the objects discovered since the last
    // flush in one batch and pushes them into H. flush() runs after the portal loop and
    // after every adjacency scan, i.e. before the next pop, so H holds exactly the same
    // entries at every pop as with immediate scoring (H is ordered by the strict total
    // order (score, id), so the push order does not matter).
    std::vector<ObjectId> pending;
    std::vector<float> pending_score;
    std::vector<Hit> band;  // navigation distance + preloading: H1 entries in the rounding band
    std::vector<ObjectId> band_ids;
    std::vector<float> band_score;
    auto discover = [&](ObjectId x) {
        sc.seen[x] = ep;
        ++st.discovered;
        const size_t lx = ds.str[x].size();
        sc.L[x] = absdiff(lx, lq);
        sc.U[x] = static_cast<uint32_t>(std::max(lx, lq));
        if (sp.check_intervals) check_interval(ds, q, x, sc.L[x], sc.U[x]);
        if (trace) trace->discovered.push_back(x);
        pending.push_back(x);
    };
    auto flush = [&]() {
        if (pending.empty()) return;
        Clock::time_point ts;
        const bool tm = timing && in_loop;  // portal discovery counts as activation
        if (tm) ts = Clock::now();
        pending_score.resize(pending.size());
        if (nav) nav->batch(nav_q.data(), pending.data(), pending.size(), pending_score.data());
        else qsc.batch(pending.data(), pending.size(), pending_score.data());
        if (prio) {
            for (size_t i = 0; i < pending.size(); ++i) {
                const ObjectId x = pending[i];
                if (sc.L[x] <= tau && !count_rejects(idx.groups.occ[x], sc.active, ep, tau)) {
                    H1.push(Hit{pending_score[i], x});
                    ++st.tier1_pushed;
                } else {
                    H.push(Hit{pending_score[i], x});
                }
            }
        } else {
            for (size_t i = 0; i < pending.size(); ++i) H.push(Hit{pending_score[i], pending[i]});
        }
        pending.clear();
        if (tm) st.t_score_queue += since(ts);
    };

    // Preloading (SearchParams::count_seed_ratio): discover every object of the active postings; flush()
    // sends the ones passing the length and count tests to H1.
    if (sp.count_seed_ratio > 0 && tau < idx.T() + 1) {
        uint64_t P = 0;
        for (ValueId g : A) P += idx.groups.postings[g].size();
        if (sp.budget == kUnlimited || static_cast<double>(P) <= sp.count_seed_ratio * static_cast<double>(sp.budget)) {
            seeded = true;
            st.seed_postings = P;
            st.seeded_queries = 1;
            for (ValueId g : A)
                for (ObjectId x : idx.groups.postings[g])
                    if (sc.seen[x] != ep) {
                        const size_t lx = ds.str[x].size();
                        if (absdiff(lx, lq) > tau || count_rejects(idx.groups.occ[x], sc.active, ep, tau)) continue;
                        discover(x);
                    }
        }
    }
    for (ValueId g : A) {
        const ObjectId p = idx.groups.portal[g];
        if (sc.seen[p] == ep) continue;  // distinct portals only
        ++st.distinct_portals;
        discover(p);
    }
    if (timing) {
        const auto t1 = Clock::now();
        st.t_act_portal = std::chrono::duration<double>(t1 - ta).count();
        ta = t1;
    }
    // Global entry (SearchParams::ge): seeds from the global-entry HNSW over D_L. A neighbor
    // is kept only if one of its witness groups is active (then it lies in G_g of an active
    // group, so the search could reach it from that group's portal anyway) and it has not
    // been discovered yet. It is scored with the same QueryScorer by flush().
    if (sp.ge && sp.entry_k > 0) {
        thread_local std::vector<ObjectId> nb;
        sp.ge->search(q.v.data(), sp.entry_k, &nb, &st.ge_dist);
        for (ObjectId x : nb) {
            if (sc.seen[x] == ep) continue;
            bool act = false;
            for (const Occurrence& o : idx.groups.occ[x])
                if (sc.active[o.value] == ep) { act = true; break; }
            if (!act) continue;
            ++st.ge_seeds;
            discover(x);
        }
    }
    if (timing) {
        const auto t1 = Clock::now();
        st.t_act_ge = std::chrono::duration<double>(t1 - ta).count();
        ta = t1;
    }
    flush();
    if (timing) st.t_act_score = since(ta);
    st.t_activation = since(t0);

    // (3) best-first search; B bounds the number of expanded objects only
    t0 = Clock::now();
    in_loop = true;
    uint64_t j = 0;
    while ((!H.empty() || !H1.empty()) && j < sp.budget) {
        // Preloaded: objects outside H1 are provably infeasible, and H1 is popped in (score, id)
        // order, so the answer is final when H1 is empty or its best entry ranks after the k-th.
        // With the navigation distance H1 is ordered by it, not by the vector score. Once preloaded
        // and with a full answer, an H1 entry whose vector score cannot beat the k-th answer can never
        // enter it, and expanding it cannot reach a feasible object that is not already in H1, so
        // it is dropped without a pop. (With the vector-score order this is exactly the stop below:
        // the first such entry ends the search.) Entries are scored only while exact_lower cannot
        // decide, i.e. inside the rounding band of the k-th score.
        if (seeded && nav && ans.full()) {
            for (;;) {  // up to 8 band entries at a time, scored in one batch
                band.clear();
                while (band.size() < 8 && !H1.empty() && !(nav->exact_lower(H1.top().dist) > ans.worst().dist)) {
                    band.push_back(H1.top());
                    H1.pop();
                }
                if (band.empty()) break;
                band_ids.resize(band.size());
                band_score.resize(band.size());
                for (size_t i = 0; i < band.size(); ++i) band_ids[i] = band[i].id;
                qsc.batch(band_ids.data(), band.size(), band_score.data());
                bool kept = false;
                for (size_t i = 0; i < band.size(); ++i) {
                    if (hit_less(Hit{band_score[i], band_ids[i]}, ans.worst())) {
                        H1.push(band[i]);  // can still enter the answer: popped normally
                        kept = true;
                    } else {
                        ++st.nav_skipped;
                    }
                }
                if (kept) break;
            }
        }
        // With the navigation distance the stop needs a proven lower
        // bound of the vector score of every remaining H1 entry above the k-th answer's score.
        if (seeded && (H1.empty() ||
                       (ans.full() && (nav ? nav->exact_lower(H1.top().dist) > ans.worst().dist
                                           : hit_less(ans.worst(), H1.top()))))) {
            std::priority_queue<Hit, std::vector<Hit>, BetterFirst>().swap(H);
            std::priority_queue<Hit, std::vector<Hit>, BetterFirst>().swap(H1);
            break;
        }
        Clock::time_point tp;
        if (timing) tp = Clock::now();
        auto& Hq = H1.empty() ? H : H1;
        const Hit top = Hq.top();
        Hq.pop();
        const ObjectId u = top.id;
        ++j;
        if (timing) {
            const auto t1 = Clock::now();
            st.t_score_queue += std::chrono::duration<double>(t1 - tp).count();
            tp = t1;
        }
        bool feasible;
        if (sc.U[u] <= tau) {
            feasible = true;
            ++st.interval_feasible;
        } else if (sc.L[u] > tau) {
            feasible = false;
            ++st.interval_infeasible;
        } else if (sp.count_filter && count_rejects(idx.groups.occ[u], sc.active, ep, tau)) {
            feasible = false;
            sc.L[u] = std::max(sc.L[u], tau + 1);  // proven "> tau"; U unchanged
            ++st.count_infeasible;
            if (sp.check_intervals) check_interval(ds, q, u, sc.L[u], sc.U[u]);
        } else {
            const uint32_t e = memo.within(ds, u, q.s, tau, st.ed_calls);
            if (e <= tau) {
                feasible = true;
                sc.L[u] = sc.U[u] = e;  // exact
            } else {
                feasible = false;
                sc.L[u] = std::max(sc.L[u], tau + 1);  // only "> tau"; U unchanged
            }
            if (sp.check_intervals) check_interval(ds, q, u, sc.L[u], sc.U[u]);
        }
        if (timing) {
            const auto t1 = Clock::now();
            st.t_predicate += std::chrono::duration<double>(t1 - tp).count();
            tp = t1;
        }

        if (trace) {
            trace->popped.push_back(u);
            trace->popped_feasible.push_back(feasible ? 1 : 0);
        }
        if (feasible) {
            ++st.long_feasible;
            if (static_cast<int64_t>(u) != q.exclude_id) {
                if (nav) {  // the answer always carries the shared vector score
                    ans.offer(Hit{qsc.one(u), u});
                    ++st.nav_rescored;
                } else {
                    ans.offer(top);
                }
            }
        }
        Clock::time_point t_adj;
        if (timing) {
            t_adj = Clock::now();
            st.t_score_queue += std::chrono::duration<double>(t_adj - tp).count();
            nested = 0;
        }
        // Expand along active edges whether or not u itself is feasible: discover v and, with
        // certificates, apply the certificate update through the edge's delta d.
        auto relax = [&](const ObjectId v, const uint32_t d) {
            if (sc.seen[v] != ep) discover(v);
            if (certs) {
                Clock::time_point tc;
                if (timing) tc = Clock::now();
                const uint32_t Lu = sc.L[u], Uu = sc.U[u];
                // certificate update: L~ = max(0, L_u - d, d - U_u), U~ = U_u + d
                uint32_t Lt = 0;
                if (Lu > d) Lt = Lu - d;
                if (d > Uu) Lt = std::max(Lt, d - Uu);
                const uint32_t Ut = Uu + d;
                const uint32_t nL = std::max(sc.L[v], Lt), nU = std::min(sc.U[v], Ut);
                if (nL > nU)
                    throw ConsistencyError("empty certificate interval for object " + std::to_string(v) +
                                           " (inconsistent certificates or implementation error)");
                sc.L[v] = nL;
                sc.U[v] = nU;
                ++st.cert_updates;
                if (sp.check_intervals) check_interval(ds, q, v, nL, nU);
                if (timing) {
                    const double dt = since(tc);
                    st.t_predicate += dt;
                    nested += dt;
                }
            }
        };
        if (pg) {  // per-group layout (ablation): the lists of u's active groups
            for (uint64_t sl = pg->obj_off[u]; sl < pg->obj_off[u + 1]; ++sl) {
                if (sc.active[pg->slot_group[sl]] != ep) continue;
                for (uint64_t a = pg->slot_off[sl]; a < pg->slot_off[sl + 1]; ++a) {
                    ++st.adj_scanned;
                    ++st.adj_active;
                    relax(pg->nb[a], certs ? pg->delta[a] : 0);
                }
            }
        } else {
            for (uint64_t a = G.adj_off[u]; a < G.adj_off[u + 1]; ++a) {
                ++st.adj_scanned;
                const uint32_t e = G.adj_edge[a];
                bool on = false;
                for (uint64_t li = G.label_off[e]; li < G.label_off[e + 1]; ++li)
                    if (sc.active[G.labels[li]] == ep) { on = true; break; }
                if (!on) continue;
                ++st.adj_active;
                relax(G.adj_nb[a], certs ? G.delta[e] : 0);
            }
        }
        if (timing) st.t_adjacency += since(t_adj) - nested;
        flush();  // score the objects discovered by this expansion before the next pop
    }
    st.expanded = j;
    st.budget_exhausted = !H.empty() || !H1.empty();
    st.t_search = since(t0);
    return finish(ans, st, t_start);
}

}  // namespace editann
