// search_diag -- per-query diagnostics of the EditANN search (analysis only,
// the method is unchanged).
//
// For every query: one B=inf search with SearchParams::trace (records discovery order and
// pop order with feasibility; the trace never changes the search). Because the answer with
// budget B is the top-k of the feasible short objects and the feasible objects among the
// first B pops of this trace (checked by editann_tests "search trace"), the recall of the
// query at any budget B follows from the pop index of each true top-k object.
//
// Per query (--out):    |F_Q| class, |s_q|, |A_Q|, distinct portals, active group sizes,
//   discovered/expanded at B=inf, infeasible fraction of the pops (all pops, and up to the
//   pop that finds the last true top-k object), the budget needed for per-query recall
//   >= 0.90/0.95/0.99/1, portal-to-query vector scores and ranks (rank among all n objects
//   by (score, id), 1-based), and the group-graph hop counts from the portals to the true
//   top-k objects.
// Per true top-k object (--out-gt): rank in the ground truth, id, short or long, discovery
//   index and pop index (1-based; 0 = never), unfiltered vector rank, number of active
//   groups containing it, and the smallest hop count from the portal p_g to it inside G_g
//   (edges carrying label g) over the active groups g that contain it.
//
// Usage:
//   search_diag --dataset DIR --queries F --source-ids F --gt F --index F --tau T --k K
//               --metric l2|cosine [--max-queries N] [--threads N] --out F.csv --out-gt F.csv
//               [--tag NAME] [--ge-index F --entry-k S]
// With --ge-index/--entry-k (EditANN-GE variant): the search uses the global-entry
// seeds; hop counts are then measured from the nearest start vertex of G_g (its portal or a GE
// seed in V_g), and the per-query CSV gets the number of seeds (ge_seeds) and ge_dist.

#include <algorithm>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "eval.h"
#include "ge_entry.h"
#include "index.h"
#include "io.h"
#include "query.h"

using namespace editann;

namespace {

struct GtRow {
    uint32_t rank = 0;
    ObjectId id = 0;
    bool is_short = false;
    uint64_t disc = 0, pop = 0, vec_rank = 0;
    uint32_t groups_containing = 0;
    int64_t hops = -1;  // -1: short object or not in any active group
};

struct QRow {
    bool empty_fq = false;
    uint32_t kq = 0, len = 0;
    uint64_t active = 0, portals = 0, sum_group = 0, max_group = 0, med_group = 0;
    uint64_t discovered = 0, expanded = 0, pop_feasible = 0;
    uint64_t gt_short = 0, gt_long = 0, gt_never = 0;
    uint64_t need[4] = {0, 0, 0, 0};  // B for recall >= 0.90, 0.95, 0.99, 1.0; UINT64_MAX if not reached
    uint64_t infeas_until_last = 0;   // infeasible pops among pops 1..need[3]
    uint64_t best_portal_rank = 0, med_portal_rank = 0;
    float best_portal_score = 0, gt1_score = 0;
    uint64_t gt1_vec_rank = 0;
    int64_t hops_min = -1, hops_med = -1, hops_max = -1;
    uint64_t ge_seeds = 0, ge_dist = 0;
    std::vector<GtRow> gt;
};

bool edge_has_label(const SharedGraph& G, uint32_t e, ValueId g) {
    return std::binary_search(G.labels.begin() + static_cast<int64_t>(G.label_off[e]),
                              G.labels.begin() + static_cast<int64_t>(G.label_off[e + 1]), g);
}

// BFS from the portal of g (and the extra start vertices in V_g, EditANN-GE) inside G_g;
// returns hop counts to the targets (-1 if unreachable, which would violate the
// connectivity invariant).
std::vector<int64_t> group_hops(const Index& idx, ValueId g, const std::vector<ObjectId>& targets,
                                std::vector<int32_t>& dist, std::vector<ObjectId>& touched,
                                const std::vector<ObjectId>& extra_sources = {}) {
    const SharedGraph& G = idx.graph;
    std::vector<int64_t> out(targets.size(), -1);
    size_t left = targets.size();
    const ObjectId p = idx.groups.portal[g];
    std::deque<ObjectId> dq;
    dist[p] = 0;
    touched.push_back(p);
    dq.push_back(p);
    for (ObjectId x : extra_sources) {
        if (dist[x] >= 0) continue;
        bool in_g = false;
        for (const auto& o : idx.groups.occ[x]) in_g |= o.value == g;
        if (!in_g) continue;
        dist[x] = 0;
        touched.push_back(x);
        dq.push_back(x);
    }
    while (!dq.empty() && left > 0) {
        const ObjectId u = dq.front();
        dq.pop_front();
        for (size_t t = 0; t < targets.size(); ++t)
            if (targets[t] == u && out[t] < 0) { out[t] = dist[u]; --left; }
        for (uint64_t a = G.adj_off[u]; a < G.adj_off[u + 1]; ++a) {
            const ObjectId v = G.adj_nb[a];
            if (dist[v] >= 0 || !edge_has_label(G, G.adj_edge[a], g)) continue;
            dist[v] = dist[u] + 1;
            touched.push_back(v);
            dq.push_back(v);
        }
    }
    for (ObjectId x : touched) dist[x] = -1;
    touched.clear();
    return out;
}

uint64_t rank_of(const std::vector<Hit>& sorted_all, const Hit& h) {
    return static_cast<uint64_t>(std::lower_bound(sorted_all.begin(), sorted_all.end(), h, hit_less) -
                                 sorted_all.begin()) + 1;
}

std::string u64s(uint64_t v) { return v == UINT64_MAX ? std::string("never") : std::to_string(v); }

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        const std::string d = a.req("dataset");
        Dataset ds = io::load_dataset(d + "/vectors.fvecs", d + "/strings.txt");
        ds.metric = parse_metric(a.str("metric", "l2"));
        auto ql = io::read_queries(a.req("queries"), ds.dim);
        const long long maxq = a.i("max-queries", 0);
        if (maxq > 0 && static_cast<size_t>(maxq) < ql.size()) ql.resize(maxq);
        auto src = io::read_source_ids(a.req("source-ids"));
        auto gt = io::read_groundtruth(a.req("gt"));
        if (src.size() < ql.size() || gt.size() < ql.size()) throw std::runtime_error("source-ids/gt shorter than queries");
        const uint32_t tau = static_cast<uint32_t>(a.i("tau", 3));
        const uint32_t k = static_cast<uint32_t>(a.i("k", 10));
        const int threads = static_cast<int>(a.i("threads", 16));
        const std::string tag = a.str("tag", "");
        std::fprintf(stderr, "loading index %s\n", a.req("index").c_str());
        Index idx = load_index(a.req("index"), ds);
        const std::string ge_file = a.str("ge-index", "");
        const uint32_t entry_k = static_cast<uint32_t>(a.i("entry-k", 0));
        GeEntry ge;
        if (!ge_file.empty()) {
            ge.load(ge_file, idx, ds);
            std::fprintf(stderr, "ge_entry: loaded %s, entry_k=%u\n", ge_file.c_str(), entry_k);
        }
        if (tau > idx.T()) throw std::runtime_error("tau > T: the search is a full scan");
        const size_t nq = ql.size();
        std::vector<QRow> rows(nq);
        uint64_t bad_answers = 0;
        const double kTargets[4] = {0.90, 0.95, 0.99, 1.0};

#pragma omp parallel num_threads(threads) reduction(+ : bad_answers)
        {
            std::vector<int32_t> dist(ds.size(), -1);
            std::vector<ObjectId> touched;
            std::vector<uint64_t> pop_at(ds.size(), 0), disc_at(ds.size(), 0);
            std::vector<ObjectId> all_ids(ds.size());
            for (size_t x = 0; x < ds.size(); ++x) all_ids[x] = static_cast<ObjectId>(x);
            std::vector<float> all_sc(ds.size());
            std::vector<Hit> sorted_all(ds.size());
            SearchTrace tr;
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < nq; ++i) {
                Query q;
                q.v = ql[i].v;
                q.s = ql[i].s;
                q.tau = tau;
                q.k = k;
                q.exclude_id = src[i];
                QRow& R = rows[i];
                R.len = static_cast<uint32_t>(q.s.size());
                SearchParams sp;
                sp.trace = &tr;
                if (ge.ready()) {
                    sp.ge = &ge;
                    sp.entry_k = entry_k;
                }
                QueryStats st;
                auto res = editann_search(idx, ds, q, sp, &st);
                // B=inf must equal the ground truth (ids)
                bool same = res.size() == gt[i].size();
                for (size_t t = 0; same && t < res.size(); ++t) same = res[t].id == gt[i][t];
                if (!same) ++bad_answers;
                R.empty_fq = gt[i].empty();
                R.kq = static_cast<uint32_t>(gt[i].size());
                R.active = st.active_keys;
                R.portals = st.distinct_portals;
                R.discovered = st.discovered;
                R.ge_seeds = st.ge_seeds;
                R.ge_dist = st.ge_dist;
                const std::vector<ObjectId> seeds(
                    tr.discovered.begin() + static_cast<int64_t>(std::min<size_t>(st.distinct_portals, tr.discovered.size())),
                    tr.discovered.begin() + static_cast<int64_t>(std::min<size_t>(st.distinct_portals + st.ge_seeds, tr.discovered.size())));
                R.expanded = st.expanded;
                const auto A = active_keys(idx, q.s);
                std::vector<uint64_t> gs;
                for (ValueId g : A) gs.push_back(idx.groups.postings[g].size());
                std::sort(gs.begin(), gs.end());
                for (auto v : gs) R.sum_group += v;
                R.max_group = gs.empty() ? 0 : gs.back();
                R.med_group = gs.empty() ? 0 : gs[gs.size() / 2];
                for (size_t t = 0; t < tr.discovered.size(); ++t) disc_at[tr.discovered[t]] = t + 1;
                for (size_t t = 0; t < tr.popped.size(); ++t) {
                    pop_at[tr.popped[t]] = t + 1;
                    R.pop_feasible += tr.popped_feasible[t];
                }
                // unfiltered ranks
                const QueryScorer qsc(ds, q.v.data());
                qsc.batch(all_ids.data(), all_ids.size(), all_sc.data());
                for (size_t x = 0; x < ds.size(); ++x) sorted_all[x] = Hit{all_sc[x], static_cast<ObjectId>(x)};
                std::sort(sorted_all.begin(), sorted_all.end(), hit_less);
                std::vector<uint64_t> prank;
                for (ValueId g : A) {
                    const ObjectId p = idx.groups.portal[g];
                    const Hit h{all_sc[p], p};
                    const uint64_t r = rank_of(sorted_all, h);
                    prank.push_back(r);
                    if (prank.size() == 1 || r < R.best_portal_rank) { R.best_portal_rank = r; R.best_portal_score = h.dist; }
                }
                std::sort(prank.begin(), prank.end());
                R.med_portal_rank = prank.empty() ? 0 : prank[prank.size() / 2];
                // ground-truth objects
                std::vector<uint64_t> found_at;  // budget at which each GT object is found (0 = short path)
                std::vector<int64_t> hops_all;
                for (size_t t = 0; t < gt[i].size(); ++t) {
                    GtRow G;
                    G.rank = static_cast<uint32_t>(t + 1);
                    G.id = gt[i][t];
                    G.is_short = !idx.is_long[G.id];
                    G.vec_rank = rank_of(sorted_all, Hit{all_sc[G.id], G.id});
                    if (t == 0) { R.gt1_score = all_sc[G.id]; R.gt1_vec_rank = G.vec_rank; }
                    if (G.is_short) {
                        ++R.gt_short;
                        found_at.push_back(0);
                    } else {
                        ++R.gt_long;
                        G.disc = disc_at[G.id];
                        G.pop = pop_at[G.id];
                        if (G.pop == 0) { ++R.gt_never; found_at.push_back(UINT64_MAX); }
                        else found_at.push_back(G.pop);
                        // hops inside every active group that contains it
                        const auto& occ = idx.groups.occ[G.id];
                        for (const auto& o : occ) {
                            const ValueId g = o.value;
                            if (!std::binary_search(A.begin(), A.end(), g)) continue;
                            ++G.groups_containing;
                            auto h = group_hops(idx, g, {G.id}, dist, touched, seeds);
                            if (h[0] >= 0 && (G.hops < 0 || h[0] < G.hops)) G.hops = h[0];
                        }
                        if (G.hops >= 0) hops_all.push_back(G.hops);
                    }
                    R.gt.push_back(G);
                }
                std::sort(found_at.begin(), found_at.end());
                for (int c = 0; c < 4; ++c) {
                    if (R.kq == 0) { R.need[c] = 0; continue; }
                    // smallest m with m/kq >= target; B = found_at[m-1]
                    uint32_t m = 0;
                    while (m < R.kq && static_cast<double>(m) / R.kq < kTargets[c] - 1e-12) ++m;
                    R.need[c] = m == 0 ? 0 : found_at[m - 1];
                }
                if (R.need[3] != UINT64_MAX)
                    for (size_t t = 0; t < tr.popped.size() && t < R.need[3]; ++t) R.infeas_until_last += !tr.popped_feasible[t];
                std::sort(hops_all.begin(), hops_all.end());
                if (!hops_all.empty()) {
                    R.hops_min = hops_all.front();
                    R.hops_max = hops_all.back();
                    R.hops_med = hops_all[hops_all.size() / 2];
                }
                for (ObjectId x : tr.discovered) disc_at[x] = 0;
                for (ObjectId x : tr.popped) pop_at[x] = 0;
            }
        }

        FILE* f = std::fopen(a.req("out").c_str(), "w");
        if (!f) throw std::runtime_error("cannot write --out");
        std::fprintf(f, "tag,query,tau,empty_fq,kq,len,active_keys,distinct_portals,sum_group,max_group,med_group,"
                        "discovered,expanded,pop_feasible,pop_infeasible_frac,gt_short,gt_long,gt_never,"
                        "B_r090,B_r095,B_r099,B_r100,infeasible_until_last,infeasible_frac_until_last,"
                        "best_portal_rank,best_portal_score,med_portal_rank,gt1_score,gt1_vec_rank,"
                        "hops_min,hops_med,hops_max,ge_seeds,ge_dist\n");
        for (size_t i = 0; i < nq; ++i) {
            const QRow& R = rows[i];
            const double pif = R.expanded ? 1.0 - static_cast<double>(R.pop_feasible) / R.expanded : 0.0;
            const double ful = (R.need[3] != UINT64_MAX && R.need[3] > 0)
                                   ? static_cast<double>(R.infeas_until_last) / R.need[3] : 0.0;
            std::fprintf(f, "%s,%zu,%u,%d,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.6f,%llu,%llu,%llu,%s,%s,%s,%s,%llu,%.6f,"
                            "%llu,%.6g,%llu,%.6g,%llu,%lld,%lld,%lld,%llu,%llu\n",
                         tag.c_str(), i, tau, R.empty_fq ? 1 : 0, R.kq, R.len,
                         (unsigned long long)R.active, (unsigned long long)R.portals, (unsigned long long)R.sum_group,
                         (unsigned long long)R.max_group, (unsigned long long)R.med_group,
                         (unsigned long long)R.discovered, (unsigned long long)R.expanded,
                         (unsigned long long)R.pop_feasible, pif, (unsigned long long)R.gt_short,
                         (unsigned long long)R.gt_long, (unsigned long long)R.gt_never, u64s(R.need[0]).c_str(),
                         u64s(R.need[1]).c_str(), u64s(R.need[2]).c_str(), u64s(R.need[3]).c_str(),
                         (unsigned long long)R.infeas_until_last, ful, (unsigned long long)R.best_portal_rank,
                         R.best_portal_score, (unsigned long long)R.med_portal_rank, R.gt1_score,
                         (unsigned long long)R.gt1_vec_rank, (long long)R.hops_min, (long long)R.hops_med,
                         (long long)R.hops_max, (unsigned long long)R.ge_seeds, (unsigned long long)R.ge_dist);
        }
        std::fclose(f);
        FILE* g = std::fopen(a.req("out-gt").c_str(), "w");
        if (!g) throw std::runtime_error("cannot write --out-gt");
        std::fprintf(g, "tag,query,gt_rank,id,short,disc_index,pop_index,vec_rank,active_groups_containing,hops\n");
        for (size_t i = 0; i < nq; ++i)
            for (const auto& G : rows[i].gt)
                std::fprintf(g, "%s,%zu,%u,%u,%d,%llu,%llu,%llu,%u,%lld\n", tag.c_str(), i, G.rank, G.id,
                             G.is_short ? 1 : 0, (unsigned long long)G.disc, (unsigned long long)G.pop,
                             (unsigned long long)G.vec_rank, G.groups_containing, (long long)G.hops);
        std::fclose(g);
        std::fprintf(stderr, "queries=%zu B=inf answers different from GT: %llu\n", nq, (unsigned long long)bad_answers);
        if (bad_answers) return 3;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
