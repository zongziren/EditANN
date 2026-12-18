#include "graph.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include <hnswlib/hnswlib.h>  // third_party, included as a system header

#include "edit_distance.h"

namespace editann {

namespace {

struct EdgeAcc {
    std::vector<ValueId> labels;
    uint8_t backbone = 0;
};

inline uint64_t key(ObjectId a, ObjectId b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | b;
}

using Cand = std::pair<ObjectId, float>;  // (neighbor, d(v_u, v_nb))

inline bool cand_less(const Cand& a, const Cand& b) {
    return a.second < b.second || (a.second == b.second && a.first < b.first);
}

// nav_local: for every member u of V_g (ascending ids), its approximate K nearest
// members (excluding u), scored with ds.score and sorted by (score, id).
// |V_g| < exact_limit: brute force (exact). Otherwise: an hnswlib graph over the
// group (M=16, efc=200, seed 100, single-threaded insertion -> deterministic),
// searched with ef = max(64, 2K) for K+1 results which are re-scored exactly.
std::vector<std::vector<Cand>> local_knn(const Dataset& ds, const std::vector<ObjectId>& mem, uint32_t K,
                                         uint32_t exact_limit) {
    const size_t m = mem.size();
    std::vector<std::vector<Cand>> out(m);
    if (K == 0 || m < 2) return out;
    const size_t keep = std::min<size_t>(K, m - 1);
    if (m < exact_limit || ds.dim == 0) {
        std::vector<Cand> all;
        for (size_t i = 0; i < m; ++i) {
            all.clear();
            for (size_t j = 0; j < m; ++j)
                if (j != i) all.emplace_back(mem[j], ds.score(mem[i], mem[j]));
            std::partial_sort(all.begin(), all.begin() + keep, all.end(), cand_less);
            out[i].assign(all.begin(), all.begin() + keep);
        }
        return out;
    }
    const size_t dim = ds.dim;
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    if (ds.metric == Metric::L2) space.reset(new hnswlib::L2Space(dim));
    else space.reset(new hnswlib::InnerProductSpace(dim));
    std::vector<float> buf(m * dim);
    for (size_t i = 0; i < m; ++i) {
        float* b = &buf[i * dim];
        std::copy(ds.v(mem[i]), ds.v(mem[i]) + dim, b);
        if (ds.metric == Metric::Cosine) {
            double s = 0;
            for (size_t t = 0; t < dim; ++t) s += static_cast<double>(b[t]) * b[t];
            if (s > 0) {
                const float inv = static_cast<float>(1.0 / std::sqrt(s));
                for (size_t t = 0; t < dim; ++t) b[t] *= inv;
            }
        }
    }
    hnswlib::HierarchicalNSW<float> h(space.get(), m, 16, 200, 100);
    for (size_t i = 0; i < m; ++i) h.addPoint(&buf[i * dim], i);
    h.setEf(std::max<size_t>(64, 2 * static_cast<size_t>(K)));
    for (size_t i = 0; i < m; ++i) {
        auto res = h.searchKnn(&buf[i * dim], keep + 1);
        std::vector<Cand> c;
        while (!res.empty()) {
            const size_t j = res.top().second;
            res.pop();
            if (j != i) c.emplace_back(mem[j], ds.score(mem[i], mem[j]));
        }
        std::sort(c.begin(), c.end(), cand_less);
        if (c.size() > keep) c.resize(keep);
        out[i] = std::move(c);
    }
    return out;
}

}  // namespace

void build_shared_graph(const Dataset& ds, const Scaffold& sc, const WitnessState& st, const GraphParams& p,
                        GroupIndex* groups, SharedGraph* graph) {
    const size_t n = ds.size();

    // ---- compact selected values into group ids (ascending candidate id) ----
    std::vector<ValueId> gid_of(st.dict.size(), kNoValue);
    std::vector<ValueId> cand_of;
    {
        std::vector<uint8_t> used(st.dict.size(), 0);
        for (size_t x = 0; x < n; ++x)
            for (ValueId v : st.W[x]) used[v] = 1;
        for (ValueId v = 0; v < used.size(); ++v)
            if (used[v]) {
                gid_of[v] = static_cast<ValueId>(cand_of.size());
                cand_of.push_back(v);
            }
    }
    const size_t G = cand_of.size();
    groups->values.resize(G);
    groups->postings.assign(G, {});
    groups->portal.assign(G, 0);
    groups->stats.assign(G, {});
    groups->occ.assign(n, {});
    for (size_t g = 0; g < G; ++g) groups->values[g] = st.dict.value(cand_of[g]);
    for (size_t x = 0; x < n; ++x) {
        for (const auto& o : st.occ[x]) groups->occ[x].push_back(Occurrence{o.pos, gid_of[o.value]});
        for (ValueId v : st.W[x]) groups->postings[gid_of[v]].push_back(static_cast<ObjectId>(x));
    }
    // postings are ascending because x is scanned in ascending order

    std::unordered_map<uint64_t, uint32_t> edge_index;
    std::vector<std::pair<ObjectId, ObjectId>> ends;
    std::vector<EdgeAcc> acc;
    auto add_edge = [&](ObjectId a, ObjectId b, ValueId g, bool is_backbone) {
        if (a == b) throw ConsistencyError("self loop in group graph");
        uint64_t k = key(a, b);
        auto it = edge_index.find(k);
        uint32_t e;
        if (it == edge_index.end()) {
            e = static_cast<uint32_t>(ends.size());
            edge_index.emplace(k, e);
            ends.emplace_back(std::min(a, b), std::max(a, b));
            acc.emplace_back();
        } else {
            e = it->second;
        }
        acc[e].labels.push_back(g);
        if (is_backbone) acc[e].backbone = 1;
    };

    // EditANN-LN: per-group local K-NN candidate lists, computed in parallel over groups
    // (each group's result is deterministic, so the graph does not depend on the schedule)
    std::vector<std::vector<std::vector<Cand>>> lknn;
    if (p.nav_local && p.R > 0) {
        lknn.resize(G);
        std::vector<size_t> order(G);
        for (size_t g = 0; g < G; ++g) order[g] = g;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return groups->postings[a].size() > groups->postings[b].size() ||
                   (groups->postings[a].size() == groups->postings[b].size() && a < b);
        });
#pragma omp parallel for schedule(dynamic, 1)
        for (long long t = 0; t < static_cast<long long>(G); ++t) {
            const size_t g = order[t];
            lknn[g] = local_knn(ds, groups->postings[g], p.nav_k, p.nav_exact_limit);
        }
    }

    for (size_t g = 0; g < G; ++g) {
        const ValueId cv = cand_of[g];
        const auto& mem = groups->postings[g];  // ascending
        const size_t m = mem.size();
        GroupStats& gs = groups->stats[g];
        gs.size = static_cast<uint32_t>(m);
        auto local = [&](ObjectId y) -> size_t {
            return static_cast<size_t>(std::lower_bound(mem.begin(), mem.end(), y) - mem.begin());
        };
        // induced scaffold neighbors (id order, since scaffold lists are sorted by id)
        std::vector<std::vector<std::pair<ObjectId, float>>> ind(m);
        for (size_t i = 0; i < m; ++i)
            for (const auto& e : sc.adj[mem[i]])
                if (std::binary_search(st.W[e.nb].begin(), st.W[e.nb].end(), cv)) ind[i].emplace_back(e.nb, e.d);

        // ---- protected backbone: BFS spanning forest + representative chain ----
        std::vector<uint8_t> vis(m, 0);
        std::vector<ObjectId> reps;
        std::vector<size_t> q;
        for (size_t s = 0; s < m; ++s) {
            if (vis[s]) continue;
            reps.push_back(mem[s]);  // smallest id of its component (members scanned ascending)
            vis[s] = 1;
            q.assign(1, s);
            for (size_t h = 0; h < q.size(); ++h) {
                size_t u = q[h];
                for (const auto& nb : ind[u]) {
                    size_t v = local(nb.first);
                    if (vis[v]) continue;
                    vis[v] = 1;
                    q.push_back(v);
                    add_edge(mem[u], nb.first, static_cast<ValueId>(g), true);
                    ++gs.forest_edges;
                }
            }
        }
        gs.components = static_cast<uint32_t>(reps.size());
        std::sort(reps.begin(), reps.end(), [&](ObjectId a, ObjectId b) {
            float fa = ds.dim ? ds.v(a)[0] : 0.0f, fb = ds.dim ? ds.v(b)[0] : 0.0f;
            return fa < fb || (fa == fb && a < b);
        });
        for (size_t i = 1; i < reps.size(); ++i) {
            add_edge(reps[i - 1], reps[i], static_cast<ValueId>(g), true);
            ++gs.bridges;
        }

        // ---- navigation proposals ----
        if (p.R > 0) {
            for (size_t i = 0; i < m; ++i) {
                auto cands = p.nav_local ? lknn[g][i] : ind[i];
                std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                    return a.second < b.second || (a.second == b.second && a.first < b.first);
                });
                std::vector<ObjectId> sel;
                for (const auto& c : cands) {
                    if (sel.size() >= p.R) break;
                    bool ok = true;
                    for (ObjectId z : sel)
                        if (p.alpha * ds.score(z, c.first) <= c.second) { ok = false; break; }
                    if (ok) sel.push_back(c.first);
                }
                for (ObjectId v : sel) {
                    add_edge(mem[i], v, static_cast<ValueId>(g), false);
                    ++gs.nav_proposals;
                }
            }
        }

        // ---- portal: highest degree in G_v[V_g], ties by smallest id ----
        size_t best = 0;
        for (size_t i = 1; i < m; ++i)
            if (ind[i].size() > ind[best].size()) best = i;  // strict: ascending scan keeps the smaller id
        groups->portal[g] = mem[best];
    }

    // ---- finalize physical edges ----
    const size_t E = ends.size();
    graph->eu.resize(E);
    graph->ev.resize(E);
    graph->backbone.resize(E);
    graph->label_off.assign(E + 1, 0);
    graph->labels.clear();
    for (size_t e = 0; e < E; ++e) {
        graph->eu[e] = ends[e].first;
        graph->ev[e] = ends[e].second;
        graph->backbone[e] = acc[e].backbone;
        auto& L = acc[e].labels;
        std::sort(L.begin(), L.end());
        L.erase(std::unique(L.begin(), L.end()), L.end());
        graph->labels.insert(graph->labels.end(), L.begin(), L.end());
        graph->label_off[e + 1] = graph->labels.size();
    }
    std::vector<std::vector<std::pair<ObjectId, uint32_t>>> lists(n);
    for (size_t e = 0; e < E; ++e) {
        lists[ends[e].first].emplace_back(ends[e].second, static_cast<uint32_t>(e));
        lists[ends[e].second].emplace_back(ends[e].first, static_cast<uint32_t>(e));
    }
    graph->adj_off.assign(n + 1, 0);
    graph->adj_nb.clear();
    graph->adj_edge.clear();
    for (size_t x = 0; x < n; ++x) {
        auto& L = lists[x];
        std::sort(L.begin(), L.end());
        for (const auto& pr : L) {
            graph->adj_nb.push_back(pr.first);
            graph->adj_edge.push_back(pr.second);
        }
        graph->adj_off[x + 1] = graph->adj_nb.size();
    }

    graph->has_certificates = false;
    graph->delta.clear();
}

void compute_certificates(const Dataset& ds, SharedGraph* graph) {
    const size_t E = graph->num_edges();
    graph->delta.assign(E, 0);
#pragma omp parallel for schedule(dynamic, 256)
    for (long long e = 0; e < static_cast<long long>(E); ++e)
        graph->delta[e] = edit_distance(ds.str[graph->eu[e]], ds.str[graph->ev[e]]);  // full DP, exact
    graph->has_certificates = true;
}

PerGroupAdjacency build_per_group_adjacency(const GroupIndex& groups, const SharedGraph& graph) {
    const size_t n = graph.adj_off.size() - 1;
    if (groups.occ.size() != n) throw std::runtime_error("per-group adjacency: occurrence lists missing");
    PerGroupAdjacency P;
    P.has_certificates = graph.has_certificates;
    P.obj_off.assign(n + 1, 0);
    P.slot_off.push_back(0);
    std::vector<ValueId> gs;
    for (size_t u = 0; u < n; ++u) {
        gs.clear();
        for (const auto& o : groups.occ[u]) gs.push_back(o.value);
        std::sort(gs.begin(), gs.end());
        gs.erase(std::unique(gs.begin(), gs.end()), gs.end());
        for (const ValueId g : gs) {
            for (uint64_t a = graph.adj_off[u]; a < graph.adj_off[u + 1]; ++a) {
                const uint32_t e = graph.adj_edge[a];
                if (!std::binary_search(graph.labels.begin() + graph.label_off[e],
                                        graph.labels.begin() + graph.label_off[e + 1], g))
                    continue;
                P.nb.push_back(graph.adj_nb[a]);
                if (P.has_certificates) P.delta.push_back(graph.delta[e]);
            }
            P.slot_group.push_back(g);
            P.slot_off.push_back(P.nb.size());
        }
        P.obj_off[u + 1] = P.slot_group.size();
    }
    return P;
}

}  // namespace editann
