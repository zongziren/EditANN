#include "witness.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>

namespace editann {

ValueId ValueDict::intern(const U32& s) {
    auto it = map_.find(s);
    if (it != map_.end()) return it->second;
    ValueId id = static_cast<ValueId>(vals_.size());
    map_.emplace(s, id);
    vals_.push_back(s);
    return id;
}

ValueId ValueDict::find(const U32& s) const {
    auto it = map_.find(s);
    return it == map_.end() ? kNoValue : it->second;
}

int WitnessState::index_of(ObjectId y, ValueId g) const {
    const auto& w = W[y];
    auto it = std::lower_bound(w.begin(), w.end(), g);
    if (it == w.end() || *it != g) return -1;
    return static_cast<int>(it - w.begin());
}

std::vector<ValueId> position_values(const WitnessState& st, const U32& s) {
    std::vector<ValueId> out;
    if (s.size() < st.ell) return out;
    out.reserve(s.size() - st.ell + 1);
    for (size_t p = 0; p + st.ell <= s.size(); ++p) out.push_back(st.dict.find(s.substr(p, st.ell)));
    return out;
}

// True when every selection of b disjoint occurrences of s has the same distinct values: the
// occurrences are forced (|s| = b * ell), or every position holds the same value.
static bool fixed_values(const WitnessState& st, const U32& s) {
    if (s.size() == static_cast<size_t>(st.b) * st.ell) return true;
    const auto pv = position_values(st, s);
    return std::all_of(pv.begin(), pv.end(), [&](ValueId v) { return v == pv[0]; });
}

std::vector<uint32_t> select_disjoint(const std::vector<double>& cost, uint32_t ell, uint32_t b) {
    const size_t M = cost.size();
    const double INF = std::numeric_limits<double>::infinity();
    // D[i][r], i = number of leading occurrences considered (0..M)
    std::vector<double> D((M + 1) * (b + 1), INF);
    auto at = [&](size_t i, size_t r) -> double& { return D[i * (b + 1) + r]; };
    for (size_t i = 0; i <= M; ++i) at(i, 0) = 0.0;
    for (size_t i = 1; i <= M; ++i) {
        size_t pred = i > ell ? i - ell : 0;
        for (size_t r = 1; r <= b; ++r) {
            double skip = at(i - 1, r);
            double take = at(pred, r - 1) == INF ? INF : at(pred, r - 1) + cost[i - 1];
            at(i, r) = take < skip ? take : skip;  // ties keep "skip"
        }
    }
    if (at(M, b) == INF) throw std::runtime_error("select_disjoint: no feasible selection");
    std::vector<uint32_t> pos;
    size_t i = M, r = b;
    while (r > 0) {
        if (i == 0) throw std::logic_error("select_disjoint: backtrack failure");
        if (at(i, r) == at(i - 1, r)) {
            --i;
        } else {
            pos.push_back(static_cast<uint32_t>(i - 1));
            i = i > ell ? i - ell : 0;
            --r;
        }
    }
    std::reverse(pos.begin(), pos.end());
    return pos;
}

namespace {

std::vector<ValueId> distinct_values(const std::vector<Occurrence>& O) {
    std::vector<ValueId> v;
    v.reserve(O.size());
    for (const auto& o : O) v.push_back(o.value);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// Labels every component of G_v[V_g] from scratch with fresh label nodes.
void recompute_group(WitnessState& st, const Scaffold& sc, ValueId g) {
    auto& mem = st.members[g];
    for (ObjectId y : mem) st.label[y][st.index_of(y, g)] = -1;
    uint32_t C = 0;
    std::vector<ObjectId> stack;
    for (ObjectId s : mem) {
        if (st.label[s][st.index_of(s, g)] != -1) continue;
        const int32_t lab = st.new_label();
        ++C;
        st.label[s][st.index_of(s, g)] = lab;
        stack.push_back(s);
        while (!stack.empty()) {
            ObjectId u = stack.back();
            stack.pop_back();
            for (const auto& e : sc.adj[u]) {
                int j = st.index_of(e.nb, g);
                if (j < 0 || st.label[e.nb][j] != -1) continue;
                st.label[e.nb][j] = lab;
                stack.push_back(e.nb);
            }
        }
    }
    st.comps[g] = C;
}

// Scratch for the interleaved BFS (per thread; the optimizer is sequential).
struct SplitScratch {
    std::vector<uint32_t> stamp;   // object -> epoch
    std::vector<uint32_t> owner;   // object -> search id
    uint32_t epoch = 0;
};
thread_local SplitScratch g_split;

// x has just been removed from group g (members/W already updated). Its
// former component may have split; nb = distinct former neighbors of x in V_g.
void split_after_removal(WitnessState& st, const Scaffold& sc, ValueId g, const std::vector<ObjectId>& nb) {
    if (nb.empty()) {  // x was an isolated component
        --st.comps[g];
        return;
    }
    if (nb.size() == 1) return;  // removing a leaf-like vertex cannot split
    SplitScratch& S = g_split;
    if (S.stamp.size() < st.W.size()) {
        S.stamp.assign(st.W.size(), 0);
        S.owner.assign(st.W.size(), 0);
        S.epoch = 0;
    }
    if (++S.epoch == 0) {
        std::fill(S.stamp.begin(), S.stamp.end(), 0);
        S.epoch = 1;
    }
    const size_t m = nb.size();
    std::vector<uint32_t> par(m);                    // union-find over searches
    for (size_t i = 0; i < m; ++i) par[i] = static_cast<uint32_t>(i);
    auto sfind = [&](uint32_t a) {
        while (par[a] != a) a = par[a] = par[par[a]];
        return a;
    };
    std::vector<std::vector<ObjectId>> queue(m), visited(m);
    std::vector<size_t> head(m, 0);
    std::vector<uint32_t> open(m, 1);                // per root: number of member searches with work left
    for (size_t i = 0; i < m; ++i) {
        S.stamp[nb[i]] = S.epoch;
        S.owner[nb[i]] = static_cast<uint32_t>(i);
        queue[i].push_back(nb[i]);
        visited[i].push_back(nb[i]);
    }
    size_t unfinished = m;  // roots with open > 0
    size_t roots = m;
    std::vector<uint8_t> finished_root(m, 0);
    while (unfinished > 1) {
        for (size_t i = 0; i < m && unfinished > 1; ++i) {
            if (head[i] >= queue[i].size()) continue;
            const ObjectId u = queue[i][head[i]++];
            for (const auto& e : sc.adj[u]) {
                const ObjectId v = e.nb;
                if (!st.has(v, g)) continue;
                if (S.stamp[v] == S.epoch) {
                    uint32_t ri = sfind(static_cast<uint32_t>(i)), rj = sfind(S.owner[v]);
                    if (ri != rj) {  // two searches met: same piece
                        par[rj] = ri;
                        open[ri] += open[rj];
                        --unfinished;
                        --roots;
                    }
                    continue;
                }
                S.stamp[v] = S.epoch;
                S.owner[v] = static_cast<uint32_t>(i);
                queue[i].push_back(v);
                visited[i].push_back(v);
            }
            if (head[i] >= queue[i].size()) {
                uint32_t r = sfind(static_cast<uint32_t>(i));
                if (--open[r] == 0) {
                    finished_root[r] = 1;
                    --unfinished;
                }
            }
        }
    }
    // The (at most one) unfinished root keeps the old label; if every root
    // finished, the first finished root keeps it. Every other finished root
    // is a separate component and gets a fresh label.
    int32_t keep = -1;
    for (size_t i = 0; i < m; ++i)
        if (sfind(static_cast<uint32_t>(i)) == i && !finished_root[i]) keep = static_cast<int32_t>(i);
    if (keep < 0)
        for (size_t i = 0; i < m; ++i)
            if (sfind(static_cast<uint32_t>(i)) == i) { keep = static_cast<int32_t>(i); break; }
    std::vector<int32_t> fresh(m, -1);
    for (size_t i = 0; i < m; ++i) {
        const uint32_t r = sfind(static_cast<uint32_t>(i));
        if (static_cast<int32_t>(r) == keep) continue;
        if (fresh[r] < 0) fresh[r] = st.new_label();
        for (ObjectId y : visited[i]) st.label[y][st.index_of(y, g)] = fresh[r];
    }
    st.comps[g] += static_cast<uint32_t>(roots - 1);
}

double rho(double c) { return c > 1 ? c - 1 : 0; }

}  // namespace

WitnessState init_witnesses(const Dataset& ds, const WitnessParams& p) {
    if (p.ell == 0) throw std::runtime_error("ell must be >= 1");
    WitnessState st;
    st.T = p.T;
    st.ell = p.ell;
    st.b = p.T + 1;
    const size_t n = ds.size();
    const size_t need = static_cast<size_t>(st.b) * st.ell;
    st.is_long.assign(n, 0);
    st.occ.assign(n, {});
    st.W.assign(n, {});
    st.label.assign(n, {});
    for (size_t x = 0; x < n; ++x) st.is_long[x] = ds.str[x].size() >= need ? 1 : 0;

    // candidate universe U: every length-ell substring of every long string
    for (size_t x = 0; x < n; ++x) {
        if (!st.is_long[x]) continue;
        const U32& s = ds.str[x];
        for (size_t q = 0; q + st.ell <= s.size(); ++q) st.dict.intern(s.substr(q, st.ell));
    }

    // f_g: number of long strings that contain g (a string counts once, however often g occurs in it)
    st.freq.assign(st.dict.size(), 0);
    std::vector<size_t> last(st.dict.size(), std::numeric_limits<size_t>::max());  // last object that counted the value
    for (size_t x = 0; x < n; ++x) {
        if (!st.is_long[x]) continue;
        const U32& s = ds.str[x];
        for (size_t q = 0; q + st.ell <= s.size(); ++q) {
            const ValueId v = st.dict.find(s.substr(q, st.ell));
            if (last[v] != x) { last[v] = x; ++st.freq[v]; }
        }
    }

    for (size_t x = 0; x < n; ++x) {
        if (!st.is_long[x]) continue;
        const U32& s = ds.str[x];
        std::vector<uint32_t> starts(st.b);
        if (p.init == "freq") {
            // the selection DP with the cost of the load term alone
            std::vector<double> cost(s.size() - st.ell + 1);
            for (size_t q = 0; q < cost.size(); ++q) cost[q] = st.freq[st.dict.find(s.substr(q, st.ell))];
            starts = select_disjoint(cost, st.ell, st.b);
        } else if (p.init == "fixed") {
            for (uint32_t i = 0; i < st.b; ++i) starts[i] = i * st.ell;
        } else if (p.init == "random") {
            const size_t slack = s.size() - need;
            std::mt19937_64 rng(p.seed ^ (0x9E3779B97F4A7C15ull * (x + 1)));
            std::uniform_int_distribution<size_t> pick(0, slack);
            std::vector<size_t> r(st.b);
            for (auto& v : r) v = pick(rng);
            std::sort(r.begin(), r.end());
            for (uint32_t i = 0; i < st.b; ++i) starts[i] = static_cast<uint32_t>(r[i] + i * st.ell);
        } else {
            throw std::runtime_error("unknown witness init '" + p.init + "'");
        }
        for (uint32_t pos : starts) st.occ[x].push_back(Occurrence{pos, st.dict.find(s.substr(pos, st.ell))});
    }
    return st;
}

void rebuild_groups(WitnessState& st, const Scaffold& sc) {
    st.members.assign(st.dict.size(), {});
    st.comps.assign(st.dict.size(), 0);
    st.uf.clear();
    st.mpos.assign(st.occ.size(), {});
    for (size_t x = 0; x < st.occ.size(); ++x) {
        st.W[x] = distinct_values(st.occ[x]);
        st.label[x].assign(st.W[x].size(), -1);
        st.mpos[x].resize(st.W[x].size());
        for (size_t j = 0; j < st.W[x].size(); ++j) {
            auto& mem = st.members[st.W[x][j]];
            st.mpos[x][j] = static_cast<uint32_t>(mem.size());
            mem.push_back(static_cast<ObjectId>(x));
        }
    }
    if (st.track_components) {
        const auto t0 = std::chrono::steady_clock::now();
        for (ValueId g = 0; g < st.members.size(); ++g)
            if (!st.members[g].empty()) recompute_group(st, sc, g);
        st.t_components += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

double cached_connection_term(const WitnessState& st, double lambda_c) {
    double c = 0;
    for (size_t g = 0; g < st.comps.size(); ++g)
        if (!st.members[g].empty()) c += lambda_c * rho(static_cast<double>(st.comps[g]));
    return c;
}

ObjectiveTerms global_objective(const WitnessState& st, const Scaffold& sc, const WitnessParams& p) {
    ObjectiveTerms t;
    const size_t n = st.W.size();
    for (size_t x = 0; x < n; ++x) {
        for (const auto& e : sc.adj[x]) {
            if (e.nb <= x) continue;  // each undirected scaffold pair once
            const auto& a = st.W[x];
            const auto& b = st.W[e.nb];
            size_t i = 0, j = 0, inter = 0;
            while (i < a.size() && j < b.size()) {
                if (a[i] < b[j]) ++i;
                else if (b[j] < a[i]) ++j;
                else { ++inter; ++i; ++j; }
            }
            if (e.h) t.good -= p.lambda_g * e.w * static_cast<double>(inter);
            else t.bad += p.lambda_b * e.w * static_cast<double>(inter);
        }
    }
    // groups and their components, recomputed from scratch
    std::vector<std::vector<ObjectId>> mem(st.dict.size());
    for (size_t x = 0; x < n; ++x)
        for (ValueId g : st.W[x]) mem[g].push_back(static_cast<ObjectId>(x));
    std::vector<uint32_t> seen(n, 0);
    uint32_t epoch = 0;
    for (ValueId g = 0; g < mem.size(); ++g) {
        if (mem[g].empty()) continue;
        double ng = static_cast<double>(mem[g].size());
        t.load += p.lambda_f * static_cast<double>(st.freq[g]) * ng;
        ++epoch;
        uint32_t C = 0;
        std::vector<ObjectId> stack;
        for (ObjectId s : mem[g]) {
            if (seen[s] == epoch) continue;
            ++C;
            seen[s] = epoch;
            stack.push_back(s);
            while (!stack.empty()) {
                ObjectId u = stack.back();
                stack.pop_back();
                for (const auto& e : sc.adj[u]) {
                    if (seen[e.nb] == epoch) continue;
                    if (!std::binary_search(st.W[e.nb].begin(), st.W[e.nb].end(), g)) continue;
                    seen[e.nb] = epoch;
                    stack.push_back(e.nb);
                }
            }
        }
        t.conn += p.lambda_c * rho(C);
    }
    return t;
}

std::unordered_map<ValueId, double> marginal_costs(const WitnessState& st, const Scaffold& sc,
                                                   const WitnessParams& p, ObjectId x,
                                                   const std::vector<ValueId>& pos_values) {
    if (!st.W[x].empty()) throw ConsistencyError("marginal_costs called outside the removed-x state");
    // distinct candidate values of x
    std::unordered_map<ValueId, size_t> slot;
    std::vector<ValueId> cand;
    for (ValueId g : pos_values) {
        if (g == kNoValue) throw ConsistencyError("candidate value missing from dictionary");
        if (slot.emplace(g, cand.size()).second) cand.push_back(g);
    }
    std::vector<double> pair(cand.size(), 0.0);
    std::vector<std::vector<int32_t>> touched(cand.size());
    for (const auto& e : sc.adj[x]) {
        // a_xy = w_xy [lambda_b (1 - h_xy) - lambda_g h_xy]
        const double a = e.w * (p.lambda_b * (e.h ? 0.0 : 1.0) - p.lambda_g * (e.h ? 1.0 : 0.0));
        const auto& wy = st.W[e.nb];
        for (size_t j = 0; j < wy.size(); ++j) {
            auto it = slot.find(wy[j]);
            if (it == slot.end()) continue;
            pair[it->second] += a;
            if (st.track_components) touched[it->second].push_back(st.find(st.label[e.nb][j]));
        }
    }
    std::unordered_map<ValueId, double> cost;
    cost.reserve(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        const ValueId g = cand[i];
        double c = pair[i] + p.lambda_f * static_cast<double>(st.freq[g]);
        if (p.lambda_c != 0.0) {
            if (!st.track_components) throw ConsistencyError("lambda_c != 0 requires component tracking");
            auto& t = touched[i];
            std::sort(t.begin(), t.end());
            t.erase(std::unique(t.begin(), t.end()), t.end());
            const double C = static_cast<double>(st.comps[g]);
            c += p.lambda_c * (rho(C + 1.0 - static_cast<double>(t.size())) - rho(C));
        }
        cost.emplace(g, c);
    }
    return cost;
}

double assignment_cost(const std::vector<Occurrence>& O, const std::unordered_map<ValueId, double>& c) {
    double s = 0.0;
    for (ValueId g : distinct_values(O)) s += c.at(g);  // each distinct value charged once, ascending id order
    return s;
}

void remove_object(WitnessState& st, const Scaffold& sc, ObjectId x) {
    const std::vector<ValueId> old = st.W[x];
    const std::vector<uint32_t> pos = st.mpos[x];
    for (size_t j = 0; j < old.size(); ++j) {
        auto& mem = st.members[old[j]];
        const uint32_t p = pos[j];
        if (p >= mem.size() || mem[p] != x) throw ConsistencyError("member list out of sync");
        const ObjectId moved = mem.back();
        mem[p] = moved;
        mem.pop_back();
        if (moved != x) st.mpos[moved][st.index_of(moved, old[j])] = p;
    }
    st.W[x].clear();
    st.label[x].clear();
    st.mpos[x].clear();
    if (st.track_components) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ObjectId> nb;
        for (ValueId g : old) {
            nb.clear();
            for (const auto& e : sc.adj[x])
                if (st.has(e.nb, g)) nb.push_back(e.nb);  // scaffold lists have no duplicates
            split_after_removal(st, sc, g, nb);
        }
        st.t_components += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

void insert_object(WitnessState& st, const Scaffold& sc, ObjectId x, const std::vector<Occurrence>& O) {
    if (!st.W[x].empty()) throw ConsistencyError("insert_object on an object that is still inserted");
    st.occ[x] = O;
    st.W[x] = distinct_values(O);
    st.label[x].assign(st.W[x].size(), -1);
    st.mpos[x].resize(st.W[x].size());
    for (size_t j = 0; j < st.W[x].size(); ++j) {
        auto& mem = st.members[st.W[x][j]];
        st.mpos[x][j] = static_cast<uint32_t>(mem.size());
        mem.push_back(x);
    }
    if (!st.track_components) return;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> roots;
    for (size_t j = 0; j < st.W[x].size(); ++j) {
        const ValueId g = st.W[x][j];
        roots.clear();
        for (const auto& e : sc.adj[x]) {
            const int k = st.index_of(e.nb, g);
            if (k >= 0) roots.push_back(st.find(st.label[e.nb][k]));
        }
        std::sort(roots.begin(), roots.end());
        roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
        if (roots.empty()) {
            st.label[x][j] = st.new_label();
            ++st.comps[g];
        } else {
            for (size_t i = 1; i < roots.size(); ++i) st.uf[roots[i]] = roots[0];  // merge touched components
            st.label[x][j] = roots[0];
            st.comps[g] -= static_cast<uint32_t>(roots.size() - 1);
        }
    }
    st.t_components += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<PassLog> optimize_witnesses(WitnessState& st, const Scaffold& sc, const WitnessParams& p,
                                        bool log_objective, const Dataset& ds) {
    std::vector<PassLog> logs;
    const size_t n = st.occ.size();
    for (uint32_t s = 1; s <= p.passes; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        if (st.track_components) rebuild_groups(st, sc);  // compacts the union-find label space
        PassLog lg;
        lg.pass = s;
        bool changed = false;
        for (size_t xi = 0; xi < n; ++xi) {  // fixed order: ascending object id
            if (!st.is_long[xi]) continue;
            const ObjectId x = static_cast<ObjectId>(xi);
            // Every proposal of such an object has the values it already holds, so J_new = J_old and
            // the update would be rejected; skipping it avoids the removal and reinsertion.
            if (fixed_values(st, ds.str[x])) {
                ++lg.rejected;
                continue;
            }
            const std::vector<Occurrence> old = st.occ[x];
            double J_before = 0.0;
            if (p.verify_each_update) J_before = global_objective(st, sc, p).total();

            remove_object(st, sc, x);
            const auto pv = position_values(st, ds.str[x]);
            const auto c = marginal_costs(st, sc, p, x, pv);
            std::vector<double> pos_cost(pv.size());
            for (size_t i = 0; i < pv.size(); ++i) pos_cost[i] = c.at(pv[i]);
            const auto starts = select_disjoint(pos_cost, st.ell, st.b);
            std::vector<Occurrence> prop;
            for (uint32_t q : starts) prop.push_back(Occurrence{q, pv[q]});

            const double J_old = assignment_cost(old, c);
            const double J_new = assignment_cost(prop, c);
            const bool accept = J_new < J_old - p.accept_eps * (1.0 + std::fabs(J_old));
            if (accept) {
                changed = true;
                ++lg.accepted;
                insert_object(st, sc, x, prop);
                if (p.verify_each_update) {
                    const double J_after = global_objective(st, sc, p).total();
                    const double expect = J_new - J_old;
                    if (!(J_after < J_before) || std::fabs((J_after - J_before) - expect) > 1e-6 * (1 + std::fabs(J_before)))
                        throw ConsistencyError("accepted update did not decrease the global objective by J_new - J_old");
                }
            } else {
                ++lg.rejected;
                insert_object(st, sc, x, old);
            }
            if (p.verify_each_update && st.track_components) {
                const double scratch = global_objective(st, sc, p).conn;
                if (std::fabs(scratch - cached_connection_term(st, p.lambda_c)) > 1e-9)
                    throw ConsistencyError("cached component counts disagree with a from-scratch recount");
            }
        }
        lg.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (log_objective) lg.objective_after = global_objective(st, sc, p).total();
        logs.push_back(lg);
        if (!changed) break;
    }
    return logs;
}

}  // namespace editann
