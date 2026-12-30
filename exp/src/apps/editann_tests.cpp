// editann_tests -- correctness tests for the EditANN implementation.
//
// Every query-level test compares against oracle::topk, which uses its own
// naive full-table edit distance and a full scan; it shares no filtering
// code with the index.
//
// Usage: editann_tests [--quick] [--seed S]

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ed_pre.h"
#include "acorn_bl.h"
#include "hnsw_pf.h"
#include "lsh_bl.h"
#include "ge_entry.h"
#include "nav_dist.h"
#include "edit_distance.h"
#include "eval.h"
#include "index.h"
#include "io.h"
#include "oracle.h"
#include "query.h"

using namespace editann;

static int g_fail = 0, g_checks = 0;
static std::string g_section;

#define CHECK(cond)                                                                            \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            ++g_fail;                                                                          \
            if (g_fail <= 40) std::fprintf(stderr, "  FAIL [%s] %s:%d: %s\n", g_section.c_str(), \
                                           __FILE__, __LINE__, #cond);                         \
        }                                                                                      \
    } while (0)

static U32 S(const char* s) { return utf8_decode(s); }

static void section(const char* name) {
    g_section = name;
    std::printf("[ %-44s ] ", name);
    std::fflush(stdout);
}
static void done(int fail_before) { std::printf("%s\n", g_fail == fail_before ? "ok" : "FAILED"); }

// ------------------------------------------------------------ data helpers

static U32 rand_string(std::mt19937_64& rng, size_t len, uint32_t alpha) {
    U32 s;
    std::uniform_int_distribution<uint32_t> c(0, alpha - 1);
    for (size_t i = 0; i < len; ++i) s.push_back(U'a' + c(rng));
    return s;
}

static U32 mutate(std::mt19937_64& rng, U32 s, uint32_t edits, uint32_t alpha) {
    std::uniform_int_distribution<uint32_t> c(0, alpha - 1);
    for (uint32_t e = 0; e < edits; ++e) {
        int op = static_cast<int>(rng() % 3);
        if (s.empty()) op = 1;
        size_t p = s.empty() ? 0 : rng() % s.size();
        if (op == 0) s[p] = U'a' + c(rng);
        else if (op == 1) s.insert(s.begin() + (s.empty() ? 0 : rng() % (s.size() + 1)), U'a' + c(rng));
        else s.erase(s.begin() + p);
    }
    return s;
}

struct GenSpec {
    size_t n = 200;
    size_t dim = 4;
    uint32_t alpha = 3;
    size_t min_len = 0, max_len = 14;
    size_t families = 12;    // strings are mutations of a few seeds (creates near neighbors)
    double dup_vec = 0.1;    // probability of copying an earlier vector exactly (distance ties)
    double dup_str = 0.1;    // probability of copying an earlier string exactly
    Metric metric = Metric::L2;
};

static Dataset gen_dataset(std::mt19937_64& rng, const GenSpec& g) {
    Dataset ds;
    ds.dim = g.dim;
    ds.metric = g.metric;
    std::vector<U32> seeds;
    std::uniform_int_distribution<size_t> L(g.min_len, g.max_len);
    for (size_t f = 0; f < g.families; ++f) seeds.push_back(rand_string(rng, L(rng), g.alpha));
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::normal_distribution<float> N(0.0f, 1.0f);
    for (size_t i = 0; i < g.n; ++i) {
        std::vector<float> v(g.dim);
        U32 s;
        if (i > 0 && U(rng) < g.dup_vec) {
            size_t j = rng() % i;
            v.assign(ds.v(static_cast<ObjectId>(j)), ds.v(static_cast<ObjectId>(j)) + g.dim);
        } else {
            for (auto& x : v) x = std::round(N(rng) * 4.0f) / 4.0f;  // coarse grid -> more exact ties
        }
        if (i > 0 && U(rng) < g.dup_str) s = ds.str[rng() % i];
        else s = mutate(rng, seeds[rng() % seeds.size()], static_cast<uint32_t>(rng() % 4), g.alpha);
        if (s.size() > g.max_len + 4) s.resize(g.max_len + 4);
        ds.add(v, s);
    }
    return ds;
}

static std::vector<Query> gen_queries(std::mt19937_64& rng, const Dataset& ds, size_t nq,
                                      const std::vector<uint32_t>& taus, uint32_t k, uint32_t alpha,
                                      bool with_exclusion) {
    std::vector<Query> qs;
    std::normal_distribution<float> N(0.0f, 1.0f);
    for (size_t i = 0; i < nq; ++i) {
        Query q;
        q.tau = taus[i % taus.size()];
        q.k = k;
        q.v.resize(ds.dim);
        if (ds.size() && i % 3 == 0) {  // database-derived query
            ObjectId src = static_cast<ObjectId>(rng() % ds.size());
            q.s = mutate(rng, ds.str[src], static_cast<uint32_t>(rng() % 3), alpha);
            for (size_t d = 0; d < ds.dim; ++d) q.v[d] = ds.v(src)[d];
            if (with_exclusion) q.exclude_id = src;
        } else {
            for (auto& x : q.v) x = std::round(N(rng) * 4.0f) / 4.0f;
            q.s = ds.size() ? mutate(rng, ds.str[rng() % ds.size()], static_cast<uint32_t>(rng() % 4), alpha)
                            : rand_string(rng, rng() % 8, alpha);
        }
        qs.push_back(q);
    }
    return qs;
}

static bool same_hits(const std::vector<Hit>& a, const std::vector<Hit>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].dist != b[i].dist) return false;
    return true;
}

static bool legal_answer(const Dataset& ds, const Query& q, const std::vector<Hit>& r) {
    if (r.size() > q.k) return false;
    std::set<ObjectId> seen;
    for (size_t i = 0; i < r.size(); ++i) {
        const Hit& h = r[i];
        if (h.id >= ds.size() || static_cast<int64_t>(h.id) == q.exclude_id) return false;
        if (!seen.insert(h.id).second) return false;
        if (oracle::naive_edit_distance(ds.str[h.id], q.s) > q.tau) return false;
        if (h.dist != ds.score_to(h.id, q.v.data())) return false;
        if (i && hit_less(h, r[i - 1])) return false;
    }
    return true;
}

// ------------------------------------------------------------------- tests

static void test_utf8_and_ed(std::mt19937_64& rng) {
    int f0 = g_fail;
    section("UTF-8 code points / edit distance");
    CHECK(S("日本").size() == 2);
    CHECK(edit_distance(S("日本"), S("日木")) == 1);  // 1 code point, not 3 bytes
    CHECK(edit_distance(S("ab"), S("ba")) == 2);      // no transposition
    CHECK(edit_distance(S(""), S("abc")) == 3);
    CHECK(utf8_encode(S("héllo €𝄞")) == std::string("héllo €𝄞"));
    bool threw = false;
    try { utf8_decode(std::string("\xC3\x28", 2)); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { utf8_decode(std::string("\xED\xA0\x80", 3)); } catch (const std::exception&) { threw = true; }  // surrogate
    CHECK(threw);
    threw = false;
    try { utf8_decode(std::string("\xC0\xAF", 2)); } catch (const std::exception&) { threw = true; }  // overlong
    CHECK(threw);
    for (int it = 0; it < 4000; ++it) {
        U32 a = rand_string(rng, rng() % 10, 3), b = rand_string(rng, rng() % 10, 3);
        uint32_t e = oracle::naive_edit_distance(a, b);
        CHECK(edit_distance(a, b) == e);
        for (uint32_t t = 0; t <= 5; ++t) {
            uint32_t w = edit_distance_within(a, b, t);
            CHECK(e <= t ? w == e : w == t + 1);
        }
    }
    done(f0);
}

static void test_select_disjoint(std::mt19937_64& rng) {
    int f0 = g_fail;
    section("disjoint-occurrence DP: exactly b disjoint, optimal");
    for (int it = 0; it < 3000; ++it) {
        uint32_t ell = 1 + rng() % 3, b = 1 + rng() % 3;
        size_t len = b * ell + rng() % 6;
        size_t M = len - ell + 1;
        std::vector<double> c(M);
        for (auto& x : c) x = static_cast<double>(static_cast<int>(rng() % 9) - 4) * 0.5;
        auto pos = select_disjoint(c, ell, b);
        CHECK(pos.size() == b);
        double got = 0;
        for (size_t i = 0; i < pos.size(); ++i) {
            got += c[pos[i]];
            if (i) CHECK(pos[i] >= pos[i - 1] + ell);
            CHECK(pos[i] < M);
        }
        // brute force over all subsets of size b
        double best = 1e300;
        std::function<void(size_t, uint32_t, double)> rec = [&](size_t from, uint32_t left, double acc) {
            if (left == 0) { best = std::min(best, acc); return; }
            for (size_t p = from; p < M; ++p) rec(p + ell, left - 1, acc + c[p]);
        };
        rec(0, b, 0.0);
        CHECK(std::abs(got - best) < 1e-9);
    }
    bool threw = false;
    try { select_disjoint(std::vector<double>(2, 0.0), 2, 2); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    done(f0);
}

// Paper Figure 3: T=1, ell=2, every weight 1, w=0.5.
static void test_figure3() {
    int f0 = g_fail;
    section("Figure 3 objective and marginal update");
    Dataset ds;
    ds.dim = 1;
    ds.add({0.f}, S("ACGTTCTG"));   // x1
    ds.add({1.f}, S("ATCGTTCTG"));  // x2: W={AT,CG}
    ds.add({2.f}, S("AGCGTTCTG"));  // x3: W={AG,CG}
    ds.add({3.f}, S("ACCAACCA"));   // x4: W={AC,AA}
    WitnessParams p;
    p.T = 1; p.ell = 2;
    p.lambda_g = 1; p.lambda_b = 1; p.lambda_c = 1; p.lambda_f = 1;
    WitnessState st = init_witnesses(ds, p);
    CHECK(st.b == 2);
    for (int x = 0; x < 4; ++x) CHECK(st.is_long[x]);
    CHECK(edit_distance(ds.str[0], ds.str[1]) == 1 && edit_distance(ds.str[0], ds.str[2]) == 1);
    CHECK(edit_distance(ds.str[0], ds.str[3]) > 1);
    Scaffold sc = scaffold_from_edges(4, {{0, 1, 0.5f, 1}, {0, 2, 0.5f, 1}, {0, 3, 0.5f, 0}});
    auto occ = [&](uint32_t pos, const char* v) { return Occurrence{pos, st.dict.find(S(v))}; };
    st.occ[1] = {occ(0, "AT"), occ(2, "CG")};
    st.occ[2] = {occ(0, "AG"), occ(2, "CG")};
    st.occ[3] = {occ(0, "AC"), occ(3, "AA")};
    std::vector<Occurrence> old = {occ(0, "AC"), occ(6, "TG")}, nw = {occ(1, "CG"), occ(6, "TG")};
    st.occ[0] = old;
    st.track_components = true;
    rebuild_groups(st, sc);
    auto t = global_objective(st, sc, p);
    CHECK(std::abs(t.good - 0.0) < 1e-12);
    CHECK(std::abs(t.bad - 0.5) < 1e-12);
    CHECK(std::abs(t.load - 16.0) < 1e-12);
    CHECK(std::abs(t.conn - 1.0) < 1e-12);
    CHECK(std::abs(t.total() - 17.5) < 1e-12);

    remove_object(st, sc, 0);
    auto pv = position_values(st, ds.str[0]);
    auto c = marginal_costs(st, sc, p, 0, pv);
    double d = assignment_cost(nw, c) - assignment_cost(old, c);
    CHECK(std::abs(d - (-1.5)) < 1e-12);
    insert_object(st, sc, 0, nw);
    t = global_objective(st, sc, p);
    CHECK(std::abs(t.good + 1.0) < 1e-12);
    CHECK(std::abs(t.bad - 0.0) < 1e-12);
    CHECK(std::abs(t.load - 17.0) < 1e-12);
    CHECK(std::abs(t.conn - 0.0) < 1e-12);
    CHECK(std::abs(t.total() - 16.0) < 1e-12);
    done(f0);
}

// Random scaffold over the long objects of ds.
static Scaffold random_scaffold(std::mt19937_64& rng, const Dataset& ds, const WitnessState& st, double p_edge,
                                uint32_t T) {
    std::vector<ManualEdge> E;
    std::uniform_real_distribution<float> U(0.05f, 1.0f);
    for (size_t a = 0; a < ds.size(); ++a)
        for (size_t b = a + 1; b < ds.size(); ++b)
            if (st.is_long[a] && st.is_long[b] && std::uniform_real_distribution<double>(0, 1)(rng) < p_edge)
                E.push_back({static_cast<ObjectId>(a), static_cast<ObjectId>(b), U(rng),
                             static_cast<uint8_t>(edit_distance(ds.str[a], ds.str[b]) <= T)});
    return scaffold_from_edges(ds.size(), E);
}

// J_x(O) must equal the exact change of the global objective,
// including duplicate values and the connection term.
static void test_marginals(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("marginal costs == global objective delta");
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 30 + rng() % 30;
        g.alpha = 2 + rng() % 2;
        g.min_len = 4; g.max_len = 12;
        g.families = 4;
        Dataset ds = gen_dataset(rng, g);
        WitnessParams p;
        p.T = rng() % 3;
        p.ell = 1 + rng() % 2;
        p.init = r % 3 == 0 ? "freq" : r % 3 == 1 ? "random" : "fixed";
        p.seed = rng();
        p.lambda_g = 0.5 + (rng() % 4) * 0.5;
        p.lambda_b = (rng() % 4) * 0.5;
        p.lambda_f = (rng() % 3) * 0.1;
        p.lambda_c = (rng() % 3) * 0.7;
        WitnessState st = init_witnesses(ds, p);
        Scaffold sc = random_scaffold(rng, ds, st, (r % 3 == 0) ? 0.4 : 0.08, p.T);
        st.track_components = true;
        rebuild_groups(st, sc);
        for (int it = 0; it < 20; ++it) {
            ObjectId x = static_cast<ObjectId>(rng() % ds.size());
            if (!st.is_long[x]) continue;
            const auto old = st.occ[x];
            remove_object(st, sc, x);
            const double J0 = global_objective(st, sc, p).total();
            auto pv = position_values(st, ds.str[x]);
            auto c = marginal_costs(st, sc, p, x, pv);
            // a random valid assignment of exactly b disjoint occurrences
            std::vector<double> rc(pv.size());
            for (auto& v : rc) v = std::uniform_real_distribution<double>(-1, 1)(rng);
            auto pos = select_disjoint(rc, st.ell, st.b);
            std::vector<Occurrence> O;
            for (auto q : pos) O.push_back(Occurrence{q, pv[q]});
            insert_object(st, sc, x, O);
            const double J1 = global_objective(st, sc, p).total();
            CHECK(std::abs((J1 - J0) - assignment_cost(O, c)) < 1e-9);
            double load = 0;  // the load term, with f_g counted independently
            for (ValueId v = 0; v < st.members.size(); ++v) {
                if (st.members[v].empty()) continue;
                uint32_t d = 0;
                for (size_t y = 0; y < ds.size(); ++y) d += st.is_long[y] && ds.str[y].find(st.dict.value(v)) != U32::npos;
                load += p.lambda_f * d * static_cast<double>(st.members[v].size());
            }
            CHECK(std::abs(global_objective(st, sc, p).load - load) < 1e-9);
            CHECK(std::abs(cached_connection_term(st, p.lambda_c) - global_objective(st, sc, p).conn) < 1e-9);
            remove_object(st, sc, x);
            CHECK(std::abs(cached_connection_term(st, p.lambda_c) - global_objective(st, sc, p).conn) < 1e-9);
            insert_object(st, sc, x, old);
        }
    }
    done(f0);
}

static void test_optimizer(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("Algorithm 1: b disjoint, strict decrease");
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 40 + rng() % 40;
        g.alpha = 2 + rng() % 3;
        g.min_len = 3; g.max_len = 14;
        Dataset ds = gen_dataset(rng, g);
        WitnessParams p;
        p.T = rng() % 3;
        p.ell = 1 + rng() % 3;
        p.init = r % 3 == 0 ? "freq" : r % 3 == 1 ? "random" : "fixed";
        p.seed = rng();
        p.lambda_c = (r % 3 == 0) ? 0.0 : 1.0;
        p.verify_each_update = true;  // throws unless each accepted update strictly decreases J by J_new - J_old
        p.passes = 6;
        WitnessState st = init_witnesses(ds, p);
        Scaffold sc = random_scaffold(rng, ds, st, 0.1, p.T);
        st.track_components = p.lambda_c != 0.0;
        rebuild_groups(st, sc);
        const double J0 = global_objective(st, sc, p).total();
        bool ok = true;
        std::vector<PassLog> logs;
        try { logs = optimize_witnesses(st, sc, p, true, ds); } catch (const ConsistencyError& e) {
            ok = false;
            std::fprintf(stderr, "  %s\n", e.what());
        }
        CHECK(ok);
        const double J1 = global_objective(st, sc, p).total();
        CHECK(J1 <= J0 + 1e-12);
        double prev = J0;
        for (const auto& l : logs) {
            if (l.accepted) CHECK(l.objective_after < prev);
            prev = l.objective_after;
        }
        for (size_t x = 0; x < ds.size(); ++x) {
            if (!st.is_long[x]) { CHECK(st.occ[x].empty()); continue; }
            CHECK(st.occ[x].size() == st.b);
            for (size_t i = 0; i < st.occ[x].size(); ++i) {
                CHECK(st.dict.value(st.occ[x][i].value) == ds.str[x].substr(st.occ[x][i].pos, st.ell));
                if (i) CHECK(st.occ[x][i].pos >= st.occ[x][i - 1].pos + st.ell);
            }
        }
    }
    done(f0);
}

// Objects whose values cannot change are skipped by the optimizer: on a 1-NN chain of identical
// strings (T = 0, ell = 1) every object has a single choice, so one pass rejects all of them.
static void test_optimizer_fixed_values() {
    int f0 = g_fail;
    section("Algorithm 1: objects with a single choice");
    for (const char* s : {"a", "aaaa"}) {
        Dataset ds;
        ds.dim = 1;
        const size_t n = 4000;
        for (size_t i = 0; i < n; ++i) ds.add({static_cast<float>(i)}, S(s));
        WitnessParams p;
        p.T = 0;
        p.ell = 1;
        p.init = "fixed";
        p.passes = 3;
        WitnessState st = init_witnesses(ds, p);
        std::vector<ManualEdge> E;
        for (size_t i = 0; i + 1 < n; ++i) E.push_back({static_cast<ObjectId>(i), static_cast<ObjectId>(i + 1), 1.0f, 1});
        Scaffold sc = scaffold_from_edges(ds.size(), E);
        st.track_components = true;
        rebuild_groups(st, sc);
        const auto before = st.occ;
        const auto logs = optimize_witnesses(st, sc, p, false, ds);
        CHECK(logs.size() == 1 && logs[0].accepted == 0 && logs[0].rejected == n);
        bool same = true;
        for (size_t x = 0; x < n; ++x)
            for (size_t i = 0; i < st.occ[x].size(); ++i)
                same = same && st.occ[x][i].pos == before[x][i].pos && st.occ[x][i].value == before[x][i].value;
        CHECK(same);
    }
    done(f0);
}

// A ground-truth line truncated below min(k, |F_Q|) is detected instead of raising recall.
static void test_truncated_groundtruth() {
    int f0 = g_fail;
    section("evaluation: truncated ground-truth line");
    Dataset ds;
    ds.dim = 1;
    for (int i = 0; i < 4; ++i) ds.add({static_cast<float>(i)}, S("aaa"));
    Query q;
    q.s = S("aaa");
    q.v = {0.0f};
    q.tau = 0;
    q.k = 3;
    std::vector<Hit> res;
    for (const auto& h : oracle::topk(ds, q)) res.push_back(h);
    CHECK(res.size() == 3);
    auto full = evaluate(ds, q, res, {0, 1, 2});
    CHECK(full.outside_gt == 0 && full.recall == 1.0);
    auto cut = evaluate(ds, q, res, {0});
    CHECK(cut.outside_gt == 2);
    std::vector<Hit> one(res.begin(), res.begin() + 1);
    CHECK(evaluate(ds, q, one, {0, 1, 2}).recall < 0.34);
    done(f0);
}

// Lemma 3.1, exhaustively: every assignment of b disjoint occurrences, every
// query string within distance T -> some selected value occurs in s_q.
static void test_coverage_exhaustive() {
    int f0 = g_fail;
    section("Lemma 3.1 coverage (exhaustive, |Σ|=2)");
    auto all_strings = [](size_t len) {
        std::vector<U32> out;
        for (uint32_t m = 0; m < (1u << len); ++m) {
            U32 s;
            for (size_t i = 0; i < len; ++i) s.push_back((m >> i) & 1 ? U'b' : U'a');
            out.push_back(s);
        }
        return out;
    };
    std::vector<std::vector<U32>> by_len(12);
    for (size_t l = 0; l < 12; ++l) by_len[l] = all_strings(l);
    uint64_t cases = 0;
    for (uint32_t T = 0; T <= 2; ++T)
        for (uint32_t ell = 1; ell <= 3; ++ell) {
            const uint32_t b = T + 1;
            for (size_t L = b * ell; L <= std::min<size_t>(b * ell + 2, std::max<size_t>(8, b * ell)); ++L)
                for (const U32& x : by_len[L]) {
                    const size_t M = L - ell + 1;
                    std::vector<std::vector<uint32_t>> assigns;
                    std::vector<uint32_t> cur;
                    std::function<void(size_t)> rec = [&](size_t from) {
                        if (cur.size() == b) { assigns.push_back(cur); return; }
                        for (size_t p = from; p < M; ++p) { cur.push_back(static_cast<uint32_t>(p)); rec(p + ell); cur.pop_back(); }
                    };
                    rec(0);
                    for (size_t lq = L > T ? L - T : 0; lq <= std::min<size_t>(L + T, 11); ++lq)
                        for (const U32& q : by_len[lq]) {
                            const uint32_t e = oracle::naive_edit_distance(x, q);
                            if (e > T) continue;
                            for (const auto& a : assigns) {
                                bool hit = false;
                                for (uint32_t p : a)
                                    if (q.find(x.substr(p, ell)) != U32::npos) { hit = true; break; }
                                ++cases;
                                CHECK(hit);
                            }
                        }
                }
        }
    std::printf("(%llu cases) ", static_cast<unsigned long long>(cases));
    done(f0);
}

// Build pieces by hand so the scaffold is available for portal checks.
static void test_graph_invariants(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("graph construction: backbone, portals, labels");
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 60 + rng() % 100;
        g.alpha = 2 + rng() % 3;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = rng() % 3;
        bp.ell = 1 + rng() % 3;
        bp.graph.R = rng() % 4;
        bp.graph.alpha = 1.0f + (rng() % 3) * 0.2f;
        bp.graph.certificates = r % 2;
        bp.witness.optimize = r % 3 != 0;
        bp.scaffold.knn = 2 + rng() % 5;
        WitnessParams wp = bp.witness;
        wp.T = bp.T; wp.ell = bp.ell;
        WitnessState st = init_witnesses(ds, wp);
        Scaffold sc = random_scaffold(rng, ds, st, 0.05, bp.T);
        Index idx = build_index(ds, bp, &sc);
        bool ok = true;
        try { validate_index(idx, ds); } catch (const ConsistencyError& e) {
            ok = false;
            std::fprintf(stderr, "  %s\n", e.what());
        }
        CHECK(ok);
        // portal = highest degree in G_v[V_g], ties by smallest id; backbone size
        for (size_t gi = 0; gi < idx.groups.values.size(); ++gi) {
            const auto& V = idx.groups.postings[gi];
            auto in = [&](ObjectId y) { return std::binary_search(V.begin(), V.end(), y); };
            size_t best_deg = 0;
            ObjectId best = V[0];
            for (ObjectId x : V) {
                size_t d = 0;
                for (const auto& e : sc.adj[x]) d += in(e.nb);
                if (d > best_deg) { best_deg = d; best = x; }
            }
            CHECK(idx.groups.portal[gi] == best);
            const auto& gs = idx.groups.stats[gi];
            CHECK(gs.forest_edges + gs.bridges + 1 == gs.size);
            CHECK(gs.bridges + 1 == gs.components);
            CHECK(gs.nav_proposals <= static_cast<uint64_t>(bp.graph.R) * gs.size);
        }
        CHECK(idx.stats.physical_edges <= idx.stats.label_incidences);
        CHECK(idx.stats.memberships <= idx.stats.n_long * idx.b());
    }
    done(f0);
}

static Query mkq(const Dataset& ds, const char* s, std::vector<float> v, uint32_t tau, uint32_t k) {
    (void)ds;
    Query q;
    q.s = S(s);
    q.v = std::move(v);
    q.tau = tau;
    q.k = k;
    return q;
}

// Feasible target reachable only through infeasible vertices; group
// disconnected in the scaffold must be repaired by the bridge chain.
static void test_constructed_paths() {
    int f0 = g_fail;
    section("infeasible intermediates / bridge repair");
    {
        Dataset ds;
        ds.dim = 1;
        ds.add({0.0f}, S("zzaa"));  // 0 portal, infeasible
        ds.add({5.0f}, S("zzbb"));  // 1 infeasible intermediate
        ds.add({9.0f}, S("zzcx"));  // 2 feasible target (ED("zzcx","zzcy") = 1)
        ds.add({1.0f}, S("zzdd"));  // 3 infeasible leaf
        BuildParams bp;
        bp.T = 1; bp.ell = 2;
        bp.witness.optimize = false;
        bp.graph.R = 0;  // backbone only
        Scaffold sc = scaffold_from_edges(4, {{0, 1, 0.5f, 0}, {0, 3, 0.5f, 0}, {1, 2, 0.5f, 0}});
        Index idx = build_index(ds, bp, &sc);
        validate_index(idx, ds);
        Query q = mkq(ds, "zzcy", {0.0f}, 1, 10);
        QueryStats qs;
        auto r = editann_search(idx, ds, q, SearchParams{}, &qs);
        CHECK(r.size() == 1 && r[0].id == 2);
        CHECK(same_hits(r, oracle::topk(ds, q)));
        CHECK(qs.active_keys == 1);
        CHECK(qs.expanded == 4);
        // with a budget too small to pass the infeasible vertices, the target is missed but nothing illegal returned
        SearchParams sp;
        sp.budget = 2;
        auto r2 = editann_search(idx, ds, q, sp, &qs);
        CHECK(r2.empty());
        CHECK(qs.budget_exhausted);
    }
    {
        // group {0,1,2,3} with NO scaffold edges at all: 4 components, 3 bridges
        Dataset ds;
        ds.dim = 2;
        ds.add({3.0f, 0.0f}, S("qqab"));
        ds.add({1.0f, 0.0f}, S("qqcd"));
        ds.add({2.0f, 0.0f}, S("qqef"));
        ds.add({0.0f, 0.0f}, S("qqgh"));
        BuildParams bp;
        bp.T = 1; bp.ell = 2;
        bp.witness.optimize = false;
        Scaffold sc = scaffold_from_edges(4, {});
        Index idx = build_index(ds, bp, &sc);
        validate_index(idx, ds);
        ValueId g = idx.dict.at(S("qq"));
        CHECK(idx.groups.stats[g].components == 4);
        CHECK(idx.groups.stats[g].bridges == 3);
        CHECK(idx.groups.portal[g] == 0);  // all degrees 0 -> smallest id
        // chain order by first coordinate: 3(0.0) - 1(1.0) - 2(2.0) - 0(3.0)
        CHECK(idx.graph.num_edges() == 3);
        for (const char* t : {"qqab", "qqcd", "qqef", "qqgh"}) {
            Query q = mkq(ds, t, {0.0f, 0.0f}, 1, 10);
            auto r = editann_search(idx, ds, q, SearchParams{}, nullptr);
            CHECK(same_hits(r, oracle::topk(ds, q)));
        }
    }
    {
        // shared portal and shared physical edge across two active groups
        Dataset ds;
        ds.dim = 1;
        ds.add({0.0f}, S("aabb"));
        ds.add({1.0f}, S("aabb"));  // duplicate string
        ds.add({1.0f}, S("aabc"));  // duplicate vector -> tie with id 1, broken by id
        BuildParams bp;
        bp.T = 1; bp.ell = 2;
        bp.witness.optimize = false;
        Scaffold sc = scaffold_from_edges(3, {{0, 1, 0.5f, 1}, {0, 2, 0.5f, 1}});
        Index idx = build_index(ds, bp, &sc);
        validate_index(idx, ds);
        ValueId gaa = idx.dict.at(S("aa")), gbb = idx.dict.at(S("bb"));
        CHECK(idx.groups.portal[gaa] == 0 && idx.groups.portal[gbb] == 0);
        CHECK(idx.graph.num_edges() == 2);
        bool two_labels = false;
        for (size_t e = 0; e < idx.graph.num_edges(); ++e)
            if (idx.graph.eu[e] == 0 && idx.graph.ev[e] == 1)
                two_labels = idx.graph.label_off[e + 1] - idx.graph.label_off[e] == 2;
        CHECK(two_labels);
        Query q = mkq(ds, "aabb", {2.0f}, 1, 10);
        QueryStats qs;
        auto r = editann_search(idx, ds, q, SearchParams{}, &qs);
        CHECK(qs.distinct_portals == 1);
        CHECK(qs.discovered == 3);
        CHECK(r.size() == 3 && r[0].id == 1 && r[1].id == 2 && r[2].id == 0);
        CHECK(same_hits(r, oracle::topk(ds, q)));
    }
    done(f0);
}

struct Config {
    BuildParams bp;
    const char* name;
};

static std::vector<Config> configs(std::mt19937_64& rng) {
    std::vector<Config> c;
    auto base = [&]() {
        BuildParams b;
        b.scaffold.knn = 4 + rng() % 6;
        b.scaffold.seed = rng();
        b.witness.seed = rng();
        return b;
    };
    { auto b = base(); b.T = 2; b.ell = 2; c.push_back({b, "T2 l2 opt"}); }
    { auto b = base(); b.T = 0; b.ell = 1; c.push_back({b, "T0 l1"}); }
    { auto b = base(); b.T = 1; b.ell = 3; b.witness.init = "random"; c.push_back({b, "T1 l3 random"}); }
    { auto b = base(); b.T = 2; b.ell = 2; b.witness.init = "fixed"; b.witness.optimize = false; c.push_back({b, "T2 fixed noopt"}); }
    { auto b = base(); b.T = 2; b.ell = 2; b.graph.R = 0; c.push_back({b, "backbone only"}); }
    { auto b = base(); b.T = 3; b.ell = 2; b.graph.certificates = true; c.push_back({b, "T3 certs"}); }
    { auto b = base(); b.T = 2; b.ell = 2; b.witness.lambda_c = 0; b.graph.certificates = true; c.push_back({b, "lc=0 certs"}); }
    { auto b = base(); b.T = 1; b.ell = 2; b.scaffold.knn_method = "nsw"; b.scaffold.nsw_M = 4; c.push_back({b, "nsw scaffold"}); }
    { auto b = base(); b.T = 1; b.ell = 2; b.scaffold.knn_method = "hnsw"; b.scaffold.nsw_M = 4; c.push_back({b, "hnsw scaffold"}); }
    { auto b = base(); b.T = 2; b.ell = 2; b.graph.certificates = true; b.scaffold.knn_method = "hnsw"; c.push_back({b, "hnsw scaffold T=2 certs"}); }
    { auto b = base(); b.T = 2; b.ell = 8; c.push_back({b, "mostly short"}); }
    return c;
}

// Witness initialization "freq": exactly b disjoint occurrences per long object whose summed
// frequency f_g (number of long strings containing the value, counted independently here) is minimal;
// an index built from it without optimization still answers B = inf exactly.
static void test_freq_init(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("freq witness init: b disjoint, minimal frequency sum; B=inf exact");
    uint64_t objs = 0, nq = 0;
    for (int r = 0; r < 4 * rounds; ++r) {
        GenSpec g;
        g.n = 40 + rng() % 120;
        g.alpha = 2 + rng() % 3;
        g.min_len = 3; g.max_len = 14;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        WitnessParams p;
        p.T = rng() % 3;
        p.ell = 1 + rng() % 3;
        p.init = "freq";
        WitnessState st = init_witnesses(ds, p);
        auto freq = [&](const U32& v) {
            uint32_t c = 0;
            for (size_t y = 0; y < ds.size(); ++y) c += st.is_long[y] && ds.str[y].find(v) != U32::npos;
            return static_cast<double>(c);
        };
        for (size_t x = 0; x < ds.size(); ++x) {
            if (!st.is_long[x]) continue;
            ++objs;
            const U32& s = ds.str[x];
            const auto& O = st.occ[x];
            CHECK(O.size() == st.b);
            double got = 0;
            for (size_t i = 0; i < O.size(); ++i) {
                CHECK(O[i].pos + st.ell <= s.size());
                if (i) CHECK(O[i].pos >= O[i - 1].pos + st.ell);
                CHECK(st.dict.value(O[i].value) == s.substr(O[i].pos, st.ell));
                got += freq(s.substr(O[i].pos, st.ell));
            }
            const size_t M = s.size() - st.ell + 1;
            std::vector<double> c(M);
            for (size_t q = 0; q < M; ++q) c[q] = freq(s.substr(q, st.ell));
            double best = 1e300;
            std::function<void(size_t, uint32_t, double)> rec = [&](size_t from, uint32_t left, double acc) {
                if (left == 0) { best = std::min(best, acc); return; }
                for (size_t q = from; q < M; ++q) rec(q + st.ell, left - 1, acc + c[q]);
            };
            rec(0, st.b, 0.0);
            CHECK(std::abs(got - best) < 1e-9);
        }
        BuildParams bp;
        bp.T = p.T;
        bp.ell = p.ell;
        bp.witness.init = "freq";
        bp.witness.optimize = false;
        bp.scaffold.knn = 4 + rng() % 6;
        bp.graph.certificates = (r % 2) == 0;
        Index idx = build_index(ds, bp);
        try { validate_index(idx, ds); } catch (const ConsistencyError& e) {
            CHECK(false);
            std::fprintf(stderr, "  [freq] %s\n", e.what());
        }
        auto qs = gen_queries(rng, ds, 40, {0, 1, 2, bp.T, bp.T + 1}, 1 + rng() % 12, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            ++nq;
            SearchParams sp;
            sp.check_intervals = bp.graph.certificates;
            CHECK(same_hits(editann_search(idx, ds, q, sp, nullptr), oracle::topk(ds, q)));
        }
    }
    std::printf("(%llu long objects, %llu queries) ", static_cast<unsigned long long>(objs),
                static_cast<unsigned long long>(nq));
    done(f0);
}

static void test_exactness(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("B=inf == Exact == Witness-Scan(+CF, sorted) == oracle");
    uint64_t nq_total = 0, cmp_fail = 0, nonempty = 0, long_hits = 0, fallback = 0, through_infeasible = 0;
    uint64_t filtered_checked = 0, filtered_saved = 0, sorted_saved = 0;  // witness_scan_cf / witness_sort
    for (int r = 0; r < rounds; ++r) {
        for (const auto& cfg : configs(rng)) {
            GenSpec g;
            g.n = (r == 0) ? 0 : 50 + rng() % 250;  // r==0: empty database
            g.alpha = 2 + rng() % 3;
            g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
            Dataset ds = gen_dataset(rng, g);
            Index idx = build_index(ds, cfg.bp);
            try { validate_index(idx, ds); } catch (const ConsistencyError& e) {
                CHECK(false);
                std::fprintf(stderr, "  [%s] %s\n", cfg.name, e.what());
            }
            std::vector<uint32_t> taus = {0, 1, 2, cfg.bp.T, cfg.bp.T + 1, cfg.bp.T + 3};
            auto qs = gen_queries(rng, ds, 40, taus, 1 + rng() % 12, g.alpha, r % 2 == 0);
            // edge-case queries
            qs.push_back(mkq(ds, "", std::vector<float>(g.dim, 0.f), cfg.bp.T, 5));
            qs.push_back(mkq(ds, "zzzzzzzz", std::vector<float>(g.dim, 0.f), cfg.bp.T, 5));  // no active key
            qs.push_back(mkq(ds, "a", std::vector<float>(g.dim, 0.f), 0, 1000));             // k > |F_Q|
            for (const auto& q : qs) {
                ++nq_total;
                auto truth = oracle::topk(ds, q);
                SearchParams sp;
                sp.check_intervals = cfg.bp.graph.certificates;
                QueryStats qst;
                auto a = editann_search(idx, ds, q, sp, &qst);
                nonempty += !truth.empty();
                long_hits += qst.long_feasible > 0;
                fallback += qst.fallback_full_scan;
                through_infeasible += qst.expanded > qst.long_feasible && qst.long_feasible > 0;
                sp.use_certificates = false;
                auto a2 = editann_search(idx, ds, q, sp, nullptr);
                QueryStats wst, cst, sst;
                auto w = witness_scan(idx, ds, q, &wst);
                auto wc = witness_scan_cf(idx, ds, q, &cst);
                auto ws = witness_sort(idx, ds, q, &sst);
                // graph-free control with a budget: B = inf is witness_sort; a finite B verifies at most
                // B candidates, a prefix of witness_sort's order, and returns only feasible objects
                SearchParams sb;
                QueryStats bst;
                auto wb = witness_sort_budget(idx, ds, q, sb, &bst);
                CHECK(same_hits(wb, ws));
                if (!bst.fallback_full_scan) CHECK(bst.ed_calls == sst.ed_calls);
                for (uint64_t B : {uint64_t(1), uint64_t(3), uint64_t(10)}) {
                    sb.budget = B;
                    QueryStats fst;
                    auto wf = witness_sort_budget(idx, ds, q, sb, &fst);
                    CHECK(legal_answer(ds, q, wf));
                    if (!fst.fallback_full_scan) {
                        CHECK(fst.ed_calls <= B && fst.ed_calls <= sst.ed_calls);
                        CHECK(fst.expanded == fst.ed_calls);
                    }
                }
                auto x = exact_scan(ds, q, nullptr);
                if (!wst.fallback_full_scan) {
                    // the length and count tests drop no feasible long object and only remove
                    // threshold tests; the sorted scan verifies a prefix of the same candidates
                    CHECK(cst.long_feasible == wst.long_feasible);
                    CHECK(cst.ed_calls <= wst.ed_calls);
                    CHECK(sst.ed_calls <= cst.ed_calls);
                    CHECK(sst.long_feasible <= cst.long_feasible);
                    ++filtered_checked;
                    filtered_saved += wst.ed_calls - cst.ed_calls;
                    sorted_saved += cst.ed_calls - sst.ed_calls;
                }
                bool ok = same_hits(a, truth) && same_hits(a2, truth) && same_hits(w, truth) && same_hits(x, truth) &&
                          same_hits(wc, truth) && same_hits(ws, truth);
                if (!ok && cmp_fail++ < 5)
                    std::fprintf(stderr, "  [%s] mismatch tau=%u k=%u |truth|=%zu |editann|=%zu |scan|=%zu\n", cfg.name,
                                 q.tau, q.k, truth.size(), a.size(), w.size());
                CHECK(ok);
            }
        }
    }
    std::printf("(%llu queries: %llu nonempty F_Q, %llu with long-path hits, %llu also expanding infeasible, %llu tau>T) ",
                static_cast<unsigned long long>(nq_total), static_cast<unsigned long long>(nonempty),
                static_cast<unsigned long long>(long_hits), static_cast<unsigned long long>(through_infeasible),
                static_cast<unsigned long long>(fallback));
    std::printf("(filtered scans on %llu queries: %llu threshold tests saved by length/count, %llu more by sorting) ",
                static_cast<unsigned long long>(filtered_checked), static_cast<unsigned long long>(filtered_saved),
                static_cast<unsigned long long>(sorted_saved));
    CHECK(filtered_saved > 0 && sorted_saved > 0);  // the tests must exercise both mechanisms
    done(f0);
}

// QueryScorer must be bit-identical to vector_score for every object, batch size and metric.
static void test_query_scorer(std::mt19937_64& rng) {
    int f0 = g_fail;
    section("QueryScorer == vector_score (bitwise)");
    uint64_t pairs = 0;
    for (int r = 0; r < 40; ++r) {
        Dataset ds;
        const size_t dims[] = {1, 2, 3, 7, 16, 128, 384, 960};
        ds.dim = dims[r % 8];
        ds.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        std::normal_distribution<float> nd(0.f, (r % 3) ? 1.f : 1e-3f);
        const size_t n = 1 + rng() % 60;
        for (size_t i = 0; i < n; ++i) {
            std::vector<float> v(ds.dim);
            const bool zero = (i % 13) == 5;  // zero vectors score 1 under cosine
            for (auto& x : v) x = zero ? 0.f : nd(rng);
            ds.add(v, S("x"));
        }
        for (int qi = 0; qi < 5; ++qi) {
            std::vector<float> q(ds.dim);
            for (auto& x : q) x = qi == 4 ? 0.f : nd(rng);
            QueryScorer qsc(ds, q.data());
            std::vector<ObjectId> ids;
            for (size_t m = 0; m < 3 * n; ++m) ids.push_back(static_cast<ObjectId>(rng() % n));
            for (size_t m : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(8), size_t(9), size_t(17), ids.size()}) {
                if (m > ids.size()) continue;
                std::vector<float> out(m);
                qsc.batch(ids.data(), m, out.data());
                for (size_t i = 0; i < m; ++i) {
                    const float ref = vector_score(ds.v(ids[i]), q.data(), ds.dim, ds.metric);
                    CHECK(std::memcmp(&ref, &out[i], sizeof(float)) == 0);
                    ++pairs;
                }
            }
            for (size_t i = 0; i < n; ++i) {
                const float ref = ds.score_to(static_cast<ObjectId>(i), q.data());
                const float one = qsc.one(static_cast<ObjectId>(i));
                CHECK(std::memcmp(&ref, &one, sizeof(float)) == 0);
            }
        }
    }
    std::printf("(%llu pairs) ", static_cast<unsigned long long>(pairs));
    done(f0);
}

// ED-Pre (Pass-Join-style partition filter) must equal the oracle exactly.
static void test_ed_pre(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("ED-Pre == oracle");
    uint64_t nq = 0, nonempty = 0, mism = 0;
    for (int r = 0; r < 6 * rounds; ++r) {
        GenSpec g;
        g.n = (r == 0) ? 0 : 50 + rng() % 300;
        g.alpha = 2 + rng() % 4;
        g.min_len = 0;
        g.max_len = (r % 3 == 0) ? 6 : (r % 3 == 1 ? 14 : 30);
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        for (uint32_t tau = 0; tau <= 5; ++tau) {
            EdPreIndex ep = build_ed_pre(ds, tau);
            const StringIds sids = build_string_ids(ds);
            const EdPreIndex epd = build_ed_pre(ds, tau, &sids);  // distinct-string variant: same answers
            auto qs = gen_queries(rng, ds, 30, {tau}, 1 + rng() % 12, g.alpha, r % 2 == 0);
            qs.push_back(mkq(ds, "", std::vector<float>(g.dim, 0.f), tau, 5));
            qs.push_back(mkq(ds, "a", std::vector<float>(g.dim, 0.f), tau, 1000));
            qs.push_back(mkq(ds, "zzzzzzzzzzzzzzzzzzzz", std::vector<float>(g.dim, 0.f), tau, 5));
            for (const auto& q : qs) {
                ++nq;
                auto truth = oracle::topk(ds, q);
                nonempty += !truth.empty();
                QueryStats st;
                auto a = ed_pre_search(ep, ds, q, &st, (nq % 2) == 0);
                bool ok = same_hits(a, truth) && legal_answer(ds, q, a);
                if (!ok && mism++ < 5)
                    std::fprintf(stderr, "  ED-Pre mismatch tau=%u k=%u |s_q|=%zu |truth|=%zu |ed_pre|=%zu\n", q.tau,
                                 q.k, q.s.size(), truth.size(), a.size());
                CHECK(ok);
                QueryStats sd;
                CHECK(same_hits(ed_pre_search(epd, ds, q, &sd, (nq % 2) == 1), truth));
                CHECK(sd.long_feasible == st.long_feasible);
                CHECK(sd.ed_calls + sd.short_ed_calls <= st.ed_calls + st.short_ed_calls + 1);
            }
            // a query with another tau is rejected
            bool threw = false;
            try {
                ed_pre_search(ep, ds, mkq(ds, "ab", std::vector<float>(g.dim, 0.f), tau + 1, 3), nullptr);
            } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);
        }
    }
    // unicode code points: segments are code points, not bytes
    {
        Dataset ds;
        ds.dim = 1;
        ds.add({0.f}, S("αβγδεζ"));
        ds.add({1.f}, S("αβγδεη"));
        ds.add({2.f}, S("abcdef"));
        EdPreIndex ep = build_ed_pre(ds, 1);
        auto q = mkq(ds, "αβγδεθ", {0.f}, 1, 10);
        CHECK(same_hits(ed_pre_search(ep, ds, q, nullptr), oracle::topk(ds, q)));
        CHECK(ed_pre_search(ep, ds, q, nullptr).size() == 2);
    }
    std::printf("(%llu queries, %llu nonempty F_Q) ", static_cast<unsigned long long>(nq),
                static_cast<unsigned long long>(nonempty));
    done(f0);
}

// ACORN (only when compiled with -DEDITANN_ACORN_DIR): answers are legal (subset of F_Q,
// source excluded, no duplicates, at most min(k, |F_Q|), ordered by (score, id)).
// Parameters as in the ACORN README (M = 32; ACORN-gamma gamma = 12, M_beta = 32;
// ACORN-1 gamma = 1, M_beta = 2M) on n = 1000..3000 objects. (Upstream ACORN crashes
// non-deterministically on very small graphs, e.g. n < 200 with M = 8, inside its own
// construction/greedy search.)
static void test_acorn(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("ACORN: legal answers");
    if (!AcornBl::available()) {
        std::printf("(not compiled in, skipped) ");
        done(f0);
        return;
    }
    uint64_t nq = 0, full = 0;
    for (int r = 0; r < std::max(2, rounds / 2); ++r) {
        GenSpec g;
        g.n = 1000 + rng() % 2001;
        g.alpha = 2 + rng() % 4;
        g.min_len = 0;
        g.max_len = (r % 2) ? 8 : 20;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        for (int variant = 0; variant < 2; ++variant) {
            AcornParams ap;
            ap.M = 32;
            ap.gamma = variant ? 1 : 12;
            ap.M_beta = variant ? 64 : 32;
            AcornBl built;
            built.build(ds, ap);
            // save/load round trip: the loaded index answers exactly like the built one
            const std::string path = "editann_tests_tmp_acorn.faiss";
            built.save(path);
            AcornBl ac;
            ac.load(path, ds);
            std::remove(path.c_str());
            for (uint32_t tau = 0; tau <= 3; ++tau) {
                auto qs = gen_queries(rng, ds, 15, {tau}, 1 + rng() % 12, g.alpha, r % 2 == 0);
                for (const auto& q : qs) {
                    ++nq;
                    auto truth = oracle::topk(ds, q);
                    for (uint64_t ef : {16ull, 1000ull}) {
                        auto a = ac.search(ds, q, ef, nullptr);
                        CHECK(same_hits(a, built.search(ds, q, ef, nullptr)));
                        CHECK(legal_answer(ds, q, a));
                        CHECK(a.size() <= truth.size());
                        CHECK(std::is_sorted(a.begin(), a.end(), hit_less));
                        full += same_hits(a, truth);
                    }
                }
            }
        }
    }
    std::printf("(%llu queries, %llu searches equal to the oracle) ", static_cast<unsigned long long>(nq),
                static_cast<unsigned long long>(full));
    done(f0);
}

// HNSW-PF: answers are always legal; shortfall only with an exhausted budget;
// exact whenever HNSW returned every object.
static void test_hnsw_pf(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("HNSW-PF (+ efSearch settings, single round): legal; exact when all n seen");
    uint64_t nq = 0, exact_full = 0, full = 0;
    for (int r = 0; r < 3 * rounds; ++r) {
        GenSpec g;
        g.n = (r == 0) ? 1 : 80 + rng() % 200;
        g.alpha = 2 + rng() % 3;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        HnswPf h;
        HnswPfParams hp;
        hp.M = 8;
        hp.ef_construction = 50;
        h.build(ds, hp);
        const StringIds sids = build_string_ids(ds);
        auto qs = gen_queries(rng, ds, 40, {0, 1, 2, 3}, 1 + rng() % 12, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            auto truth = oracle::topk(ds, q);
            for (uint64_t B : {uint64_t(1), uint64_t(5), uint64_t(20), static_cast<uint64_t>(ds.size())})
            for (const HnswPfQuery opt : {HnswPfQuery{1, false}, HnswPfQuery{2, false}, HnswPfQuery{1, true},
                                          HnswPfQuery{3, true}, HnswPfQuery{1, false, 40, nullptr},
                                          HnswPfQuery{1, false, 40, &sids}}) {
                ++nq;
                QueryStats st;
                auto a = h.search(ds, q, B, &st, (nq % 2) == 0, opt);
                CHECK(legal_answer(ds, q, a));
                // one round examines at most K_max candidates (with doubling, rounds may return different sets)
                if (opt.one_round) CHECK(st.pf_rounds == 1 && st.scan_candidates <= std::min<uint64_t>(B, ds.size()));
                CHECK(a.size() <= truth.size());
                // fewer than min(k, |F_Q|) answers only when the budget was exhausted
                if (a.size() < truth.size()) CHECK(st.budget_exhausted);
                // HNSW-PF stops as soon as k feasible objects were seen, so it is exact
                // only when every object was examined (all n returned by HNSW)
                if (st.scan_candidates == ds.size()) {
                    ++full;
                    exact_full += same_hits(a, truth);
                    CHECK(same_hits(a, truth));
                }
            }
        }
    }
    std::printf("(%llu searches, %llu/%llu exact when all n seen) ", static_cast<unsigned long long>(nq),
                static_cast<unsigned long long>(exact_full), static_cast<unsigned long long>(full));
    done(f0);
}

// Global-entry start vertices (ge_entry.h). Uses its own rng so adding it does not change
// the random inputs of the other tests.
static void test_ge_entry(std::mt19937_64& rng, int rounds, const std::string& tmp) {
    int f0 = g_fail;
    section("global entry: entry_k=0 == portal; B=inf exact; seeds active; legal; fingerprint check");
    uint64_t nq = 0, seeded = 0;
    for (int r = 0; r < 3 * rounds; ++r) {
        GenSpec g;
        g.n = 150 + rng() % 300;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 2; bp.ell = 2;
        bp.graph.certificates = r % 2;
        Index idx = build_index(ds, bp);
        GeEntry ge;
        GeEntryParams gp;
        gp.M = 8;
        gp.ef_construction = 50;
        ge.build(idx, ds, gp);
        uint64_t nlong = 0;
        for (uint8_t b : idx.is_long) nlong += b;
        CHECK(ge.n_long == nlong);
        auto qs = gen_queries(rng, ds, 40, {0, 1, 2, 3}, 1 + rng() % 10, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            ++nq;
            const auto truth = oracle::topk(ds, q);
            for (uint64_t B : std::vector<uint64_t>{kUnlimited, 0, 1, 3, 10, 50}) {
                SearchParams sp;
                sp.budget = B;
                sp.use_certificates = (nq % 2) == 0;
                QueryStats s0, s1;
                auto a0 = editann_search(idx, ds, q, sp, &s0);  // portal (default)
                SearchParams sz = sp;
                sz.ge = &ge;
                sz.entry_k = 0;  // S = 0: identical to portal
                auto az = editann_search(idx, ds, q, sz, &s1);
                CHECK(same_hits(a0, az));
                CHECK(s0.discovered == s1.discovered && s0.expanded == s1.expanded && s0.ed_calls == s1.ed_calls &&
                      s1.ge_dist == 0 && s1.ge_seeds == 0);
                if (B == kUnlimited) CHECK(same_hits(a0, truth));
                for (uint32_t S : {1u, 4u, 16u, 64u, 1000u}) {
                    SearchParams sg = sp;
                    sg.ge = &ge;
                    sg.entry_k = S;
                    SearchTrace tr;
                    sg.trace = &tr;
                    QueryStats st;
                    auto ag = editann_search(idx, ds, q, sg, &st);
                    CHECK(legal_answer(ds, q, ag));
                    if (B == kUnlimited) CHECK(same_hits(ag, truth));
                    if (q.tau > bp.T) continue;  // exact fallback: no search
                    CHECK(st.ge_seeds <= S);
                    seeded += st.ge_seeds;
                    if (nlong > 0 && S > 0) CHECK(st.ge_dist > 0);
                    // discovery order: distinct portals, then the GE seeds
                    CHECK(tr.discovered.size() >= st.distinct_portals + st.ge_seeds);
                    const auto A = active_keys(idx, q.s);
                    std::set<ValueId> act(A.begin(), A.end());
                    std::set<ObjectId> uniq;
                    for (size_t i = 0; i < st.distinct_portals + st.ge_seeds && i < tr.discovered.size(); ++i) {
                        const ObjectId x = tr.discovered[i];
                        CHECK(uniq.insert(x).second);  // no duplicates
                        if (i < st.distinct_portals) continue;
                        CHECK(idx.is_long[x]);
                        bool in_active = false;
                        for (const auto& o : idx.groups.occ[x]) in_active |= act.count(o.value) > 0;
                        CHECK(in_active);
                    }
                }
            }
        }
        // save / load round trip; a sidecar for another main index is refused
        if (r == 0) {
            ge.save(tmp);
            GeEntry g2;
            g2.load(tmp, idx, ds);
            CHECK(g2.n_long == ge.n_long && g2.fingerprint == ge.fingerprint);
            for (const auto& q : qs) {
                SearchParams sa, sb;
                sa.ge = &ge; sb.ge = &g2;
                sa.entry_k = sb.entry_k = 16;
                sa.budget = sb.budget = 5;
                CHECK(same_hits(editann_search(idx, ds, q, sa, nullptr), editann_search(idx, ds, q, sb, nullptr)));
            }
            BuildParams bp2 = bp;
            bp2.graph.R = bp.graph.R + 1;  // different main index on the same data
            Index other = build_index(ds, bp2);
            bool threw = false;
            try { GeEntry g3; g3.load(tmp, other, ds); } catch (const std::exception&) { threw = true; }
            CHECK(threw);
            BuildParams bp3 = bp;
            bp3.ell = 3;
            Index other3 = build_index(ds, bp3);
            threw = false;
            try { GeEntry g3; g3.load(tmp, other3, ds); } catch (const std::exception&) { threw = true; }
            CHECK(threw);
            CHECK(index_fingerprint(idx) != index_fingerprint(other));
            std::remove(tmp.c_str());
            std::remove((tmp + ".meta").c_str());
        }
    }
    CHECK(seeded > 0);
    std::printf("(%llu queries, %llu seeds) ", static_cast<unsigned long long>(nq), static_cast<unsigned long long>(seeded));
    done(f0);
}

static void test_lsh_baselines(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("cgk_lsh / minhash_lsh: legal, tau=0 exact, knob monotone");
    // CGK embedding (EmbedJoin Algorithm 1): deterministic, length L, a walk over s then padding
    for (int t = 0; t < 50; ++t) {
        U32 a = rand_string(rng, rng() % 30, 2 + rng() % 4);
        const uint32_t L = 1 + rng() % 60;
        const uint64_t sd = rng();
        U32 e = cgk_embed(a, sd, L), e2 = cgk_embed(a, sd, L);
        CHECK(e == e2 && e.size() == L);
        if (!a.empty()) CHECK(e[0] == a[0]);
        // e must be produced by some walk: state i in [0, |a|], output a[i] (pad when i = |a|),
        // then i stays or advances by one (i = |a| is absorbing); track every consistent state
        std::vector<char> can(a.size() + 1, 0), nxt;
        can[0] = 1;
        for (uint32_t j = 0; j < L; ++j) {
            nxt.assign(a.size() + 1, 0);
            for (size_t st = 0; st <= a.size(); ++st) {
                if (!can[st]) continue;
                const char32_t sym = st < a.size() ? a[st] : static_cast<char32_t>(0x110000);
                if (e[j] != sym) continue;
                nxt[st] = 1;
                if (st < a.size()) nxt[st + 1] = 1;
            }
            can.swap(nxt);
        }
        bool walk_ok = false;
        for (char c : can) walk_ok |= c != 0;
        CHECK(walk_ok);
    }
    uint64_t nq = 0, nonempty = 0;
    for (int r = 0; r < 2 * rounds; ++r) {
        GenSpec g;
        g.n = 150 + rng() % 250;
        g.alpha = 2 + rng() % 4;
        g.min_len = 4;
        g.max_len = 10 + rng() % 30;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        for (uint32_t tau : {0u, 1u, 2u, 3u}) {
            CgkLshParams cp;
            cp.r = 1 + rng() % 7;
            cp.z_max = 1 + rng() % 8;
            cp.m = (rng() % 2) ? 0 : static_cast<uint32_t>(2 + rng() % 10);
            cp.seed = rng();
            MinHashLshParams mp;
            mp.b_max = 1 + rng() % 32;
            mp.seed = rng();
            const CgkLshIndex ci = build_cgk_lsh(ds, tau, cp);
            const MinHashLshIndex mi = build_minhash_lsh(ds, tau, mp);
            CHECK(ci.t.keys.size() == static_cast<size_t>(ci.params.r) * ci.params.z_max);
            CHECK(mi.t.keys.size() == mi.params.b_max && mi.params.q >= 2 && mi.params.r >= 1);
            auto qs = gen_queries(rng, ds, 25, {tau}, 1 + rng() % 10, g.alpha, r % 2 == 0);
            for (const auto& q : qs) {
                ++nq;
                const auto truth = oracle::topk(ds, q);
                nonempty += !truth.empty();
                uint64_t prev_c = 0, prev_m = 0;
                for (uint32_t z = 1; z <= ci.params.z_max + 1; ++z) {
                    QueryStats st;
                    auto a = cgk_lsh_search(ci, ds, q, z, &st, z % 2);
                    CHECK(legal_answer(ds, q, a));
                    CHECK(st.scan_candidates >= prev_c);
                    prev_c = st.scan_candidates;
                    if (tau == 0) CHECK(same_hits(a, truth));  // identical strings collide in every table
                }
                for (uint32_t b = 1; b <= mi.params.b_max + 1; ++b) {
                    QueryStats st;
                    auto a = minhash_lsh_search(mi, ds, q, b, &st, b % 2);
                    CHECK(legal_answer(ds, q, a));
                    CHECK(st.scan_candidates >= prev_m);
                    prev_m = st.scan_candidates;
                    if (tau == 0) CHECK(same_hits(a, truth));
                }
            }
            bool threw = false;
            try {
                Query q = qs[0];
                q.tau = tau + 1;
                (void)cgk_lsh_search(ci, ds, q, 1, nullptr);
            } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);
        }
    }
    CHECK(nq > 0 && nonempty > 0);
    done(f0);
}

static void test_finite_budget(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("finite B: legal answers, recall <= 1");
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 300;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 2; bp.ell = 2;
        bp.graph.certificates = r % 2;
        Index idx = build_index(ds, bp);
        auto qs = gen_queries(rng, ds, 60, {0, 1, 2}, 10, g.alpha, true);
        for (uint64_t B : std::vector<uint64_t>{1, 3, 10, 50}) {
            EvalSummary sum;
            for (const auto& q : qs) {
                SearchParams sp;
                sp.budget = B;
                QueryStats st;
                auto res = editann_search(idx, ds, q, sp, &st);
                CHECK(legal_answer(ds, q, res));
                CHECK(st.expanded <= B);
                auto gt = oracle::topk(ds, q);
                std::vector<ObjectId> ids;
                for (auto& h : gt) ids.push_back(h.id);
                auto e = evaluate(ds, q, res, ids);
                CHECK(e.invalid == 0 && e.outside_gt == 0);
                CHECK(e.recall <= 1.0);
                sum.add(e, same_hits(res, gt));
            }
            CHECK(sum.invalid == 0);
        }
    }
    done(f0);
}

// SearchTrace must not change the search, and the answer
// with budget B must be the top-k of (feasible short objects) U (feasible objects among
// the first B pops of the B=inf trace), minus the source id, so recall(B) for every B can be
// derived from one B=inf trace.
static void test_search_trace(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("search trace: no effect; budget-B answer == prefix of the B=inf trace");
    uint64_t nq = 0;
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 200 + rng() % 200;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 2; bp.ell = 2;
        bp.graph.certificates = r % 2;
        Index idx = build_index(ds, bp);
        auto qs = gen_queries(rng, ds, 40, {0, 1, 2, 3}, 1 + rng() % 10, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            ++nq;
            SearchParams sp;
            SearchTrace tr;
            QueryStats s0, s1;
            auto a0 = editann_search(idx, ds, q, sp, &s0);
            sp.trace = &tr;
            auto a1 = editann_search(idx, ds, q, sp, &s1);
            CHECK(same_hits(a0, a1));
            CHECK(s0.discovered == s1.discovered && s0.expanded == s1.expanded && s0.ed_calls == s1.ed_calls);
            if (q.tau > bp.T) { CHECK(tr.popped.empty() && tr.discovered.empty()); continue; }
            CHECK(tr.discovered.size() == s1.discovered);
            CHECK(tr.popped.size() == s1.expanded && tr.popped_feasible.size() == tr.popped.size());
            // pop order does not depend on certificates
            SearchTrace tr2;
            SearchParams sp2 = sp;
            sp2.use_certificates = !sp.use_certificates;
            sp2.trace = &tr2;
            editann_search(idx, ds, q, sp2, nullptr);
            CHECK(tr2.popped == tr.popped && tr2.popped_feasible == tr.popped_feasible);
            for (size_t i = 0; i < tr.popped.size(); ++i)
                CHECK((edit_distance(ds.str[tr.popped[i]], q.s) <= q.tau) == (tr.popped_feasible[i] != 0));
            std::vector<ObjectId> short_feas;
            for (size_t x = 0; x < ds.size(); ++x)
                if (!idx.is_long[x] && static_cast<int64_t>(x) != q.exclude_id &&
                    edit_distance(ds.str[x], q.s) <= q.tau)
                    short_feas.push_back(static_cast<ObjectId>(x));
            for (uint64_t B : std::vector<uint64_t>{0, 1, 2, 5, 20, 100}) {
                SearchParams sb;
                sb.budget = B;
                auto res = editann_search(idx, ds, q, sb, nullptr);
                std::vector<Hit> cand;
                for (ObjectId x : short_feas) cand.push_back(Hit{ds.score_to(x, q.v.data()), x});
                for (size_t i = 0; i < tr.popped.size() && i < B; ++i)
                    if (tr.popped_feasible[i] && static_cast<int64_t>(tr.popped[i]) != q.exclude_id)
                        cand.push_back(Hit{ds.score_to(tr.popped[i], q.v.data()), tr.popped[i]});
                std::sort(cand.begin(), cand.end(), hit_less);
                if (cand.size() > q.k) cand.resize(q.k);
                CHECK(same_hits(res, cand));
            }
        }
    }
    std::printf("(%llu queries) ", static_cast<unsigned long long>(nq));
    done(f0);
}

static void test_certificate_error() {
    int f0 = g_fail;
    section("empty certificate interval is an error");
    Dataset ds;
    ds.dim = 1;
    ds.add({0.0f}, S("xxab"));
    ds.add({1.0f}, S("xxcd"));
    BuildParams bp;
    bp.T = 1; bp.ell = 2;
    bp.witness.optimize = false;
    bp.graph.certificates = true;
    Scaffold sc = scaffold_from_edges(2, {{0, 1, 0.5f, 0}});
    Index idx = build_index(ds, bp, &sc);
    validate_index(idx, ds);
    idx.graph.delta[0] = 1000;  // corrupt: no string pair of these lengths is that far apart
    Query q = mkq(ds, "xxab", {0.0f}, 1, 10);
    bool threw = false;
    try { editann_search(idx, ds, q, SearchParams{}, nullptr); } catch (const ConsistencyError&) { threw = true; }
    CHECK(threw);
    done(f0);
}

static void test_save_load(std::mt19937_64& rng, const std::string& tmp) {
    int f0 = g_fail;
    section("save/load round trip");
    GenSpec g;
    g.n = 400;
    Dataset ds = gen_dataset(rng, g);
    BuildParams bp;
    bp.T = 2; bp.ell = 2;
    bp.graph.certificates = true;
    Index a = build_index(ds, bp);
    save_index(a, tmp);
    Index b = load_index(tmp, ds);
    validate_index(b, ds);
    CHECK(describe_build(a) == describe_build(b));
    CHECK(a.graph.labels == b.graph.labels && a.graph.adj_nb == b.graph.adj_nb && a.graph.delta == b.graph.delta);
    auto qs = gen_queries(rng, ds, 50, {0, 1, 2, 3}, 10, g.alpha, true);
    for (const auto& q : qs) {
        for (uint64_t B : std::vector<uint64_t>{kUnlimited, 5}) {
            SearchParams sp;
            sp.budget = B;
            QueryStats s1, s2;
            auto r1 = editann_search(a, ds, q, sp, &s1);
            auto r2 = editann_search(b, ds, q, sp, &s2);
            CHECK(same_hits(r1, r2));
            CHECK(s1.expanded == s2.expanded && s1.discovered == s2.discovered && s1.ed_calls == s2.ed_calls);
        }
    }
    Dataset other = ds;
    other.str[0].push_back(U'q');
    bool threw = false;
    try { load_index(tmp, other); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    std::remove(tmp.c_str());
    done(f0);
}

static void test_io(const std::string& dir) {
    int f0 = g_fail;
    section("file formats");
    std::vector<io::QueryLine> ql = {{{1.5f, -2.0f}, S("hello world")}, {{0.0f, 3.25f}, S("")},
                                     {{1e-3f, 7.0f}, S("日本 語")}};
    io::write_queries(dir + "/q.txt", ql);
    auto back = io::read_queries(dir + "/q.txt", 2);
    CHECK(back.size() == 3);
    for (size_t i = 0; i < 3 && i < back.size(); ++i) CHECK(back[i].s == ql[i].s && back[i].v == ql[i].v);
    std::vector<float> flat = {1, 2, 3, 4, 5, 6};
    io::write_fvecs(dir + "/v.fvecs", flat, 3);
    size_t dim = 0, cnt = 0;
    CHECK(io::read_fvecs(dir + "/v.fvecs", &dim, &cnt) == flat && dim == 3 && cnt == 2);
    io::write_groundtruth(dir + "/gt.txt", {{3, 1}, {}, {7}});
    auto gt = io::read_groundtruth(dir + "/gt.txt");
    CHECK(gt.size() == 3 && gt[0] == std::vector<ObjectId>({3, 1}) && gt[1].empty() && gt[2].size() == 1);
    for (const char* f : {"/q.txt", "/v.fvecs", "/gt.txt"}) std::remove((dir + f).c_str());
    done(f0);
}

// Candidate test (count filter): every budget and certificate mode gives exactly the same
// answer and the same pop sequence length with and without it; B=inf equals the oracle; the
// intervals stay valid (check_intervals); the filter must actually fire on some queries.
// Candidate-first order with preloading (count seeding): legal, at most B pops; whenever a query is seeded and
// the search ended by itself (not by B), the answer equals the oracle (always seeded for B=inf).
// KeyTable (query-time lookup) returns exactly what dict.find returns, for every window of
// every object and query string, after build and after a save / load round trip.
static void test_key_table(std::mt19937_64& rng, int rounds, const std::string& tmp) {
    int f0 = g_fail;
    section("key table: same lookups as the dictionary (build and load)");
    uint64_t looked = 0, hits = 0;
    auto check_all = [&](const Index& idx, const Dataset& ds, const std::vector<Query>& qs) {
        CHECK(idx.keys.slot.size() >= 2 * idx.groups.values.size());
        for (size_t g = 0; g < idx.groups.values.size(); ++g) {
            const U32& v = idx.groups.values[g];
            CHECK(idx.keys.find(idx.groups.values, v.data(), v.size()) == g);
        }
        auto win = [&](const U32& s) {
            for (size_t l = 1; l <= idx.ell() + 1; ++l)
                for (size_t p = 0; p + l <= s.size(); ++p) {
                    const U32 w = s.substr(p, l);
                    const auto it = idx.dict.find(w);
                    const ValueId want = it == idx.dict.end() ? kNoValue : it->second;
                    CHECK(idx.keys.find(idx.groups.values, s.data() + p, l) == want);
                    ++looked;
                    hits += want != kNoValue;
                }
        };
        for (const auto& s : ds.str) win(s);
        for (const auto& q : qs) win(q.s);
    };
    for (int r = 0; r < rounds; ++r) {
        GenSpec g;
        g.n = 50 + rng() % 200;
        g.alpha = 2 + rng() % 4;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 1 + rng() % 3;
        bp.ell = 2 + rng() % 2;
        Index idx = build_index(ds, bp);
        auto qs = gen_queries(rng, ds, 20, {0, 1, 2}, 1 + rng() % 12, g.alpha, r % 2 == 0);
        check_all(idx, ds, qs);
        if (r < 3) {
            save_index(idx, tmp);
            const Index li = load_index(tmp, ds);
            check_all(li, ds, qs);
            for (const auto& q : qs) CHECK(active_keys(li, q.s) == active_keys(idx, q.s));
        }
    }
    std::remove(tmp.c_str());
    std::printf("  %llu window lookups (%llu hits)%s\n", (unsigned long long)looked, (unsigned long long)hits,
                g_fail == f0 ? "" : "  FAILED");
}

static void test_count_filter(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("count filter / count seeding: identical / legal; B=inf exact; intervals valid");
    uint64_t nq = 0, fired = 0, dp_saved = 0, tier1 = 0, seeded_exact = 0;
    for (int r = 0; r < 2 * rounds; ++r) {
        GenSpec g;
        g.n = 100 + rng() % 300;
        g.alpha = 2 + rng() % 3;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 1 + rng() % 3;
        bp.ell = 2;
        bp.graph.certificates = (r / 2) % 2;
        Index idx = build_index(ds, bp);
        std::vector<uint32_t> taus = {0, 1, 2, bp.T, bp.T + 1};
        auto qs = gen_queries(rng, ds, 40, taus, 1 + rng() % 12, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            ++nq;
            const auto truth = oracle::topk(ds, q);
            bool any = false;
            for (uint64_t B : std::vector<uint64_t>{kUnlimited, 1, 3, 10, 50}) {
                for (bool uc : {true, false}) {
                    SearchParams sp;
                    sp.budget = B;
                    sp.use_certificates = uc;
                    sp.check_intervals = bp.graph.certificates;
                    QueryStats s0, s1;
                    const auto a0 = editann_search(idx, ds, q, sp, &s0);
                    sp.count_filter = true;
                    const auto a1 = editann_search(idx, ds, q, sp, &s1);
                    CHECK(same_hits(a0, a1));
                    CHECK(s0.expanded == s1.expanded);
                    CHECK(s1.ed_calls + s1.count_infeasible == s0.ed_calls);
                    CHECK(s0.count_infeasible == 0);
                    CHECK(legal_answer(ds, q, a1));
                    if (B == kUnlimited) CHECK(same_hits(a1, truth));
                    if (s1.count_infeasible > 0) any = true;
                    dp_saved += s1.count_infeasible;
                    // count seeding: legal, within budget; exact whenever the query was seeded
                    // (always for B=inf), for any ratio
                    for (double ratio : {0.5, 4.0, 1e9}) {
                        SearchParams sp3 = sp;
                        sp3.count_seed_ratio = ratio;
                        QueryStats s3;
                        const auto a3 = editann_search(idx, ds, q, sp3, &s3);
                        CHECK(legal_answer(ds, q, a3));
                        CHECK(s3.expanded <= B);
                        tier1 += s3.tier1_pushed;
                        if (B == kUnlimited) CHECK(s3.seeded_queries == 1 || q.tau > bp.T);
                        // the preloading rule documented at active_postings() (used offline on its output)
                        const uint64_t P = active_postings(idx, q.s);
                        const bool predicted = q.tau <= bp.T && (B == kUnlimited || static_cast<double>(P) <=
                                                                                         ratio * static_cast<double>(B));
                        CHECK((s3.seeded_queries == 1) == predicted);
                        if (s3.seeded_queries && !s3.budget_exhausted) {
                            CHECK(same_hits(a3, truth));
                            ++seeded_exact;
                        }
                    }
                }
            }
            fired += any;
        }
    }
    CHECK(fired > 0);
    CHECK(tier1 > 0);
    CHECK(seeded_exact > 0);
    std::printf("(%llu queries, filter fired on %llu, %llu DPs skipped, %llu first-tier pushes, %llu seeded exact) ",
                static_cast<unsigned long long>(nq), static_cast<unsigned long long>(fired),
                static_cast<unsigned long long>(dp_saved), static_cast<unsigned long long>(tier1),
                static_cast<unsigned long long>(seeded_exact));
    done(f0);
}

// Edge layout ablation (graph.h PerGroupAdjacency): every slot (u, g) lists exactly the neighbors v
// with g in Lambda_uv (2 entries per label incidence); searches through the per-group lists give the
// same answers, pops, discoveries, threshold DPs and intervals as the shared layout at every budget,
// with and without certificates, count filter and count seeding; B = inf equals the oracle.
static void test_per_group_layout(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("per-group edge layout: same lists as the shared graph; identical searches; B=inf exact");
    uint64_t nq = 0, more_reads = 0;
    for (int r = 0; r < 2 * rounds; ++r) {
        GenSpec g;
        g.n = 100 + rng() % 300;
        g.alpha = 2 + rng() % 3;
        g.metric = (r % 2) ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        BuildParams bp;
        bp.T = 1 + rng() % 3;
        bp.ell = 2;
        bp.graph.certificates = (r / 2) % 2;
        Index idx = build_index(ds, bp);
        const SharedGraph& G = idx.graph;
        const PerGroupAdjacency P = build_per_group_adjacency(idx.groups, G);
        CHECK(P.obj_off.size() == ds.size() + 1);
        CHECK(P.num_entries() == 2 * G.num_label_incidences());
        CHECK(P.has_certificates == G.has_certificates);
        for (size_t u = 0; u < ds.size(); ++u) {
            std::vector<ValueId> gs;
            for (const auto& o : idx.groups.occ[u]) gs.push_back(o.value);
            std::sort(gs.begin(), gs.end());
            gs.erase(std::unique(gs.begin(), gs.end()), gs.end());
            CHECK(std::vector<ValueId>(P.slot_group.begin() + P.obj_off[u], P.slot_group.begin() + P.obj_off[u + 1]) == gs);
            for (uint64_t sl = P.obj_off[u]; sl < P.obj_off[u + 1]; ++sl) {
                std::vector<std::pair<ObjectId, uint32_t>> want, got;
                for (uint64_t a = G.adj_off[u]; a < G.adj_off[u + 1]; ++a) {
                    const uint32_t e = G.adj_edge[a];
                    if (std::binary_search(G.labels.begin() + G.label_off[e], G.labels.begin() + G.label_off[e + 1],
                                           P.slot_group[sl]))
                        want.emplace_back(G.adj_nb[a], G.has_certificates ? G.delta[e] : 0);
                }
                for (uint64_t a = P.slot_off[sl]; a < P.slot_off[sl + 1]; ++a)
                    got.emplace_back(P.nb[a], P.has_certificates ? P.delta[a] : 0);
                CHECK(want == got);
            }
        }
        std::vector<uint32_t> taus = {0, 1, 2, bp.T, bp.T + 1};
        auto qs = gen_queries(rng, ds, 30, taus, 1 + rng() % 12, g.alpha, r % 2 == 0);
        for (const auto& q : qs) {
            ++nq;
            const auto truth = oracle::topk(ds, q);
            for (uint64_t B : std::vector<uint64_t>{kUnlimited, 1, 3, 10, 50}) {
                for (bool uc : {true, false}) {
                    for (double ratio : {0.0, 4.0}) {
                        SearchParams sp;
                        sp.budget = B;
                        sp.use_certificates = uc;
                        sp.check_intervals = bp.graph.certificates;
                        sp.count_filter = ratio > 0;
                        sp.count_seed_ratio = ratio;
                        QueryStats s0, s1;
                        const auto a0 = editann_search(idx, ds, q, sp, &s0);
                        sp.per_group = &P;
                        const auto a1 = editann_search(idx, ds, q, sp, &s1);
                        CHECK(same_hits(a0, a1));
                        CHECK(s0.expanded == s1.expanded);
                        CHECK(s0.discovered == s1.discovered);
                        CHECK(s0.ed_calls == s1.ed_calls);
                        CHECK(s0.interval_feasible == s1.interval_feasible);
                        CHECK(s0.interval_infeasible == s1.interval_infeasible);
                        CHECK(s1.adj_scanned >= s0.adj_active);
                        CHECK(legal_answer(ds, q, a1));
                        if (B == kUnlimited && (ratio == 0 || s1.seeded_queries || q.tau > bp.T))
                            CHECK(same_hits(a1, truth));
                        if (s1.adj_scanned > s0.adj_active) ++more_reads;
                    }
                }
            }
        }
    }
    std::printf("(%llu queries, %llu searches read an edge more than once) ", static_cast<unsigned long long>(nq),
                static_cast<unsigned long long>(more_reads));
    done(f0);
}

// Navigation distance: exact_lower is a lower bound of the shared vector
// score; with the navigation distance every answer carries the shared score, finite budgets are
// legal, B = inf (and every seeded query that did not exhaust B) equals the oracle bit for bit, for
// portal / global-entry starts, count filter and count seeding.
static void test_nav_dist(std::mt19937_64& rng, int rounds) {
    int f0 = g_fail;
    section("navigation distance: lower bound; scores shared; B=inf / seeded exact; legal");
    uint64_t nq = 0, bound_checks = 0, seeded_exact = 0, rescored = 0, skipped = 0;
    const std::vector<size_t> dims = {1, 3, 4, 7, 16, 20, 33, 64, 128, 384};
    for (int r = 0; r < rounds * static_cast<int>(dims.size()); ++r) {
        GenSpec g;
        g.n = 120 + rng() % 250;
        g.dim = dims[r % dims.size()];
        g.alpha = 2 + rng() % 3;
        g.metric = (r / static_cast<int>(dims.size())) % 2 ? Metric::L2 : Metric::Cosine;
        if (r % 3 == 0) g.metric = g.metric == Metric::L2 ? Metric::Cosine : Metric::L2;
        Dataset ds = gen_dataset(rng, g);
        // near-duplicates and large magnitudes stress the rounding bound
        std::uniform_real_distribution<float> tiny(-1e-6f, 1e-6f);
        for (size_t x = 1; x < ds.size(); x += 7) {
            float* v = ds.vec.data() + x * ds.dim;
            const float* w = ds.v(static_cast<ObjectId>(x - 1));
            for (size_t i = 0; i < ds.dim; ++i) v[i] = w[i] * (1.0f + tiny(rng)) + ((x % 21 == 0) ? 1e3f : 0.0f);
        }
        if (ds.size() > 5) std::fill(ds.vec.begin() + 5 * ds.dim, ds.vec.begin() + 6 * ds.dim, 0.0f);  // zero vector
        NavVectors nav;
        nav.build(ds);
        CHECK(nav.ready() && nav.dim() == ds.dim && nav.metric() == ds.metric);
        BuildParams bp;
        bp.T = 1 + rng() % 3;
        bp.ell = 2;
        bp.graph.certificates = r % 2;
        Index idx = build_index(ds, bp);
        GeEntry ge;
        GeEntryParams gp;
        gp.M = 8;
        gp.ef_construction = 50;
        ge.build(idx, ds, gp);
        const StringIds sids = build_string_ids(ds);
        std::vector<uint32_t> taus = {0, 1, 2, bp.T, bp.T + 1};
        auto qs = gen_queries(rng, ds, 25, taus, 1 + rng() % 12, g.alpha, r % 2 == 0);
        if (!qs.empty()) qs[0].v = std::vector<float>(ds.dim, 0.0f);  // zero query
        for (const auto& q : qs) {
            ++nq;
            std::vector<float> pq;
            nav.prepare_query(q.v.data(), pq);
            for (size_t x = 0; x < ds.size(); ++x) {
                const ObjectId id = static_cast<ObjectId>(x);
                const float nd = nav.dist(pq.data(), id);
                CHECK(nav.exact_lower(nd) <= ds.score_to(id, q.v.data()));
                ++bound_checks;
            }
            const auto truth = oracle::topk(ds, q);
            for (uint64_t B : std::vector<uint64_t>{kUnlimited, 1, 3, 10, 50}) {
                for (uint32_t S : {0u, 16u}) {
                    for (double ratio : {0.0, 4.0, 1e9}) {
                        SearchParams sp;
                        sp.budget = B;
                        sp.use_certificates = (nq % 2) == 0;
                        sp.count_filter = (nq % 3) != 0;
                        sp.count_seed_ratio = ratio;
                        sp.nav = &nav;
                        if (S > 0) {
                            sp.ge = &ge;
                            sp.entry_k = S;
                        }
                        QueryStats st;
                        const auto a = editann_search(idx, ds, q, sp, &st);
                        CHECK(legal_answer(ds, q, a));  // includes: every score is the shared score
                        CHECK(st.expanded <= B);
                        rescored += st.nav_rescored;
                        skipped += st.nav_skipped;
                        SearchParams sm = sp;  // shared tests of identical strings: same search, same answer
                        sm.strings = &sids;
                        QueryStats sst;
                        CHECK(same_hits(editann_search(idx, ds, q, sm, &sst), a));
                        CHECK(sst.expanded == st.expanded && sst.long_feasible == st.long_feasible);
                        CHECK(sst.ed_calls + sst.short_ed_calls <= st.ed_calls + st.short_ed_calls);
                        if (B == kUnlimited) CHECK(same_hits(a, truth));
                        if (ratio > 0 && st.seeded_queries && !st.budget_exhausted) {
                            CHECK(same_hits(a, truth));
                            ++seeded_exact;
                        }
                    }
                }
                // graph-free control with the navigation order: exact at B = inf, legal and within B otherwise
                SearchParams sb;
                sb.budget = B;
                sb.nav = &nav;
                QueryStats bst;
                const auto wb = witness_sort_budget(idx, ds, q, sb, &bst);
                CHECK(legal_answer(ds, q, wb));
                if (!bst.fallback_full_scan) CHECK(bst.ed_calls <= B);
                if (B == kUnlimited) CHECK(same_hits(wb, truth));
                // the scored objects are the candidates after the length and count tests, i.e. the objects
                // that Witness-Scan+CF verifies; the scan counts every distinct object of the active postings
                QueryStats cst;
                witness_scan_cf(idx, ds, q, &cst);
                if (!bst.fallback_full_scan)
                    CHECK(bst.scored_candidates == cst.ed_calls && bst.scored_candidates <= bst.scan_candidates);
            }
        }
        if (r == 0) {  // nav on a dataset of another metric / dimension is refused
            Dataset other = ds;
            other.metric = ds.metric == Metric::L2 ? Metric::Cosine : Metric::L2;
            NavVectors bad;
            bad.build(other);
            SearchParams sp;
            sp.nav = &bad;
            bool threw = false;
            try { editann_search(idx, ds, qs[1 % qs.size()], sp, nullptr); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw || qs[1 % qs.size()].tau > bp.T);
        }
    }
    CHECK(seeded_exact > 0);
    CHECK(rescored > 0);
    CHECK(skipped > 0);
    std::printf("(%llu queries, %llu bound checks, %llu seeded exact, %llu band skips) ", static_cast<unsigned long long>(nq),
                static_cast<unsigned long long>(bound_checks), static_cast<unsigned long long>(seeded_exact),
                static_cast<unsigned long long>(skipped));
    done(f0);
}

int main(int argc, char** argv) {
    bool quick = false;
    uint64_t seed = 20260101;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    std::mt19937_64 rng(seed);
    const int R = quick ? 1 : 3;
    std::printf("editann_tests (%s), seed=%llu\n", kSoftwareVersion, static_cast<unsigned long long>(seed));
    try {
        test_utf8_and_ed(rng);
        test_select_disjoint(rng);
        test_figure3();
        test_marginals(rng, 10 * R);
        test_optimizer(rng, 8 * R);
        test_optimizer_fixed_values();
        test_truncated_groundtruth();
        test_coverage_exhaustive();
        test_graph_invariants(rng, 10 * R);
        test_constructed_paths();
        test_exactness(rng, 2 * R);
        test_finite_budget(rng, R);
        test_search_trace(rng, R);
        test_query_scorer(rng);
        test_ed_pre(rng, R);
        test_acorn(rng, R);
        test_hnsw_pf(rng, R);
        {
            std::mt19937_64 rng_ge(seed ^ 0x4745ull);
            test_ge_entry(rng_ge, R, "editann_tests_tmp.ge.hnsw");
        }
        {
            std::mt19937_64 rng_lsh(seed ^ 0x4c5348ull);
            test_lsh_baselines(rng_lsh, R);
        }
        {
            std::mt19937_64 rng_cf(seed ^ 0x4346ull);
            test_count_filter(rng_cf, R);
        }
        {
            std::mt19937_64 rng_kt(seed ^ 0x4b54ull);
            test_key_table(rng_kt, R, "editann_tests_tmp_kt.idx");
        }
        {
            std::mt19937_64 rng_nd(seed ^ 0x4e44ull);
            test_nav_dist(rng_nd, R);
        }
        {
            std::mt19937_64 rng_pg(seed ^ 0x5047ull);
            test_per_group_layout(rng_pg, R);
        }
        {
            std::mt19937_64 rng_fq(seed ^ 0x4651ull);
            test_freq_init(rng_fq, R);
        }
        test_certificate_error();
        test_save_load(rng, "editann_tests_tmp.idx");
        test_io(".");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nUNCAUGHT EXCEPTION in [%s]: %s\n", g_section.c_str(), e.what());
        return 2;
    }
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
