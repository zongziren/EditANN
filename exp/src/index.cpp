#include "index.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <algorithm>

#include "edit_distance.h"

namespace editann {

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

}  // namespace

Index build_index(const Dataset& ds, const BuildParams& p_in, const Scaffold* scaffold_override) {
    BuildParams p = p_in;
    p.witness.T = p.T;
    p.witness.ell = p.ell;
    if (p.ell == 0) throw std::runtime_error("ell must be >= 1");
    if (p.graph.alpha < 1.0f) throw std::runtime_error("alpha must be >= 1");

    Index idx;
    idx.version = kSoftwareVersion;
    idx.params = p;
    idx.dataset_fingerprint = ds.fingerprint();
    idx.n = ds.size();
    idx.dim = ds.dim;
    idx.metric = ds.metric;
    BuildStats& bs = idx.stats;
    const auto t_all = Clock::now();

    // ---- witnesses: partition + candidate dictionary + initial occurrences ----
    auto t0 = Clock::now();
    WitnessState st = init_witnesses(ds, p.witness);
    bs.t_witness_init = secs(t0);
    std::vector<ObjectId> long_ids;
    for (size_t x = 0; x < ds.size(); ++x)
        if (st.is_long[x]) long_ids.push_back(static_cast<ObjectId>(x));
    bs.n_long = long_ids.size();
    bs.n_short = ds.size() - long_ids.size();
    bs.candidate_values = st.dict.size();

    // ---- scaffold over D_L ----
    t0 = Clock::now();
    Scaffold sc;
    if (scaffold_override) {
        sc = *scaffold_override;
        bs.knn_method = "manual";
        sc.adj.resize(ds.size());
        for (size_t x = 0; x < sc.adj.size(); ++x)
            for (auto& e : sc.adj[x]) {
                if (!st.is_long[x] || !st.is_long[e.nb])
                    throw std::runtime_error("scaffold override has an edge on a short-string object");
                e.d = ds.score(static_cast<ObjectId>(x), e.nb);  // w and h are kept as given
            }
    } else {
        sc = build_scaffold(ds, long_ids, p.T, p.scaffold, &bs.knn_method);
    }
    sc.adj.resize(ds.size());
    bs.t_scaffold = secs(t0);
    bs.t_compat = sc.t_compat;
    bs.beta = sc.beta;
    bs.scaffold_edges = sc.num_edges();
    for (size_t x = 0; x < sc.adj.size(); ++x)
        for (const auto& e : sc.adj[x])
            if (e.nb > x && e.h) ++bs.compatible_pairs;

    // ---- witness optimization (Algorithm 1) ----
    t0 = Clock::now();
    st.track_components = p.witness.lambda_c != 0.0;
    rebuild_groups(st, sc);
    if (p.log_objective) bs.objective_init = global_objective(st, sc, p.witness);
    if (p.witness.optimize) bs.passes = optimize_witnesses(st, sc, p.witness, p.log_objective, ds);
    if (p.log_objective) bs.objective_final = global_objective(st, sc, p.witness);
    bs.t_optimize = secs(t0);
    bs.t_components = st.t_components;

    // ---- groups + shared graph (Algorithm 2) ----
    t0 = Clock::now();
    build_shared_graph(ds, sc, st, p.graph, &idx.groups, &idx.graph);
    bs.t_graph = secs(t0);
    if (p.graph.certificates) {
        t0 = Clock::now();
        compute_certificates(ds, &idx.graph);
        bs.t_certificates = secs(t0);
    }

    idx.is_long = st.is_long;
    const size_t need = static_cast<size_t>(idx.b()) * p.ell;
    idx.short_buckets.assign(need, {});
    for (size_t x = 0; x < ds.size(); ++x)
        if (!st.is_long[x]) idx.short_buckets[ds.str[x].size()].push_back(static_cast<ObjectId>(x));
    for (size_t g = 0; g < idx.groups.values.size(); ++g) idx.dict.emplace(idx.groups.values[g], static_cast<ValueId>(g));
    idx.keys.build(idx.groups.values);

    bs.groups = idx.groups.values.size();
    for (const auto& gs : idx.groups.stats) {
        bs.memberships += gs.size;
        bs.max_group = std::max<uint64_t>(bs.max_group, gs.size);
        if (gs.components > 1) ++bs.multi_component_groups;
        bs.bridges += gs.bridges;
    }
    bs.physical_edges = idx.graph.num_edges();
    bs.label_incidences = idx.graph.num_label_incidences();
    for (uint8_t f : idx.graph.backbone) bs.backbone_edges += f;
    bs.t_total = secs(t_all);
    return idx;
}

// ---------------------------------------------------------------- save/load

namespace {

constexpr char kMagic[8] = {'E', 'D', 'A', 'N', 'N', 'I', 'X', '2'};

struct Writer {
    std::ofstream f;
    explicit Writer(const std::string& path) : f(path, std::ios::binary) {
        if (!f) throw std::runtime_error("cannot write " + path);
    }
    template <class T>
    void pod(const T& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
    template <class T>
    void vec(const std::vector<T>& v) {
        pod<uint64_t>(v.size());
        if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), sizeof(T) * v.size());
    }
    void str(const std::string& s) {
        pod<uint64_t>(s.size());
        f.write(s.data(), s.size());
    }
    void u32s(const U32& s) {
        pod<uint64_t>(s.size());
        if (!s.empty()) f.write(reinterpret_cast<const char*>(s.data()), sizeof(char32_t) * s.size());
    }
};

struct Reader {
    std::ifstream f;
    std::string path;
    explicit Reader(const std::string& p) : f(p, std::ios::binary), path(p) {
        if (!f) throw std::runtime_error("cannot read " + p);
    }
    void raw(void* d, size_t n) {
        f.read(reinterpret_cast<char*>(d), n);
        if (!f) throw std::runtime_error("truncated index file " + path);
    }
    template <class T>
    T pod() { T v; raw(&v, sizeof(T)); return v; }
    template <class T>
    std::vector<T> vec() {
        uint64_t n = pod<uint64_t>();
        std::vector<T> v(n);
        if (n) raw(v.data(), sizeof(T) * n);
        return v;
    }
    std::string str() {
        uint64_t n = pod<uint64_t>();
        std::string s(n, '\0');
        if (n) raw(&s[0], n);
        return s;
    }
    U32 u32s() {
        uint64_t n = pod<uint64_t>();
        U32 s(n, U'\0');
        if (n) raw(&s[0], sizeof(char32_t) * n);
        return s;
    }
};

}  // namespace

void save_index(const Index& idx, const std::string& path) {
    Writer w(path);
    w.f.write(kMagic, 8);
    w.str(idx.version);
    const BuildParams& p = idx.params;
    w.pod(p.T); w.pod(p.ell);
    w.pod(p.scaffold.knn); w.str(p.scaffold.knn_method); w.pod<uint64_t>(p.scaffold.exact_limit);
    w.pod(p.scaffold.nsw_M); w.pod(p.scaffold.nsw_ef_construction); w.pod(p.scaffold.nsw_ef_search);
    w.pod(p.scaffold.beta); w.pod(p.scaffold.seed);
    w.str(p.witness.init); w.pod<uint8_t>(p.witness.optimize);
    w.pod(p.witness.lambda_g); w.pod(p.witness.lambda_b); w.pod(p.witness.lambda_f); w.pod(p.witness.lambda_c);
    w.pod(p.witness.passes); w.pod(p.witness.seed); w.pod(p.witness.accept_eps);
    w.pod(p.graph.R); w.pod(p.graph.alpha);
    // bit 0: certificates; bit 1: nav_local, followed by nav_k and nav_exact_limit (files without
    // nav_local are byte-identical to the earlier format)
    w.pod<uint8_t>(static_cast<uint8_t>((p.graph.certificates ? 1 : 0) | (p.graph.nav_local ? 2 : 0)));
    if (p.graph.nav_local) { w.pod(p.graph.nav_k); w.pod(p.graph.nav_exact_limit); }

    w.pod(idx.dataset_fingerprint); w.pod(idx.n); w.pod(idx.dim); w.pod(static_cast<uint32_t>(idx.metric));
    w.vec(idx.is_long);
    w.pod<uint64_t>(idx.short_buckets.size());
    for (const auto& b : idx.short_buckets) w.vec(b);

    const GroupIndex& G = idx.groups;
    w.pod<uint64_t>(G.values.size());
    for (size_t g = 0; g < G.values.size(); ++g) {
        w.u32s(G.values[g]);
        w.vec(G.postings[g]);
        w.pod(G.portal[g]);
        w.pod(G.stats[g]);
    }
    w.pod<uint64_t>(G.occ.size());
    for (const auto& o : G.occ) w.vec(o);

    const SharedGraph& S = idx.graph;
    w.vec(S.adj_off); w.vec(S.adj_nb); w.vec(S.adj_edge);
    w.vec(S.eu); w.vec(S.ev); w.vec(S.label_off); w.vec(S.labels); w.vec(S.backbone);
    w.pod<uint8_t>(S.has_certificates); w.vec(S.delta);

    // build statistics (informational)
    const BuildStats& b = idx.stats;
    w.str(b.knn_method); w.pod(b.beta);
    w.pod(b.n_long); w.pod(b.n_short); w.pod(b.scaffold_edges); w.pod(b.compatible_pairs);
    w.pod(b.candidate_values); w.pod(b.groups); w.pod(b.memberships);
    w.pod(b.physical_edges); w.pod(b.label_incidences); w.pod(b.backbone_edges);
    w.pod(b.max_group); w.pod(b.multi_component_groups); w.pod(b.bridges);
    w.pod(b.objective_init); w.pod(b.objective_final);
    w.vec(b.passes);
    w.pod(b.t_scaffold); w.pod(b.t_witness_init); w.pod(b.t_optimize); w.pod(b.t_graph);
    w.pod(b.t_certificates); w.pod(b.t_total);
    w.pod(b.t_compat); w.pod(b.t_components);
    w.f.write(kMagic, 8);
    if (!w.f) throw std::runtime_error("write failed: " + path);
}

Index load_index(const std::string& path, const Dataset& ds) {
    Reader r(path);
    char m[8];
    r.raw(m, 8);
    if (std::memcmp(m, kMagic, 8) != 0) throw std::runtime_error(path + ": not an EditANN index (bad magic)");
    Index idx;
    idx.version = r.str();
    if (idx.version != kSoftwareVersion)
        throw std::runtime_error(path + ": index written by '" + idx.version + "', this is '" + kSoftwareVersion + "'");
    BuildParams& p = idx.params;
    p.T = r.pod<uint32_t>(); p.ell = r.pod<uint32_t>();
    p.scaffold.knn = r.pod<uint32_t>(); p.scaffold.knn_method = r.str(); p.scaffold.exact_limit = r.pod<uint64_t>();
    p.scaffold.nsw_M = r.pod<uint32_t>(); p.scaffold.nsw_ef_construction = r.pod<uint32_t>();
    p.scaffold.nsw_ef_search = r.pod<uint32_t>();
    p.scaffold.beta = r.pod<float>(); p.scaffold.seed = r.pod<uint64_t>();
    p.witness.init = r.str(); p.witness.optimize = r.pod<uint8_t>() != 0;
    p.witness.lambda_g = r.pod<double>(); p.witness.lambda_b = r.pod<double>();
    p.witness.lambda_f = r.pod<double>(); p.witness.lambda_c = r.pod<double>();
    p.witness.passes = r.pod<uint32_t>(); p.witness.seed = r.pod<uint64_t>(); p.witness.accept_eps = r.pod<double>();
    p.witness.T = p.T; p.witness.ell = p.ell;
    p.graph.R = r.pod<uint32_t>(); p.graph.alpha = r.pod<float>();
    {
        const uint8_t gf = r.pod<uint8_t>();
        if (gf > 3) throw std::runtime_error(path + ": unknown graph flags");
        p.graph.certificates = (gf & 1) != 0;
        p.graph.nav_local = (gf & 2) != 0;
        if (p.graph.nav_local) { p.graph.nav_k = r.pod<uint32_t>(); p.graph.nav_exact_limit = r.pod<uint32_t>(); }
    }

    idx.dataset_fingerprint = r.pod<uint64_t>();
    idx.n = r.pod<uint64_t>();
    idx.dim = r.pod<uint64_t>();
    idx.metric = static_cast<Metric>(r.pod<uint32_t>());
    if (idx.n != ds.size() || idx.dim != ds.dim || idx.metric != ds.metric || idx.dataset_fingerprint != ds.fingerprint())
        throw std::runtime_error(path + ": index was built for a different dataset (size/dim/metric/fingerprint mismatch)");
    idx.is_long = r.vec<uint8_t>();
    idx.short_buckets.resize(r.pod<uint64_t>());
    for (auto& b : idx.short_buckets) b = r.vec<ObjectId>();

    GroupIndex& G = idx.groups;
    const size_t ng = r.pod<uint64_t>();
    G.values.resize(ng); G.postings.resize(ng); G.portal.resize(ng); G.stats.resize(ng);
    for (size_t g = 0; g < ng; ++g) {
        G.values[g] = r.u32s();
        G.postings[g] = r.vec<ObjectId>();
        G.portal[g] = r.pod<ObjectId>();
        G.stats[g] = r.pod<GroupStats>();
    }
    G.occ.resize(r.pod<uint64_t>());
    for (auto& o : G.occ) o = r.vec<Occurrence>();

    SharedGraph& S = idx.graph;
    S.adj_off = r.vec<uint64_t>(); S.adj_nb = r.vec<ObjectId>(); S.adj_edge = r.vec<uint32_t>();
    S.eu = r.vec<ObjectId>(); S.ev = r.vec<ObjectId>(); S.label_off = r.vec<uint64_t>();
    S.labels = r.vec<ValueId>(); S.backbone = r.vec<uint8_t>();
    S.has_certificates = r.pod<uint8_t>() != 0; S.delta = r.vec<uint32_t>();

    BuildStats& b = idx.stats;
    b.knn_method = r.str(); b.beta = r.pod<float>();
    b.n_long = r.pod<uint64_t>(); b.n_short = r.pod<uint64_t>();
    b.scaffold_edges = r.pod<uint64_t>(); b.compatible_pairs = r.pod<uint64_t>();
    b.candidate_values = r.pod<uint64_t>(); b.groups = r.pod<uint64_t>(); b.memberships = r.pod<uint64_t>();
    b.physical_edges = r.pod<uint64_t>(); b.label_incidences = r.pod<uint64_t>(); b.backbone_edges = r.pod<uint64_t>();
    b.max_group = r.pod<uint64_t>(); b.multi_component_groups = r.pod<uint64_t>(); b.bridges = r.pod<uint64_t>();
    b.objective_init = r.pod<ObjectiveTerms>(); b.objective_final = r.pod<ObjectiveTerms>();
    b.passes = r.vec<PassLog>();
    b.t_scaffold = r.pod<double>(); b.t_witness_init = r.pod<double>(); b.t_optimize = r.pod<double>();
    b.t_graph = r.pod<double>(); b.t_certificates = r.pod<double>(); b.t_total = r.pod<double>();
    b.t_compat = r.pod<double>(); b.t_components = r.pod<double>();
    r.raw(m, 8);
    if (std::memcmp(m, kMagic, 8) != 0) throw std::runtime_error(path + ": corrupt index (bad trailer)");

    // structural sanity
    if (idx.is_long.size() != idx.n || S.adj_off.size() != idx.n + 1 || S.label_off.size() != S.eu.size() + 1 ||
        G.occ.size() != idx.n || (S.has_certificates && S.delta.size() != S.eu.size()))
        throw std::runtime_error(path + ": corrupt index (inconsistent sizes)");
    for (size_t g = 0; g < ng; ++g) idx.dict.emplace(G.values[g], static_cast<ValueId>(g));
    idx.keys.build(G.values);
    return idx;
}

std::string describe_build(const Index& idx) {
    const BuildParams& p = idx.params;
    const BuildStats& b = idx.stats;
    std::ostringstream o;
    o << "software_version=" << idx.version << "\n";
#if defined(__VERSION__)
    o << "compiler=" << __VERSION__ << "\n";
#endif
    o << "dataset_fingerprint=" << std::hex << idx.dataset_fingerprint << std::dec << "\n";
    o << "n=" << idx.n << " dim=" << idx.dim << " metric=" << metric_name(idx.metric) << "\n";
    o << "T=" << p.T << " ell=" << p.ell << " b=" << idx.b() << " long_threshold=" << idx.b() * p.ell << "\n";
    o << "scaffold: knn=" << p.scaffold.knn << " method=" << b.knn_method << " (requested " << p.scaffold.knn_method
      << ") nsw_M=" << p.scaffold.nsw_M << " ef_c=" << p.scaffold.nsw_ef_construction
      << " ef_s=" << p.scaffold.nsw_ef_search << " beta=" << b.beta << " seed=" << p.scaffold.seed << "\n";
    o << "witness: init=" << p.witness.init << " optimize=" << p.witness.optimize << " lambda_g=" << p.witness.lambda_g
      << " lambda_b=" << p.witness.lambda_b << " lambda_f=" << p.witness.lambda_f << " lambda_c=" << p.witness.lambda_c
      << " passes=" << p.witness.passes << " seed=" << p.witness.seed << "\n";
    o << "graph: R=" << p.graph.R << " alpha=" << p.graph.alpha << " certificates=" << p.graph.certificates;
    if (p.graph.nav_local) o << " nav=local nav_k=" << p.graph.nav_k << " nav_exact_limit=" << p.graph.nav_exact_limit;
    o << "\n";
    o << "|D_L|=" << b.n_long << " |D_S|=" << b.n_short << " scaffold_edges=" << b.scaffold_edges
      << " compatible_pairs=" << b.compatible_pairs << "\n";
    o << "|U|=" << b.candidate_values << " |W|=" << b.groups << " M=" << b.memberships << " max_group=" << b.max_group
      << " multi_component_groups=" << b.multi_component_groups << " bridges=" << b.bridges << "\n";
    o << "|E|=" << b.physical_edges << " L_E=" << b.label_incidences << " backbone_edges=" << b.backbone_edges << "\n";
    char buf[512];
    std::snprintf(buf, sizeof buf, "objective_init: good=%.6f bad=%.6f load=%.6f conn=%.6f total=%.6f\n",
                  b.objective_init.good, b.objective_init.bad, b.objective_init.load, b.objective_init.conn,
                  b.objective_init.total());
    o << buf;
    std::snprintf(buf, sizeof buf, "objective_final: good=%.6f bad=%.6f load=%.6f conn=%.6f total=%.6f\n",
                  b.objective_final.good, b.objective_final.bad, b.objective_final.load, b.objective_final.conn,
                  b.objective_final.total());
    o << buf;
    for (const auto& pl : b.passes) {
        std::snprintf(buf, sizeof buf, "pass %u: accepted=%llu rejected=%llu objective_after=%.6f seconds=%.3f\n",
                      pl.pass, static_cast<unsigned long long>(pl.accepted), static_cast<unsigned long long>(pl.rejected),
                      pl.objective_after, pl.seconds);
        o << buf;
    }
    std::snprintf(buf, sizeof buf,
                  "build_seconds: witness_init=%.3f scaffold=%.3f optimize=%.3f graph=%.3f certificates=%.3f total=%.3f\n",
                  b.t_witness_init, b.t_scaffold, b.t_optimize, b.t_graph, b.t_certificates, b.t_total);
    o << buf;
    std::snprintf(buf, sizeof buf, "build_substages: compat_h=%.3f (in scaffold) components=%.3f (in optimize)\n",
                  b.t_compat, b.t_components);
    o << buf;
    return o.str();
}

static inline uint64_t key_hash(const char32_t* p, size_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ len;
    for (size_t i = 0; i < len; ++i) h = (h ^ static_cast<uint64_t>(p[i])) * 0xff51afd7ed558ccdull;
    return h ^ (h >> 32);
}

void KeyTable::build(const std::vector<U32>& values) {
    uint64_t cap = 16;
    while (cap < 2 * values.size()) cap <<= 1;
    slot.assign(cap, kNoValue);
    mask = cap - 1;
    for (size_t g = 0; g < values.size(); ++g) {
        uint64_t i = key_hash(values[g].data(), values[g].size()) & mask;
        while (slot[i] != kNoValue) {
            if (values[slot[i]] == values[g]) throw ConsistencyError("duplicate witness value in dictionary");
            i = (i + 1) & mask;
        }
        slot[i] = static_cast<ValueId>(g);
    }
}

ValueId KeyTable::find(const std::vector<U32>& values, const char32_t* p, size_t len) const {
    if (slot.empty()) return kNoValue;
    uint64_t i = key_hash(p, len) & mask;
    for (ValueId g; (g = slot[i]) != kNoValue; i = (i + 1) & mask) {
        const U32& v = values[g];
        if (v.size() == len && std::char_traits<char32_t>::compare(v.data(), p, len) == 0) return g;
    }
    return kNoValue;
}

IndexBytes index_bytes(const Index& idx, const Dataset& ds) {
    IndexBytes r;
    const GroupIndex& G = idx.groups;
    const SharedGraph& S = idx.graph;
    for (const auto& v : G.values) r.dictionary += 4 * v.size() + 4 /*group id*/ + 4 /*portal*/;
    r.dictionary += 4 * idx.keys.slot.size();  // query-time lookup table
    for (const auto& p : G.postings) r.memberships += 4 * p.size();
    r.physical_edges = 8 * S.adj_off.size() + 4 * S.adj_nb.size() + 4 * S.adj_edge.size() + 4 * S.eu.size() +
                       4 * S.ev.size() + S.backbone.size();
    r.edge_labels = 8 * S.label_off.size() + 4 * S.labels.size();
    r.certificates = 4 * S.delta.size();
    for (const auto& b : idx.short_buckets) r.short_buckets += 8 + 4 * b.size();
    r.object_flags = idx.is_long.size();
    for (const auto& o : G.occ) r.aux_occurrences += sizeof(Occurrence) * o.size();
    r.aux_occurrences += sizeof(GroupStats) * G.stats.size();
    r.raw_vectors = 4ull * ds.size() * ds.dim;
    for (size_t x = 0; x < ds.size(); ++x) r.raw_strings += 4 * ds.str[x].size();
    r.total = r.dictionary + r.memberships + r.physical_edges + r.edge_labels + r.certificates + r.short_buckets +
              r.object_flags;
    return r;
}

namespace {
std::string quantiles(std::vector<double> v) {
    char buf[256];
    if (v.empty()) return "none";
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; };
    double mean = 0;
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    std::snprintf(buf, sizeof buf, "count=%zu min=%g p50=%g p90=%g p99=%g max=%g mean=%.3f", v.size(), v.front(),
                  q(0.5), q(0.9), q(0.99), v.back(), mean);
    return buf;
}
}  // namespace

std::string describe_index_size(const Index& idx, const Dataset& ds) {
    std::vector<double> sizes, comps;
    for (const auto& gs : idx.groups.stats) {
        sizes.push_back(gs.size);
        comps.push_back(gs.components);
    }
    const IndexBytes b = index_bytes(idx, ds);
    std::ostringstream o;
    o << "group_size: " << quantiles(sizes) << "\n";
    o << "group_components_C_g: " << quantiles(comps) << "\n";
    o << "index_bytes: dictionary=" << b.dictionary << " memberships=" << b.memberships
      << " physical_edges=" << b.physical_edges << " edge_labels=" << b.edge_labels
      << " certificates=" << b.certificates << " short_buckets=" << b.short_buckets
      << " object_flags=" << b.object_flags << " total_excl_raw=" << b.total << " aux_occurrences=" << b.aux_occurrences
      << " raw_vectors=" << b.raw_vectors << " raw_strings=" << b.raw_strings << "\n";
    return o.str();
}

}  // namespace editann

namespace editann {

void validate_index(const Index& idx, const Dataset& ds) {
    auto fail = [](const std::string& m) { throw ConsistencyError("validate_index: " + m); };
    const size_t n = ds.size();
    const uint32_t b = idx.b(), ell = idx.ell();
    const GroupIndex& G = idx.groups;
    const SharedGraph& S = idx.graph;
    const size_t ng = G.values.size();
    if (idx.is_long.size() != n || G.occ.size() != n || S.adj_off.size() != n + 1) fail("size mismatch");

    std::vector<std::vector<ValueId>> W(n);
    for (size_t x = 0; x < n; ++x) {
        const bool lg = ds.str[x].size() >= static_cast<size_t>(b) * ell;
        if (lg != (idx.is_long[x] != 0)) fail("long/short partition wrong for " + std::to_string(x));
        const auto& O = G.occ[x];
        if (!lg) {
            if (!O.empty()) fail("short object with witnesses");
            if (S.adj_off[x + 1] != S.adj_off[x]) fail("short object with graph edges");
            continue;
        }
        if (O.size() != b) fail("object " + std::to_string(x) + " has " + std::to_string(O.size()) + " occurrences");
        for (size_t i = 0; i < O.size(); ++i) {
            if (O[i].pos + ell > ds.str[x].size()) fail("occurrence out of range");
            if (i && O[i].pos < O[i - 1].pos + ell) fail("overlapping occurrences in " + std::to_string(x));
            if (O[i].value >= ng || G.values[O[i].value] != ds.str[x].substr(O[i].pos, ell))
                fail("occurrence value mismatch in " + std::to_string(x));
            W[x].push_back(O[i].value);
        }
        std::sort(W[x].begin(), W[x].end());
        W[x].erase(std::unique(W[x].begin(), W[x].end()), W[x].end());
    }
    // postings
    std::vector<std::vector<ObjectId>> post(ng);
    for (size_t x = 0; x < n; ++x)
        for (ValueId g : W[x]) post[g].push_back(static_cast<ObjectId>(x));
    for (size_t g = 0; g < ng; ++g) {
        if (post[g] != G.postings[g]) fail("postings mismatch for group " + std::to_string(g));
        if (post[g].empty()) fail("empty group stored");
        if (!std::binary_search(post[g].begin(), post[g].end(), G.portal[g])) fail("portal not in its group");
    }
    // edges
    const size_t E = S.num_edges();
    std::vector<uint64_t> pairs;
    for (size_t e = 0; e < E; ++e) {
        const ObjectId u = S.eu[e], v = S.ev[e];
        if (!(u < v) || v >= n) fail("bad edge endpoints");
        pairs.push_back((static_cast<uint64_t>(u) << 32) | v);
        if (S.label_off[e + 1] <= S.label_off[e]) fail("edge without labels");
        for (uint64_t i = S.label_off[e]; i < S.label_off[e + 1]; ++i) {
            const ValueId g = S.labels[i];
            if (i > S.label_off[e] && S.labels[i - 1] >= g) fail("labels not sorted/unique");
            if (!std::binary_search(W[u].begin(), W[u].end(), g) || !std::binary_search(W[v].begin(), W[v].end(), g))
                fail("illegal label on edge " + std::to_string(u) + "-" + std::to_string(v));
        }
        if (S.has_certificates && S.delta[e] != edit_distance(ds.str[u], ds.str[v])) fail("wrong certificate");
    }
    std::sort(pairs.begin(), pairs.end());
    if (std::adjacent_find(pairs.begin(), pairs.end()) != pairs.end()) fail("duplicate physical edge");
    uint64_t deg_sum = 0;
    for (size_t x = 0; x < n; ++x) {
        for (uint64_t a = S.adj_off[x]; a < S.adj_off[x + 1]; ++a) {
            const uint32_t e = S.adj_edge[a];
            const ObjectId y = S.adj_nb[a];
            if (!((S.eu[e] == x && S.ev[e] == y) || (S.ev[e] == x && S.eu[e] == y))) fail("adjacency/edge mismatch");
            ++deg_sum;
        }
    }
    if (deg_sum != 2 * E) fail("adjacency not symmetric");
    // connectivity of every group through its own labels
    std::vector<uint32_t> mark(n, 0);
    uint32_t ep = 0;
    std::vector<ObjectId> st;
    for (size_t g = 0; g < ng; ++g) {
        ++ep;
        st.assign(1, G.portal[g]);
        mark[G.portal[g]] = ep;
        size_t reached = 1;
        while (!st.empty()) {
            ObjectId u = st.back();
            st.pop_back();
            for (uint64_t a = S.adj_off[u]; a < S.adj_off[u + 1]; ++a) {
                const uint32_t e = S.adj_edge[a];
                if (!std::binary_search(S.labels.begin() + S.label_off[e], S.labels.begin() + S.label_off[e + 1],
                                        static_cast<ValueId>(g)))
                    continue;
                const ObjectId v = S.adj_nb[a];
                if (mark[v] == ep) continue;
                mark[v] = ep;
                ++reached;
                st.push_back(v);
            }
        }
        if (reached != post[g].size())
            fail("group " + std::to_string(g) + " not connected from its portal (" + std::to_string(reached) + "/" +
                 std::to_string(post[g].size()) + ")");
    }
    // short buckets
    size_t nshort = 0;
    for (size_t len = 0; len < idx.short_buckets.size(); ++len)
        for (ObjectId x : idx.short_buckets[len]) {
            ++nshort;
            if (idx.is_long[x] || ds.str[x].size() != len) fail("short bucket content wrong");
        }
    size_t expect = 0;
    for (uint8_t f : idx.is_long) expect += f ? 0 : 1;
    if (nshort != expect) fail("short buckets incomplete");
}

}  // namespace editann
