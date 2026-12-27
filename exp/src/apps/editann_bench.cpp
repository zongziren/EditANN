// editann_bench -- build (or load) an EditANN index and evaluate methods.
//
// Data (either):
//   --dataset DIR                 uses DIR/vectors.fvecs, DIR/strings.txt, DIR/query.txt
//   --vectors F --strings F --queries F
// Ground truth:
//   --gt FILE                     use this file (only with a single --tau); it is checked
//                                 against the edit-distance filter before use
//                                 and the first --gt-check (20) lines are recomputed exactly
//                                 (each must hold exactly the first min(k, |F_Q|) objects)
//   (no --gt)                     computed in-process: --gt-mode exact (default) | oracle
// Query options:
//   --tau 2[,..]  --k 10  --methods editann,witness_scan,exact,ed_pre
//                                 witness_scan_cf / witness_sort: Witness-Scan with the length and count
//                                 tests; witness_sort verifies in vector order (both exact; query.h)
//                                 witness_sort_budget: witness_sort's candidates in the queue order of
//                                 EditANN (--nav-dist), the best --budget verified (graph-free control)
//                                 ed_pre builds one Pass-Join-style index per tau (timed and
//                                 sized separately: method_build_s, method_bytes)
//   acorn_1, acorn_gamma          ACORN baselines (needs -DEDITANN_ACORN_DIR at configure time):
//   --acorn-ef 16,32,..           efSearch sweep (budget column)
//   --acorn-M 32 --acorn-gamma 12 --acorn-mbeta 32
//                                 acorn_gamma = IndexACORNFlat(d, M, gamma, M_beta);
//                                 acorn_1 = IndexACORNFlat(d, M, 1, 2M)
//   --acorn-index P               load P.acorn_1 / P.acorn_gamma when they exist, else build and save
//   cgk_lsh, minhash_lsh          approximate pre-filtering baselines (lsh_bl.h; built per tau,
//                                 timed and sized separately); recall knob in the budget column:
//   --cgk-m 4,6,..                cgk_lsh: signature length m (one index per m; budget column)
//   --cgk-r 7 --cgk-z 7 --cgk-L 0 cgk_lsh embeddings / tables per embedding / truncation (0 = avg length)
//   --mh-b 1,2,4,..               minhash_lsh: bands probed (b <= --mh-bmax 512)
//   --mh-q 0 --mh-r 0             minhash_lsh gram length / rows per band (0 = rule in lsh_bl.h)
//   --lsh-seed 42
//   --pf-budget 100,1000,..       HNSW-PF exploration budget K_max (method hnsw_pf; budget column)
//   --pf-ef-mult 1[,2,4]          HNSW-PF: efSearch = c * K_r (default c = 1); rows with c > 1 are named
//                                 hnsw_pf_ef<c>
//   --pf-ef-min 0[,64,..]         HNSW-PF: efSearch = max(c * K_r, f); rows with f > 0 are named hnsw_pf_efmin<f>
//   hnsw_pf_1r                    HNSW-PF with a single round of K_max candidates; rows hnsw_pf_1r[_ef<c>]
//   --distinct-strings 0|1        identical strings share one threshold test per query (default 0; string_ids.h;
//                                 methods editann, editann_ge, hnsw_pf, ed_pre; the method column gets the suffix _ds)
//   --hnsw-M 16 --hnsw-efc 200 --hnsw-index F
//                                 HNSW-PF graph parameters; F is loaded if it exists, otherwise
//                                 the graph is built and saved to F
//   --budget inf[,1000,..]        B = max expanded objects (editann / editann_ge)
//   editann_ge                    EditANN search with additional start vertices: the nearest long
//                                 objects in active groups, found with a global-entry HNSW over the
//                                 long objects (ge_entry.h; used on SSH, BGL, SIFT and GIST)
//   --entry-k 64[,16,..]          S: number of global-entry neighbors (editann_ge; ef = max(64,S))
//   --ge-index F                  sidecar file (default <load-index>.ge.hnsw); loaded if it exists
//                                 (fingerprint-checked), otherwise built (--threads) and saved
//   --ge-M 16 --ge-efc 200        sidecar HNSW parameters (build only)
//   --ge-build-only 1             build/load the sidecar, write the manifest, and exit
//   --use-certs 0[,1]             use stored certificates (requires --certs 1 at build)
//   --source-ids FILE             per-query id excluded from every method and the GT
//   --max-queries N  --detailed-timing 0|1  --check-intervals 0|1
//   --count-filter 0|1  (default 0) candidate test: reject a popped object with fewer than T+1-tau
//                       active witness occurrences without a threshold test
//   --count-seed rho    (default 0 = off) candidate-first order: objects passing the length and
//                       candidate tests are expanded first; when the active postings hold at most
//                       rho*B entries, all candidates are queued at the start (preloading) and the
//                       search stops once none can enter the answer
//   --nav-dist exact|hnswlib (default exact; nav_dist.h): EditANN queues use HNSW-PF's hnswlib
//                       distance; answers are re-scored with the shared scorer
//   --edge-layout shared|pergroup (ablation, default shared): pergroup expands EditANN searches through
//                       per-group neighbor lists derived from the shared graph at load time (graph.h
//                       PerGroupAdjacency; answers unchanged); its size goes to stderr and the manifest
//   --label NAME        method column of every EditANN row (e.g. editann for the final configuration;
//                       entry_k then holds S, 0 = portal start); default: editann / editann_ge
//   --warmup 1  --repeats 3  --order-seed 1
//                                 one unmeasured warm-up pass over every configuration,
//                                 then `repeats` measured passes, each with the configuration
//                                 order shuffled; latency/qps are averaged over the repetitions
//                                 and answers must be identical in every repetition.
//                                 --detailed-timing 1 adds one extra pass per EditANN
//                                 configuration that measures the stage breakdown (so the
//                                 clock reads do not distort the reported qps).
// Build options:
//   --T 2 --ell 3 --R 16 --alpha 1.2 --certs 0|1
//   --knn 16 --knn-method auto|exact|nsw|hnsw --exact-limit 5000 --nsw-M 16 --nsw-efc 100 --nsw-efs 100
//   --beta 0 (median) --init fixed|random --optimize 0|1 --passes 10
//   --lambda-g 1 --lambda-b 1 --lambda-f 0.25 --lambda-c 1 --seed 42 --metric l2|cosine
//   --save-index F | --load-index F   --validate 0|1   --threads N
// Output:
//   --out result/x.csv (appended; header written only for a new/empty file)
//   --manifest F (build description; default <out>.build.txt)   --tag STR
//   --per-query-out F             append one row per (configuration, query): latency (mean over
//                                 the repetitions), recall, k_Q, hits, invalid, empty F_Q
//   --postings-out F              append one row per query: |A_Q| and P_Q (total postings of A_Q,
//                                 query.h active_postings), then exit without searching; preloading
//                                 with ratio rho runs iff tau <= T and (B = inf or P_Q <= rho B)
//   --dump-answers F              append every answer (tag, tau, method, budget, use_certs,
//                                 query, then id:score-bits pairs) to F, for verifying that an
//                                 implementation change leaves all answers bit-identical
// Environment:
//   TIMING_REGIME                 optional label copied into the timing_regime column (e.g. the CPU/NUMA
//                                 binding of the run); "-" when unset

#include <algorithm>
#include <map>
#include <random>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli.h"
#include "ed_pre.h"
#include "hnsw_pf.h"
#include "ge_entry.h"
#include "nav_dist.h"
#include "acorn_bl.h"
#include "lsh_bl.h"
#include "edit_distance.h"
#include "eval.h"
#include "io.h"
#include "oracle.h"
#include "query.h"

using namespace editann;

namespace {

bool file_nonempty(const std::string& p) {
    struct stat s;
    return stat(p.c_str(), &s) == 0 && s.st_size > 0;
}

std::string budget_str(uint64_t b) { return b == kUnlimited ? "inf" : std::to_string(b); }

// Peak resident set size of this process (VmHWM in /proc/self/status), kB; -1 if unavailable.
long vmhwm_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmHWM:", 0) == 0) return std::stol(line.substr(6));
    return -1;
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(p * (v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        // ---------------- data
        std::string vf, sf, qf;
        if (a.has("dataset")) {
            const std::string d = a.str("dataset");
            vf = d + "/vectors.fvecs";
            sf = d + "/strings.txt";
            qf = d + "/query.txt";
        }
        vf = a.str("vectors", vf);
        sf = a.str("strings", sf);
        qf = a.str("queries", qf);
        if (vf.empty() || sf.empty() || qf.empty()) throw std::runtime_error("give --dataset DIR or --vectors/--strings/--queries");
        const std::string dataset_name = a.str("dataset", vf);
        Dataset ds = io::load_dataset(vf, sf);
        ds.metric = parse_metric(a.str("metric", "l2"));
        auto ql = io::read_queries(qf, ds.dim);
        const long long maxq = a.i("max-queries", 0);
        if (maxq > 0 && static_cast<size_t>(maxq) < ql.size()) ql.resize(maxq);
        std::vector<int64_t> src;
        if (a.has("source-ids")) {
            src = io::read_source_ids(a.str("source-ids"));
            if (src.size() < ql.size()) throw std::runtime_error("--source-ids has fewer lines than queries");
        }

        std::vector<uint32_t> taus;
        for (const auto& t : a.list("tau", "2")) taus.push_back(static_cast<uint32_t>(std::stoul(t)));
        const uint32_t k = static_cast<uint32_t>(a.i("k", 10));
        auto methods = a.list("methods", "editann,witness_scan,exact");
        std::vector<uint64_t> budgets;
        for (const auto& b : a.list("budget", "inf")) budgets.push_back(b == "inf" ? kUnlimited : std::stoull(b));
        std::vector<int> use_certs;
        for (const auto& u : a.list("use-certs", "0")) use_certs.push_back(std::stoi(u) != 0);
        const bool detailed = a.b("detailed-timing", false);
        const bool count_filter = a.b("count-filter", false);  // candidate test, answers unchanged
        const double count_seed = a.d("count-seed", 0.0);  // rho of the candidate-first order, 0 = off
        const std::string nav_dist = a.str("nav-dist", "exact");  // see nav_dist.h
        if (nav_dist != "exact" && nav_dist != "hnswlib") throw std::runtime_error("--nav-dist must be exact or hnswlib");
        const std::string edge_layout = a.str("edge-layout", "shared");  // ablation, see graph.h
        if (edge_layout != "shared" && edge_layout != "pergroup")
            throw std::runtime_error("--edge-layout must be shared or pergroup");
        const std::string ea_label = a.str("label", "");  // method column of EditANN rows (empty = method name)
        const bool check_iv = a.b("check-intervals", false);
        const std::string dump_answers = a.str("dump-answers", "");
        const int warmup = static_cast<int>(a.i("warmup", 1));
        const int repeats = static_cast<int>(a.i("repeats", 3));
        const uint64_t order_seed = static_cast<uint64_t>(a.i("order-seed", 1));
        std::vector<uint64_t> acorn_efs;
        for (const auto& b : a.list("acorn-ef", "16,32,64,128,256,512")) acorn_efs.push_back(std::stoull(b));
        AcornParams acp_gamma, acp_one;
        acp_gamma.M = acp_one.M = static_cast<int>(a.i("acorn-M", 32));
        acp_gamma.gamma = static_cast<int>(a.i("acorn-gamma", 12));
        acp_gamma.M_beta = static_cast<int>(a.i("acorn-mbeta", 32));
        const std::string acorn_index = a.str("acorn-index", "");
        acp_one.gamma = 1;
        acp_one.M_beta = 2 * acp_one.M;
        std::vector<uint64_t> pf_budgets;
        for (const auto& b : a.list("pf-budget", "100,1000,10000,100000")) pf_budgets.push_back(std::stoull(b));
        std::vector<uint32_t> pf_ef_mults, pf_ef_mins;
        for (const auto& c : a.list("pf-ef-mult", "1")) {
            pf_ef_mults.push_back(static_cast<uint32_t>(std::stoul(c)));
            if (pf_ef_mults.back() == 0) throw std::runtime_error("--pf-ef-mult must be >= 1");
        }
        for (const auto& c : a.list("pf-ef-min", "0")) pf_ef_mins.push_back(static_cast<uint32_t>(std::stoul(c)));
        const bool distinct = a.b("distinct-strings", false);
        HnswPfParams hp;
        hp.M = static_cast<uint32_t>(a.i("hnsw-M", 16));
        hp.ef_construction = static_cast<uint32_t>(a.i("hnsw-efc", 200));
        const std::string hnsw_index = a.str("hnsw-index", "");
        CgkLshParams cgp;
        cgp.r = static_cast<uint32_t>(a.i("cgk-r", 7));
        cgp.z_max = static_cast<uint32_t>(a.i("cgk-z", 7));
        cgp.L = static_cast<uint32_t>(a.i("cgk-L", 0));
        MinHashLshParams mhp;
        mhp.q = static_cast<uint32_t>(a.i("mh-q", 0));
        mhp.r = static_cast<uint32_t>(a.i("mh-r", 0));
        mhp.b_max = static_cast<uint32_t>(a.i("mh-bmax", 512));
        cgp.seed = mhp.seed = static_cast<uint64_t>(a.i("lsh-seed", 42));
        std::vector<uint64_t> cgk_zs, mh_bs;
        for (const auto& b : a.list("cgk-m", "4,6,8,10,12,16,20,24,32,48,64")) cgk_zs.push_back(std::stoull(b));
        for (const auto& b : a.list("mh-b", "1,2,4,8,16,32,64,128,256,512")) mh_bs.push_back(std::stoull(b));
        const std::string per_query_out = a.str("per-query-out", "");
        const std::string postings_out = a.str("postings-out", "");
        std::vector<uint32_t> entry_ks;
        for (const auto& b : a.list("entry-k", "64")) entry_ks.push_back(static_cast<uint32_t>(std::stoul(b)));
        GeEntryParams gep;
        gep.M = static_cast<uint32_t>(a.i("ge-M", 16));
        gep.ef_construction = static_cast<uint32_t>(a.i("ge-efc", 200));
        std::string ge_index_arg = a.str("ge-index", "");
        const bool ge_build_only = a.b("ge-build-only", false);
        const char* tr_env = std::getenv("TIMING_REGIME");
        const std::string timing_regime = tr_env && *tr_env ? tr_env : "-";
        if (warmup < 0 || repeats < 1) throw std::runtime_error("--warmup must be >= 0 and --repeats >= 1");
        const std::string gt_file = a.str("gt", "");
        const std::string gt_mode = a.str("gt-mode", "exact");
        const long long gt_check = a.i("gt-check", 20);
        if (!gt_file.empty() && taus.size() != 1)
            throw std::runtime_error("--gt FILE is valid for a single --tau only (ground truth depends on tau)");
        if (gt_mode != "exact" && gt_mode != "oracle") throw std::runtime_error("--gt-mode must be exact or oracle");

        // ---------------- build params
        BuildParams bp;
        bp.T = static_cast<uint32_t>(a.i("T", 2));
        bp.ell = static_cast<uint32_t>(a.i("ell", 3));
        bp.graph.R = static_cast<uint32_t>(a.i("R", 16));
        bp.graph.alpha = static_cast<float>(a.d("alpha", 1.2));
        bp.graph.certificates = a.b("certs", false);
        {
        }
        bp.scaffold.knn = static_cast<uint32_t>(a.i("knn", 16));
        bp.scaffold.knn_method = a.str("knn-method", "auto");
        bp.scaffold.exact_limit = a.i("exact-limit", 5000);
        bp.scaffold.nsw_M = static_cast<uint32_t>(a.i("nsw-M", 16));
        bp.scaffold.nsw_ef_construction = static_cast<uint32_t>(a.i("nsw-efc", 100));
        bp.scaffold.nsw_ef_search = static_cast<uint32_t>(a.i("nsw-efs", 100));
        bp.scaffold.beta = static_cast<float>(a.d("beta", 0.0));
        const uint64_t seed = a.i("seed", 42);
        bp.scaffold.seed = seed;
        bp.witness.seed = seed;
        bp.witness.init = a.str("init", "fixed");
        bp.witness.optimize = a.b("optimize", true);
        bp.witness.passes = static_cast<uint32_t>(a.i("passes", 10));
        bp.witness.lambda_g = a.d("lambda-g", 1.0);
        bp.witness.lambda_b = a.d("lambda-b", 1.0);
        bp.witness.lambda_f = a.d("lambda-f", 0.25);
        bp.witness.lambda_c = a.d("lambda-c", 1.0);
        bp.log_objective = a.b("log-objective", true);
        const std::string save = a.str("save-index", ""), load = a.str("load-index", "");
        const bool validate = a.b("validate", false);
        const std::string out = a.str("out", "");
        std::string manifest = a.str("manifest", out.empty() ? "" : out + ".build.txt");
        const std::string tag = a.str("tag", "");
#ifdef _OPENMP
        if (a.has("threads")) omp_set_num_threads(static_cast<int>(a.i("threads", 1)));
#else
        a.i("threads", 1);
#endif
        a.check_unused();

        // ---------------- index
        Index idx;
        const auto tb = std::chrono::steady_clock::now();
        if (!load.empty()) {
            idx = load_index(load, ds);
            std::fprintf(stderr, "loaded index %s (build params come from the file)\n", load.c_str());
        } else {
            idx = build_index(ds, bp);
        }
        const double t_build_or_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        if (!save.empty()) save_index(idx, save);
        if (validate) {
            validate_index(idx, ds);
            std::fprintf(stderr, "validate_index: ok\n");
        }
        NavVectors navv;  // --nav-dist hnswlib: HNSW-PF's distance function for the EditANN queues
        if (nav_dist == "hnswlib") {
            navv.build(ds);
            std::fprintf(stderr, "nav-dist hnswlib: %s, dim %zu, copy %.1f MB\n", navv.simd_name(), ds.dim,
                         navv.bytes() / 1048576.0);
        }
        PerGroupAdjacency pga;  // --edge-layout pergroup
        std::string pga_desc;
        if (edge_layout == "pergroup") {
            const auto tp0 = std::chrono::steady_clock::now();
            pga = build_per_group_adjacency(idx.groups, idx.graph);
            const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            const IndexBytes ib = index_bytes(idx, ds);
            const uint64_t shared_edge_bytes = ib.physical_edges + ib.edge_labels + ib.certificates;
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "edge_layout=pergroup slots=%zu entries=%zu pergroup_bytes=%llu "
                          "shared_edge_bytes=%llu (physical_edges + edge_labels + certificates) "
                          "total_excl_raw_pergroup=%llu derive_seconds=%.3f\n",
                          pga.num_slots(), pga.num_entries(), static_cast<unsigned long long>(pga.bytes()),
                          static_cast<unsigned long long>(shared_edge_bytes),
                          static_cast<unsigned long long>(ib.total - shared_edge_bytes + pga.bytes()), tp);
            pga_desc = buf;
            std::fprintf(stderr, "%s", pga_desc.c_str());
        }
        const std::string desc = describe_build(idx);
        std::fprintf(stderr, "%s", desc.c_str());
        if (!manifest.empty()) {
            std::ofstream m(manifest, std::ios::app);
            m << "=== " << (tag.empty() ? "build" : tag) << "  dataset=" << dataset_name << "\n" << desc;
            if (!load.empty()) m << "loaded_from=" << load << "\n";
            if (count_filter) m << "count_filter=1\n";
            if (count_seed > 0) m << "count_seed_ratio=" << count_seed << "\n";
            if (nav_dist == "hnswlib") m << "nav_dist=hnswlib (" << navv.simd_name() << ")\n";
            if (!ea_label.empty()) m << "editann_label=" << ea_label << "\n";
            m << pga_desc;
            m << "\n";
        }
        const BuildParams& P = idx.params;

        const IndexBytes IB = index_bytes(idx, ds);
        const long vmhwm_build = vmhwm_kb();
        {
            const std::string sz = describe_index_size(idx, ds);
            std::fprintf(stderr, "%s", sz.c_str());
            if (!manifest.empty()) {
                std::ofstream m(manifest, std::ios::app);
                m << "--- size/distribution (" << (tag.empty() ? "build" : tag) << ")\n" << sz
                  << "vmhwm_after_build_kb=" << vmhwm_build << "\n";
                if (!load.empty()) m << "load_seconds=" << t_build_or_load << "\n";
                m << "\n";
            }
        }

        // ---------------- --postings-out: P_Q per query (preloading share, computed offline), then exit
        if (!postings_out.empty()) {
            const bool hdr = !file_nonempty(postings_out);
            std::FILE* f = std::fopen(postings_out.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + postings_out);
            if (hdr) std::fputs("tag,query,qlen,T,ell,active_keys,active_postings\n", f);
            for (size_t i = 0; i < ql.size(); ++i)
                std::fprintf(f, "%s,%zu,%zu,%u,%u,%zu,%llu\n", tag.c_str(), i, ql[i].s.size(), P.T, P.ell,
                             active_keys(idx, ql[i].s).size(),
                             static_cast<unsigned long long>(active_postings(idx, ql[i].s)));
            std::fclose(f);
            return 0;
        }

        // ---------------- global-entry sidecar (only when editann_ge is requested or --ge-build-only)
        const bool want_ge = ge_build_only || std::find(methods.begin(), methods.end(), "editann_ge") != methods.end();
        GeEntry ge;
        if (want_ge) {
            const std::string gf = !ge_index_arg.empty() ? ge_index_arg : (!load.empty() ? load + ".ge.hnsw" : "");
            if (!gf.empty() && file_nonempty(gf)) {
                ge.load(gf, idx, ds);
                std::fprintf(stderr, "ge_entry: loaded %s (M=%u efc=%u, built in %.3fs) in %.3fs\n", gf.c_str(),
                             ge.params.M, ge.params.ef_construction, ge.build_seconds, ge.load_seconds);
            } else {
                ge.build(idx, ds, gep);
                std::fprintf(stderr, "ge_entry: built M=%u efc=%u over %llu long objects in %.3fs\n", gep.M,
                             gep.ef_construction, (unsigned long long)ge.n_long, ge.build_seconds);
                if (!gf.empty()) ge.save(gf);
            }
            std::string gdesc;
            {
                char buf[512];
                std::snprintf(buf, sizeof buf,
                              "--- ge_entry (global-entry sidecar) file=%s M=%u efc=%u n_long=%llu main_fingerprint=%llx "
                              "build_seconds=%.3f bytes_excl_vectors=%llu file_bytes=%llu main_bytes_total=%llu "
                              "main_plus_ge_bytes=%llu main_build_s=%.3f main_plus_ge_build_s=%.3f\n",
                              gf.empty() ? "-" : gf.c_str(), ge.params.M, ge.params.ef_construction,
                              (unsigned long long)ge.n_long, (unsigned long long)ge.fingerprint, ge.build_seconds,
                              (unsigned long long)ge.bytes(), (unsigned long long)ge.file_bytes(),
                              (unsigned long long)IB.total, (unsigned long long)(IB.total + ge.bytes()),
                              idx.stats.t_total, idx.stats.t_total + ge.build_seconds);
                gdesc = buf;
            }
            std::fprintf(stderr, "%s", gdesc.c_str());
            if (!manifest.empty()) {
                std::ofstream m(manifest, std::ios::app);
                m << gdesc << "\n";
            }
        }
        if (ge_build_only) return 0;

        // ---------------- csv
        std::FILE* csv = nullptr;
        if (!out.empty()) {
            const bool header = !file_nonempty(out);
            const std::string hdr =
                             "tag,dataset,n,dim,metric,T,ell,R,alpha,knn,knn_method,init,optimize,lambda_g,lambda_b,"
                             "lambda_f,lambda_c,passes,seed,certs_built,method,tau,k,budget,use_certs,gt_source,"
                             "queries,empty_fq,recall,exact_match,invalid,shortfall,shortfall_queries,warmup,repeats,"
                             "qps,mean_ms,p50_ms,p95_ms,p99_ms,active_keys,distinct_portals,discovered,expanded,"
                             "adj_scanned,adj_active,ed_calls,interval_feasible,interval_infeasible,cert_updates,"
                             "short_candidates,short_ed_calls,scan_candidates,fallback_queries,budget_exhausted_queries,"
                             "t_activation_ms,t_short_ms,t_search_ms,t_finalize_ms,detailed_timing,t_scorequeue_ms,"
                             "t_adjacency_ms,t_predicate_ms,build_s,build_compat_s,build_components_s,groups,"
                             "memberships,edges,label_incidences,bytes_dictionary,bytes_memberships,bytes_edges,"
                             "bytes_labels,bytes_certs,bytes_short,bytes_total,vmhwm_build_kb,vmhwm_kb,method_build_s,"
                             "method_bytes,pf_rounds,version,entry_k,ge_dist,ge_seeds,ge_build_s,ge_bytes,"
                             "main_plus_ge_bytes,timing_regime,t_act_keys_ms,t_act_portal_ms,t_act_ge_ms,t_act_score_ms,scored_candidates\n";
            if (!header) {  // never append rows to a file with a different column layout
                std::ifstream in(out);
                std::string first;
                std::getline(in, first);
                if (first + "\n" != hdr)
                    throw std::runtime_error(out + " has a different CSV header (older layout); write to a new file");
            }
            csv = std::fopen(out.c_str(), "a");
            if (!csv) throw std::runtime_error("cannot open " + out);
            if (header) std::fputs(hdr.c_str(), csv);
        }

        std::printf("%-12s %4s %6s %5s %8s %6s %7s %7s %9s %9s %10s %10s %9s\n", "method", "tau", "budget", "certs",
                    "recall", "emptyF", "invalid", "short", "qps", "p95_ms", "expanded", "discovered", "ed_calls");

        struct Config {
            std::string method;
            uint64_t budget;
            bool uc;
            uint32_t entry_k = 0;    // editann_ge only
            uint32_t ef_mult = 1;    // hnsw_pf only: efSearch = max(ef_mult * K_r, ef_min)
            bool one_round = false;  // hnsw_pf only: method hnsw_pf_1r
            uint32_t ef_min = 0;     // hnsw_pf only
        };
        std::vector<Config> configs;
        for (const auto& m : methods) {
            if (m != "editann" && m != "editann_ge" && m != "witness_scan" && m != "witness_scan_cf" && m != "witness_sort" && m != "witness_sort_budget" && m != "exact" && m != "ed_pre" &&
                m != "hnsw_pf" && m != "hnsw_pf_1r" && m != "acorn_1" && m != "acorn_gamma" && m != "cgk_lsh" && m != "minhash_lsh")
                throw std::runtime_error("unknown method '" + m + "'");
            if (m == "editann_ge") {
                for (uint32_t ek : entry_ks)
                    for (uint64_t b : budgets)
                        for (int uc : use_certs) {
                            if (uc && !idx.graph.has_certificates) continue;
                            configs.push_back({m, b, uc != 0, ek});
                        }
            } else if (m == "editann") {
                for (uint64_t b : budgets)
                    for (int uc : use_certs) {
                        if (uc && !idx.graph.has_certificates) {
                            std::fprintf(stderr, "skipping use-certs=1: index has no certificates (build with --certs 1)\n");
                            continue;
                        }
                        configs.push_back({m, b, uc != 0});
                    }
            } else if (m == "witness_sort_budget") {
                for (uint64_t b : budgets) configs.push_back({m, b, false});
            } else if (m == "hnsw_pf" || m == "hnsw_pf_1r") {
                for (uint64_t b : pf_budgets)
                    for (uint32_t c : pf_ef_mults)
                        for (uint32_t f : pf_ef_mins) configs.push_back({"hnsw_pf", b, false, 0, c, m == "hnsw_pf_1r", f});
            } else if (m == "cgk_lsh") {
                for (uint64_t b : cgk_zs) configs.push_back({m, b, false});
            } else if (m == "minhash_lsh") {
                for (uint64_t b : mh_bs) configs.push_back({m, b, false});
            } else if (m == "acorn_1" || m == "acorn_gamma") {
                if (!AcornBl::available()) throw std::runtime_error(m + ": built without ACORN (-DEDITANN_ACORN_DIR)");
                for (uint64_t b : acorn_efs) configs.push_back({m, b, false});
            } else {
                configs.push_back({m, kUnlimited, false});
            }
        }

        StringIds sids;
        if (distinct) {
            for (const auto& c : configs)
                if (c.method != "editann" && c.method != "editann_ge" && c.method != "hnsw_pf" && c.method != "ed_pre")
                    throw std::runtime_error("--distinct-strings: not supported by method " + c.method);
            sids = build_string_ids(ds);
            std::fprintf(stderr, "distinct strings: %u of %zu objects\n", sids.count, ds.size());
        }

        // HNSW-PF index over all objects (independent of tau): load if the file exists, else build (and save)
        HnswPf hpf;
        for (const auto& c : configs)
            if (c.method == "hnsw_pf" && !hpf.ready()) {
                if (!hnsw_index.empty() && file_nonempty(hnsw_index)) {
                    hpf.load(hnsw_index, ds);
                    std::fprintf(stderr, "hnsw_pf: loaded %s (M=%u efc=%u) in %.3fs\n", hnsw_index.c_str(), hpf.params.M,
                                 hpf.params.ef_construction, hpf.build_seconds);
                } else {
                    hpf.build(ds, hp);
                    std::fprintf(stderr, "hnsw_pf: built M=%u efc=%u in %.3fs\n", hp.M, hp.ef_construction,
                                 hpf.build_seconds);
                    if (!hnsw_index.empty()) hpf.save(hnsw_index);
                }
                if (!manifest.empty()) {
                    std::ofstream m(manifest, std::ios::app);
                    m << "--- hnsw_pf M=" << hpf.params.M << " efc=" << hpf.params.ef_construction
                      << (hnsw_index.empty() ? "" : " file=" + hnsw_index) << " seconds=" << hpf.build_seconds
                      << " bytes_excl_vectors=" << hpf.bytes() << " vmhwm_kb=" << vmhwm_kb() << "\n\n";
                }
            }

        // ACORN indexes (independent of tau), built once
        AcornBl acorn1, acorng;
        for (const auto& c : configs) {
            AcornBl* A = c.method == "acorn_1" ? &acorn1 : c.method == "acorn_gamma" ? &acorng : nullptr;
            if (!A || A->ready()) continue;
            const AcornParams& ap = c.method == "acorn_1" ? acp_one : acp_gamma;
            const std::string af = acorn_index.empty() ? "" : acorn_index + "." + c.method;
            const bool loaded = !af.empty() && file_nonempty(af);
            if (loaded) A->load(af, ds);
            else A->build(ds, ap);
            if (!af.empty() && !loaded) A->save(af);
            std::fprintf(stderr, "%s: %s M=%d gamma=%d M_beta=%d in %.3fs\n", c.method.c_str(),
                         loaded ? ("loaded " + af).c_str() : "built", A->params.M, A->params.gamma, A->params.M_beta,
                         A->build_seconds);
            if (!manifest.empty()) {
                std::ofstream m(manifest, std::ios::app);
                m << "--- " << c.method << " M=" << A->params.M << " gamma=" << A->params.gamma
                  << " M_beta=" << A->params.M_beta << (loaded ? " loaded_from=" + af : std::string(" built"))
                  << " seconds=" << A->build_seconds << " vmhwm_kb=" << vmhwm_kb() << "\n\n";
            }
        }

        for (uint32_t tau : taus) {
            std::vector<Query> qs(ql.size());
            for (size_t i = 0; i < ql.size(); ++i) {
                qs[i].v = ql[i].v;
                qs[i].s = ql[i].s;
                qs[i].tau = tau;
                qs[i].k = k;
                qs[i].exclude_id = src.empty() ? -1 : src[i];
            }
            // ground truth
            std::vector<std::vector<ObjectId>> gt;
            std::string gt_source;
            if (!gt_file.empty()) {
                gt = io::read_groundtruth(gt_file);
                if (gt.size() < qs.size())
                    throw std::runtime_error(gt_file + " has " + std::to_string(gt.size()) + " lines for " +
                                             std::to_string(qs.size()) + " queries");
                gt.resize(qs.size());
                // the file must be consistent with this tau / exclusion rule
                size_t bad = 0, total = 0;
                for (size_t i = 0; i < qs.size(); ++i)
                    for (ObjectId id : gt[i]) {
                        ++total;
                        if (id >= ds.size() || static_cast<int64_t>(id) == qs[i].exclude_id ||
                            edit_distance_within(ds.str[id], qs[i].s, tau) > tau)
                            ++bad;
                    }
                if (bad)
                    throw std::runtime_error(gt_file + ": " + std::to_string(bad) + " of " + std::to_string(total) +
                                             " ground-truth ids violate ED <= " + std::to_string(tau) +
                                             " (or the exclusion rule) -- the file was generated with other parameters");
                // spot-check: recompute the first queries exactly; a GT generated with a
                // different tau / k / exclusion rule / tie-breaking shows up here
                const size_t nchk = std::min<size_t>(qs.size(), static_cast<size_t>(gt_check));
                size_t diff = 0;
                for (size_t i = 0; i < nchk; ++i) {
                    std::vector<ObjectId> ids;
                    for (const auto& h : exact_scan(ds, qs[i], nullptr)) ids.push_back(h.id);
                    std::vector<ObjectId> g = gt[i];
                    if (g.size() > k) g.resize(k);
                    diff += ids != g;  // a line must hold exactly the first min(k, |F_Q|) objects
                }
                if (diff)
                    throw std::runtime_error(
                        gt_file + ": " + std::to_string(diff) + " of the first " + std::to_string(nchk) +
                        " lines differ from an exact scan at tau=" + std::to_string(tau) + " k=" + std::to_string(k) +
                        " (another tau, k, exclusion rule or tie-breaking, or a truncated line); regenerate it with "
                        "generate_groundtruth");
                gt_source = "file";
            } else {
                gt.resize(qs.size());
#pragma omp parallel for schedule(dynamic, 1)
                for (long long i = 0; i < static_cast<long long>(qs.size()); ++i) {
                    auto r = gt_mode == "oracle" ? oracle::topk(ds, qs[i]) : exact_scan(ds, qs[i], nullptr);
                    for (const auto& h : r) gt[i].push_back(h.id);
                }
                gt_source = gt_mode;
            }

            // per-tau baseline indexes (built here, timed separately from the EditANN build)
            EdPreIndex ep;
            bool have_ep = false;
            for (const auto& c : configs)
                if (c.method == "ed_pre" && !have_ep) {
                    ep = build_ed_pre(ds, tau, distinct ? &sids : nullptr);
                    have_ep = true;
                    std::fprintf(stderr, "ed_pre index tau=%u: keys=%llu postings=%llu bytes=%llu build=%.3fs\n", tau,
                                 (unsigned long long)ep.keys, (unsigned long long)ep.postings,
                                 (unsigned long long)ep.bytes, ep.build_seconds);
                    if (!manifest.empty()) {
                        std::ofstream m(manifest, std::ios::app);
                        m << "--- ed_pre tau=" << tau << " keys=" << ep.keys << " postings=" << ep.postings
                          << " bytes=" << ep.bytes << " build_seconds=" << ep.build_seconds << "\n\n";
                    }
                }

            std::map<uint64_t, CgkLshIndex> cgk;  // one index per signature length m
            MinHashLshIndex mhl;
            bool have_mhl = false;
            for (const auto& c : configs) {
                if (c.method == "cgk_lsh" && !cgk.count(c.budget)) {
                    CgkLshParams cm = cgp;
                    cm.m = static_cast<uint32_t>(c.budget);
                    const CgkLshIndex& ci = cgk[c.budget] = build_cgk_lsh(ds, tau, cm);
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "--- cgk_lsh tau=%u r=%u z_max=%u m=%u L=%u seed=%llu bytes=%llu build_seconds=%.3f\n",
                                  tau, ci.params.r, ci.params.z_max, ci.params.m, ci.params.L,
                                  (unsigned long long)ci.params.seed, (unsigned long long)ci.bytes(), ci.build_seconds);
                    std::fprintf(stderr, "%s", buf);
                    if (!manifest.empty()) std::ofstream(manifest, std::ios::app) << buf << "\n";
                }
                if (c.method == "minhash_lsh" && !have_mhl) {
                    mhl = build_minhash_lsh(ds, tau, mhp);
                    have_mhl = true;
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "--- minhash_lsh tau=%u q=%u r=%u b_max=%u seed=%llu bytes=%llu build_seconds=%.3f\n",
                                  tau, mhl.params.q, mhl.params.r, mhl.params.b_max, (unsigned long long)mhl.params.seed,
                                  (unsigned long long)mhl.bytes(), mhl.build_seconds);
                    std::fprintf(stderr, "%s", buf);
                    if (!manifest.empty()) std::ofstream(manifest, std::ios::app) << buf << "\n";
                }
            }

            // One pass of a configuration over all queries.
            struct Pass {
                std::vector<double> lat;  // ms per query
                std::vector<std::vector<Hit>> res;
                QueryStats sum;
                uint64_t fallback = 0, exhausted = 0;
            };
            auto run_pass = [&](const Config& c, bool timing) {
                Pass ps;
                SearchParams sp;
                sp.budget = c.budget;
                sp.strings = distinct ? &sids : nullptr;
                sp.use_certificates = c.uc;
                sp.detailed_timing = timing;
                sp.check_intervals = check_iv;
                sp.count_filter = count_filter;
                sp.count_seed_ratio = count_seed;
                sp.nav = navv.ready() ? &navv : nullptr;
                sp.per_group = edge_layout == "pergroup" ? &pga : nullptr;
                ps.lat.resize(qs.size());
                ps.res.resize(qs.size());
                for (size_t i = 0; i < qs.size(); ++i) {
                    QueryStats st;
                    const auto t0 = std::chrono::steady_clock::now();
                    std::vector<Hit> r;
                    if (c.method == "editann") r = editann_search(idx, ds, qs[i], sp, &st);
                    else if (c.method == "editann_ge") {
                        SearchParams sg = sp;
                        sg.ge = &ge;
                        sg.entry_k = c.entry_k;
                        r = editann_search(idx, ds, qs[i], sg, &st);
                    }
                    else if (c.method == "witness_scan") r = witness_scan(idx, ds, qs[i], &st);
                    else if (c.method == "witness_scan_cf") r = witness_scan_cf(idx, ds, qs[i], &st);
                    else if (c.method == "witness_sort") r = witness_sort(idx, ds, qs[i], &st);
                    else if (c.method == "witness_sort_budget") r = witness_sort_budget(idx, ds, qs[i], sp, &st);
                    else if (c.method == "ed_pre") r = ed_pre_search(ep, ds, qs[i], &st, timing);
                    else if (c.method == "acorn_1") r = acorn1.search(ds, qs[i], c.budget, &st);
                    else if (c.method == "acorn_gamma") r = acorng.search(ds, qs[i], c.budget, &st);
                    else if (c.method == "hnsw_pf") r = hpf.search(ds, qs[i], c.budget, &st, timing, HnswPfQuery{c.ef_mult, c.one_round, c.ef_min, distinct ? &sids : nullptr});
                    else if (c.method == "cgk_lsh") r = cgk_lsh_search(cgk.at(c.budget), ds, qs[i], cgp.z_max, &st, timing);
                    else if (c.method == "minhash_lsh") r = minhash_lsh_search(mhl, ds, qs[i], static_cast<uint32_t>(c.budget), &st, timing);
                    else r = exact_scan(ds, qs[i], &st);
                    ps.lat[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    ps.res[i] = std::move(r);
                    ps.sum.add(st);
                    ps.fallback += st.fallback_full_scan;
                    ps.exhausted += st.budget_exhausted;
                }
                return ps;
            };

            // warm-up passes (fixed order), then `repeats` measured passes with the
            // configuration order shuffled per repetition (paper Section 5.1)
            for (int w = 0; w < warmup; ++w)
                for (const auto& c : configs) (void)run_pass(c, false);
            struct Acc {
                std::vector<double> lat_sum;
                QueryStats first, tsum;  // counters from the first repetition; times summed over repetitions
                std::vector<std::vector<Hit>> res;
                uint64_t fallback = 0, exhausted = 0;
                QueryStats detail;
            };
            std::vector<Acc> acc(configs.size());
            std::mt19937_64 order_rng(order_seed + 1000003ull * tau);
            for (int rep = 0; rep < repeats; ++rep) {
                std::vector<size_t> order(configs.size());
                for (size_t c = 0; c < order.size(); ++c) order[c] = c;
                std::shuffle(order.begin(), order.end(), order_rng);
                std::string ord;
                for (size_t c : order) ord += " " + std::to_string(c);
                std::fprintf(stderr, "tau=%u repetition %d order:%s\n", tau, rep + 1, ord.c_str());
                for (size_t c : order) {
                    Pass ps = run_pass(configs[c], false);
                    Acc& A = acc[c];
                    if (rep == 0) {
                        A.lat_sum = ps.lat;
                        A.first = ps.sum;
                        A.res = std::move(ps.res);
                        A.fallback = ps.fallback;
                        A.exhausted = ps.exhausted;
                    } else {
                        for (size_t i = 0; i < qs.size(); ++i) {
                            A.lat_sum[i] += ps.lat[i];
                            if (ps.res[i].size() != A.res[i].size() ||
                                !std::equal(ps.res[i].begin(), ps.res[i].end(), A.res[i].begin(),
                                            [](const Hit& x, const Hit& y) { return x.id == y.id && x.dist == y.dist; }))
                                throw ConsistencyError("answers differ between repetitions (method " + configs[c].method + ")");
                        }
                    }
                    A.tsum.add(ps.sum);
                }
            }
            if (detailed)
                for (size_t c = 0; c < configs.size(); ++c)
                    if (configs[c].method.rfind("witness_s", 0) != 0 && configs[c].method != "exact")
                        acc[c].detail = run_pass(configs[c], true).sum;

            if (!dump_answers.empty()) {
                std::FILE* df = std::fopen(dump_answers.c_str(), "a");
                if (!df) throw std::runtime_error("cannot open " + dump_answers);
                for (size_t c = 0; c < configs.size(); ++c)
                    for (size_t i = 0; i < qs.size(); ++i) {
                        const std::string mname = configs[c].method == "editann_ge"
                                                      ? "editann_ge:" + std::to_string(configs[c].entry_k)
                                                      : configs[c].method;
                        std::fprintf(df, "%s %u %s %s %d %zu", tag.c_str(), tau, mname.c_str(),
                                     budget_str(configs[c].budget).c_str(), configs[c].uc ? 1 : 0, i);
                        for (const auto& h : acc[c].res[i]) {
                            uint32_t bits;
                            std::memcpy(&bits, &h.dist, 4);
                            std::fprintf(df, " %u:%08x", h.id, bits);
                        }
                        std::fprintf(df, "\n");
                    }
                std::fclose(df);
            }
            for (size_t c = 0; c < configs.size(); ++c) {
                const Config& cf = configs[c];
                Acc& A = acc[c];
                EvalSummary ev;
                std::vector<QueryEval> qev(qs.size());
                for (size_t i = 0; i < qs.size(); ++i) {
                    auto e = evaluate(ds, qs[i], A.res[i], gt[i]);
                    if (e.outside_gt)
                        throw std::runtime_error("ground-truth line " + std::to_string(i) + " lists fewer than k ids, but " +
                                                 cf.method + " returned an eligible object outside it: the ground truth is incomplete");
                    qev[i] = e;
                    std::vector<ObjectId> rid;
                    for (const auto& h : A.res[i]) rid.push_back(h.id);
                    std::vector<ObjectId> g = gt[i];
                    if (g.size() > k) g.resize(k);
                    ev.add(e, rid == g);
                }
                std::vector<double> lat(qs.size());
                double tot = 0;
                for (size_t i = 0; i < qs.size(); ++i) {
                    lat[i] = A.lat_sum[i] / repeats;
                    tot += lat[i];
                }
                const double nq = std::max<double>(1.0, static_cast<double>(qs.size()));
                const double nqr = nq * repeats;
                const double qps = tot > 0 ? 1000.0 * qs.size() / tot : 0;
                const auto& S = A.first;
                const auto& TS = A.tsum;
                const auto& D = A.detail;
                const bool has_detail = detailed && cf.method.rfind("witness_s", 0) != 0 && cf.method != "exact";
                const double mbuild = cf.method == "ed_pre" ? ep.build_seconds
                                      : cf.method == "acorn_1" ? acorn1.build_seconds
                                      : cf.method == "acorn_gamma" ? acorng.build_seconds
                                      : cf.method == "hnsw_pf" ? hpf.build_seconds
                                      : cf.method == "cgk_lsh" ? cgk.at(cf.budget).build_seconds
                                      : cf.method == "minhash_lsh" ? mhl.build_seconds
                                      : cf.method == "editann_ge" ? ge.build_seconds : 0.0;
                const unsigned long long mbytes = cf.method == "ed_pre" ? (unsigned long long)ep.bytes
                                                  : cf.method == "hnsw_pf" ? (unsigned long long)hpf.bytes()
                                                  : cf.method == "cgk_lsh" ? (unsigned long long)cgk.at(cf.budget).bytes()
                                                  : cf.method == "minhash_lsh" ? (unsigned long long)mhl.bytes()
                                                  : cf.method == "editann_ge" ? (unsigned long long)ge.bytes() : 0ull;
                const std::string bstr =
                    (cf.method == "editann" || cf.method == "editann_ge" || cf.method == "hnsw_pf" || cf.method == "acorn_1" ||
                     cf.method == "acorn_gamma" || cf.method == "cgk_lsh" || cf.method == "minhash_lsh" ||
                     cf.method == "witness_sort_budget")
                        ? budget_str(cf.budget)
                        : "-";
                auto csv_method = [&](const Config& c) -> std::string {
                    const bool ea = c.method == "editann" || c.method == "editann_ge";
                    std::string r = ea && !ea_label.empty() ? ea_label : c.method;  // --label: one name, S in entry_k
                    if (c.one_round) r += "_1r";
                    if (c.ef_mult > 1) r += "_ef" + std::to_string(c.ef_mult);
                    if (c.ef_min > 0) r += "_efmin" + std::to_string(c.ef_min);
                    if (distinct) r += "_ds";
                    return r;
                };
                const bool is_ea = cf.method == "editann" || cf.method == "editann_ge";
                // entry_k column: S for editann_ge; with --label also 0 for the portal start
                const std::string ek = cf.method == "editann_ge" ? std::to_string(cf.entry_k)
                                       : (cf.method == "editann" && !ea_label.empty()) ? "0" : "-";
                if (!per_query_out.empty()) {
                    const bool pq_header = !file_nonempty(per_query_out);
                    std::FILE* pf = std::fopen(per_query_out.c_str(), "a");
                    if (!pf) throw std::runtime_error("cannot open " + per_query_out);
                    if (pq_header)
                        std::fputs("tag,method,tau,budget,use_certs,entry_k,query,lat_ms,recall,kq,hits,invalid,empty_fq,"
                                   "repeats,timing_regime\n", pf);
                    for (size_t i = 0; i < qs.size(); ++i)
                        std::fprintf(pf, "%s,%s,%u,%s,%s,%s,%zu,%.5f,%.6f,%u,%u,%u,%d,%d,%s\n", tag.c_str(),
                                     csv_method(cf).c_str(), tau, bstr.c_str(),
                                     is_ea ? (cf.uc ? "1" : "0") : "-",
                                     ek.c_str(), i, lat[i],
                                     qev[i].empty_fq ? 0.0 : qev[i].recall, qev[i].kq, qev[i].hits, qev[i].invalid,
                                     qev[i].empty_fq ? 1 : 0, repeats, timing_regime.c_str());
                    std::fclose(pf);
                }
                const std::string cstr = is_ea ? std::to_string(cf.uc ? 1 : 0) : "-";
                const long hwm = vmhwm_kb();
                std::printf("%-12s %4u %6s %5s %8.4f %6llu %7llu %7llu %9.1f %9.3f %10.1f %10.1f %9.1f\n",
                            (cf.method == "editann_ge" ? "ge:" + std::to_string(cf.entry_k) : cf.method == "hnsw_pf" ? csv_method(cf) : cf.method).c_str(), tau,
                            bstr.c_str(), cstr.c_str(), ev.mean_recall(),
                            (unsigned long long)ev.empty_fq, (unsigned long long)ev.invalid,
                            (unsigned long long)ev.shortfall, qps, pct(lat, 0.95), S.expanded / nq, S.discovered / nq,
                            (S.ed_calls + S.short_ed_calls) / nq);
                std::fflush(stdout);
                if (csv) {
                    std::fprintf(
                        csv,
                        "%s,%s,%zu,%zu,%s,%u,%u,%u,%g,%u,%s,%s,%d,%g,%g,%g,%g,%u,%llu,%d,%s,%u,%u,%s,%s,%s,"
                        "%zu,%llu,%.6f,%llu,%llu,%llu,%llu,%d,%d,%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                        "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%llu,%.5f,%.5f,%.5f,%.5f,%d,%.5f,%.5f,%.5f,"
                        "%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%ld,%ld,%.3f,%llu,%.3f,%s,"
                        "%s,%.3f,%.3f,%.3f,%llu,%llu,%s,%.5f,%.5f,%.5f,%.5f,%.3f\n",
                        tag.c_str(), dataset_name.c_str(), ds.size(), ds.dim, metric_name(ds.metric), P.T, P.ell,
                        P.graph.R, P.graph.alpha, P.scaffold.knn, idx.stats.knn_method.c_str(), P.witness.init.c_str(),
                        P.witness.optimize ? 1 : 0, P.witness.lambda_g, P.witness.lambda_b, P.witness.lambda_f,
                        P.witness.lambda_c, P.witness.passes, (unsigned long long)P.scaffold.seed,
                        idx.graph.has_certificates ? 1 : 0, csv_method(cf).c_str(), tau, k, bstr.c_str(), cstr.c_str(),
                        gt_source.c_str(), qs.size(), (unsigned long long)ev.empty_fq, ev.mean_recall(),
                        (unsigned long long)ev.exact_match, (unsigned long long)ev.invalid,
                        (unsigned long long)ev.shortfall, (unsigned long long)ev.shortfall_queries, warmup, repeats,
                        qps, tot / nq, pct(lat, 0.5), pct(lat, 0.95), pct(lat, 0.99), S.active_keys / nq,
                        S.distinct_portals / nq, S.discovered / nq, S.expanded / nq, S.adj_scanned / nq,
                        S.adj_active / nq, S.ed_calls / nq, S.interval_feasible / nq, S.interval_infeasible / nq,
                        S.cert_updates / nq, S.short_candidates / nq, S.short_ed_calls / nq, S.scan_candidates / nq,
                        (unsigned long long)A.fallback, (unsigned long long)A.exhausted, 1e3 * TS.t_activation / nqr,
                        1e3 * TS.t_short / nqr, 1e3 * TS.t_search / nqr, 1e3 * TS.t_finalize / nqr, has_detail ? 1 : 0,
                        has_detail ? 1e3 * D.t_score_queue / nq : 0.0, has_detail ? 1e3 * D.t_adjacency / nq : 0.0,
                        has_detail ? 1e3 * D.t_predicate / nq : 0.0,
                        load.empty() ? idx.stats.t_total : t_build_or_load, idx.stats.t_compat,
                        idx.stats.t_components, (unsigned long long)idx.stats.groups,
                        (unsigned long long)idx.stats.memberships, (unsigned long long)idx.stats.physical_edges,
                        (unsigned long long)idx.stats.label_incidences, (unsigned long long)IB.dictionary,
                        (unsigned long long)IB.memberships, (unsigned long long)IB.physical_edges,
                        (unsigned long long)IB.edge_labels, (unsigned long long)IB.certificates,
                        (unsigned long long)IB.short_buckets, (unsigned long long)IB.total, vmhwm_build, hwm, mbuild,
                        mbytes, S.pf_rounds / nq, kSoftwareVersion,
                        ek.c_str(), S.ge_dist / nq,
                        S.ge_seeds / nq, cf.method == "editann_ge" ? ge.build_seconds : 0.0,
                        (unsigned long long)(cf.method == "editann_ge" ? ge.bytes() : 0),
                        (unsigned long long)(IB.total + (cf.method == "editann_ge" ? ge.bytes() : 0)),
                        timing_regime.c_str(), has_detail ? 1e3 * D.t_act_keys / nq : 0.0,
                        has_detail ? 1e3 * D.t_act_portal / nq : 0.0, has_detail ? 1e3 * D.t_act_ge / nq : 0.0,
                        has_detail ? 1e3 * D.t_act_score / nq : 0.0, S.scored_candidates / nq);
                    std::fflush(csv);
                }
            }
        }
        if (csv) std::fclose(csv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "editann_bench: %s\n", e.what());
        return 1;
    }
    return 0;
}
