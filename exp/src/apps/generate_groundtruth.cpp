// generate_groundtruth -- exact top-k under the edit-distance filter.
//
//   generate_groundtruth --vectors V --strings S --queries Q --tau T --k K --out GT
//                        [--metric l2|cosine] [--mode exact|oracle]
//                        [--source-ids FILE] [--check-oracle N] [--fq-count-out CSV]
//
// mode=exact  : length bound + banded threshold DP (fast; shares the DP
//               kernel with the methods, which the test suite checks
//               against the naive oracle).
// mode=oracle : the independent naive full-table DP over every object.
// --check-oracle N recomputes the first N queries with the naive oracle and
// aborts on any difference (default 0).
// --source-ids: one id per query line (or -1); that object is excluded from
// the answer, the same rule editann_bench applies to every method.
//
// --fq-count-out: also write |F_Q| of every query (CSV "query,fq_size"; a
// separate exact scan without the top-k cut, so the ground truth itself is
// computed exactly as without the option).
//
// Each output line holds min(k, |F_Q|) ids sorted by (distance, id); an
// empty line means F_Q is empty.

#include <chrono>
#include <cstdio>

#include "cli.h"
#include "io.h"
#include "oracle.h"
#include "query.h"

using namespace editann;

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        Dataset ds = io::load_dataset(a.req("vectors"), a.req("strings"));
        ds.metric = parse_metric(a.str("metric", "l2"));
        auto ql = io::read_queries(a.req("queries"), ds.dim);
        const uint32_t tau = static_cast<uint32_t>(a.i("tau", 0));
        const uint32_t k = static_cast<uint32_t>(a.i("k", 10));
        const std::string mode = a.str("mode", "exact");
        const std::string out = a.req("out");
        const long long check = a.i("check-oracle", 0);
        const std::string fq_out = a.str("fq-count-out", "");
        std::vector<int64_t> src;
        if (a.has("source-ids")) src = io::read_source_ids(a.str("source-ids"));
        a.check_unused();
        if (mode != "exact" && mode != "oracle") throw std::runtime_error("--mode must be exact or oracle");
        if (!src.empty() && src.size() != ql.size()) throw std::runtime_error("--source-ids line count != queries");

        std::vector<Query> qs(ql.size());
        for (size_t i = 0; i < ql.size(); ++i) {
            qs[i].v = ql[i].v;
            qs[i].s = ql[i].s;
            qs[i].tau = tau;
            qs[i].k = k;
            qs[i].exclude_id = src.empty() ? -1 : src[i];
        }
        std::vector<std::vector<ObjectId>> gt(qs.size());
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (long long i = 0; i < static_cast<long long>(qs.size()); ++i) {
            auto r = mode == "oracle" ? oracle::topk(ds, qs[i]) : exact_scan(ds, qs[i], nullptr);
            for (const auto& h : r) gt[i].push_back(h.id);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        long long bad = 0;
        const long long nc = std::min<long long>(check, static_cast<long long>(qs.size()));
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
        for (long long i = 0; i < nc; ++i) {
            auto r = oracle::topk(ds, qs[i]);
            std::vector<ObjectId> ids;
            for (const auto& h : r) ids.push_back(h.id);
            if (ids != gt[i]) ++bad;
        }
        if (bad) throw std::runtime_error(std::to_string(bad) + " queries differ from the naive oracle");
        io::write_groundtruth(out, gt);
        if (!fq_out.empty()) {
            std::vector<size_t> fq(qs.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long long i = 0; i < static_cast<long long>(qs.size()); ++i) {
                Query q = qs[i];
                q.k = static_cast<uint32_t>(ds.size());
                fq[i] = exact_scan(ds, q, nullptr).size();
            }
            FILE* f = std::fopen(fq_out.c_str(), "w");
            if (!f) throw std::runtime_error("cannot open " + fq_out);
            std::fprintf(f, "query,fq_size\n");
            for (size_t i = 0; i < fq.size(); ++i) {
                if (std::min<size_t>(fq[i], k) != gt[i].size()) throw std::runtime_error("|F_Q| count disagrees with the ground truth");
                std::fprintf(f, "%zu,%zu\n", i, fq[i]);
            }
            std::fclose(f);
        }
        size_t empty = 0, short_lines = 0;
        for (const auto& g : gt) {
            empty += g.empty();
            short_lines += (!g.empty() && g.size() < k);
        }
        std::fprintf(stderr,
                     "groundtruth: %zu queries, tau=%u k=%u mode=%s metric=%s, %.2fs; empty F_Q: %zu, |F_Q|<k: %zu%s\n",
                     qs.size(), tau, k, mode.c_str(), metric_name(ds.metric), secs, empty, short_lines,
                     nc ? (", oracle check passed on " + std::to_string(nc) + " queries").c_str() : "");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "generate_groundtruth: %s\n", e.what());
        return 1;
    }
    return 0;
}
