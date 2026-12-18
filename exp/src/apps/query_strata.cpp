// query_strata -- per-query stratification quantities (paper Section 5.1).
//
// For every query: |s_q| (code points); for every tau in --taus, |F_Q| (objects with
// ED(s_x, s_q) <= tau, the source id excluded) and the fraction of feasible objects among
// the unfiltered top-`--topk` vector neighbors (the source id excluded from the neighbors
// as well). Brute force (exact), so it is the reference for the strata.
//
// Usage:
//   query_strata --dataset DIR | --vectors F --strings F   --queries Q [--source-ids S]
//                [--metric l2|cosine] [--taus 0,1,2,3] [--topk 100] [--threads N] --out CSV
// CSV columns: query,len,fq_tau<t>...,top<k>_feasible_tau<t>...

#include <algorithm>
#include <cstdio>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli.h"
#include "edit_distance.h"
#include "io.h"

using namespace editann;

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        std::string vp = a.str("vectors", ""), sp = a.str("strings", "");
        const std::string dir = a.str("dataset", "");
        if (!dir.empty()) {
            if (vp.empty()) vp = dir + "/vectors.fvecs";
            if (sp.empty()) sp = dir + "/strings.txt";
        }
        const std::string qp = a.str("queries", ""), srcp = a.str("source-ids", ""), out = a.str("out", "");
        const Metric metric = parse_metric(a.str("metric", "l2"));
        const size_t topk = static_cast<size_t>(a.i("topk", 100));
        std::vector<uint32_t> taus;
        for (const auto& t : a.list("taus", "0,1,2,3")) taus.push_back(static_cast<uint32_t>(std::stoul(t)));
#ifdef _OPENMP
        if (a.has("threads")) omp_set_num_threads(static_cast<int>(a.i("threads", 1)));
#else
        a.i("threads", 1);
#endif
        a.check_unused();
        if (vp.empty() || sp.empty() || qp.empty() || out.empty())
            throw std::runtime_error("need --dataset (or --vectors/--strings), --queries and --out");
        Dataset ds = io::load_dataset(vp, sp);
        ds.metric = metric;
        const auto ql = io::read_queries(qp, ds.dim);
        std::vector<int64_t> src = srcp.empty() ? std::vector<int64_t>(ql.size(), -1) : io::read_source_ids(srcp);
        if (src.size() < ql.size()) throw std::runtime_error("fewer source ids than queries");
        const uint32_t tmax = *std::max_element(taus.begin(), taus.end());
        std::vector<std::vector<ObjectId>> by_len;
        for (size_t x = 0; x < ds.size(); ++x) {
            if (ds.str[x].size() >= by_len.size()) by_len.resize(ds.str[x].size() + 1);
            by_len[ds.str[x].size()].push_back(static_cast<ObjectId>(x));
        }
        const size_t nq = ql.size(), T = taus.size();
        std::vector<std::vector<uint64_t>> fq(nq, std::vector<uint64_t>(T, 0));
        std::vector<std::vector<double>> ff(nq, std::vector<double>(T, 0));
#pragma omp parallel for schedule(dynamic, 1)
        for (long long qi = 0; qi < static_cast<long long>(nq); ++qi) {
            const U32& s = ql[qi].s;
            const size_t ls = s.size(), lo = ls > tmax ? ls - tmax : 0, hi = ls + tmax;
            std::vector<uint8_t> dist(ds.size(), static_cast<uint8_t>(tmax + 1));
            for (size_t l = lo; l <= hi && l < by_len.size(); ++l)
                for (ObjectId x : by_len[l]) {
                    if (static_cast<int64_t>(x) == src[qi]) continue;
                    dist[x] = static_cast<uint8_t>(edit_distance_within(ds.str[x], s, tmax));
                }
            for (size_t t = 0; t < T; ++t) {
                uint64_t c = 0;
                for (size_t l = lo; l <= hi && l < by_len.size(); ++l)
                    for (ObjectId x : by_len[l]) c += dist[x] <= taus[t];
                fq[qi][t] = c;
            }
            std::vector<Hit> h;
            h.reserve(ds.size());
            for (size_t x = 0; x < ds.size(); ++x)
                if (static_cast<int64_t>(x) != src[qi]) h.push_back(Hit{ds.score_to(static_cast<ObjectId>(x), ql[qi].v.data()), static_cast<ObjectId>(x)});
            const size_t kk = std::min(topk, h.size());
            std::partial_sort(h.begin(), h.begin() + kk, h.end(), hit_less);
            for (size_t t = 0; t < T; ++t) {
                size_t c = 0;
                for (size_t j = 0; j < kk; ++j) c += dist[h[j].id] <= taus[t];
                ff[qi][t] = kk ? double(c) / kk : 0.0;
            }
        }
        std::FILE* f = std::fopen(out.c_str(), "w");
        if (!f) throw std::runtime_error("cannot open " + out);
        std::fprintf(f, "query,len");
        for (uint32_t t : taus) std::fprintf(f, ",fq_tau%u", t);
        for (uint32_t t : taus) std::fprintf(f, ",top%zu_feasible_tau%u", topk, t);
        std::fprintf(f, "\n");
        for (size_t qi = 0; qi < nq; ++qi) {
            std::fprintf(f, "%zu,%zu", qi, ql[qi].s.size());
            for (size_t t = 0; t < T; ++t) std::fprintf(f, ",%llu", (unsigned long long)fq[qi][t]);
            for (size_t t = 0; t < T; ++t) std::fprintf(f, ",%.4f", ff[qi][t]);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
        std::fprintf(stderr, "query_strata: %zu queries, n=%zu -> %s\n", nq, ds.size(), out.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "query_strata: %s\n", e.what());
        return 1;
    }
    return 0;
}
