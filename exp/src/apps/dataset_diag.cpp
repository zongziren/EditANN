// dataset_diag -- screening statistics for a candidate dataset.
//
// Samples, with a seeded permutation of the N lines of --strings, `--queries` held-out
// records (removed from the database) and a database of the next `--db` records, then
// reports:
//   * database string-length distribution (code points), alphabet size, duplicate rate;
//   * |D_S|/n for every (T, ell): fraction of database strings with |s| < (T+1)*ell;
//   * |F_Q| distribution over the held-out queries for tau in --taus
//     (buckets 0, 1-9, 10-99, 100-999, >=1000; non-empty fraction; median; mean);
//   * with --vectors: for every tau, the mean fraction of feasible objects
//     (ED <= tau) among the unfiltered top-`--topk` vector neighbors of each query.
// Nothing is written except the report on stdout and (optionally) one CSV row per tau
// appended to --csv. The input files are only read.
//
// Usage:
//   dataset_diag --strings F [--vectors F.fvecs --metric l2|cosine] [--name NAME]
//                [--db 100000] [--queries 1000] [--seed 1] [--taus 1,2,3]
//                [--Ts 1,2,3] [--ells 2,3,4,5,6] [--topk 100] [--threads N] [--csv F]

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli.h"
#include "edit_distance.h"
#include "io.h"

using namespace editann;

namespace {

bool file_nonempty(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    return f && f.tellg() > 0;
}

// Reads the rows `rows` (returned in that order) of an fvecs file with one sequential
// pass (random seeks on a large file on disk are far slower).
std::vector<float> read_fvecs_rows(const std::string& path, const std::vector<size_t>& rows, size_t* dim_out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    int32_t d = 0;
    if (std::fread(&d, 4, 1, f) != 1 || d <= 0) throw std::runtime_error("bad fvecs header in " + path);
    std::rewind(f);
    const size_t dim = static_cast<size_t>(d);
    std::vector<std::pair<size_t, size_t>> order(rows.size());  // (row, output slot)
    for (size_t i = 0; i < rows.size(); ++i) order[i] = {rows[i], i};
    std::sort(order.begin(), order.end());
    std::vector<float> out(rows.size() * dim), buf(dim);
    size_t row = 0, next = 0;
    while (next < order.size()) {
        int32_t dd = 0;
        if (std::fread(&dd, 4, 1, f) != 1 || dd != d) throw std::runtime_error("bad or short fvecs file " + path);
        if (std::fread(buf.data(), 4, dim, f) != dim) throw std::runtime_error("short fvecs record");
        while (next < order.size() && order[next].first == row) {
            std::copy(buf.begin(), buf.end(), out.begin() + order[next].second * dim);
            ++next;
        }
        ++row;
    }
    std::fclose(f);
    *dim_out = dim;
    return out;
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
        const std::string sp = a.str("strings", ""), vp = a.str("vectors", ""), csvp = a.str("csv", "");
        const std::string name = a.str("name", sp);
        const Metric metric = parse_metric(a.str("metric", "l2"));
        const size_t ndb_req = static_cast<size_t>(a.i("db", 100000)), nq_req = static_cast<size_t>(a.i("queries", 1000));
        const uint64_t seed = static_cast<uint64_t>(a.i("seed", 1));
        const size_t topk = static_cast<size_t>(a.i("topk", 100));
        std::vector<uint32_t> taus, Ts, ells;
        for (const auto& t : a.list("taus", "1,2,3")) taus.push_back(static_cast<uint32_t>(std::stoul(t)));
        for (const auto& t : a.list("Ts", "1,2,3")) Ts.push_back(static_cast<uint32_t>(std::stoul(t)));
        for (const auto& t : a.list("ells", "2,3,4,5,6")) ells.push_back(static_cast<uint32_t>(std::stoul(t)));
#ifdef _OPENMP
        if (a.has("threads")) omp_set_num_threads(static_cast<int>(a.i("threads", 1)));
#else
        a.i("threads", 1);
#endif
        a.check_unused();
        if (sp.empty()) throw std::runtime_error("--strings is required");
        const uint32_t tmax = *std::max_element(taus.begin(), taus.end());

        std::vector<U32> all = io::read_strings(sp);
        const size_t N = all.size();
        std::vector<size_t> perm(N);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937_64 rng(seed);
        std::shuffle(perm.begin(), perm.end(), rng);
        const size_t nq = std::min(nq_req, N / 2), ndb = std::min(ndb_req, N - nq);
        std::vector<size_t> qrows(perm.begin(), perm.begin() + nq), drows(perm.begin() + nq, perm.begin() + nq + ndb);
        std::vector<U32> qs(nq), db(ndb);
        for (size_t i = 0; i < nq; ++i) qs[i] = all[qrows[i]];
        for (size_t i = 0; i < ndb; ++i) db[i] = all[drows[i]];
        all.clear();
        all.shrink_to_fit();

        // database statistics
        std::vector<double> lens(ndb);
        std::set<uint32_t> alpha;
        for (size_t i = 0; i < ndb; ++i) {
            lens[i] = static_cast<double>(db[i].size());
            for (uint32_t c : db[i]) alpha.insert(c);
        }
        std::map<U32, uint32_t> cnt;
        for (const auto& s : db) ++cnt[s];
        size_t dup = 0;
        for (const auto& s : db) dup += cnt[s] > 1;
        const double mean_len = ndb ? std::accumulate(lens.begin(), lens.end(), 0.0) / ndb : 0;

        std::printf("# dataset_diag %s\n", name.c_str());
        std::printf("source_lines=%zu db=%zu heldout_queries=%zu seed=%llu\n", N, ndb, nq, (unsigned long long)seed);
        std::printf("length: min=%.0f p10=%.0f p25=%.0f p50=%.0f p75=%.0f p90=%.0f p99=%.0f max=%.0f mean=%.2f\n",
                    pct(lens, 0), pct(lens, .1), pct(lens, .25), pct(lens, .5), pct(lens, .75), pct(lens, .9),
                    pct(lens, .99), pct(lens, 1), mean_len);
        std::printf("alphabet=%zu duplicate_fraction=%.4f distinct=%zu\n", alpha.size(), ndb ? double(dup) / ndb : 0.0,
                    cnt.size());
        std::printf("|D_S|/n (|s| < (T+1)*ell):\n  T\\ell");
        for (uint32_t l : ells) std::printf(" %7u", l);
        std::printf("\n");
        std::map<std::pair<uint32_t, uint32_t>, double> ds_frac;
        for (uint32_t T : Ts) {
            std::printf("  %5u", T);
            for (uint32_t l : ells) {
                size_t c = 0;
                for (double x : lens) c += x < (T + 1.0) * l;
                ds_frac[{T, l}] = ndb ? double(c) / ndb : 0.0;
                std::printf(" %7.4f", ds_frac[{T, l}]);
            }
            std::printf("\n");
        }

        // |F_Q| per tau: one bounded DP at tmax per (query, length-compatible object)
        std::vector<std::vector<uint32_t>> by_len;
        for (size_t i = 0; i < ndb; ++i) {
            if (db[i].size() >= by_len.size()) by_len.resize(db[i].size() + 1);
            by_len[db[i].size()].push_back(static_cast<uint32_t>(i));
        }
        std::vector<std::vector<uint64_t>> fq(taus.size(), std::vector<uint64_t>(nq, 0));
        std::vector<std::vector<uint8_t>> qdist(nq);  // only filled with vectors: ED (capped tmax+1) per db object
        const bool vec = !vp.empty();
#pragma omp parallel for schedule(dynamic, 1)
        for (long long qi = 0; qi < static_cast<long long>(nq); ++qi) {
            const U32& s = qs[qi];
            const size_t ls = s.size(), lo = ls > tmax ? ls - tmax : 0, hi = ls + tmax;
            std::vector<uint64_t> c(tmax + 2, 0);
            if (vec) qdist[qi].assign(ndb, static_cast<uint8_t>(tmax + 1));
            for (size_t l = lo; l <= hi && l < by_len.size(); ++l)
                for (uint32_t x : by_len[l]) {
                    const uint32_t d = edit_distance_within(db[x], s, tmax);
                    if (d <= tmax) {
                        ++c[d];
                        if (vec) qdist[qi][x] = static_cast<uint8_t>(d);
                    }
                }
            for (size_t t = 0; t < taus.size(); ++t) {
                uint64_t sum = 0;
                for (uint32_t d = 0; d <= taus[t]; ++d) sum += c[d];
                fq[t][qi] = sum;
            }
        }

        // unfiltered top-k vector neighbors: feasible fraction
        std::vector<double> feas_top(taus.size(), -1.0);
        size_t dim = 0;
        if (vec) {
            std::vector<float> dv = read_fvecs_rows(vp, drows, &dim), qv = read_fvecs_rows(vp, qrows, &dim);
            const size_t kk = std::min(topk, ndb);
            std::vector<std::vector<double>> per(taus.size(), std::vector<double>(nq, 0));
#pragma omp parallel for schedule(dynamic, 1)
            for (long long qi = 0; qi < static_cast<long long>(nq); ++qi) {
                std::vector<Hit> h(ndb);
                for (size_t x = 0; x < ndb; ++x)
                    h[x] = Hit{vector_score(dv.data() + x * dim, qv.data() + qi * dim, dim, metric), static_cast<ObjectId>(x)};
                std::partial_sort(h.begin(), h.begin() + kk, h.end(), hit_less);
                for (size_t t = 0; t < taus.size(); ++t) {
                    size_t f = 0;
                    for (size_t j = 0; j < kk; ++j) f += qdist[qi][h[j].id] <= taus[t];
                    per[t][qi] = kk ? double(f) / kk : 0.0;
                }
            }
            for (size_t t = 0; t < taus.size(); ++t)
                feas_top[t] = nq ? std::accumulate(per[t].begin(), per[t].end(), 0.0) / nq : 0.0;
        }

        std::FILE* csv = nullptr;
        if (!csvp.empty()) {
            const bool header = !file_nonempty(csvp);
            csv = std::fopen(csvp.c_str(), "a");
            if (!csv) throw std::runtime_error("cannot open " + csvp);
            if (header) {
                std::fprintf(csv, "name,source_lines,db,queries,seed,len_p10,len_p50,len_p90,len_mean,alphabet,dup_frac,tau,"
                                  "fq_0,fq_1_9,fq_10_99,fq_100_999,fq_ge1000,nonempty_frac,fq_median,fq_mean,"
                                  "top%zu_feasible_frac", topk);
                for (uint32_t T : Ts)
                    for (uint32_t l : ells) std::fprintf(csv, ",ds_T%u_l%u", T, l);
                std::fprintf(csv, "\n");
            }
        }
        std::printf("|F_Q| over %zu held-out queries:\n", nq);
        std::printf("  tau   empty    1-9  10-99 100-999  >=1000  nonempty  median      mean  top%zu_feasible\n", topk);
        for (size_t t = 0; t < taus.size(); ++t) {
            uint64_t b[5] = {0, 0, 0, 0, 0};
            std::vector<double> v(nq);
            double mean = 0;
            for (size_t i = 0; i < nq; ++i) {
                const uint64_t f = fq[t][i];
                v[i] = static_cast<double>(f);
                mean += v[i];
                b[f == 0 ? 0 : f < 10 ? 1 : f < 100 ? 2 : f < 1000 ? 3 : 4]++;
            }
            mean = nq ? mean / nq : 0;
            const double ne = nq ? 1.0 - double(b[0]) / nq : 0, med = pct(v, 0.5);
            std::printf("  %3u %7llu %6llu %6llu %7llu %7llu %9.4f %7.0f %9.2f  %s\n", taus[t], (unsigned long long)b[0],
                        (unsigned long long)b[1], (unsigned long long)b[2], (unsigned long long)b[3],
                        (unsigned long long)b[4], ne, med, mean,
                        feas_top[t] < 0 ? "-" : std::to_string(feas_top[t]).c_str());
            if (csv) {
                std::fprintf(csv, "%s,%zu,%zu,%zu,%llu,%.0f,%.0f,%.0f,%.3f,%zu,%.5f,%u,%llu,%llu,%llu,%llu,%llu,%.5f,%.1f,%.3f,%s",
                             name.c_str(), N, ndb, nq, (unsigned long long)seed, pct(lens, .1), pct(lens, .5),
                             pct(lens, .9), mean_len, alpha.size(), ndb ? double(dup) / ndb : 0.0, taus[t],
                             (unsigned long long)b[0], (unsigned long long)b[1], (unsigned long long)b[2],
                             (unsigned long long)b[3], (unsigned long long)b[4], ne, med, mean,
                             feas_top[t] < 0 ? "" : std::to_string(feas_top[t]).c_str());
                for (uint32_t T : Ts)
                    for (uint32_t l : ells) std::fprintf(csv, ",%.5f", ds_frac[{T, l}]);
                std::fprintf(csv, "\n");
            }
        }
        if (csv) std::fclose(csv);
        if (vec) std::printf("vectors: %s dim=%zu metric=%s\n", vp.c_str(), dim, metric_name(metric));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dataset_diag: %s\n", e.what());
        return 1;
    }
    return 0;
}
