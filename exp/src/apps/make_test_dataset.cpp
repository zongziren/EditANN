// make_test_dataset -- synthetic dataset in the dataset/<name>/ layout.
//
//   make_test_dataset --out DIR [--n 2000] [--nq 50] [--dim 32] [--clusters 20]
//                     [--alphabet 26] [--len 50] [--families 200] [--edits 3]
//                     [--tau 2] [--k 10] [--seed 1] [--metric l2|cosine]
//
// Vectors: Gaussian clusters. Strings: random "family" seeds over an
// alphabet of uppercase letters, each object a seed with up to --edits random
// edits. Queries: mutated database strings with perturbed vectors.
// Writes vectors.fvecs, strings.txt, query.txt and groundtruth.txt (naive
// oracle, tau/k as given).

#include <cstdio>
#include <random>
#include <sys/stat.h>

#include "cli.h"
#include "io.h"
#include "oracle.h"

using namespace editann;

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        const std::string out = a.req("out");
        const size_t n = a.i("n", 2000), nq = a.i("nq", 50), dim = a.i("dim", 32), C = a.i("clusters", 20);
        const uint32_t alpha = static_cast<uint32_t>(a.i("alphabet", 26)), len = static_cast<uint32_t>(a.i("len", 50));
        const size_t F = a.i("families", 200);
        const uint32_t edits = static_cast<uint32_t>(a.i("edits", 3));
        const uint32_t tau = static_cast<uint32_t>(a.i("tau", 2)), k = static_cast<uint32_t>(a.i("k", 10));
        const uint64_t seed = a.i("seed", 1);
        const Metric metric = parse_metric(a.str("metric", "l2"));
        a.check_unused();
        if (alpha < 1 || alpha > 26) throw std::runtime_error("--alphabet must be in 1..26");
        mkdir(out.c_str(), 0755);

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> N(0.f, 1.f);
        std::uniform_int_distribution<uint32_t> ch(0, alpha - 1);
        auto rnd = [&](uint32_t l) {
            U32 s;
            for (uint32_t i = 0; i < l; ++i) s.push_back(U'A' + ch(rng));
            return s;
        };
        auto mut = [&](U32 s, uint32_t e) {
            for (uint32_t t = 0; t < e; ++t) {
                int op = static_cast<int>(rng() % 3);
                if (s.empty()) op = 1;
                if (op == 0) s[rng() % s.size()] = U'A' + ch(rng);
                else if (op == 1) s.insert(s.begin() + rng() % (s.size() + 1), U'A' + ch(rng));
                else s.erase(s.begin() + rng() % s.size());
            }
            return s;
        };
        std::vector<std::vector<float>> centers(C, std::vector<float>(dim));
        for (auto& c : centers)
            for (auto& x : c) x = 4.f * N(rng);
        std::vector<U32> fam(F);
        for (auto& f : fam) f = rnd(len);

        Dataset ds;
        ds.dim = dim;
        ds.metric = metric;
        for (size_t i = 0; i < n; ++i) {
            const auto& c = centers[rng() % C];
            std::vector<float> v(dim);
            for (size_t d = 0; d < dim; ++d) v[d] = c[d] + N(rng);
            ds.add(v, mut(fam[rng() % F], static_cast<uint32_t>(rng() % (edits + 1))));
        }
        std::vector<io::QueryLine> ql(nq);
        std::vector<std::vector<ObjectId>> gt(nq);
        for (size_t i = 0; i < nq; ++i) {
            ObjectId src = static_cast<ObjectId>(rng() % n);
            ql[i].s = mut(ds.str[src], static_cast<uint32_t>(rng() % (tau + 1)));
            ql[i].v.resize(dim);
            for (size_t d = 0; d < dim; ++d) ql[i].v[d] = ds.v(src)[d] + 0.5f * N(rng);
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (long long i = 0; i < static_cast<long long>(nq); ++i) {
            Query q;
            q.v = ql[i].v;
            q.s = ql[i].s;
            q.tau = tau;
            q.k = k;
            for (const auto& h : oracle::topk(ds, q)) gt[i].push_back(h.id);
        }
        io::write_fvecs(out + "/vectors.fvecs", ds.vec, dim);
        io::write_strings(out + "/strings.txt", ds.str);
        io::write_queries(out + "/query.txt", ql);
        io::write_groundtruth(out + "/groundtruth.txt", gt);
        std::fprintf(stderr, "wrote %s: n=%zu nq=%zu dim=%zu (groundtruth: tau=%u k=%u metric=%s)\n", out.c_str(), n, nq,
                     dim, tau, k, metric_name(metric));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "make_test_dataset: %s\n", e.what());
        return 1;
    }
    return 0;
}
