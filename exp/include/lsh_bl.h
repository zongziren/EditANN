#pragma once
// lsh_bl.h -- approximate pre-filtering baselines for the edit-distance predicate.
//
// Both methods share one query pipeline; only candidate generation is approximate:
//   approximate candidates -> length filter (| |s_x| - |s_q| | <= tau) -> source-id exclusion
//   -> threshold DP (exact) -> exact vector score of every verified object
//   -> top-k by (score, id).
// So every returned object satisfies ED <= tau; a feasible object can only be missed.
//
// cgk_lsh -- CGK embedding + bit-sampling LSH, following EmbedJoin (Zhang & Zhang, KDD 2017,
//   arXiv 1702.00093, Sections 3-4) adapted from a self-join to a query-vs-collection search
//   (our implementation; EmbedJoin itself is a join algorithm):
//   * CGK embedding (their Algorithm 1): with random bits pi_j(c) (j = output position,
//     c = code point), walk i over s: output s[i] and advance i by pi_j(s[i]); after the end
//     of s output the pad symbol. The output is truncated to L symbols (their "embedrange",
//     recommended: the average string length).
//   * r independent embeddings (independent pi); for each, z_max hash functions, each sampling
//     m random positions of the truncated embedding (bit-sampling LSH, AND of m positions);
//     a string is stored in one bucket per (embedding, hash function) table.
//   * Query: embed the query with the same pi and probe the tables of every embedding.
//   * Recall knob: m (the signature length; EmbedJoin: larger m -> fewer collisions, lower
//     recall and time). One index per (tau, m). r = z = 7 (EmbedJoin's default r = z = 7);
//     L = average length. (EmbedJoin's rule m = log2 N - floor(log2(100 tau / N)) is printed for
//     reference; on our data it gives a single, nearly exhaustive operating point.)
//   * cgk_lsh_search can also probe only the first z tables per embedding (used by tests).
//
// minhash_lsh -- MinHash LSH over q-gram sets (Broder; banding of Indyk-Motwani / Leskovec et al.):
//   * set of q-grams of s (the whole string when |s| < q); b_max bands of r rows, each row
//     a min-wise hash; a string is stored in one bucket per band (key = the band's r minima).
//   * Query: probe the first b bands (recall knob b <= b_max).
//   * Defaults: q = ceil(log_|Sigma| N) + 1 (|Sigma| = distinct code points, N = average
//     length; at least 2); r = max(1, min(16, floor(ln 0.1 / ln J_min))) where
//     J_min = (G - q*tau) / (G + q*tau), G = N - q + 1, is the smallest Jaccard similarity of
//     two average-length strings within tau edits (each edit changes at most q q-grams);
//     b_max = 512 (recall knob b in 1..512).
//
// Both indexes depend on tau (m resp. r) and are built per tau, timed and sized separately.

#include <cstdint>
#include <vector>

#include "dataset.h"
#include "query.h"

namespace editann {

struct LshTables {
    // one table per (embedding, hash function) or band: sorted (key, id) pairs
    std::vector<std::vector<uint64_t>> keys;
    std::vector<std::vector<ObjectId>> ids;
    uint64_t bytes() const;
};

struct CgkLshParams {
    uint32_t r = 7;        // embeddings
    uint32_t z_max = 7;    // hash functions (tables) per embedding
    uint32_t m = 0;        // sampled positions per hash function (0 = EmbedJoin's rule)
    uint32_t L = 0;        // embedding truncation length (0 = average length)
    uint64_t seed = 42;
};

struct CgkLshIndex {
    CgkLshParams params;  // resolved (m, L filled in)
    uint32_t tau = 0;
    std::vector<uint64_t> emb_seed;            // per embedding: seed of pi
    std::vector<std::vector<uint32_t>> pos;    // per table: m sampled positions in [0, L)
    LshTables t;                               // table index = e * z_max + h
    double build_seconds = 0;
    uint64_t bytes() const;
};

struct MinHashLshParams {
    uint32_t q = 0;        // gram length (0 = rule above)
    uint32_t r = 0;        // rows per band (0 = rule above)
    uint32_t b_max = 512;  // bands
    uint64_t seed = 42;
};

struct MinHashLshIndex {
    MinHashLshParams params;  // resolved
    uint32_t tau = 0;
    std::vector<uint64_t> row_seed;  // b_max * r hash seeds
    LshTables t;                     // table index = band
    double build_seconds = 0;
    uint64_t bytes() const;
};

CgkLshIndex build_cgk_lsh(const Dataset& ds, uint32_t tau, const CgkLshParams& p);
MinHashLshIndex build_minhash_lsh(const Dataset& ds, uint32_t tau, const MinHashLshParams& p);

// cgk_lsh_search probes the first z tables of every embedding (z >= z_max: all);
// minhash_lsh_search probes the first b bands. QueryStats: active_keys = buckets probed,
// scan_candidates = distinct bucket members, ed_calls = threshold DPs after the length filter,
// long_feasible = verified objects; t_activation = candidate generation, t_search =
// verification + scoring (detailed timing: t_predicate = verification, t_score_queue = scoring).
std::vector<Hit> cgk_lsh_search(const CgkLshIndex& idx, const Dataset& ds, const Query& q, uint32_t z,
                                QueryStats* st, bool detailed_timing = false);
std::vector<Hit> minhash_lsh_search(const MinHashLshIndex& idx, const Dataset& ds, const Query& q, uint32_t b,
                                    QueryStats* st, bool detailed_timing = false);

// exposed for tests
U32 cgk_embed(const U32& s, uint64_t seed, uint32_t L);

}  // namespace editann
