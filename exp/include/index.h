#pragma once
// index.h -- EditANN index: build, save, load.

#include <string>
#include <unordered_map>
#include <vector>

#include "dataset.h"
#include "graph.h"
#include "scaffold.h"
#include "witness.h"

namespace editann {

struct BuildParams {
    uint32_t T = 2;    // largest supported threshold; b = T + 1
    uint32_t ell = 3;  // witness length
    ScaffoldParams scaffold;
    WitnessParams witness;  // T/ell are overwritten from the fields above
    GraphParams graph;
    bool log_objective = true;
};

struct BuildStats {
    std::string knn_method;
    float beta = 0;
    uint64_t n_long = 0, n_short = 0;
    uint64_t scaffold_edges = 0, compatible_pairs = 0;
    uint64_t candidate_values = 0, groups = 0, memberships = 0;  // |U|, |W|, M = sum n_g
    uint64_t physical_edges = 0, label_incidences = 0, backbone_edges = 0;
    uint64_t max_group = 0, multi_component_groups = 0, bridges = 0;
    ObjectiveTerms objective_init, objective_final;
    std::vector<PassLog> passes;
    double t_scaffold = 0, t_witness_init = 0, t_optimize = 0, t_graph = 0, t_certificates = 0, t_total = 0;
    // sub-stages (paper Section 5.5): h_xy compatibility tests (inside t_scaffold)
    // and component bookkeeping of the connection term (inside t_optimize)
    double t_compat = 0, t_components = 0;
};

// Logical index size in bytes (array payload: element size x count; no
// allocator or hash-table overhead). total covers every structure a query reads,
// including the per-object witness occurrences used by the candidate test; it
// excludes the raw vectors and strings and the per-group build statistics.
struct IndexBytes {
    uint64_t dictionary = 0;      // witness values (4 bytes per code point) + group id + portal per group
    uint64_t memberships = 0;     // postings V_g (4 bytes per membership)
    uint64_t physical_edges = 0;  // CSR adjacency (offsets, neighbor, edge id) + endpoints + backbone flag
    uint64_t edge_labels = 0;     // label offsets + label ids
    uint64_t certificates = 0;    // delta_uv (4 bytes per edge) when stored
    uint64_t short_buckets = 0;   // short-string ids by length
    uint64_t object_flags = 0;    // is_long (1 byte per object)
    uint64_t occurrences = 0;     // per-object witness occurrences O_x (position + value id, 8 bytes each)
    uint64_t group_stats = 0;     // per-group build statistics (size, components, ...; not read by queries)
    uint64_t raw_vectors = 0;     // n * dim * 4 (for reference, not in total)
    uint64_t raw_strings = 0;     // sum |s_x| * 4 (code points, for reference, not in total)
    uint64_t total = 0;
};

// Allocation-free lookup of witness values (open addressing over the group ids; a hit is
// verified against the stored value, so find() returns exactly what dict.find() returns).
// Rebuilt from groups.values after build and load; not stored in the index file.
struct KeyTable {
    std::vector<ValueId> slot;  // kNoValue = empty
    uint64_t mask = 0;
    void build(const std::vector<U32>& values);
    ValueId find(const std::vector<U32>& values, const char32_t* p, size_t len) const;
};

struct Index {
    std::string version;
    BuildParams params;
    uint64_t dataset_fingerprint = 0;
    uint64_t n = 0, dim = 0;
    Metric metric = Metric::L2;

    std::vector<uint8_t> is_long;
    std::vector<std::vector<ObjectId>> short_buckets;  // by string length, 0 .. b*ell - 1
    std::unordered_map<U32, ValueId> dict;             // selected witness value -> group id
    KeyTable keys;                                     // same mapping as dict, used by queries
    GroupIndex groups;
    SharedGraph graph;
    BuildStats stats;

    uint32_t T() const { return params.T; }
    uint32_t ell() const { return params.ell; }
    uint32_t b() const { return params.T + 1; }
};

// scaffold_override (tests/ablations only): use this scaffold instead of
// building one from approximate neighbor lists; it must be indexed by global
// object id and contain edges between long objects only.
Index build_index(const Dataset& ds, const BuildParams& p, const Scaffold* scaffold_override = nullptr);

void save_index(const Index& idx, const std::string& path);
// Throws if the file was built for a different dataset (fingerprint check).
Index load_index(const std::string& path, const Dataset& ds);

std::string describe_build(const Index& idx);  // human-readable manifest
IndexBytes index_bytes(const Index& idx, const Dataset& ds);
// quantiles (min p50 p90 p99 max mean) of group sizes and of C_g, plus index bytes
std::string describe_index_size(const Index& idx, const Dataset& ds);

// Structural invariants (throws ConsistencyError on the first violation):
//  * long iff |s| >= b*ell; long objects hold exactly b pairwise-disjoint
//    occurrences whose values equal the substrings at their positions;
//    short objects hold none and have no adjacency;
//  * postings V_g = {x : g in W_x}, ascending; portal p_g in V_g;
//  * physical edges: eu < ev, each unordered pair once, adjacency symmetric,
//    every label in W_u ∩ W_v, labels sorted and unique;
//  * every group is connected through edges carrying its label;
//  * certificates (if stored) equal the full edit distance.
void validate_index(const Index& idx, const Dataset& ds);

}  // namespace editann
