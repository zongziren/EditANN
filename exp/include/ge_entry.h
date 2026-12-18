#pragma once
// ge_entry.h -- global-entry sidecar for the EditANN-GE variant.
//
// NOT part of the paper's method: EditANN-GE is a separately named variant
// (method column "editann_ge"); the default EditANN search (portals only) is unchanged.
//
// Sidecar: one hnswlib HierarchicalNSW (exp/third_party/hnswlib v0.8.0, the same
// copy HNSW-PF uses) over the vectors of the LONG objects D_L only, labels = global
// object ids (L2: squared-L2 space; cosine: inner product on normalized copies).
// Files: <index>.ge.hnsw (hnswlib payload) and <index>.ge.hnsw.meta (magic,
// fingerprint of the main index, number of long objects, payload size, build
// parameters and build time). Loading refuses a sidecar whose main-index fingerprint,
// long-object count or payload size does not match.
//
// Query use (editann_search with SearchParams::ge != nullptr and entry_k = S > 0):
// after the portals are discovered, the sidecar is searched for the top-S long objects
// with ef = max(64, S); each neighbor whose witness group set intersects A_Q (and that
// was not discovered yet) is discovered with the same QueryScorer and pushed into the
// same queue. Everything else (best-first loop, budget, verification, certificates) is
// unchanged. Since seeds only add start vertices, B = inf still visits every vertex
// reachable from the portals, i.e. the answer still equals Exact.

#include <memory>
#include <string>
#include <vector>

#include "dataset.h"
#include "index.h"

namespace editann {

struct GeEntryParams {
    uint32_t M = 16;
    uint32_t ef_construction = 200;
    uint64_t seed = 100;
};

// Structural fingerprint of a main index (dataset fingerprint, version, build
// parameters, long/short partition, group values and portals, edge count).
uint64_t index_fingerprint(const Index& idx);

class GeEntry {
public:
    GeEntry();
    ~GeEntry();
    GeEntry(GeEntry&&) noexcept;
    GeEntry& operator=(GeEntry&&) noexcept;

    // Multithreaded build (OpenMP) over the long objects of idx.
    void build(const Index& idx, const Dataset& ds, const GeEntryParams& p);
    void save(const std::string& path) const;  // writes path and path + ".meta"
    // Throws std::runtime_error if the sidecar does not belong to idx / ds.
    void load(const std::string& path, const Index& idx, const Dataset& ds);
    bool ready() const;

    // Top-S long objects by vector distance (approximate), nearest first.
    // *ndist += number of distance computations performed by the HNSW search.
    void search(const float* q, uint32_t S, std::vector<ObjectId>* out, uint64_t* ndist) const;

    GeEntryParams params;
    double build_seconds = 0;  // build time (from the meta file when loaded)
    double load_seconds = 0;
    uint64_t n_long = 0;
    uint64_t fingerprint = 0;  // of the main index
    // logical bytes excluding the stored vector copies (level-0 links + labels + upper levels)
    uint64_t bytes() const;
    uint64_t file_bytes() const;  // payload file size including the vector copies

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace editann
