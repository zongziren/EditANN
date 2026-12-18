#pragma once
// graph.h -- connected witness groups stored in one shared labeled graph
// (paper Section 3.3, Algorithm 2).
//
// For every nonempty group V_g:
//   E_g^conn : BFS spanning forest of G_v[V_g] (identifier-ordered neighbors)
//              plus a chain over component representatives (smallest id of
//              each component), ordered by first vector coordinate, ties by
//              id -> exactly n_g - 1 protected edges, G_g connected.
//   E_g^nav  : each u proposes at most R candidates from N_v(u) ∩ V_g,
//              scanned by (d(v_u, v_v), id(v)); v is accepted unless an
//              already selected z has alpha * d(v_z, v_v) <= d(v_u, v_v).
//              Proposals are symmetrized and united with the backbone.
//              (GraphParams::nav_local: candidates = approximate K-NN of u in V_g.)
//   portal   : the vertex of highest degree in G_v[V_g], ties by smallest id.
// No degree cap is applied, so no backbone edge is ever removed. A vertex
// proposes at most R navigation edges per group; incoming proposals and
// backbone edges can make its final physical degree larger.
// Each unordered pair {u,v} is stored once with label set Lambda_uv.

#include <vector>

#include "dataset.h"
#include "scaffold.h"
#include "witness.h"

namespace editann {

struct GraphParams {
    uint32_t R = 16;
    float alpha = 1.2f;
    bool certificates = false;  // store delta_uv = ED(s_u, s_v) on every physical edge
    // EditANN-LN (optional variant, flag --nav local; off = the paper's rule): the navigation
    // candidates of u in group g are u's approximate nav_k nearest neighbors inside V_g
    // (exact by brute force when |V_g| < nav_exact_limit, else an in-group HNSW) instead
    // of N_v(u) ∩ V_g. alpha pruning, the cap R, symmetrization, the backbone, the portal,
    // the labels and the witnesses are unchanged.
    bool nav_local = false;
    uint32_t nav_k = 32;
    uint32_t nav_exact_limit = 2000;
};

struct GroupStats {
    uint32_t size = 0;
    uint32_t components = 0;   // C_g in G_v[V_g]
    uint32_t forest_edges = 0;
    uint32_t bridges = 0;
    uint32_t nav_proposals = 0;
};

struct SharedGraph {
    // CSR adjacency over all n objects (short-string objects have none).
    std::vector<uint64_t> adj_off;    // n + 1
    std::vector<ObjectId> adj_nb;
    std::vector<uint32_t> adj_edge;   // index into the edge arrays
    // physical edges
    std::vector<ObjectId> eu, ev;     // eu < ev
    std::vector<uint64_t> label_off;  // |E| + 1
    std::vector<ValueId> labels;      // sorted per edge, group ids
    std::vector<uint8_t> backbone;    // 1 if the edge is a backbone edge of at least one label
    std::vector<uint32_t> delta;      // exact ED per edge, only if has_certificates
    bool has_certificates = false;

    size_t num_edges() const { return eu.size(); }
    size_t num_label_incidences() const { return labels.size(); }
};

struct GroupIndex {
    std::vector<U32> values;                      // group id -> witness value
    std::vector<std::vector<ObjectId>> postings;  // V_g, ascending ids
    std::vector<ObjectId> portal;                 // p_g
    std::vector<GroupStats> stats;
    // per object: selected occurrences with GROUP ids (for diagnostics / saving)
    std::vector<std::vector<Occurrence>> occ;
};

// Compacts the final assignment into groups (ascending candidate value id)
// and builds the shared graph.
void build_shared_graph(const Dataset& ds, const Scaffold& sc, const WitnessState& st, const GraphParams& p,
                        GroupIndex* groups, SharedGraph* graph);

// Ablation layout (Section 5.6 "shared physical edges vs. per-group edges"; off by
// default, derived from the shared graph at load time, never saved). The same edge set stored
// per group: for every long object u and every distinct group g of u, the neighbors v with
// g in Lambda_uv, in u's shared adjacency order (plus delta_uv when the graph has certificates).
// An edge carrying several labels is stored once per label and per endpoint. With this layout the
// search reads, for a popped u, the lists of u's active groups instead of u's shared adjacency
// with its label sets; it discovers the same neighbors and applies the same Eq. (15) updates
// (an edge with several active labels is read once per label), so answers are unchanged.
struct PerGroupAdjacency {
    std::vector<uint64_t> obj_off;    // n + 1, into slot_group / slot_off
    std::vector<ValueId> slot_group;  // the distinct groups of u, ascending
    std::vector<uint64_t> slot_off;   // slots + 1, into nb / delta
    std::vector<ObjectId> nb;
    std::vector<uint32_t> delta;      // per entry, only if the shared graph has certificates
    bool has_certificates = false;

    size_t num_slots() const { return slot_group.size(); }
    size_t num_entries() const { return nb.size(); }
    // array payload as in IndexBytes (8 per offset, 4 per id / group / delta)
    uint64_t bytes() const {
        return 8 * obj_off.size() + 4 * slot_group.size() + 8 * slot_off.size() + 4 * nb.size() + 4 * delta.size();
    }
};

PerGroupAdjacency build_per_group_adjacency(const GroupIndex& groups, const SharedGraph& graph);

// Optional certificates (Section 3.3.3): delta_uv = ED(s_u, s_v) computed
// with the full DP for every physical edge (E_cert = E). Never a threshold
// value and never the compatibility bit.
void compute_certificates(const Dataset& ds, SharedGraph* graph);

}  // namespace editann
