#pragma once
// witness.h -- witness occurrences, the candidate value dictionary, and the
// sharing-aware witness optimization (paper Section 3.2, Algorithm 1).
//
// Terminology kept distinct throughout:
//   occurrence = (value, start position) of a length-ell substring of s_x;
//   value      = the substring content. Several selected occurrences may
//                share a value.
// Each long object (|s_x| >= b*ell, b = T+1) selects EXACTLY b pairwise
// disjoint occurrences O_x. W_x is the set of DISTINCT values of O_x
// (1 <= |W_x| <= b). Groups, memberships and the objective use W_x.

#include <string>
#include <unordered_map>
#include <vector>

#include "dataset.h"
#include "scaffold.h"

namespace editann {

struct Occurrence {
    uint32_t pos;   // 0-based start; covers [pos, pos + ell)
    ValueId value;  // id in the dictionary the occurrence belongs to
};

class ValueDict {
public:
    ValueId intern(const U32& s);
    ValueId find(const U32& s) const;  // kNoValue if absent
    const U32& value(ValueId id) const { return vals_[id]; }
    size_t size() const { return vals_.size(); }
    const std::vector<U32>& values() const { return vals_; }

private:
    std::unordered_map<U32, ValueId> map_;
    std::vector<U32> vals_;
};

struct WitnessParams {
    uint32_t T = 2;
    uint32_t ell = 3;
    // Initial occurrences: "freq": the selection DP with the cost f_g alone (the lowest total frequency, i.e. the
    // minimum of the load term); "fixed": starts 0, ell, ..., (b-1)ell; "random": seeded random disjoint.
    std::string init = "freq";
    bool optimize = true;        // run Algorithm 1 after initialization
    double lambda_g = 1.0, lambda_b = 1.0, lambda_f = 1.0, lambda_c = 1.0;
    uint32_t passes = 10;        // pass limit I
    uint64_t seed = 42;
    // Relative tolerance for the strict-decrease test (acceptance rule):
    // accept iff J_new < J_old - accept_eps * (1 + |J_old|). Guards against
    // accepting floating-point noise as a decrease. Engineering convention.
    double accept_eps = 1e-12;
    // Test-only: recompute the global objective around every accepted update
    // and throw ConsistencyError unless it strictly decreased by exactly
    // J_new - J_old. Very slow; for small inputs.
    bool verify_each_update = false;
};

inline uint32_t witness_count(const WitnessParams& p) { return p.T + 1; }

struct WitnessState {
    uint32_t T = 0, ell = 1, b = 1;
    ValueDict dict;                             // candidate universe U
    std::vector<uint32_t> freq;                 // f_g per ValueId: number of long strings that contain g
    std::vector<uint8_t> is_long;               // per object
    std::vector<std::vector<Occurrence>> occ;   // O_x, exactly b entries for long objects, sorted by pos
    std::vector<std::vector<ValueId>> W;        // distinct values of O_x, sorted
    std::vector<std::vector<ObjectId>> members; // V_g per ValueId (unordered)
    std::vector<std::vector<uint32_t>> mpos;    // position of x in members[W[x][j]]
    // Component bookkeeping for the connection term (only if track_components):
    // label[x][j] is a union-find node; find(label) identifies the component
    // of x inside G_v[V_{W[x][j]}]. Insertions merge components by union;
    // a removal that splits a component relabels the split-off parts found by
    // an interleaved BFS from x's former neighbors (the largest part, which
    // the BFS does not need to finish, keeps its label).
    std::vector<std::vector<int32_t>> label;
    std::vector<uint32_t> comps;                // C_g per ValueId (components of G_v[V_g])
    bool track_components = true;
    // Wall seconds spent maintaining the component bookkeeping (from-scratch
    // recounts in rebuild_groups, splits on removal, unions on insertion).
    double t_components = 0;
    mutable std::vector<int32_t> uf;            // union-find parents over labels

    int index_of(ObjectId y, ValueId g) const;  // position of g in W[y], or -1
    bool has(ObjectId y, ValueId g) const { return index_of(y, g) >= 0; }
    int32_t find(int32_t a) const {
        while (uf[a] != a) {
            uf[a] = uf[uf[a]];
            a = uf[a];
        }
        return a;
    }
    int32_t new_label() {
        uf.push_back(static_cast<int32_t>(uf.size()));
        return uf.back();
    }
};

// Sum over groups of lambda_c * max(C_g - 1, 0) using the cached C_g
// (tests compare it with the from-scratch value of global_objective).
double cached_connection_term(const WitnessState& st, double lambda_c);

// Values of the length-ell substrings of s at every start position
// (size |s| - ell + 1), looked up in st.dict (kNoValue when absent).
std::vector<ValueId> position_values(const WitnessState& st, const U32& s);

// Selection DP: choose exactly `b` pairwise-disjoint occurrences among
// positions 0..cost.size()-1 (occurrence length ell) minimizing the sum of
// per-occurrence costs. Deterministic tie-breaking (prefer skipping).
// Returns ascending start positions; throws if infeasible.
std::vector<uint32_t> select_disjoint(const std::vector<double>& cost, uint32_t ell, uint32_t b);

// Partitions objects (|s| >= b*ell is long), builds the candidate
// dictionary over all long strings, and initializes O_x.
WitnessState init_witnesses(const Dataset& ds, const WitnessParams& p);

// (Re)builds memberships and component bookkeeping from O_x.
void rebuild_groups(WitnessState& st, const Scaffold& sc);

struct ObjectiveTerms {
    double good = 0, bad = 0, load = 0, conn = 0;
    double total() const { return good + bad + load + conn; }
};
// The global objective, computed from scratch (independent of the cached
// component labels).
ObjectiveTerms global_objective(const WitnessState& st, const Scaffold& sc, const WitnessParams& p);

// Marginal cost c_x(g) = c_pair + c_load + c_conn for every
// distinct value in pos_values (= position_values(st, s_x)).
// Precondition: x has been removed from its groups (removed-x state).
std::unordered_map<ValueId, double> marginal_costs(const WitnessState& st, const Scaffold& sc,
                                                   const WitnessParams& p, ObjectId x,
                                                   const std::vector<ValueId>& pos_values);

// J_x(O): sum of c_x over the DISTINCT values of O.
double assignment_cost(const std::vector<Occurrence>& O, const std::unordered_map<ValueId, double>& c);

void remove_object(WitnessState& st, const Scaffold& sc, ObjectId x);
void insert_object(WitnessState& st, const Scaffold& sc, ObjectId x, const std::vector<Occurrence>& O);

struct PassLog {
    uint32_t pass = 0;
    uint64_t accepted = 0;
    uint64_t rejected = 0;        // DP proposal not strictly better (acceptance rule), or no other values possible
    double objective_after = 0;   // only filled when log_objective is set
    double seconds = 0;
};

// Algorithm 1. Returns one entry per executed pass. Stops after a pass with
// no accepted update or after p.passes passes. A pass without accepted
// updates means no DP proposal passed the acceptance rule; it does not certify a
// coordinate-wise optimum.
std::vector<PassLog> optimize_witnesses(WitnessState& st, const Scaffold& sc, const WitnessParams& p,
                                        bool log_objective, const Dataset& ds);

}  // namespace editann
