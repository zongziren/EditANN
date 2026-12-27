#pragma once
// string_ids.h -- identical strings share one threshold test per query (off by default; bench flag
// --distinct-strings 1). Whether ED(s, s_q) <= tau depends only on the string, so the answers are
// unchanged; every object keeps its own id and vector.

#include <vector>

#include "dataset.h"
#include "edit_distance.h"

namespace editann {

struct StringIds {
    std::vector<uint32_t> id;  // object -> distinct-string id (numbered by first occurrence)
    uint32_t count = 0;
};

StringIds build_string_ids(const Dataset& ds);

// Per-query memo of edit_distance_within, keyed by the distinct-string id (one per thread).
class VerifyMemo {
public:
    void begin(const StringIds* ids) {
        ids_ = ids;
        if (!ids_) return;
        if (slot_.size() < ids_->count) {
            slot_.assign(ids_->count, Slot{});
            epoch_ = 0;
        }
        if (++epoch_ == 0) {
            slot_.assign(slot_.size(), Slot{});
            epoch_ = 1;
        }
    }
    // Same value as edit_distance_within(ds.str[x], s, tau); calls counts the evaluations made.
    uint32_t within(const Dataset& ds, ObjectId x, const U32& s, uint32_t tau, uint64_t& calls) {
        if (!ids_) {
            ++calls;
            return edit_distance_within(ds.str[x], s, tau);
        }
        Slot& c = slot_[ids_->id[x]];
        if (c.epoch != epoch_) {
            ++calls;
            c.epoch = epoch_;
            c.e = edit_distance_within(ds.str[x], s, tau);
        }
        return c.e;
    }

private:
    struct Slot {
        uint32_t epoch = 0, e = 0;
    };
    const StringIds* ids_ = nullptr;
    std::vector<Slot> slot_;
    uint32_t epoch_ = 0;
};

}  // namespace editann
