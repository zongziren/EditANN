#include "eval.h"

#include <algorithm>
#include <unordered_set>

#include "edit_distance.h"

namespace editann {

QueryEval evaluate(const Dataset& ds, const Query& q, const std::vector<Hit>& result,
                   const std::vector<ObjectId>& gt_in) {
    QueryEval e;
    std::vector<ObjectId> gt = gt_in;
    if (gt.size() > q.k) gt.resize(q.k);
    e.kq = static_cast<uint32_t>(gt.size());
    e.empty_fq = gt.empty();
    std::unordered_set<ObjectId> truth(gt.begin(), gt.end()), seen;
    uint32_t valid = 0;
    for (const Hit& h : result) {
        bool ok = h.id < ds.size() && static_cast<int64_t>(h.id) != q.exclude_id && seen.insert(h.id).second &&
                  edit_distance(ds.str[h.id], q.s) <= q.tau;
        if (!ok) {
            ++e.invalid;
            continue;
        }
        ++valid;
        if (truth.count(h.id)) ++e.hits;
        else if (gt.size() < q.k) ++e.outside_gt;
    }
    e.shortfall = valid < e.kq ? e.kq - valid : 0;
    e.recall = e.kq ? static_cast<double>(e.hits) / e.kq : 0.0;
    return e;
}

void EvalSummary::add(const QueryEval& e, bool identical) {
    ++queries;
    invalid += e.invalid;
    shortfall += e.shortfall;
    if (e.shortfall) ++shortfall_queries;
    if (identical) ++exact_match;
    if (e.empty_fq) ++empty_fq;
    else recall_sum += e.recall;
}

}  // namespace editann
