#include "oracle.h"

#include <algorithm>

namespace editann {
namespace oracle {

uint32_t naive_edit_distance(const U32& a, const U32& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<std::vector<uint32_t>> t(n + 1, std::vector<uint32_t>(m + 1, 0));
    for (size_t i = 0; i <= n; ++i) t[i][0] = static_cast<uint32_t>(i);
    for (size_t j = 0; j <= m; ++j) t[0][j] = static_cast<uint32_t>(j);
    for (size_t i = 1; i <= n; ++i) {
        for (size_t j = 1; j <= m; ++j) {
            uint32_t del = t[i - 1][j] + 1;
            uint32_t ins = t[i][j - 1] + 1;
            uint32_t sub = t[i - 1][j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            t[i][j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
        }
    }
    return t[n][m];
}

std::vector<Hit> feasible_sorted(const Dataset& ds, const Query& q) {
    std::vector<Hit> out;
    for (size_t i = 0; i < ds.size(); ++i) {
        if (q.exclude_id >= 0 && static_cast<int64_t>(i) == q.exclude_id) continue;
        if (naive_edit_distance(ds.str[i], q.s) <= q.tau) {
            out.push_back(Hit{ds.score_to(static_cast<ObjectId>(i), q.v.data()), static_cast<ObjectId>(i)});
        }
    }
    std::sort(out.begin(), out.end(), hit_less);
    return out;
}

std::vector<Hit> topk(const Dataset& ds, const Query& q) {
    auto all = feasible_sorted(ds, q);
    if (all.size() > q.k) all.resize(q.k);
    return all;
}

}  // namespace oracle
}  // namespace editann
