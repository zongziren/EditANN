#include "edit_distance.h"

#include <algorithm>

namespace editann {

uint32_t edit_distance(const U32& a, const U32& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<uint32_t> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = static_cast<uint32_t>(j);
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = static_cast<uint32_t>(i);
        for (size_t j = 1; j <= m; ++j) {
            uint32_t sub = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0u : 1u);
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, sub});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

uint32_t edit_distance_within(const U32& a, const U32& b, uint32_t tau) {
    const size_t n = a.size(), m = b.size();
    const uint32_t INF = tau + 1;
    const size_t diff = n > m ? n - m : m - n;
    if (diff > tau) return INF;
    if (n == 0) return static_cast<uint32_t>(m);  // m <= tau here
    if (m == 0) return static_cast<uint32_t>(n);

    // Every cell outside the band |i - j| <= tau is treated as INF. Only the
    // cells the next row can read are reset, so stale values from older rows
    // are never observed.
    std::vector<uint32_t> prev(m + 2, INF), cur(m + 2, INF);
    for (size_t j = 0; j <= std::min<size_t>(m, tau); ++j) prev[j] = static_cast<uint32_t>(j);

    for (size_t i = 1; i <= n; ++i) {
        const size_t lo = i > tau ? i - tau : 0;
        const size_t hi = std::min(m, i + tau);
        if (lo >= 1) cur[lo - 1] = INF;
        uint32_t row_min = INF;
        for (size_t j = lo; j <= hi; ++j) {
            uint32_t v;
            if (j == 0) {
                v = static_cast<uint32_t>(i);  // i <= tau because lo == 0
            } else {
                uint32_t sub = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0u : 1u);
                v = std::min({prev[j] + 1, cur[j - 1] + 1, sub});
            }
            if (v > INF) v = INF;
            cur[j] = v;
            row_min = std::min(row_min, v);
        }
        if (hi + 1 <= m) cur[hi + 1] = INF;
        if (row_min >= INF) return INF;  // every alignment already exceeds tau
        std::swap(prev, cur);
    }
    return std::min(prev[m], INF);
}

}  // namespace editann
