#pragma once
// common.h -- basic types and conventions shared by every component.
//
// Character unit: every string is decoded from UTF-8 into Unicode code
// points (std::u32string) when it is read. Edit distances, q-gram/witness
// substrings and lengths are all measured in code points, never in bytes.
// No Unicode normalization (NFC/NFKC) is applied: the same decoder is used
// for the database, the queries and the ground truth, so they agree, but
// two canonically-equivalent spellings that differ in code points are
// treated as different strings. Invalid UTF-8 is rejected with an error.

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace editann {

using ObjectId = uint32_t;
using ValueId = uint32_t;
using U32 = std::u32string;

constexpr const char* kSoftwareVersion = "editann 2.1.0";
constexpr uint64_t kUnlimited = std::numeric_limits<uint64_t>::max();
constexpr uint32_t kNoValue = std::numeric_limits<uint32_t>::max();

// Thrown when an internal invariant is violated (e.g. an empty certificate
// interval). Never used for ordinary "not found" / "not eligible" outcomes.
struct ConsistencyError : std::logic_error {
    using std::logic_error::logic_error;
};

U32 utf8_decode(const std::string& bytes);  // throws std::runtime_error on invalid UTF-8
std::string utf8_encode(const U32& s);

// FNV-1a 64-bit, used to fingerprint datasets so a saved index cannot be
// loaded against different data.
struct Fnv64 {
    uint64_t h = 1469598103934665603ull;
    void add(const void* p, size_t n) {
        const unsigned char* c = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= c[i];
            h *= 1099511628211ull;
        }
    }
    template <class T>
    void add_pod(const T& v) { add(&v, sizeof(T)); }
};

}  // namespace editann
