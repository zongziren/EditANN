#include "io.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace editann {
namespace io {

namespace {
void strip_cr(std::string& s) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
}
bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; }
std::string where(const std::string& path, size_t line) {
    return path + ":" + std::to_string(line);
}
}  // namespace

std::vector<float> read_fvecs(const std::string& path, size_t* dim_out, size_t* count_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<float> flat;
    int32_t dim0 = -1;
    size_t count = 0;
    while (true) {
        int32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), 4);
        if (in.gcount() == 0) break;
        if (in.gcount() != 4) throw std::runtime_error(path + ": truncated dimension header");
        if (d <= 0 || d > (1 << 24)) throw std::runtime_error(path + ": invalid dimension " + std::to_string(d));
        if (dim0 < 0) dim0 = d;
        if (d != dim0) throw std::runtime_error(path + ": record " + std::to_string(count) + " has dimension " +
                                                std::to_string(d) + ", expected " + std::to_string(dim0));
        size_t off = flat.size();
        flat.resize(off + static_cast<size_t>(d));
        in.read(reinterpret_cast<char*>(flat.data() + off), static_cast<std::streamsize>(d) * 4);
        if (in.gcount() != static_cast<std::streamsize>(d) * 4) throw std::runtime_error(path + ": truncated vector record");
        ++count;
    }
    *dim_out = dim0 < 0 ? 0 : static_cast<size_t>(dim0);
    *count_out = count;
    return flat;
}

std::vector<U32> read_strings(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<U32> out;
    std::string line;
    size_t ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        strip_cr(line);
        try {
            out.push_back(utf8_decode(line));
        } catch (const std::exception& e) {
            throw std::runtime_error(where(path, ln) + ": " + e.what());
        }
    }
    return out;
}

Dataset load_dataset(const std::string& fvecs_path, const std::string& strings_path) {
    Dataset ds;
    size_t count = 0;
    ds.vec = read_fvecs(fvecs_path, &ds.dim, &count);
    ds.str = read_strings(strings_path);
    if (count != ds.str.size()) {
        throw std::runtime_error("record count mismatch: " + fvecs_path + " has " + std::to_string(count) +
                                 " vectors, " + strings_path + " has " + std::to_string(ds.str.size()) + " lines");
    }
    return ds;
}

std::vector<QueryLine> read_queries(const std::string& path, size_t dim) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<QueryLine> out;
    std::string line;
    size_t ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        strip_cr(line);
        bool blank = true;
        for (char c : line) if (!is_ws(c)) { blank = false; break; }
        if (blank) continue;

        std::vector<std::pair<size_t, size_t>> spans;
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && is_ws(line[i])) ++i;
            if (i >= line.size()) break;
            size_t st = i;
            while (i < line.size() && !is_ws(line[i])) ++i;
            spans.emplace_back(st, i);
        }
        if (spans.size() < dim) {
            throw std::runtime_error(where(path, ln) + ": expected <string> followed by " + std::to_string(dim) +
                                     " floats, found only " + std::to_string(spans.size()) + " tokens");
        }
        const size_t first = spans.size() - dim;
        QueryLine q;
        q.v.reserve(dim);
        for (size_t t = first; t < spans.size(); ++t) {
            std::string tok = line.substr(spans[t].first, spans[t].second - spans[t].first);
            char* end = nullptr;
            float x = std::strtof(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0') {
                throw std::runtime_error(where(path, ln) + ": vector component " + std::to_string(t - first + 1) +
                                         "/" + std::to_string(dim) + " is not a number: '" + tok + "'");
            }
            q.v.push_back(x);
        }
        std::string prefix = first == 0 ? std::string() : line.substr(0, spans[first].first);
        size_t endp = prefix.size();
        while (endp > 0 && is_ws(prefix[endp - 1])) --endp;
        prefix.resize(endp);
        try {
            q.s = utf8_decode(prefix);
        } catch (const std::exception& e) {
            throw std::runtime_error(where(path, ln) + ": " + e.what());
        }
        out.push_back(std::move(q));
    }
    return out;
}

std::vector<std::vector<ObjectId>> read_groundtruth(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<ObjectId>> out;
    std::string line;
    size_t ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        strip_cr(line);
        std::istringstream iss(line);
        std::vector<ObjectId> ids;
        std::string tok;
        while (iss >> tok) {
            char* end = nullptr;
            long long x = std::strtoll(tok.c_str(), &end, 10);
            if (*end != '\0' || x < 0) throw std::runtime_error(where(path, ln) + ": bad object id '" + tok + "'");
            ids.push_back(static_cast<ObjectId>(x));
        }
        out.push_back(std::move(ids));
    }
    return out;
}

std::vector<int64_t> read_source_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<int64_t> out;
    std::string line;
    while (std::getline(in, line)) {
        strip_cr(line);
        if (line.empty()) continue;
        out.push_back(std::stoll(line));
    }
    return out;
}

void write_fvecs(const std::string& path, const std::vector<float>& flat, size_t dim) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    int32_t d = static_cast<int32_t>(dim);
    for (size_t off = 0; off + dim <= flat.size() && dim > 0; off += dim) {
        out.write(reinterpret_cast<const char*>(&d), 4);
        out.write(reinterpret_cast<const char*>(flat.data() + off), static_cast<std::streamsize>(dim) * 4);
    }
}

void write_strings(const std::string& path, const std::vector<U32>& s) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    for (const auto& x : s) out << utf8_encode(x) << '\n';
}

void write_queries(const std::string& path, const std::vector<QueryLine>& q) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    char buf[64];
    for (const auto& x : q) {
        out << utf8_encode(x.s);
        for (size_t i = 0; i < x.v.size(); ++i) {
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(x.v[i]));  // round-trips float32
            out << (i == 0 && x.s.empty() ? "" : " ") << buf;
        }
        out << '\n';
    }
}

void write_groundtruth(const std::string& path, const std::vector<std::vector<ObjectId>>& gt) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    for (const auto& ids : gt) {
        for (size_t i = 0; i < ids.size(); ++i) out << (i ? " " : "") << ids[i];
        out << '\n';
    }
}

}  // namespace io
}  // namespace editann
