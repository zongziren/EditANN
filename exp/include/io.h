#pragma once
// io.h -- dataset file formats (dataset/<name>/):
//
//   vectors.fvecs   binary; records of [int32 LE dim][dim x float32 LE]
//   strings.txt     UTF-8 text, one string per line, line i <-> vector i
//                   (a trailing '\r' is removed; nothing else is trimmed,
//                   an empty line is an empty string)
//   query.txt       UTF-8 text, one query per line:
//                     <query string> <f1> <f2> ... <f_dim>
//                   The LAST dim whitespace-separated tokens are the vector;
//                   everything before them is the query string, with the
//                   separating whitespace removed (so the string may contain
//                   inner spaces; trailing whitespace of the string itself is
//                   not representable). A line with exactly dim tokens is a
//                   query with the empty string.
//   groundtruth.txt one line per query: whitespace-separated object ids of
//                   the true top-k (ascending distance, ties by id). The line
//                   holds min(k, |F_Q|) ids; an empty line means F_Q is empty.

#include <string>
#include <vector>

#include "dataset.h"

namespace editann {
namespace io {

std::vector<float> read_fvecs(const std::string& path, size_t* dim, size_t* count);
std::vector<U32> read_strings(const std::string& path);
Dataset load_dataset(const std::string& fvecs_path, const std::string& strings_path);

struct QueryLine {
    std::vector<float> v;
    U32 s;
};
std::vector<QueryLine> read_queries(const std::string& path, size_t dim);
std::vector<std::vector<ObjectId>> read_groundtruth(const std::string& path);
std::vector<int64_t> read_source_ids(const std::string& path);  // one id (or -1) per line

void write_fvecs(const std::string& path, const std::vector<float>& flat, size_t dim);
void write_strings(const std::string& path, const std::vector<U32>& s);
void write_queries(const std::string& path, const std::vector<QueryLine>& q);
void write_groundtruth(const std::string& path, const std::vector<std::vector<ObjectId>>& gt);

}  // namespace io
}  // namespace editann
