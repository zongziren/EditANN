// pgvector_bench -- timing client for the pgvector baseline (PostgreSQL + pgvector HNSW + fuzzystrmatch).
//
//   pgvector_bench --conninfo "host=H port=P dbname=D" --table T --dataset DIR --queries Q
//                  --source-ids F --gt GT --tau t --k 10 --metric l2|cosine
//                  --ef 40,80,.. --max-scan-tuples 20000,..   (every combination is one configuration)
//                  or --configs 40x1000,100x30000,..          (explicit list of <ef_search>x<max_scan_tuples>)
//                  [--max-queries N] [--warmup 1] [--repeats 3] [--order-seed 1]
//                  --tag TAG --out result.csv [--per-query-out pq.csv] [--explain 1] [--exact 1]
//
// One connection, one prepared statement:
//   WITH c AS MATERIALIZED (SELECT id, v <op> $1::vector AS d FROM T
//                           WHERE id <> $2 AND levenshtein_less_equal(s, $3, $4) <= $4
//                           ORDER BY v <op> $1::vector LIMIT $5)
//   SELECT id FROM c ORDER BY d, id
// with SET hnsw.iterative_scan = relaxed_order (the materialized CTE restores the strict order),
// enable_seqscan / enable_bitmapscan / enable_sort-free plans forced to the HNSW index, and per
// configuration SET hnsw.ef_search / hnsw.max_scan_tuples. <op> is <=> (cosine) or <-> (l2).
// Latency = client end-to-end time of PQexecPrepared plus reading the result (the query vector
// and string are formatted before the clock starts). Warm-up passes, then `repeats` measured passes
// with the configuration order shuffled per repetition; latency per query is averaged over them.
// Answers are checked with the shared evaluate() (edit distance of every returned id against the
// dataset strings in DIR; invalid must be 0) and recall uses the same ground truth file as every
// other method. The CSV has the columns the plotting scripts read (method pgvector_hnsw; budget =
// "<ef_search>x<max_scan_tuples>").
// --exact 1: correctness check of the SQL itself: the HNSW index is disabled (sequential scan, exact
// filter and exact sort, ties by id as in the ground truth; method pgvector_exact, budget "-"); its
// answers must equal the ground truth.
// PostgreSQL text cannot hold U+0000 (and libpq parameters are NUL-terminated), so U+0000 is stored and
// sent as U+E000 (scripts/run/pgvector_copy.py does the same for the table). The run stops if U+E000
// occurs in a dataset string or a query, so the mapping is one-to-one and every edit distance is unchanged.

#include <libpq-fe.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "eval.h"
#include "io.h"

using namespace editann;

namespace {

struct Conn {
    PGconn* c = nullptr;
    explicit Conn(const std::string& info) {
        c = PQconnectdb(info.c_str());
        if (PQstatus(c) != CONNECTION_OK) throw std::runtime_error(std::string("connect: ") + PQerrorMessage(c));
    }
    ~Conn() { PQfinish(c); }
    void exec(const std::string& sql) {
        PGresult* r = PQexec(c, sql.c_str());
        const auto st = PQresultStatus(r);
        const bool ok = st == PGRES_COMMAND_OK || st == PGRES_TUPLES_OK;
        std::string err = ok ? "" : PQerrorMessage(c);
        PQclear(r);
        if (!ok) throw std::runtime_error(sql + ": " + err);
    }
    std::vector<std::string> rows(const std::string& sql) {
        PGresult* r = PQexec(c, sql.c_str());
        if (PQresultStatus(r) != PGRES_TUPLES_OK) {
            std::string err = PQerrorMessage(c);
            PQclear(r);
            throw std::runtime_error(sql + ": " + err);
        }
        std::vector<std::string> out;
        for (int i = 0; i < PQntuples(r); ++i) out.push_back(PQgetvalue(r, i, 0));
        PQclear(r);
        return out;
    }
};

std::string vec_text(const std::vector<float>& v) {
    std::string s = "[";
    char buf[32];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%.9g", i ? "," : "", v[i]);
        s += buf;
    }
    return s + "]";
}

bool file_nonempty(const std::string& p) {
    std::ifstream f(p);
    return f.good() && f.peek() != std::ifstream::traits_type::eof();
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(p * (v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a(argc, argv);
        const std::string dir = a.req("dataset");
        Dataset ds = io::load_dataset(dir + "/vectors.fvecs", dir + "/strings.txt");
        ds.metric = parse_metric(a.str("metric", "l2"));
        auto ql = io::read_queries(a.req("queries"), ds.dim);
        std::vector<int64_t> src;
        if (a.has("source-ids")) src = io::read_source_ids(a.str("source-ids"));
        auto gt = io::read_groundtruth(a.req("gt"));
        const uint32_t tau = static_cast<uint32_t>(a.i("tau", 0));
        const uint32_t k = static_cast<uint32_t>(a.i("k", 10));
        const long long maxq = a.i("max-queries", 0);
        const int warmup = static_cast<int>(a.i("warmup", 1));
        const int repeats = static_cast<int>(a.i("repeats", 3));
        const uint64_t order_seed = static_cast<uint64_t>(a.i("order-seed", 1));
        const std::string table = a.req("table"), tag = a.str("tag", ""), out = a.req("out");
        const std::string pq_out = a.str("per-query-out", "");
        const bool explain = a.i("explain", 0) != 0;
        const bool exact = a.i("exact", 0) != 0;
        std::vector<long long> efs, msts;
        for (const auto& x : a.list("ef", "40")) efs.push_back(std::stoll(x));
        for (const auto& x : a.list("max-scan-tuples", "20000")) msts.push_back(std::stoll(x));
        std::vector<std::pair<long long, long long>> listed;  // --configs: explicit (ef, mst) pairs
        if (a.has("configs"))
            for (const auto& x : a.list("configs", "")) {
                const size_t p = x.find('x');
                if (p == std::string::npos || p == 0 || p + 1 == x.size())
                    throw std::runtime_error("--configs entries must be <ef_search>x<max_scan_tuples>: " + x);
                listed.emplace_back(std::stoll(x.substr(0, p)), std::stoll(x.substr(p + 1)));
            }
        Conn db(a.req("conninfo"));
        a.check_unused();
        if (warmup < 0 || repeats < 1) throw std::runtime_error("--warmup must be >= 0 and --repeats >= 1");

        size_t nq = ql.size();
        if (maxq > 0) nq = std::min<size_t>(nq, static_cast<size_t>(maxq));
        if (gt.size() < nq) throw std::runtime_error("ground truth has fewer lines than queries");
        if (!src.empty() && src.size() < nq) throw std::runtime_error("--source-ids has fewer lines than queries");
        constexpr char32_t kNulStandIn = 0xE000;
        for (const auto& x : ds.str)
            if (x.find(kNulStandIn) != U32::npos) throw std::runtime_error("a dataset string contains U+E000");
        std::vector<Query> qs(nq);
        std::vector<std::string> pv(nq), ps(nq), pid(nq);
        for (size_t i = 0; i < nq; ++i) {
            qs[i].v = ql[i].v;
            qs[i].s = ql[i].s;
            qs[i].tau = tau;
            qs[i].k = k;
            qs[i].exclude_id = src.empty() ? -1 : src[i];
            pv[i] = vec_text(ql[i].v);
            if (ql[i].s.find(kNulStandIn) != U32::npos) throw std::runtime_error("a query string contains U+E000");
            U32 sq = ql[i].s;
            std::replace(sq.begin(), sq.end(), char32_t(0), kNulStandIn);
            ps[i] = utf8_encode(sq);
            pid[i] = std::to_string(qs[i].exclude_id);
        }
        const std::string op = ds.metric == Metric::Cosine ? "<=>" : "<->";
        const std::string sql = "WITH c AS MATERIALIZED (SELECT id, v " + op + " $1::vector AS d FROM " + table +
                                " WHERE id <> $2::bigint AND levenshtein_less_equal(s, $3::text, $4::int) <= $4::int"
                                " ORDER BY v " + op + " $1::vector" + (exact ? ", id" : "") +
                                " LIMIT $5::int) SELECT id FROM c ORDER BY d, id";
        db.exec("SET hnsw.iterative_scan = relaxed_order");
        if (exact) {
            db.exec("SET enable_indexscan = off");
            db.exec("SET enable_indexonlyscan = off");
        } else
            db.exec("SET enable_seqscan = off");
        db.exec("SET enable_bitmapscan = off");
        db.exec("SET jit = off");
        db.exec("SET max_parallel_workers_per_gather = 0");
        {
            PGresult* r = PQprepare(db.c, "q", sql.c_str(), 5, nullptr);
            if (PQresultStatus(r) != PGRES_COMMAND_OK) {
                std::string err = PQerrorMessage(db.c);
                PQclear(r);
                throw std::runtime_error("prepare: " + err);
            }
            PQclear(r);
        }
        const std::string kstr = std::to_string(k), tstr = std::to_string(tau);
        auto run_one = [&](size_t i, std::vector<Hit>* res) {
            const char* vals[5] = {pv[i].c_str(), pid[i].c_str(), ps[i].c_str(), tstr.c_str(), kstr.c_str()};
            PGresult* r = PQexecPrepared(db.c, "q", 5, vals, nullptr, nullptr, 0);
            if (PQresultStatus(r) != PGRES_TUPLES_OK) {
                std::string err = PQerrorMessage(db.c);
                PQclear(r);
                throw std::runtime_error("query " + std::to_string(i) + ": " + err);
            }
            res->clear();
            for (int j = 0; j < PQntuples(r); ++j) res->push_back({0.0f, static_cast<ObjectId>(std::stoul(PQgetvalue(r, j, 0)))});
            PQclear(r);
        };
        struct Cfg {
            long long ef, mst;
        };
        std::vector<Cfg> cfgs;
        if (exact) cfgs.push_back({0, 0});
        else if (!listed.empty())
            for (const auto& [e, m] : listed) cfgs.push_back({e, m});
        else
            for (long long e : efs)
                for (long long m : msts) cfgs.push_back({e, m});
        auto set_cfg = [&](const Cfg& c) {
            if (exact) return;
            db.exec("SET hnsw.ef_search = " + std::to_string(c.ef));
            db.exec("SET hnsw.max_scan_tuples = " + std::to_string(c.mst));
        };
        if (explain && nq > 0) {  // the plan of the first query (must use the HNSW index)
            set_cfg(cfgs[0]);
            const char* vals[5] = {pv[0].c_str(), pid[0].c_str(), ps[0].c_str(), tstr.c_str(), kstr.c_str()};
            PGresult* r = PQexecParams(db.c, ("EXPLAIN " + sql).c_str(), 5, nullptr, vals, nullptr, nullptr, 0);
            if (PQresultStatus(r) != PGRES_TUPLES_OK) {
                std::string err = PQerrorMessage(db.c);
                PQclear(r);
                throw std::runtime_error("explain: " + err);
            }
            for (int j = 0; j < PQntuples(r); ++j) std::fprintf(stderr, "plan: %s\n", PQgetvalue(r, j, 0));
            PQclear(r);
        }
        auto pass = [&](const Cfg& c, std::vector<double>* lat, std::vector<std::vector<Hit>>* res) {
            set_cfg(c);
            std::vector<Hit> r;
            for (size_t i = 0; i < nq; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                run_one(i, &r);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (lat) (*lat)[i] += ms;
                if (res) (*res)[i] = r;
            }
        };
        for (int w = 0; w < warmup; ++w)
            for (const auto& c : cfgs) pass(c, nullptr, nullptr);
        std::vector<std::vector<double>> lat(cfgs.size(), std::vector<double>(nq, 0.0));
        std::vector<std::vector<std::vector<Hit>>> res(cfgs.size(), std::vector<std::vector<Hit>>(nq));
        std::vector<uint64_t> changed(cfgs.size(), 0);
        std::mt19937_64 rng(order_seed + 1000003ull * tau);
        for (int rep = 0; rep < repeats; ++rep) {
            std::vector<size_t> order(cfgs.size());
            for (size_t c = 0; c < order.size(); ++c) order[c] = c;
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t c : order) {
                std::vector<std::vector<Hit>> r(nq);
                pass(cfgs[c], &lat[c], &r);
                if (rep == 0) res[c] = std::move(r);
                else
                    for (size_t i = 0; i < nq; ++i) {
                        bool same = r[i].size() == res[c][i].size();
                        for (size_t j = 0; same && j < r[i].size(); ++j) same = r[i][j].id == res[c][i][j].id;
                        changed[c] += !same;
                    }
            }
        }
        const bool header = !file_nonempty(out);
        const std::string hdr =
            "tag,dataset,n,dim,metric,method,tau,k,budget,ef_search,max_scan_tuples,queries,empty_fq,recall,exact_match,"
            "invalid,shortfall,shortfall_queries,warmup,repeats,qps,mean_ms,p50_ms,p95_ms,p99_ms,entry_k,"
            "answer_changes,timing_regime,server_version\n";
        if (!header) {
            std::ifstream in(out);
            std::string first;
            std::getline(in, first);
            if (first + "\n" != hdr) throw std::runtime_error(out + " has a different CSV header");
        }
        std::FILE* csv = std::fopen(out.c_str(), "a");
        if (!csv) throw std::runtime_error("cannot open " + out);
        if (header) std::fputs(hdr.c_str(), csv);
        std::FILE* pf = nullptr;
        if (!pq_out.empty()) {
            const bool h = !file_nonempty(pq_out);
            pf = std::fopen(pq_out.c_str(), "a");
            if (!pf) throw std::runtime_error("cannot open " + pq_out);
            if (h) std::fputs("tag,method,tau,budget,query,lat_ms,recall,kq,hits,invalid,empty_fq,shortfall\n", pf);
        }
        const std::string ver = db.rows("SHOW server_version").at(0);
        const char* regime = std::getenv("TIMING_REGIME");
        std::printf("%-14s %10s %8s %6s %7s %7s %9s %9s\n", "method", "budget", "recall", "emptyF", "invalid", "short",
                    "qps", "p95_ms");
        uint64_t total_invalid = 0;
        for (size_t c = 0; c < cfgs.size(); ++c) {
            EvalSummary ev;
            std::vector<double> l(nq);
            double tot = 0;
            const std::string bud = exact ? "-" : std::to_string(cfgs[c].ef) + "x" + std::to_string(cfgs[c].mst);
            const char* mname = exact ? "pgvector_exact" : "pgvector_hnsw";
            for (size_t i = 0; i < nq; ++i) {
                for (auto& h : res[c][i])
                    if (h.id < ds.size()) h.dist = ds.score_to(h.id, qs[i].v.data());
                auto e = evaluate(ds, qs[i], res[c][i], gt[i]);
                if (e.outside_gt)
                    throw std::runtime_error("ground-truth line " + std::to_string(i) +
                                             " lists fewer than k ids, but pgvector returned an eligible object outside it: "
                                             "the ground truth is incomplete");
                std::vector<ObjectId> rid, g = gt[i];
                for (const auto& h : res[c][i]) rid.push_back(h.id);
                if (g.size() > k) g.resize(k);
                ev.add(e, rid == g);
                l[i] = lat[c][i] / repeats;
                tot += l[i];
                if (pf)
                    std::fprintf(pf, "%s,%s,%u,%s,%zu,%.6f,%.6f,%u,%u,%u,%d,%u\n", tag.c_str(), mname, tau, bud.c_str(), i,
                                 l[i], e.empty_fq ? 0.0 : e.recall, e.kq, e.hits, e.invalid, e.empty_fq ? 1 : 0, e.shortfall);
            }
            total_invalid += ev.invalid;
            const double qps = tot > 0 ? 1000.0 * nq / tot : 0;
            std::fprintf(csv,
                         "%s,%s,%zu,%zu,%s,%s,%u,%u,%s,%lld,%lld,%zu,%llu,%.6f,%llu,%llu,%llu,%llu,%d,%d,%.3f,%.6f,"
                         "%.6f,%.6f,%.6f,-,%llu,%s,%s\n",
                         tag.c_str(), dir.c_str(), ds.size(), ds.dim, metric_name(ds.metric), mname, tau, k, bud.c_str(), cfgs[c].ef,
                         cfgs[c].mst, nq, (unsigned long long)ev.empty_fq, ev.mean_recall(),
                         (unsigned long long)ev.exact_match, (unsigned long long)ev.invalid,
                         (unsigned long long)ev.shortfall, (unsigned long long)ev.shortfall_queries, warmup, repeats, qps,
                         tot / std::max<size_t>(1, nq), pct(l, 0.5), pct(l, 0.95), pct(l, 0.99),
                         (unsigned long long)changed[c], regime ? regime : "-", ver.c_str());
            std::printf("%-14s %10s %8.4f %6llu %7llu %7llu %9.1f %9.3f\n", mname, bud.c_str(), ev.mean_recall(),
                        (unsigned long long)ev.empty_fq, (unsigned long long)ev.invalid, (unsigned long long)ev.shortfall,
                        qps, pct(l, 0.95));
        }
        std::fclose(csv);
        if (pf) std::fclose(pf);
        if (total_invalid) std::fprintf(stderr, "ERROR: %llu invalid answers\n", (unsigned long long)total_invalid);
        return total_invalid ? 2 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
