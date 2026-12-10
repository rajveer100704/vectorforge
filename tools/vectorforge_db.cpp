// vectorforge_db: command-line access to a VectorForge v0.12 database.
//
//   vectorforge_db create  --db DIR --dim N [--metric l2|cosine]
//   vectorforge_db ingest  --db DIR --vecs FILE [--rows N] [--batch 1000] [--id-offset 0]
//   vectorforge_db churn   --db DIR --vecs FILE --rows N [--update-fraction 0.1] [--delete-fraction 0.1] [--seed 1]
//   vectorforge_db bench   --db DIR --query FILE [--queries 200] [--k 10] [--lists 20,40,80,160] [--threads 4]
//                          [--segment-threads 1] [--json FILE]
//   vectorforge_db stats   --db DIR
//   vectorforge_db flush   --db DIR
//   vectorforge_db compact --db DIR [--force 1]
//   vectorforge_db verify  --db DIR            (opens with full checksum verification)
//   vectorforge_db migrate --db DIR --from-segment FILE.vfseg | --from-flat FILE | --from-graph FILE.vfidx
//
// Migration is copy-only: sources are opened read-only and never modified.
// Common options: --memtable-rows, --index-min-rows, --build-budget-mb, --no-sync 1.

#include "vectorforge/database.hpp"
#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/memory_budget.hpp"
#include "vectorforge/segment.hpp"
#include "vectorforge/vecs_file.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/utsname.h>

namespace fs = std::filesystem;
using namespace vectorforge;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string command;
    std::map<std::string, std::string> values;
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback = "") const {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }
    [[nodiscard]] std::size_t size(const std::string& key, std::size_t fallback) const {
        const auto v = get(key);
        return v.empty() ? fallback : static_cast<std::size_t>(std::stoull(v));
    }
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

DatabaseOptions options_from(const Args& args) {
    DatabaseOptions options;
    options.dimension = args.size("dim", 0);
    options.metric = args.get("metric", "l2") == "cosine" ? Metric::cosine : Metric::l2;
    options.memtable_max_rows = args.size("memtable-rows", 50'000);
    options.index_min_rows = args.size("index-min-rows", 20'000);
    options.build_memory_budget_bytes = static_cast<std::uint64_t>(args.size("build-budget-mb", 512)) << 20U;
    options.graph_max_degree = args.size("R", 32);
    options.graph_build_list = args.size("L", 64);
    options.paranoid_checks = args.command == "verify";
    if (args.get("no-sync") == "1") options.wal_sync = WalSyncMode::no_sync;
    // Creating requires a dimension; other commands open existing databases only.
    options.create_if_missing = args.command == "create" || args.command == "migrate" || options.dimension != 0;
    return options;
}

void print_stats(const DatabaseStats& s) {
    std::cout << "last_lsn=" << s.last_lsn << " flushed_lsn=" << s.flushed_lsn << " live_rows=" << s.live_rows
              << " memtable_rows=" << s.memtable_rows << " segments=" << s.segments << " segment_rows=" << s.segment_rows
              << " deleted_rows=" << s.deleted_rows << " disk_bytes=" << s.disk_bytes << " wal_bytes=" << s.wal_bytes
              << " flushes=" << s.flushes << " compactions=" << s.compactions << " group_commits=" << s.group_commits
              << " batches=" << s.batches_written << " id_cache_hits=" << s.id_cache_hits
              << " id_cache_misses=" << s.id_cache_misses << " manifest_generation=" << s.manifest_generation
              << " recovered_wal_records=" << s.recovered_wal_records
              << " recovery_truncated_bytes=" << s.recovery_truncated_bytes
              << " orphans_removed=" << s.orphan_files_removed << '\n';
}

int ingest(const Args& args, Database& database) {
    auto file = VecsFile::open(args.get("vecs"));
    file.validate_headers();
    if (file.dimension() != database.dimension()) throw std::runtime_error("vecs dimension does not match the database");
    const std::size_t rows = std::min(args.size("rows", file.rows()), file.rows());
    const std::size_t batch_rows = args.size("batch", 1000);
    const std::uint64_t offset = args.size("id-offset", 0);
    const std::size_t dim = file.dimension();
    std::vector<float> vectors(batch_rows * dim);
    const auto start = Clock::now();
    for (std::size_t begin = 0; begin < rows; begin += batch_rows) {
        const std::size_t count = std::min(batch_rows, rows - begin);
        file.read_rows(begin, count, std::span<float>(vectors.data(), count * dim));
        WriteBatch batch(dim);
        for (std::size_t i = 0; i < count; ++i) {
            batch.upsert(offset + begin + i, std::span<const float>(vectors.data() + i * dim, dim));
        }
        database.write(batch);
    }
    const double write_seconds = seconds_since(start);
    const auto flush_start = Clock::now();
    database.flush();
    const double flush_seconds = seconds_since(flush_start);
    const auto memory = read_process_memory();
    std::cout << "ingested_rows=" << rows << " write_s=" << write_seconds
              << " rows_per_s=" << static_cast<double>(rows) / write_seconds << " final_flush_s=" << flush_seconds
              << " peak_rss_mib=" << static_cast<double>(memory.peak_rss_bytes) / 1048576.0 << '\n';
    print_stats(database.stats());
    return 0;
}

// Updates and deletes a deterministic fraction of ids [0, rows).
int churn(const Args& args, Database& database) {
    auto file = VecsFile::open(args.get("vecs"));
    const std::size_t rows = args.size("rows", 0);
    const double update_fraction = std::stod(args.get("update-fraction", "0.1"));
    const double delete_fraction = std::stod(args.get("delete-fraction", "0.1"));
    std::mt19937_64 generator(args.size("seed", 1));
    const std::size_t dim = file.dimension();
    std::vector<float> vector(dim);
    std::size_t updates = 0, deletes = 0;
    const auto start = Clock::now();
    WriteBatch batch(dim);
    for (std::uint64_t id = 0; id < rows; ++id) {
        const double r = static_cast<double>(generator() % 1'000'000) / 1'000'000.0;
        if (r < delete_fraction) {
            batch.remove(id);
            ++deletes;
        } else if (r < delete_fraction + update_fraction) {
            // New version: the vector of a different base row (deterministic).
            file.read_rows((id * 7919 + 13) % file.rows(), 1, vector);
            batch.upsert(id, vector);
            ++updates;
        }
        if (batch.size() >= 1000) {
            database.write(batch);
            batch.clear();
        }
    }
    if (!batch.empty()) database.write(batch);
    const double seconds = seconds_since(start);
    std::cout << "updates=" << updates << " deletes=" << deletes << " churn_s=" << seconds << '\n';
    print_stats(database.stats());
    return 0;
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double rank = p * static_cast<double>(values.size() - 1);
    const auto low = static_cast<std::size_t>(rank);
    const std::size_t high = std::min(low + 1, values.size() - 1);
    return values[low] + (values[high] - values[low]) * (rank - static_cast<double>(low));
}

// Recall of approximate database search against the database's own exact
// (exhaustive, snapshot-consistent) search over the live set.
int bench(const Args& args, Database& database) {
    auto file = VecsFile::open(args.get("query"));
    const std::size_t queries = std::min(args.size("queries", 200), file.rows());
    const std::size_t k = args.size("k", 10);
    const std::size_t threads = args.size("threads", 4);
    const std::size_t dim = file.dimension();
    std::vector<float> query(queries * dim);
    file.read_rows(0, queries, query);
    const Snapshot snapshot = database.snapshot();

    const auto truth_start = Clock::now();
    std::vector<std::vector<SearchHit>> truth(queries);
    {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                SearchOptions exact;
                exact.exact = true;
                for (std::size_t q; (q = next.fetch_add(1)) < queries;) {
                    truth[q] = snapshot.search(std::span<const float>(query.data() + q * dim, dim), k, exact);
                }
            });
        }
        for (auto& thread : pool) thread.join();
    }
    const double truth_seconds = seconds_since(truth_start);
    std::cout << "exact_ground_truth_s=" << truth_seconds << " queries=" << queries << " k=" << k << '\n';

    std::ostringstream sweep;
    sweep << '[';
    std::vector<std::size_t> lists;
    {
        std::stringstream text(args.get("lists", "20,40,80,160"));
        std::string item;
        while (std::getline(text, item, ',')) lists.push_back(std::stoull(item));
    }
    for (std::size_t s = 0; s < lists.size(); ++s) {
        SearchOptions options;
        options.search_list = lists[s];
        options.segment_threads = args.size("segment-threads", 1);
        std::vector<double> latencies(queries);
        double recall1 = 0.0, recall10 = 0.0;
        for (std::size_t q = 0; q < queries; ++q) {
            const auto start = Clock::now();
            const auto hits = snapshot.search(std::span<const float>(query.data() + q * dim, dim), k, options);
            latencies[q] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            std::size_t found = 0;
            for (const auto& hit : hits) {
                for (const auto& t : truth[q]) found += hit.id == t.id ? 1 : 0;
            }
            recall10 += static_cast<double>(found) / static_cast<double>(std::max<std::size_t>(1, truth[q].size()));
            if (!hits.empty() && !truth[q].empty() && hits[0].id == truth[q][0].id) recall1 += 1.0;
        }
        recall10 /= static_cast<double>(queries);
        recall1 /= static_cast<double>(queries);
        std::atomic<std::size_t> next{0};
        const auto start = Clock::now();
        std::vector<std::thread> pool;
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                for (std::size_t q; (q = next.fetch_add(1)) < queries;) {
                    (void)snapshot.search(std::span<const float>(query.data() + q * dim, dim), k, options);
                }
            });
        }
        for (auto& thread : pool) thread.join();
        const double qps = static_cast<double>(queries) / seconds_since(start);
        std::cout << std::fixed << std::setprecision(4) << "L=" << lists[s] << " recall@1=" << recall1
                  << " recall@10=" << recall10 << std::setprecision(3) << " p50_ms=" << percentile(latencies, 0.5)
                  << " p95_ms=" << percentile(latencies, 0.95) << " p99_ms=" << percentile(latencies, 0.99)
                  << " qps_" << threads << "t=" << qps << '\n' << std::defaultfloat;
        sweep << (s ? "," : "") << "{\"search_list\":" << lists[s] << ",\"recall_at_1\":" << recall1
              << ",\"recall_at_10\":" << recall10 << ",\"p50_ms\":" << percentile(latencies, 0.5)
              << ",\"p95_ms\":" << percentile(latencies, 0.95) << ",\"p99_ms\":" << percentile(latencies, 0.99)
              << ",\"qps\":" << qps << ",\"threads\":" << threads << '}';
    }
    sweep << ']';
    const auto stats = database.stats();
    print_stats(stats);
    if (const std::string json_path = args.get("json"); !json_path.empty()) {
        utsname host{};
        (void)::uname(&host);
        if (const auto parent = fs::path(json_path).parent_path(); !parent.empty()) fs::create_directories(parent);
        std::ofstream json(json_path, std::ios::app);
        json << "{\"label\":\"" << args.get("label") << "\",\"segment_threads\":" << args.size("segment-threads", 1)
             << ",\"live_rows\":" << stats.live_rows
             << ",\"segments\":" << stats.segments << ",\"deleted_rows\":" << stats.deleted_rows
             << ",\"disk_bytes\":" << stats.disk_bytes << ",\"queries\":" << queries << ",\"k\":" << k
             << ",\"ground_truth\":\"exact snapshot search\",\"exact_ground_truth_s\":" << truth_seconds
             << ",\"peak_rss_mib\":" << static_cast<double>(read_process_memory().peak_rss_bytes) / 1048576.0
             << ",\"host\":\"" << host.release << "\",\"sweep\":" << sweep.str() << "}\n";
    }
    return 0;
}

int migrate(const Args& args, Database& database) {
    std::size_t imported = 0;
    const std::size_t dim = database.dimension();
    const auto write_rows = [&](const std::vector<std::uint64_t>& ids, const std::vector<float>& vectors) {
        for (std::size_t begin = 0; begin < ids.size(); begin += 1000) {
            WriteBatch batch(dim);
            for (std::size_t i = begin; i < std::min(ids.size(), begin + 1000); ++i) {
                batch.upsert(ids[i], std::span<const float>(vectors.data() + i * dim, dim));
            }
            database.write(batch);
        }
        imported += ids.size();
    };
    if (const std::string path = args.get("from-segment"); !path.empty()) {
        auto segment = VectorSegment::open(path);
        segment.validate_full();
        if (segment.dimension() != dim) throw std::runtime_error("segment dimension does not match the database");
        for (std::size_t begin = 0; begin < segment.size(); begin += 8192) {
            const std::size_t count = std::min<std::size_t>(8192, segment.size() - begin);
            std::vector<std::uint64_t> ids(count);
            std::vector<float> vectors(count * dim);
            segment.read_records(begin, count, ids, vectors);
            write_rows(ids, vectors);
        }
    } else if (const std::string flat = args.get("from-flat"); !flat.empty()) {
        const auto index = FlatIndex::load(flat);
        if (index.dimension() != dim) throw std::runtime_error("flat index dimension does not match the database");
        write_rows(index.ids(), index.raw_vectors());
    } else if (const std::string graph = args.get("from-graph"); !graph.empty()) {
        // v0.10 disk graph indexes store vectors in search form (L2-normalized
        // for cosine), so cosine imports keep direction but not magnitude.
        auto index = DiskVamanaIndex::open(graph, 1);
        index.validate_full();
        if (index.dimension() != dim) throw std::runtime_error("graph index dimension does not match the database");
        std::cerr << "note: importing stored (search-form) vectors from a v0.10 graph index\n";
        for (std::size_t begin = 0; begin < index.size(); begin += 8192) {
            const std::size_t count = std::min<std::size_t>(8192, index.size() - begin);
            std::vector<std::uint64_t> ids(count);
            std::vector<float> vectors(count * dim);
            index.read_rows(begin, count, ids, vectors);
            write_rows(ids, vectors);
        }
    } else {
        throw std::invalid_argument("migrate needs --from-segment, --from-flat or --from-graph");
    }
    database.flush();
    std::cout << "migrated_rows=" << imported << " (copy-only; source unchanged)\n";
    print_stats(database.stats());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: vectorforge_db <create|ingest|churn|bench|stats|flush|compact|verify|migrate> --db DIR [options]\n";
            return 2;
        }
        Args args;
        args.command = argv[1];
        for (int i = 2; i + 1 < argc; i += 2) args.values[std::string(argv[i]).substr(2)] = argv[i + 1];
        const fs::path dir = args.get("db");
        if (dir.empty()) throw std::invalid_argument("--db is required");
        if (args.command == "migrate" && args.get("dim").empty()) {
            // Infer the dimension and metric from the source.
            if (const auto seg = args.get("from-segment"); !seg.empty()) {
                const auto s = VectorSegment::open(seg);
                args.values["dim"] = std::to_string(s.dimension());
                args.values["metric"] = s.metric() == Metric::cosine ? "cosine" : "l2";
            } else if (const auto flat = args.get("from-flat"); !flat.empty()) {
                const auto f = FlatIndex::load(flat);
                args.values["dim"] = std::to_string(f.dimension());
                args.values["metric"] = f.metric() == Metric::cosine ? "cosine" : "l2";
            } else if (const auto graph = args.get("from-graph"); !graph.empty()) {
                const auto g = DiskVamanaIndex::open(graph, 1);
                args.values["dim"] = std::to_string(g.dimension());
                args.values["metric"] = g.metric() == Metric::cosine ? "cosine" : "l2";
            }
        }
        const auto start = Clock::now();
        auto database = Database::open(dir, options_from(args));
        int rc = 0;
        if (args.command == "create") print_stats(database->stats());
        else if (args.command == "ingest") rc = ingest(args, *database);
        else if (args.command == "churn") rc = churn(args, *database);
        else if (args.command == "bench") rc = bench(args, *database);
        else if (args.command == "stats" || args.command == "verify") print_stats(database->stats());
        else if (args.command == "flush") { database->flush(); print_stats(database->stats()); }
        else if (args.command == "compact") {
            const auto c = Clock::now();
            database->compact(args.get("force") == "1");
            std::cout << "compact_s=" << seconds_since(c) << '\n';
            print_stats(database->stats());
        } else if (args.command == "migrate") rc = migrate(args, *database);
        else throw std::invalid_argument("unknown command: " + args.command);
        std::cout << "command_s=" << seconds_since(start) << '\n';
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "vectorforge_db failed: " << error.what() << '\n';
        return 1;
    }
}
