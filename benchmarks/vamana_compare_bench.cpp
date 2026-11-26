// Graph builder comparison benchmark (legacy refinement vs Vamana).
//
// Streams base/query vectors from TEXMEX vecs files via mmap, obtains exact
// ground truth (published ivecs for the full base, otherwise exact blocked
// brute force cached to disk), builds one graph, and reports build time, peak
// RSS, connectivity, recall@1/@10, latency percentiles and multi-threaded QPS.
// One JSON object per run is appended to --json.
//
// Example:
//   vectorforge_vamana_compare --base data/sift1m/sift/sift_base.fvecs \
//       --query data/sift1m/sift/sift_query.fvecs --rows 100000 --queries 1000 \
//       --algorithm vamana --R 32 --L 64 --alpha 1.2 --passes 2 \
//       --search-lists 10,20,40,80,160 --json benchmarks/results/m1.jsonl

#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/distance_kernels.hpp"
#include "vectorforge/vamana_index.hpp"
#include "vectorforge/vecs_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/utsname.h>

namespace {

using Clock = std::chrono::steady_clock;
namespace vf = vectorforge;

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument: " + key);
            key = key.substr(2);
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --" + key);
            values_[key] = argv[++i];
        }
    }
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback = "") const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }
    [[nodiscard]] std::size_t size(const std::string& key, std::size_t fallback) const {
        const auto value = get(key);
        return value.empty() ? fallback : static_cast<std::size_t>(std::stoull(value));
    }
    [[nodiscard]] double real(const std::string& key, double fallback) const {
        const auto value = get(key);
        return value.empty() ? fallback : std::stod(value);
    }

private:
    std::map<std::string, std::string> values_;
};

std::vector<std::size_t> parse_list(const std::string& text) {
    std::vector<std::size_t> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) values.push_back(static_cast<std::size_t>(std::stoull(item)));
    }
    return values;
}

std::uint64_t status_kib(const char* field) {
    std::ifstream status("/proc/self/status");
    std::string line;
    const std::size_t length = std::strlen(field);
    while (std::getline(status, line)) {
        if (line.compare(0, length, field) == 0) {
            return std::stoull(line.substr(length + 1));
        }
    }
    return 0;
}

bool reset_peak_rss() {
    std::ofstream clear("/proc/self/clear_refs");
    if (!clear) return false;
    clear << "5";
    return static_cast<bool>(clear);
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double rank = p * static_cast<double>(values.size() - 1);
    const auto low = static_cast<std::size_t>(rank);
    const std::size_t high = std::min(low + 1, values.size() - 1);
    const double weight = rank - static_cast<double>(low);
    return values[low] * (1.0 - weight) + values[high] * weight;
}

float exact_distance(vf::Metric metric, const float* a, const float* b, std::size_t dim) {
    if (metric == vf::Metric::l2) return vf::kernels::l2_squared(a, b, dim);
    const float na = vf::kernels::dot(a, a, dim);
    const float nb = vf::kernels::dot(b, b, dim);
    if (na <= 1e-30F && nb <= 1e-30F) return 0.0F;
    if (na <= 1e-30F || nb <= 1e-30F) return 1.0F;
    const float similarity = vf::kernels::dot(a, b, dim) / std::sqrt(na * nb);
    return 1.0F - std::clamp(similarity, -1.0F, 1.0F);
}

// Exact top-k by blocked brute force; one query per task, parallel over queries.
std::vector<std::uint32_t> brute_force_ground_truth(const std::vector<float>& base, std::size_t rows,
                                                    const std::vector<float>& queries, std::size_t query_count,
                                                    std::size_t dim, std::size_t k, vf::Metric metric,
                                                    std::size_t threads) {
    std::vector<std::uint32_t> truth(query_count * k);
    std::atomic<std::size_t> next{0};
    const auto worker = [&] {
        std::vector<std::pair<float, std::uint32_t>> heap;
        for (;;) {
            const std::size_t q = next.fetch_add(1);
            if (q >= query_count) return;
            heap.clear();
            const float* query = queries.data() + q * dim;
            for (std::size_t row = 0; row < rows; ++row) {
                const std::pair<float, std::uint32_t> item{
                    exact_distance(metric, query, base.data() + row * dim, dim), static_cast<std::uint32_t>(row)};
                if (heap.size() < k) {
                    heap.push_back(item);
                    std::push_heap(heap.begin(), heap.end());
                } else if (item < heap.front()) {
                    std::pop_heap(heap.begin(), heap.end());
                    heap.back() = item;
                    std::push_heap(heap.begin(), heap.end());
                }
            }
            std::sort(heap.begin(), heap.end());
            for (std::size_t i = 0; i < k; ++i) truth[q * k + i] = heap[i].second;
        }
    };
    std::vector<std::thread> pool;
    for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& thread : pool) thread.join();
    return truth;
}

void write_ivecs(const std::filesystem::path& path, const std::vector<std::uint32_t>& values, std::size_t dim) {
    const auto temporary = std::filesystem::path(path.string() + ".tmp");
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        const auto header = static_cast<std::int32_t>(dim);
        for (std::size_t row = 0; row < values.size() / dim; ++row) {
            out.write(reinterpret_cast<const char*>(&header), 4);
            out.write(reinterpret_cast<const char*>(values.data() + row * dim),
                      static_cast<std::streamsize>(dim * 4));
        }
        if (!out) throw std::runtime_error("failed to write ground-truth cache");
    }
    std::filesystem::rename(temporary, path);
}

std::string json_escape(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Args args(argc, argv);
        const std::filesystem::path base_path = args.get("base");
        const std::filesystem::path query_path = args.get("query");
        if (base_path.empty() || query_path.empty()) {
            std::cerr << "usage: vectorforge_vamana_compare --base FILE --query FILE [--gt FILE] [--rows N]\n"
                         "  [--queries Q] [--algorithm legacy|vamana] [--R 32] [--L 64] [--alpha 1.2]\n"
                         "  [--passes 2] [--threads 0] [--seed 42] [--batch-fraction 0.02]\n"
                         "  [--search-lists 10,20,40,80,160] [--qps-threads 4] [--metric l2|cosine]\n"
                         "  [--budget-mb 0] [--gt-cache FILE] [--json FILE] [--label TEXT] [--save INDEX]\n";
            return 2;
        }
        const std::string algorithm = args.get("algorithm", "vamana");
        const vf::Metric metric = args.get("metric", "l2") == "cosine" ? vf::Metric::cosine : vf::Metric::l2;
        const std::size_t degree = args.size("R", 32);
        const std::size_t build_list = args.size("L", 64);
        const auto alpha = static_cast<float>(args.real("alpha", 1.2));
        const std::size_t passes = args.size("passes", 2);
        const std::size_t threads = args.size("threads", 0);
        const auto seed = static_cast<std::uint32_t>(args.size("seed", 42));
        const std::size_t qps_threads = args.size("qps-threads", 4);
        const std::size_t k = 10;
        const auto search_lists = parse_list(args.get("search-lists", "10,20,40,80,160"));
        const std::uint64_t budget = static_cast<std::uint64_t>(args.size("budget-mb", 0)) << 20U;

        // ---- Dataset ingestion (mmap, validated) ----
        const auto ingest_start = Clock::now();
        auto base_file = vf::VecsFile::open(base_path);
        base_file.validate_headers();
        auto query_file = vf::VecsFile::open(query_path);
        query_file.validate_headers();
        const std::size_t dim = base_file.dimension();
        if (query_file.dimension() != dim) throw std::runtime_error("query/base dimension mismatch");
        const std::size_t rows = std::min(args.size("rows", base_file.rows()), base_file.rows());
        const std::size_t query_count = std::min(args.size("queries", 1000), query_file.rows());

        std::vector<float> base(rows * dim);
        base_file.advise_sequential();
        constexpr std::size_t kChunk = 65536;
        for (std::size_t begin = 0; begin < rows; begin += kChunk) {
            const std::size_t count = std::min(kChunk, rows - begin);
            base_file.read_rows(begin, count, std::span<float>(base.data() + begin * dim, count * dim));
        }
        std::vector<float> queries(query_count * dim);
        query_file.read_rows(0, query_count, queries);
        const double ingest_seconds = std::chrono::duration<double>(Clock::now() - ingest_start).count();

        // ---- Ground truth ----
        const auto gt_start = Clock::now();
        std::vector<std::uint32_t> truth;
        std::string truth_source;
        const std::filesystem::path gt_path = args.get("gt");
        const std::filesystem::path gt_cache = args.get("gt-cache");
        if (!gt_path.empty() && rows == base_file.rows() && metric == vf::Metric::l2) {
            const auto gt_file = vf::VecsFile::open(gt_path, vf::VecsFormat::ivecs);
            gt_file.validate_headers();
            if (gt_file.rows() < query_count || gt_file.dimension() < k) throw std::runtime_error("ground truth too small");
            truth.resize(query_count * k);
            for (std::size_t q = 0; q < query_count; ++q) {
                const auto row = gt_file.int_row(q);
                for (std::size_t i = 0; i < k; ++i) truth[q * k + i] = static_cast<std::uint32_t>(row[i]);
            }
            truth_source = "published:" + gt_path.filename().string();
            // Spot-check the published ground truth against brute force
            // (distance ties may legitimately reorder equal-distance ids).
            const std::size_t check = std::min<std::size_t>(20, query_count);
            std::vector<float> check_queries(queries.begin(), queries.begin() + static_cast<std::ptrdiff_t>(check * dim));
            const auto recomputed = brute_force_ground_truth(base, rows, check_queries, check, dim, k, metric, 4);
            std::size_t mismatched = 0;
            for (std::size_t i = 0; i < check * k; ++i) {
                const float published = exact_distance(metric, queries.data() + (i / k) * dim,
                                                       base.data() + static_cast<std::size_t>(truth[i]) * dim, dim);
                const float ours = exact_distance(metric, queries.data() + (i / k) * dim,
                                                  base.data() + static_cast<std::size_t>(recomputed[i]) * dim, dim);
                if (published != ours) ++mismatched;
            }
            std::cout << "ground_truth_spot_check queries=" << check << " distance_mismatches=" << mismatched << '\n';
            if (mismatched != 0) throw std::runtime_error("published ground truth disagrees with brute force");
        } else if (!gt_cache.empty() && std::filesystem::exists(gt_cache)) {
            const auto cached = vf::VecsFile::open(gt_cache, vf::VecsFormat::ivecs);
            cached.validate_headers();
            if (cached.rows() < query_count || cached.dimension() != k) throw std::runtime_error("ground-truth cache shape mismatch");
            truth.resize(query_count * k);
            for (std::size_t q = 0; q < query_count; ++q) {
                const auto row = cached.int_row(q);
                for (std::size_t i = 0; i < k; ++i) truth[q * k + i] = static_cast<std::uint32_t>(row[i]);
            }
            truth_source = "cache:" + gt_cache.filename().string();
        } else {
            truth = brute_force_ground_truth(base, rows, queries, query_count, dim, k, metric, 4);
            truth_source = "brute_force";
            if (!gt_cache.empty()) write_ivecs(gt_cache, truth, k);
        }
        const double gt_seconds = std::chrono::duration<double>(Clock::now() - gt_start).count();
        // Unmap dataset files so RSS measurements cover only process memory
        // (file-backed mapped pages would otherwise be counted in VmRSS).
        base_file = vf::VecsFile{};
        query_file = vf::VecsFile{};

        // ---- Build ----
        std::vector<std::uint64_t> ids(rows);
        for (std::size_t row = 0; row < rows; ++row) ids[row] = row;
        vf::VamanaIndex index(dim, metric, degree);
        vf::VamanaBuildParams params;
        params.max_degree = degree;
        params.build_list = build_list;
        params.alpha = alpha;
        params.passes = passes;
        params.threads = threads;
        params.seed = seed;
        params.max_batch_fraction = args.real("batch-fraction", 0.02);
        params.memory_budget_bytes = budget;
        const std::uint64_t estimate = algorithm == "vamana" ? index.estimate_vamana_build_bytes(rows, params) : 0;

        const std::uint64_t input_bytes = static_cast<std::uint64_t>(rows) * dim * sizeof(float);
        const std::uint64_t rss_before_kib = status_kib("VmRSS");
        const bool peak_reset = reset_peak_rss();
        vf::VamanaBuildReport report;
        const auto build_start = Clock::now();
        if (algorithm == "legacy") {
            index.build_legacy(ids, base, build_list, alpha, passes, seed);
        } else if (algorithm == "vamana") {
            index.build_vamana(ids, base, params, &report);
        } else {
            throw std::invalid_argument("--algorithm must be legacy or vamana");
        }
        const double build_seconds = std::chrono::duration<double>(Clock::now() - build_start).count();
        const std::uint64_t build_peak_kib = status_kib("VmHWM");
        const auto connectivity = index.connectivity();
        std::uint64_t saved_bytes = 0;
        if (const std::filesystem::path save_path = args.get("save"); !save_path.empty()) {
            vf::DiskVamanaIndex::save(index, save_path);
            saved_bytes = std::filesystem::file_size(save_path);
            std::cout << "saved_index=" << save_path.string() << " bytes=" << saved_bytes << '\n';
        }
        std::vector<float>().swap(base); // Search does not need the caller's copy.
        std::vector<std::uint64_t>().swap(ids);

        std::cout << "algorithm=" << algorithm << " rows=" << rows << " dim=" << dim
                  << " metric=" << vf::metric_name(metric) << " R=" << degree << " L=" << build_list
                  << " alpha=" << alpha << " passes=" << passes << " kernel=" << vf::kernels::active_kernel() << '\n'
                  << "ingest_s=" << ingest_seconds << " ground_truth_s=" << gt_seconds << " (" << truth_source << ")\n"
                  << "build_s=" << build_seconds << " build_peak_rss_mib=" << (build_peak_kib / 1024.0)
                  << " (rss_before=" << (rss_before_kib / 1024.0) << " incl. caller input "
                  << (static_cast<double>(input_bytes) / 1048576.0) << ", peak_reset=" << peak_reset << ")"
                  << " estimate_mib=" << (static_cast<double>(estimate) / 1048576.0) << '\n'
                  << "reachable=" << connectivity.reachable << '/' << connectivity.rows
                  << " zero_in_degree=" << connectivity.zero_in_degree
                  << " avg_degree=" << connectivity.average_out_degree
                  << " min_degree=" << connectivity.min_out_degree
                  << " max_degree=" << connectivity.max_out_degree
                  << " well_formed=" << connectivity.well_formed()
                  << " repaired=" << report.repaired_nodes << '\n';

        std::ostringstream sweep_json;
        sweep_json << '[';
        for (std::size_t s = 0; s < search_lists.size(); ++s) {
            const std::size_t search_list = search_lists[s];
            // Warm-up pass over a subset (not timed).
            for (std::size_t q = 0; q < std::min<std::size_t>(query_count, 50); ++q) {
                (void)index.search(std::span<const float>(queries.data() + q * dim, dim), k, search_list);
            }
            std::vector<double> latencies(query_count);
            double recall1 = 0.0;
            double recall10 = 0.0;
            for (std::size_t q = 0; q < query_count; ++q) {
                const auto start = Clock::now();
                const auto results = index.search(std::span<const float>(queries.data() + q * dim, dim), k, search_list);
                latencies[q] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                const std::uint32_t* expected = truth.data() + q * k;
                std::size_t hits = 0;
                for (const auto& result : results) {
                    if (std::find(expected, expected + k, static_cast<std::uint32_t>(result.id)) != expected + k) ++hits;
                }
                recall10 += static_cast<double>(hits) / static_cast<double>(k);
                if (!results.empty() && results[0].id == expected[0]) recall1 += 1.0;
            }
            recall10 /= static_cast<double>(query_count);
            recall1 /= static_cast<double>(query_count);

            // Throughput with concurrent readers (same index, no locking).
            std::atomic<std::size_t> next{0};
            const auto qps_start = Clock::now();
            std::vector<std::thread> pool;
            for (std::size_t t = 0; t < qps_threads; ++t) {
                pool.emplace_back([&] {
                    for (;;) {
                        const std::size_t q = next.fetch_add(1);
                        if (q >= query_count) return;
                        (void)index.search(std::span<const float>(queries.data() + q * dim, dim), k, search_list);
                    }
                });
            }
            for (auto& thread : pool) thread.join();
            const double qps_seconds = std::chrono::duration<double>(Clock::now() - qps_start).count();
            const double qps = static_cast<double>(query_count) / qps_seconds;
            double total_ms = 0.0;
            for (const double latency : latencies) total_ms += latency;

            std::cout << std::fixed << std::setprecision(4) << "L_search=" << search_list
                      << " recall@1=" << recall1 << " recall@10=" << recall10
                      << std::setprecision(3) << " p50_ms=" << percentile(latencies, 0.50)
                      << " p95_ms=" << percentile(latencies, 0.95) << " p99_ms=" << percentile(latencies, 0.99)
                      << " qps_1t=" << (1000.0 * static_cast<double>(query_count) / total_ms)
                      << " qps_" << qps_threads << "t=" << qps << '\n'
                      << std::defaultfloat;
            sweep_json << (s == 0 ? "" : ",") << "{\"search_list\":" << search_list
                       << ",\"recall_at_1\":" << recall1 << ",\"recall_at_10\":" << recall10
                       << ",\"p50_ms\":" << percentile(latencies, 0.50) << ",\"p95_ms\":" << percentile(latencies, 0.95)
                       << ",\"p99_ms\":" << percentile(latencies, 0.99)
                       << ",\"qps_1t\":" << (1000.0 * static_cast<double>(query_count) / total_ms)
                       << ",\"qps_mt\":" << qps << ",\"qps_threads\":" << qps_threads << '}';
        }
        sweep_json << ']';

        const std::string json_path = args.get("json");
        if (!json_path.empty()) {
            utsname host{};
            (void)::uname(&host);
            if (const auto parent = std::filesystem::path(json_path).parent_path(); !parent.empty()) {
                std::filesystem::create_directories(parent);
            }
            std::ofstream json(json_path, std::ios::app);
            json << "{\"label\":\"" << json_escape(args.get("label")) << "\",\"algorithm\":\"" << algorithm
                 << "\",\"dataset\":\"" << json_escape(base_path.filename().string()) << "\",\"rows\":" << rows
                 << ",\"dim\":" << dim << ",\"metric\":\"" << vf::metric_name(metric) << "\",\"queries\":" << query_count
                 << ",\"k\":" << k << ",\"R\":" << degree << ",\"L\":" << build_list << ",\"alpha\":" << alpha
                 << ",\"passes\":" << passes << ",\"build_threads\":" << (report.threads == 0 ? 1 : report.threads)
                 << ",\"seed\":" << seed << ",\"kernel\":\"" << vf::kernels::active_kernel() << "\""
                 << ",\"ground_truth\":\"" << json_escape(truth_source) << "\""
                 << ",\"build_seconds\":" << build_seconds << ",\"build_peak_rss_mib\":" << (build_peak_kib / 1024.0)
                 << ",\"rss_before_build_mib\":" << (rss_before_kib / 1024.0)
                 << ",\"input_mib\":" << (static_cast<double>(input_bytes) / 1048576.0)
                 << ",\"peak_reset\":" << (peak_reset ? "true" : "false")
                 << ",\"estimate_mib\":" << (static_cast<double>(estimate) / 1048576.0)
                 << ",\"distance_computations\":" << report.distance_computations
                 << ",\"reachable\":" << connectivity.reachable << ",\"zero_in_degree\":" << connectivity.zero_in_degree
                 << ",\"avg_degree\":" << connectivity.average_out_degree << ",\"max_degree\":" << connectivity.max_out_degree
                 << ",\"repaired\":" << report.repaired_nodes << ",\"index_bytes\":" << saved_bytes
                 << ",\"host\":\"" << json_escape(std::string(host.release)) << "\",\"cpus\":" << std::thread::hardware_concurrency()
                 << ",\"sweep\":" << sweep_json.str() << "}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vamana_compare failed: " << error.what() << '\n';
        return 1;
    }
}
