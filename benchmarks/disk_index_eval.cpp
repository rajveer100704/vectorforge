// Recall / latency / QPS of a persisted DiskVamanaIndex against ground truth.
// IDs in the index must be base row numbers (as written by vecs_to_segments
// and vamana_compare --save), so they compare directly with ivecs ground truth.
//
//   vectorforge_disk_index_eval --index FILE --query sift_query.fvecs --gt GT.ivecs
//       [--queries 1000] [--search-lists 10,20,40,80,160] [--qps-threads 4]
//       [--json FILE] [--label TEXT]

#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/vecs_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double rank = p * static_cast<double>(values.size() - 1);
    const auto low = static_cast<std::size_t>(rank);
    const std::size_t high = std::min(low + 1, values.size() - 1);
    const double weight = rank - static_cast<double>(low);
    return values[low] * (1.0 - weight) + values[high] * weight;
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i + 1 < argc; i += 2) args[std::string(argv[i]).substr(2)] = argv[i + 1];
        const auto get = [&](const std::string& key, const std::string& fallback) {
            const auto it = args.find(key);
            return it == args.end() ? fallback : it->second;
        };
        if (!args.count("index") || !args.count("query") || !args.count("gt")) {
            std::cerr << "usage: vectorforge_disk_index_eval --index FILE --query FILE --gt FILE [options]\n";
            return 2;
        }
        constexpr std::size_t k = 10;
        auto index = vectorforge::DiskVamanaIndex::open(get("index", ""), 1);
        index.validate_full();
        auto query_file = vectorforge::VecsFile::open(get("query", ""));
        auto gt_file = vectorforge::VecsFile::open(get("gt", ""), vectorforge::VecsFormat::ivecs);
        query_file.validate_headers();
        gt_file.validate_headers();
        const std::size_t dim = query_file.dimension();
        if (dim != index.dimension()) throw std::runtime_error("query dimension does not match index");
        const std::size_t queries = std::min<std::size_t>({std::stoull(get("queries", "1000")), query_file.rows(), gt_file.rows()});
        std::vector<float> query(queries * dim);
        query_file.read_rows(0, queries, query);
        std::vector<std::uint32_t> truth(queries * k);
        for (std::size_t q = 0; q < queries; ++q) {
            const auto row = gt_file.int_row(q);
            for (std::size_t i = 0; i < k; ++i) truth[q * k + i] = static_cast<std::uint32_t>(row[i]);
        }
        const std::size_t qps_threads = std::stoull(get("qps-threads", "4"));
        std::vector<std::size_t> lists;
        {
            std::stringstream text(get("search-lists", "10,20,40,80,160"));
            std::string item;
            while (std::getline(text, item, ',')) lists.push_back(std::stoull(item));
        }

        std::ostringstream sweep;
        sweep << '[';
        for (std::size_t s = 0; s < lists.size(); ++s) {
            const std::size_t L = lists[s];
            for (std::size_t q = 0; q < std::min<std::size_t>(queries, 50); ++q) {
                (void)index.search(std::span<const float>(query.data() + q * dim, dim), k, L);
            }
            std::vector<double> latencies(queries);
            double recall = 0.0;
            for (std::size_t q = 0; q < queries; ++q) {
                const auto start = std::chrono::steady_clock::now();
                const auto results = index.search(std::span<const float>(query.data() + q * dim, dim), k, L);
                latencies[q] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                std::size_t hits = 0;
                for (const auto& result : results) {
                    if (std::find(truth.begin() + static_cast<std::ptrdiff_t>(q * k),
                                  truth.begin() + static_cast<std::ptrdiff_t>((q + 1) * k),
                                  static_cast<std::uint32_t>(result.id)) != truth.begin() + static_cast<std::ptrdiff_t>((q + 1) * k)) ++hits;
                }
                recall += static_cast<double>(hits) / k;
            }
            recall /= static_cast<double>(queries);
            std::atomic<std::size_t> next{0};
            const auto start = std::chrono::steady_clock::now();
            std::vector<std::thread> pool;
            for (std::size_t t = 0; t < qps_threads; ++t) {
                pool.emplace_back([&] {
                    for (std::size_t q; (q = next.fetch_add(1)) < queries;) {
                        (void)index.search(std::span<const float>(query.data() + q * dim, dim), k, L);
                    }
                });
            }
            for (auto& thread : pool) thread.join();
            const double qps = static_cast<double>(queries) /
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::cout << std::fixed << std::setprecision(4) << "L_search=" << L << " recall@10=" << recall
                      << std::setprecision(3) << " p50_ms=" << percentile(latencies, 0.5)
                      << " p95_ms=" << percentile(latencies, 0.95) << " p99_ms=" << percentile(latencies, 0.99)
                      << " qps_" << qps_threads << "t=" << qps << '\n' << std::defaultfloat;
            sweep << (s ? "," : "") << "{\"search_list\":" << L << ",\"recall_at_10\":" << recall
                  << ",\"p50_ms\":" << percentile(latencies, 0.5) << ",\"p95_ms\":" << percentile(latencies, 0.95)
                  << ",\"p99_ms\":" << percentile(latencies, 0.99) << ",\"qps_mt\":" << qps << '}';
        }
        sweep << ']';
        if (const std::string json_path = get("json", ""); !json_path.empty()) {
            std::ofstream json(json_path, std::ios::app);
            json << "{\"label\":\"" << get("label", "") << "\",\"index\":\"" << std::filesystem::path(get("index", "")).filename().string()
                 << "\",\"rows\":" << index.size() << ",\"queries\":" << queries << ",\"index_bytes\":" << index.mapped_bytes()
                 << ",\"sweep\":" << sweep.str() << "}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "disk_index_eval failed: " << error.what() << '\n';
        return 1;
    }
}
