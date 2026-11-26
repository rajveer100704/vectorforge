#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/vamana_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {
std::size_t parse_arg(char** argv, int argc, int position, std::size_t fallback) {
    if (argc <= position) return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(argv[position], &end, 10);
    if (end == argv[position] || *end != '\0' || parsed == 0ULL) {
        throw std::invalid_argument("all arguments must be positive integers");
    }
    return static_cast<std::size_t>(parsed);
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const auto index = static_cast<std::size_t>(std::ceil(p * static_cast<double>(values.size()))) - 1;
    return values[std::min(index, values.size() - 1)];
}

struct Measurement {
    double mean_ms{};
    double p95_ms{};
    double recall{};
};

template <typename Search>
Measurement measure(const std::vector<std::vector<float>>& queries,
                    const vectorforge::FlatIndex& exact,
                    Search&& search) {
    std::vector<double> latencies;
    latencies.reserve(queries.size());
    double recall_sum = 0.0;
    for (const auto& query : queries) {
        const auto truth = exact.search(query, 10);
        const auto start = std::chrono::steady_clock::now();
        const auto results = search(query);
        const auto end = std::chrono::steady_clock::now();
        latencies.push_back(std::chrono::duration<double, std::milli>(end - start).count());

        std::unordered_set<std::uint64_t> truth_ids;
        for (const auto& item : truth) truth_ids.insert(item.id);
        std::size_t hits = 0;
        for (const auto& item : results) {
            if (truth_ids.contains(item.id)) ++hits;
        }
        if (!truth_ids.empty()) recall_sum += static_cast<double>(hits) / static_cast<double>(truth_ids.size());
    }
    Measurement result;
    result.mean_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) /
                     static_cast<double>(latencies.size());
    result.p95_ms = percentile(latencies, 0.95);
    result.recall = recall_sum / static_cast<double>(queries.size());
    return result;
}
}

int main(int argc, char** argv) {
    std::filesystem::path index_path;
    try {
        const std::size_t count = parse_arg(argv, argc, 1, 10'000);
        const std::size_t dimension = parse_arg(argv, argc, 2, 128);
        const std::size_t queries = parse_arg(argv, argc, 3, 100);
        const std::size_t degree = parse_arg(argv, argc, 4, 64);
        const std::size_t build_list = parse_arg(argv, argc, 5, 256);
        const std::size_t search_list = parse_arg(argv, argc, 6, 256);
        const std::size_t passes = parse_arg(argv, argc, 7, 4);
        const std::size_t io_threads = parse_arg(argv, argc, 8, 4);
        const std::size_t io_batch = parse_arg(argv, argc, 9, 8);
        if (count < 2 || degree < 4 || build_list < degree || passes > 10 ||
            count > static_cast<std::size_t>(UINT32_MAX) ||
            dimension > std::numeric_limits<std::size_t>::max() / count ||
            io_threads > 64 || io_batch > 64) {
            throw std::invalid_argument("invalid graph benchmark dimensions or I/O parameters");
        }

        std::mt19937 generator(42);
        std::normal_distribution<float> distribution(0.0F, 1.0F);
        std::vector<std::uint64_t> ids(count);
        std::vector<float> data(count * dimension);
        for (std::size_t i = 0; i < count; ++i) ids[i] = static_cast<std::uint64_t>(i);
        for (float& value : data) value = distribution(generator);

        vectorforge::FlatIndex exact(dimension, vectorforge::Metric::cosine);
        exact.insert_batch(ids, data);
        std::vector<std::vector<float>> query_vectors(queries, std::vector<float>(dimension));
        for (auto& query : query_vectors) {
            for (float& value : query) value = distribution(generator);
        }

        vectorforge::VamanaIndex graph(dimension, vectorforge::Metric::cosine, degree);
        const auto build_start = std::chrono::steady_clock::now();
        graph.build(ids, data, build_list, 1.2F, passes, 42);
        const auto build_end = std::chrono::steady_clock::now();

#if defined(__unix__) || defined(__APPLE__)
        const auto process_id = static_cast<unsigned long long>(::getpid());
#else
        const auto process_id = 0ULL;
#endif
        index_path = std::filesystem::temp_directory_path() /
            ("vectorforge-async-disk-bench-" + std::to_string(process_id) + ".vfann");
        std::error_code ignored;
        std::filesystem::remove(index_path, ignored);

        const auto save_start = std::chrono::steady_clock::now();
        vectorforge::DiskVamanaIndex::save(graph, index_path);
        const auto save_end = std::chrono::steady_clock::now();
        graph = vectorforge::VamanaIndex(dimension, vectorforge::Metric::cosine, degree);

        const auto open_start = std::chrono::steady_clock::now();
        auto disk = vectorforge::DiskVamanaIndex::open(index_path, io_threads);
        const auto open_end = std::chrono::steady_clock::now();
        if (!disk.async_io_enabled()) {
            throw std::runtime_error("this build does not provide POSIX asynchronous pread support");
        }

        const std::size_t warmups = std::min<std::size_t>(5, queries);
        for (std::size_t q = 0; q < warmups; ++q) {
            (void)disk.search_async(query_vectors[q], 10, search_list, io_batch);
        }

        const Measurement mmap_result = measure(query_vectors, exact,
            [&](const auto& query) { return disk.search(query, 10, search_list); });
        const Measurement async_result = measure(query_vectors, exact,
            [&](const auto& query) { return disk.search_async(query, 10, search_list, io_batch); });

        std::cout << "VectorForge batched asynchronous pread prototype (v0.6.0)\n"
                  << "warmup_queries=" << warmups << '\n'
                  << "vectors=" << count << " dimension=" << dimension
                  << " queries=" << queries << " metric=cosine top_k=10\n"
                  << "max_degree=" << degree << " build_list=" << build_list
                  << " search_list=" << search_list << " refinement_passes=" << passes << '\n'
                  << "io_threads=" << io_threads << " io_batch=" << io_batch << '\n'
                  << std::fixed << std::setprecision(2)
                  << "graph_build_ms=" << std::chrono::duration<double, std::milli>(build_end - build_start).count() << '\n'
                  << "index_save_ms=" << std::chrono::duration<double, std::milli>(save_end - save_start).count() << '\n'
                  << "index_open_ms=" << std::chrono::duration<double, std::milli>(open_end - open_start).count() << '\n'
                  << "mapped_file_bytes=" << disk.mapped_bytes() << '\n'
                  << "graph_edges=" << disk.edge_count() << '\n'
                  << "mmap_mean_query_ms=" << mmap_result.mean_ms << '\n'
                  << "mmap_p95_query_ms=" << mmap_result.p95_ms << '\n'
                  << "mmap_recall_at_10=" << mmap_result.recall << '\n'
                  << "async_pread_mean_query_ms=" << async_result.mean_ms << '\n'
                  << "async_pread_p95_query_ms=" << async_result.p95_ms << '\n'
                  << "async_pread_recall_at_10=" << async_result.recall << '\n'
                  << "search_mode=batched_frontier_expansion_with_parallel_buffered_pread\n"
                  << "note=thread-pool pread baseline; not io_uring, not direct I/O, and not billion-scale validated\n";

        disk = vectorforge::DiskVamanaIndex{};
        std::filesystem::remove(index_path, ignored);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        if (!index_path.empty()) {
            std::error_code ignored;
            std::filesystem::remove(index_path, ignored);
        }
        return 2;
    }
}
