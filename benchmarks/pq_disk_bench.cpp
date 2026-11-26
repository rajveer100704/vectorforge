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

struct Measurement { double mean_ms{}; double p95_ms{}; double recall{}; };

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
        for (const auto& item : results) if (truth_ids.contains(item.id)) ++hits;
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
        const std::size_t subquantizers = parse_arg(argv, argc, 8, 16);
        const std::size_t centroids = parse_arg(argv, argc, 9, 256);
        const std::size_t rerank = parse_arg(argv, argc, 10, 128);
        bool run_full_validation = false;
        if (argc > 11) {
            const std::string flag(argv[11]);
            if (flag == "1") run_full_validation = true;
            else if (flag != "0") throw std::invalid_argument("optional full-validation flag must be 0 or 1");
        }
        vectorforge::RerankBackend rerank_backend = vectorforge::RerankBackend::mmap;
        std::string backend_name = "mmap";
        if (argc > 12) {
            backend_name = argv[12];
            if (backend_name == "mmap") rerank_backend = vectorforge::RerankBackend::mmap;
            else if (backend_name == "io_uring") rerank_backend = vectorforge::RerankBackend::io_uring;
            else throw std::invalid_argument("rerank backend must be 'mmap' or 'io_uring'");
        }
        if (count < centroids || count < 2 || degree < 4 || build_list < degree || passes > 10 ||
            dimension == 0 || dimension % subquantizers != 0 || centroids > 256 ||
            subquantizers > std::numeric_limits<std::uint32_t>::max() ||
            count > static_cast<std::size_t>(UINT32_MAX) ||
            dimension > std::numeric_limits<std::size_t>::max() / count) {
            throw std::invalid_argument("invalid graph/PQ benchmark dimensions or parameters");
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
        for (auto& query : query_vectors) for (float& value : query) value = distribution(generator);

        vectorforge::VamanaIndex graph(dimension, vectorforge::Metric::cosine, degree);
        const auto build_start = std::chrono::steady_clock::now();
        graph.build(ids, data, build_list, 1.2F, passes, 42);
        const auto graph_built = std::chrono::steady_clock::now();

#if defined(__unix__) || defined(__APPLE__)
        const auto pid = static_cast<unsigned long long>(::getpid());
#else
        const auto pid = 0ULL;
#endif
        index_path = std::filesystem::temp_directory_path() /
            ("vectorforge-pq-disk-bench-" + std::to_string(pid) + ".vfann");
        std::error_code ignored;
        std::filesystem::remove(index_path, ignored);

        const auto save_start = std::chrono::steady_clock::now();
        vectorforge::DiskVamanaIndex::save_pq(
            graph, index_path, subquantizers, centroids, 12, 42);
        const auto save_end = std::chrono::steady_clock::now();
        graph = vectorforge::VamanaIndex(dimension, vectorforge::Metric::cosine, degree);

        const auto open_start = std::chrono::steady_clock::now();
        auto disk = vectorforge::DiskVamanaIndex::open(index_path, 1);
        const auto open_end = std::chrono::steady_clock::now();
        double full_validation_ms = -1.0;
        if (run_full_validation) {
            const auto validation_start = std::chrono::steady_clock::now();
            disk.validate_full();
            const auto validation_end = std::chrono::steady_clock::now();
            full_validation_ms = std::chrono::duration<double, std::milli>(validation_end - validation_start).count();
        }
        if (!disk.has_pq() || disk.pq_code_size() != subquantizers) {
            throw std::runtime_error("persisted PQ metadata was not restored");
        }

        const std::size_t warmups = std::min<std::size_t>(5, queries);
        for (std::size_t q = 0; q < warmups; ++q) {
            (void)disk.search_pq(query_vectors[q], 10, search_list, rerank, rerank_backend);
        }
        const Measurement full = measure(query_vectors, exact,
            [&](const auto& query) { return disk.search(query, 10, search_list); });
        const Measurement compressed = measure(query_vectors, exact,
            [&](const auto& query) { return disk.search_pq(query, 10, search_list, rerank, rerank_backend); });

        std::cout << "VectorForge PQ-assisted disk graph benchmark (v0.9.0)\n"
                  << "warmup_queries=" << warmups << '\n'
                  << "vectors=" << count << " dimension=" << dimension
                  << " queries=" << queries << " metric=cosine top_k=10\n"
                  << "max_degree=" << degree << " build_list=" << build_list
                  << " search_list=" << search_list << " refinement_passes=" << passes << '\n'
                  << "pq_subquantizers=" << subquantizers << " pq_centroids=" << centroids
                  << " rerank_candidates=" << rerank << '\n'
                  << std::fixed << std::setprecision(2)
                  << "graph_build_ms=" << std::chrono::duration<double, std::milli>(graph_built - build_start).count() << '\n'
                  << "pq_train_encode_and_save_ms=" << std::chrono::duration<double, std::milli>(save_end - save_start).count() << '\n'
                  << "index_open_ms=" << std::chrono::duration<double, std::milli>(open_end - open_start).count() << '\n'
                  << "open_validation=structural_only\n"
                  << "full_validation_ms=";
        if (full_validation_ms >= 0.0) std::cout << full_validation_ms << '\n';
        else std::cout << "not_run\n";
        std::cout << "mapped_file_bytes=" << disk.mapped_bytes() << '\n'
                  << "pq_code_bytes_per_vector=" << disk.pq_code_size() << '\n'
                  << "full_vector_bytes_per_vector=" << dimension * sizeof(float) << '\n'
                  << "full_vector_mmap_mean_ms=" << full.mean_ms << '\n'
                  << "full_vector_mmap_p95_ms=" << full.p95_ms << '\n'
                  << "full_vector_recall_at_10=" << full.recall << '\n'
                  << "pq_graph_mean_ms=" << compressed.mean_ms << '\n'
                  << "pq_graph_p95_ms=" << compressed.p95_ms << '\n'
                  << "pq_graph_recall_at_10=" << compressed.recall << '\n'
                  << "visited_tracking="
                  << (count <= (1U << 20U) ? "dense_bitmap" : "sparse_open_addressed") << '\n'
                  << "search_mode=pq_graph_plus_exact_full_precision_shortlist_rerank\n"
                  << "note=warm-cache benchmark; io_uring mode reads shortlisted FP32 vectors through buffered IORING_OP_READ; not cold-NVMe or billion-scale validated\n";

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
