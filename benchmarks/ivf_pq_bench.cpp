#include "vectorforge/flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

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
}

int main(int argc, char** argv) {
    try {
        const std::size_t count = parse_arg(argv, argc, 1, 100'000);
        const std::size_t dimension = parse_arg(argv, argc, 2, 128);
        const std::size_t queries = parse_arg(argv, argc, 3, 20);
        const std::size_t nlist = parse_arg(argv, argc, 4, 64);
        const std::size_t nprobe = parse_arg(argv, argc, 5, 8);
        const std::size_t subquantizers = parse_arg(argv, argc, 6, 16);
        const std::size_t pq_centroids = parse_arg(argv, argc, 7, 64);
        const std::size_t rerank_factor = parse_arg(argv, argc, 8, 4);

        if (dimension % subquantizers != 0) {
            throw std::invalid_argument("dimension must be divisible by subquantizers");
        }
        if (count < nlist || count < pq_centroids) {
            throw std::invalid_argument("vector count must be >= nlist and pq_centroids");
        }

        std::mt19937 generator(42);
        std::normal_distribution<float> distribution(0.0F, 1.0F);
        std::vector<std::uint64_t> ids(count);
        std::vector<float> data(count * dimension);
        for (std::size_t i = 0; i < count; ++i) ids[i] = static_cast<std::uint64_t>(i);
        for (float& value : data) value = distribution(generator);

        const auto build_start = std::chrono::steady_clock::now();
        vectorforge::IvfPqIndex index(dimension, nlist, subquantizers,
                                     pq_centroids, vectorforge::Metric::cosine);
        index.build(ids, data, 8, 6, 42);
        const auto build_end = std::chrono::steady_clock::now();

        // Exact flat search is the ground-truth reference for recall@10.
        vectorforge::FlatIndex exact(dimension, vectorforge::Metric::cosine);
        exact.insert_batch(ids, data);

        std::vector<std::vector<float>> query_vectors(queries, std::vector<float>(dimension));
        for (auto& query : query_vectors) {
            for (float& value : query) value = distribution(generator);
        }

        // Warm the query path before collecting measurements. The warm-up is
        // excluded from both latency and recall aggregation.
        const std::size_t warmup_count = std::min<std::size_t>(5, queries);
        for (std::size_t q = 0; q < warmup_count; ++q) {
            (void)index.search(query_vectors[q], 10, nprobe, rerank_factor);
        }

        std::vector<double> latencies_ms;
        latencies_ms.reserve(queries);
        double recall_sum = 0.0;
        for (std::size_t q = 0; q < queries; ++q) {
            const auto& query = query_vectors[q];
            const auto ground_truth = exact.search(query, 10);
            const auto start = std::chrono::steady_clock::now();
            const auto approximate = index.search(query, 10, nprobe, rerank_factor);
            const auto end = std::chrono::steady_clock::now();
            latencies_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());

            std::unordered_set<std::uint64_t> truth_ids;
            for (const auto& result : ground_truth) truth_ids.insert(result.id);
            std::size_t hits = 0;
            for (const auto& result : approximate) {
                if (truth_ids.contains(result.id)) ++hits;
            }
            recall_sum += static_cast<double>(hits) / static_cast<double>(truth_ids.size());
        }

        const double mean = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0) /
                            static_cast<double>(latencies_ms.size());
        std::cout << "VectorForge IVF-PQ in-memory prototype (v0.3.1)\n"
                  << "warmup_queries=" << warmup_count << '\n'
                  << "vectors=" << count << " dimension=" << dimension
                  << " queries=" << queries << " metric=cosine top_k=10\n"
                  << "nlist=" << nlist << " nprobe=" << nprobe
                  << " subquantizers=" << subquantizers
                  << " pq_centroids=" << pq_centroids
                  << " rerank_factor=" << rerank_factor << '\n'
                  << std::fixed << std::setprecision(2)
                  << "build_ms=" << std::chrono::duration<double, std::milli>(build_end - build_start).count() << '\n'
                  << "mean_query_ms=" << mean << '\n'
                  << "p95_query_ms=" << percentile(latencies_ms, 0.95) << '\n'
                  << "recall_at_10=" << (recall_sum / static_cast<double>(queries)) << '\n'
                  << "pq_code_bytes_per_vector=" << subquantizers << '\n'
                  << "note=full-precision vectors are retained in RAM for reranking; this is not disk-backed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 2;
    }
}
