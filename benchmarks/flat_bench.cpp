#include "vectorforge/flat_index.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const std::size_t count = argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10)) : 100'000;
    const std::size_t dimension = argc > 2 ? static_cast<std::size_t>(std::strtoull(argv[2], nullptr, 10)) : 128;
    const std::size_t queries = argc > 3 ? static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10)) : 20;
    if (count == 0 || dimension == 0 || queries == 0) {
        std::cerr << "Usage: vectorforge_bench [count>0] [dimension>0] [queries>0]\n"; return 2;
    }
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution(0.0F, 1.0F);
    std::vector<std::uint64_t> ids(count);
    std::vector<float> data(count * dimension);
    std::vector<float> query(dimension);
    for (std::size_t i = 0; i < count; ++i) ids[i] = static_cast<std::uint64_t>(i);
    for (float& value : data) value = distribution(generator);
    for (float& value : query) value = distribution(generator);
    const auto build_start = std::chrono::steady_clock::now();
    vectorforge::FlatIndex index(dimension, vectorforge::Metric::cosine);
    index.insert_batch(ids, data);
    const auto build_end = std::chrono::steady_clock::now();
    std::vector<double> latencies_ms;
    latencies_ms.reserve(queries);
    for (std::size_t i = 0; i < queries; ++i) {
        const auto start = std::chrono::steady_clock::now();
        (void)index.search(query, 10);
        const auto end = std::chrono::steady_clock::now();
        latencies_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        for (float& value : query) value = distribution(generator);
    }
    double total = 0.0;
    for (const double latency : latencies_ms) total += latency;
    std::cout << "VectorForge exact flat-search baseline\n"
              << "vectors=" << count << " dimension=" << dimension << " queries=" << queries << '\n'
              << "build_ms=" << std::fixed << std::setprecision(2)
              << std::chrono::duration<double, std::milli>(build_end - build_start).count() << '\n'
              << "mean_query_ms=" << (total / static_cast<double>(queries)) << '\n'
              << "note=exact linear scan; latency grows linearly with vector count\n";
    return 0;
}
