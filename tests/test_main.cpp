#include "vectorforge/distance.hpp"
#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/product_quantizer.hpp"
#include "vectorforge/segment.hpp"
#include "vectorforge/vamana_index.hpp"
#include "vectorforge/distance_kernels.hpp"
#include "vectorforge/vamana_builder.hpp"
#include "vectorforge/vecs_file.hpp"
#include "vectorforge/io/crc32c.hpp"
#include "vectorforge/io/file.hpp"
#include "vectorforge/memory_budget.hpp"
#include "vectorforge/out_of_core_builder.hpp"
#include <csignal>
#include <sys/wait.h>

#include <array>
#include <cmath>
#include <cerrno>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <random>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <system_error>
#include <algorithm>
#include <unistd.h>

namespace {
int failures = 0;
void check(bool condition, const std::string& message) {
    if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
template <typename Function>
void check_throws(Function&& function, const std::string& message) {
    try { function(); check(false, message); }
    catch (const std::exception&) { check(true, message); }
}
void test_distances() {
    const std::array<float, 3> x{1.0F, 0.0F, 0.0F};
    const std::array<float, 3> y{0.0F, 1.0F, 0.0F};
    const std::array<float, 3> z{2.0F, 0.0F, 0.0F};
    check(std::abs(vectorforge::squared_l2(x, y) - 2.0F) < 1e-6F, "squared L2 distance");
    check(std::abs(vectorforge::cosine_distance(x, y) - 1.0F) < 1e-6F, "orthogonal cosine distance");
    check(std::abs(vectorforge::cosine_distance(x, z)) < 1e-6F, "parallel cosine distance");
    check_throws([&] { (void)vectorforge::squared_l2(x, std::span<const float>(y.data(), 2)); }, "distance rejects mismatched dimensions");
}
void test_cosine_search_and_ties() {
    vectorforge::FlatIndex index(3, vectorforge::Metric::cosine);
    index.insert(30, std::array<float, 3>{0.0F, 1.0F, 0.0F});
    index.insert(20, std::array<float, 3>{1.0F, 0.0F, 0.0F});
    index.insert(10, std::array<float, 3>{2.0F, 0.0F, 0.0F});
    const auto results = index.search(std::array<float, 3>{1.0F, 0.0F, 0.0F}, 3);
    check(results.size() == 3, "search returns requested result count");
    check(results[0].id == 10 && results[1].id == 20, "ties are deterministically ordered by ID");
    check(results[2].id == 30, "orthogonal vector ranks after parallel vectors");
    check(index.search(std::array<float, 3>{1.0F, 0.0F, 0.0F}, 0).empty(), "top_k zero returns empty results");
}
void test_l2_search() {
    vectorforge::FlatIndex index(2, vectorforge::Metric::l2);
    index.insert(1, std::array<float, 2>{0.0F, 0.0F});
    index.insert(2, std::array<float, 2>{2.0F, 2.0F});
    index.insert(3, std::array<float, 2>{1.0F, 1.0F});
    const auto results = index.search(std::array<float, 2>{0.8F, 0.8F}, 2);
    check(results.size() == 2 && results[0].id == 3, "L2 search returns closest vector first");
}
void test_validation_and_batch() {
    vectorforge::FlatIndex index(2);
    check_throws([&] { index.insert(1, std::array<float, 3>{1.0F, 2.0F, 3.0F}); }, "insert rejects wrong dimensions");
    check_throws([&] { index.insert(1, std::array<float, 2>{NAN, 0.0F}); }, "insert rejects NaN");
    index.insert(1, std::array<float, 2>{1.0F, 0.0F});
    check_throws([&] { index.insert(1, std::array<float, 2>{0.0F, 1.0F}); }, "insert rejects duplicate IDs");
    const std::array<std::uint64_t, 2> ids{2, 3};
    const std::array<float, 4> data{0.0F, 1.0F, -1.0F, 0.0F};
    index.insert_batch(ids, data);
    check(index.size() == 3 && index.contains(3), "batch insert stores rows and IDs");
    const std::array<std::uint64_t, 2> duplicate_ids{4, 4};
    check_throws([&] { index.insert_batch(duplicate_ids, data); }, "batch insert rejects duplicate IDs transactionally");
    check(index.size() == 3, "failed batch leaves existing index unchanged");
}
void test_product_quantizer() {
    constexpr std::size_t dimension = 4;
    std::vector<float> training;
    training.reserve(64 * dimension);
    for (std::size_t row = 0; row < 64; ++row) {
        const float base = static_cast<float>(row % 8) * 0.25F;
        training.push_back(base);
        training.push_back(base + 0.05F);
        training.push_back(static_cast<float>(row / 8) * 0.2F);
        training.push_back(static_cast<float>(row % 3) * 0.1F);
    }

    vectorforge::ProductQuantizer pq(dimension, 2, 4);
    check_throws([&] { (void)pq.encode(std::array<float, 4>{0.0F, 0.0F, 0.0F, 0.0F}); },
                 "PQ rejects encode before training");
    pq.train(training, 12, 123);
    check(pq.trained() && pq.code_size() == 2, "PQ trains and reports compact code size");

    const std::array<float, 4> query{0.42F, 0.47F, 0.61F, 0.12F};
    const auto code = pq.encode(query);
    const auto reconstructed = pq.decode(code);
    const auto table = pq.build_l2_distance_table(query);
    const float table_distance = pq.approximate_l2(code, table);
    const float direct_distance = pq.approximate_l2(query, code);
    check(code.size() == 2 && reconstructed.size() == 4, "PQ encoding and decoding have expected shapes");
    check(std::isfinite(table_distance) && std::abs(table_distance - direct_distance) < 1e-5F,
          "PQ lookup-table distance matches direct approximate distance");
    check(table_distance >= 0.0F, "PQ approximate L2 distance is non-negative");
    check_throws([&] { (void)pq.encode(std::array<float, 3>{1.0F, 2.0F, 3.0F}); },
                 "PQ rejects vectors with the wrong dimension");
}


void test_ivf_pq_index() {
    constexpr std::size_t rows = 256;
    constexpr std::size_t dimension = 8;
    std::vector<std::uint64_t> ids(rows);
    std::vector<float> vectors(rows * dimension);
    std::mt19937 generator(7);
    std::normal_distribution<float> distribution(0.0F, 1.0F);
    for (std::size_t row = 0; row < rows; ++row) {
        ids[row] = static_cast<std::uint64_t>(1000 + row);
        for (std::size_t d = 0; d < dimension; ++d) {
            vectors[row * dimension + d] = distribution(generator);
        }
    }

    vectorforge::IvfPqIndex index(dimension, 8, 2, 8, vectorforge::Metric::cosine);
    check_throws([&] { (void)index.search(std::array<float, 8>{1,0,0,0,0,0,0,0}, 5); },
                 "IVF-PQ rejects search before build");
    index.build(ids, vectors, 5, 5, 17);
    check(index.trained() && index.size() == rows, "IVF-PQ builds and reports vector count");
    check(index.code_size() == 2, "IVF-PQ reports bytes per vector code");

    const std::array<float, 8> query{0.3F, -0.1F, 0.8F, 0.2F, -0.4F, 0.7F, 0.1F, -0.2F};
    vectorforge::FlatIndex exact(dimension, vectorforge::Metric::cosine);
    exact.insert_batch(ids, vectors);
    const auto truth = exact.search(query, 10);
    const auto approximate = index.search(query, 10, 8, 100);
    check(approximate.size() == 10, "IVF-PQ returns top-k results");
    bool matches = truth.size() == approximate.size();
    for (std::size_t i = 0; matches && i < truth.size(); ++i) {
        matches = truth[i].id == approximate[i].id;
    }
    check(matches, "probing all lists and reranking all rows matches exact ground truth");
    check_throws([&] { (void)index.search(query, 10, 0, 4); }, "IVF-PQ rejects nprobe zero");
    check_throws([&] {
        const std::array<std::uint64_t, 2> duplicate_ids{1, 1};
        const std::array<float, 16> duplicate_vectors{};
        vectorforge::IvfPqIndex duplicate_index(dimension, 1, 2, 2);
        duplicate_index.build(duplicate_ids, duplicate_vectors);
    }, "IVF-PQ rejects duplicate IDs");
}


void test_vamana_graph_index() {
    constexpr std::size_t rows = 128;
    constexpr std::size_t dimension = 8;
    std::vector<std::uint64_t> ids(rows);
    std::vector<float> vectors(rows * dimension);
    std::mt19937 generator(91);
    std::normal_distribution<float> distribution(0.0F, 1.0F);
    for (std::size_t row = 0; row < rows; ++row) {
        ids[row] = static_cast<std::uint64_t>(5000 + row);
        for (std::size_t d = 0; d < dimension; ++d) {
            vectors[row * dimension + d] = distribution(generator);
        }
    }

    vectorforge::VamanaIndex graph(dimension, vectorforge::Metric::cosine, 12);
    const std::array<float, 8> query{0.3F, -0.1F, 0.8F, 0.2F, -0.4F, 0.7F, 0.1F, -0.2F};
    check_throws([&] { (void)graph.search(query, 5, 16); },
                 "graph rejects search before build");
    graph.build(ids, vectors, 32, 1.2F, 2, 17);
    check(graph.built() && graph.size() == rows, "graph builds and reports vector count");
    check(graph.average_degree() > 0.0 && graph.average_degree() <= 12.0,
          "graph degree respects configured maximum");
    check_throws([&] { (void)graph.search(std::array<float, 7>{1,2,3,4,5,6,7}, 5, 16); },
                 "graph rejects mismatched query dimension");
    check_throws([&] { (void)graph.search(query, 5, 0); },
                 "graph rejects zero search list");

    vectorforge::FlatIndex exact(dimension, vectorforge::Metric::cosine);
    exact.insert_batch(ids, vectors);
    const auto truth = exact.search(query, 10);
    const auto exhaustive_graph = graph.search(query, 10, rows);
    bool exact_match = truth.size() == exhaustive_graph.size();
    for (std::size_t i = 0; exact_match && i < truth.size(); ++i) {
        exact_match = truth[i].id == exhaustive_graph[i].id &&
            std::abs(truth[i].distance - exhaustive_graph[i].distance) < 1e-5F;
    }
    check(exact_match, "large graph beam traverses connected graph and matches exact ground truth");

    const auto approximate = graph.search(query, 10, 24);
    check(!approximate.empty() && approximate.size() <= 10,
          "graph ANN search returns up to top-k results");

    const std::array<std::uint64_t, 2> duplicate_ids{7, 7};
    const std::array<float, 16> duplicate_vectors{};
    vectorforge::VamanaIndex invalid(8, vectorforge::Metric::cosine, 8);
    check_throws([&] { invalid.build(duplicate_ids, duplicate_vectors, 16, 1.2F, 1, 3); },
                 "graph builder rejects duplicate IDs");
}

void test_disk_vamana_index() {
    constexpr std::size_t rows = 160;
    constexpr std::size_t dimension = 8;
    std::vector<std::uint64_t> ids(rows);
    std::vector<float> vectors(rows * dimension);
    std::mt19937 generator(1234);
    std::normal_distribution<float> distribution(0.0F, 1.0F);
    for (std::size_t row = 0; row < rows; ++row) {
        ids[row] = static_cast<std::uint64_t>(9000 + row);
        for (std::size_t d = 0; d < dimension; ++d) {
            vectors[row * dimension + d] = distribution(generator);
        }
    }

    vectorforge::VamanaIndex graph(dimension, vectorforge::Metric::cosine, 12);
    graph.build(ids, vectors, 32, 1.2F, 2, 19);
    const auto path = std::filesystem::temp_directory_path() / "vectorforge-test-disk-graph.vfann";
    const auto truncated_path = std::filesystem::temp_directory_path() / "vectorforge-test-disk-graph-truncated.vfann";
    const auto pq_path = std::filesystem::temp_directory_path() / "vectorforge-test-disk-graph-pq.vfann";
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(truncated_path, ignored);
    std::filesystem::remove(pq_path, ignored);

    vectorforge::DiskVamanaIndex::save(graph, path);
    auto disk = vectorforge::DiskVamanaIndex::open(path, 3);
    check(disk.is_open() && disk.size() == rows && disk.dimension() == dimension,
          "disk graph opens and restores index metadata");
    disk.validate_full();
    check(true, "full disk graph payload validation accepts a valid index");
    check_throws([&] { (void)vectorforge::DiskVamanaIndex::open(path, 0); },
                 "disk graph rejects zero asynchronous I/O threads");
    check(disk.edge_count() > 0 && disk.mapped_bytes() == std::filesystem::file_size(path),
          "disk graph maps a non-empty CSR index file");

    const std::array<float, 8> query{0.3F, -0.1F, 0.8F, 0.2F, -0.4F, 0.7F, 0.1F, -0.2F};
    const auto memory_results = graph.search(query, 10, rows);
    const auto disk_results = disk.search(query, 10, rows);
    bool same = memory_results.size() == disk_results.size();
    for (std::size_t i = 0; same && i < memory_results.size(); ++i) {
        same = memory_results[i].id == disk_results[i].id &&
            std::abs(memory_results[i].distance - disk_results[i].distance) < 1e-5F;
    }
    check(same, "disk-backed exhaustive beam search matches in-memory graph results");
    check_throws([&] { (void)disk.search_pq(query, 10, rows, rows); },
                 "PQ search rejects an index without persisted PQ codes");
    const auto async_results = disk.search_async(query, 10, rows, 8);
    bool async_same = memory_results.size() == async_results.size();
    for (std::size_t i = 0; async_same && i < memory_results.size(); ++i) {
        async_same = memory_results[i].id == async_results[i].id &&
            std::abs(memory_results[i].distance - async_results[i].distance) < 1e-5F;
    }
    check(async_same, "batched asynchronous pread exhaustive search matches in-memory graph results");
    check_throws([&] { (void)disk.search_async(query, 5, 32, 0); },
                 "asynchronous disk search rejects zero I/O batch");
    check_throws([&] { (void)disk.search(std::array<float, 7>{1,2,3,4,5,6,7}, 5, 32); },
                 "disk graph rejects mismatched query dimension");
    check_throws([&] { (void)disk.search(query, 5, 0); },
                 "disk graph rejects zero search list");

    vectorforge::DiskVamanaIndex::save_pq(graph, pq_path, 4, 16, 5, 23);
    auto pq_disk = vectorforge::DiskVamanaIndex::open(pq_path, 1);
    check(pq_disk.has_pq() && pq_disk.pq_code_size() == 4,
          "PQ graph file persists and restores code size metadata");
    pq_disk.validate_full();
    check(true, "full disk graph validation accepts valid persisted PQ codes");
    const auto pq_exhaustive = pq_disk.search_pq(query, 10, rows, rows);
    bool pq_exact_match = memory_results.size() == pq_exhaustive.size();
    for (std::size_t i = 0; pq_exact_match && i < memory_results.size(); ++i) {
        pq_exact_match = memory_results[i].id == pq_exhaustive[i].id &&
            std::abs(memory_results[i].distance - pq_exhaustive[i].distance) < 1e-5F;
    }
    check(pq_exact_match, "PQ search reranks exhaustive candidates to exact results");
    const auto pq_approximate = pq_disk.search_pq(query, 10, 64, 32);
    check(!pq_approximate.empty() && pq_approximate.size() <= 10,
          "PQ-guided graph search returns top-k candidates");
#if defined(__linux__)
    try {
        const auto io_uring_results = pq_disk.search_pq(
            query, 10, rows, rows, vectorforge::RerankBackend::io_uring);
        bool io_uring_matches = io_uring_results.size() == pq_exhaustive.size();
        for (std::size_t i = 0; io_uring_matches && i < io_uring_results.size(); ++i) {
            io_uring_matches = io_uring_results[i].id == pq_exhaustive[i].id &&
                std::abs(io_uring_results[i].distance - pq_exhaustive[i].distance) < 1e-5F;
        }
        check(io_uring_matches, "io_uring reranking returns the same exact shortlist results as mmap");
    } catch (const std::system_error& error) {
        const int code = error.code().value();
        const bool policy_blocked = code == EPERM || code == EACCES || code == ENOSYS ||
                                    code == EOPNOTSUPP || code == ENOMEM;
        check(policy_blocked, "io_uring is either functional or reports an expected kernel/policy limitation");
    }
#else
    check_throws([&] {
        (void)pq_disk.search_pq(query, 10, rows, rows, vectorforge::RerankBackend::io_uring);
    }, "io_uring backend is explicitly unavailable on non-Linux platforms");
#endif
    check_throws([&] { (void)pq_disk.search_pq(query, 10, 64, 0); },
                 "PQ graph search rejects a zero rerank candidate count");
    pq_disk = vectorforge::DiskVamanaIndex{};

    // Corrupt the entry-point PQ code. Structural open should stay fast and
    // succeed; explicit full validation and query-time validation must catch it.
    const auto corrupt_pq_path = std::filesystem::temp_directory_path() / "vectorforge-test-disk-graph-bad-pq.vfann";
    std::filesystem::copy_file(pq_path, corrupt_pq_path, std::filesystem::copy_options::overwrite_existing);
    std::uint64_t entrypoint = 0;
    std::uint64_t pq_codes_offset = 0;
    std::uint32_t pq_subquantizers = 0;
    {
        std::ifstream metadata(pq_path, std::ios::binary);
        metadata.seekg(32);
        metadata.read(reinterpret_cast<char*>(&entrypoint), sizeof(entrypoint));
        metadata.seekg(112);
        metadata.read(reinterpret_cast<char*>(&pq_codes_offset), sizeof(pq_codes_offset));
        metadata.seekg(128);
        metadata.read(reinterpret_cast<char*>(&pq_subquantizers), sizeof(pq_subquantizers));
        if (!metadata) throw std::runtime_error("failed to read PQ header fields in test");
    }
    {
        std::fstream corrupt(corrupt_pq_path, std::ios::binary | std::ios::in | std::ios::out);
        const std::uint64_t bad_code_offset = pq_codes_offset + entrypoint * pq_subquantizers;
        corrupt.seekp(static_cast<std::streamoff>(bad_code_offset));
        const char invalid_code = static_cast<char>(255);
        corrupt.write(&invalid_code, 1);
        if (!corrupt) throw std::runtime_error("failed to corrupt PQ code in test");
    }
    auto structurally_opened_bad_pq = vectorforge::DiskVamanaIndex::open(corrupt_pq_path, 1);
    check(structurally_opened_bad_pq.is_open(),
          "structural open does not scan every PQ payload page");
    check_throws([&] { structurally_opened_bad_pq.validate_full(); },
                 "full validation catches an invalid persisted PQ code");
    check_throws([&] { (void)structurally_opened_bad_pq.search_pq(query, 10, 64, 32); },
                 "PQ search catches an invalid code when the entry point is touched");
    structurally_opened_bad_pq = vectorforge::DiskVamanaIndex{};

    const auto corrupt_path = std::filesystem::temp_directory_path() / "vectorforge-test-disk-graph-corrupt.vfann";
    std::filesystem::copy_file(path, corrupt_path, std::filesystem::copy_options::overwrite_existing);
    {
        std::fstream corrupt(corrupt_path, std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekg(16); // First metadata field (dimension), covered by header checksum.
        char byte = 0;
        corrupt.read(&byte, 1);
        corrupt.clear();
        corrupt.seekp(16);
        byte = static_cast<char>(byte ^ 0x01);
        corrupt.write(&byte, 1);
    }
    check_throws([&] { (void)vectorforge::DiskVamanaIndex::open(corrupt_path); },
                 "disk graph loader rejects a header checksum mismatch");
    {
        std::ofstream truncated(truncated_path, std::ios::binary | std::ios::trunc);
        truncated.write("VFDISK07", 8);
    }
    check_throws([&] { (void)vectorforge::DiskVamanaIndex::open(truncated_path); },
                 "disk graph loader rejects truncated files");
    vectorforge::VamanaIndex unbuilt(dimension, vectorforge::Metric::cosine, 8);
    check_throws([&] { vectorforge::DiskVamanaIndex::save(unbuilt, path); },
                 "disk graph saver rejects an unbuilt graph");

    disk = vectorforge::DiskVamanaIndex{};
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(truncated_path, ignored);
    std::filesystem::remove(corrupt_path, ignored);
    std::filesystem::remove(corrupt_pq_path, ignored);
    std::filesystem::remove(pq_path, ignored);
}


void test_streaming_segment() {
    const auto path = std::filesystem::temp_directory_path() / "vectorforge-test-streaming.vfseg";
    const auto corrupt_path = std::filesystem::temp_directory_path() / "vectorforge-test-streaming-corrupt.vfseg";
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(corrupt_path, ignored);

    const std::array<std::uint64_t, 2> ids_a{101, 102};
    const std::array<float, 6> vectors_a{1.0F, 0.0F, 0.0F, 0.0F, 3.0F, 4.0F};
    const std::array<std::uint64_t, 1> ids_b{103};
    const std::array<float, 3> vectors_b{0.0F, 0.0F, 0.0F};
    {
        vectorforge::VectorSegmentWriter writer(path, 3, vectorforge::Metric::cosine, 2);
        writer.append(ids_a, vectors_a);
        writer.append(ids_b, vectors_b);
        check(writer.rows_written() == 3 && writer.buffer_rows() == 2,
              "streaming segment writer reports rows and bounded batch capacity");
        writer.finalize();
        check(writer.finalized(), "streaming segment writer finalizes atomically");
        check_throws([&] { writer.append(ids_b, vectors_b); },
                     "streaming segment rejects appends after finalize");
    }

    auto segment = vectorforge::VectorSegment::open(path);
    check(segment.is_open() && segment.size() == 3 && segment.dimension() == 3,
          "streaming segment opens with expected metadata");
    check(segment.id(0) == 101 && segment.id(2) == 103,
          "streaming segment preserves IDs across append batches");
    check(std::abs(segment.norm(1) - 5.0F) < 1e-6F,
          "streaming segment persists vector norms");
    check(segment.vector(1).size() == 3 && segment.vector(1)[1] == 3.0F &&
          segment.vector(1)[2] == 4.0F,
          "streaming segment exposes zero-copy vector spans");
    check(segment.norm(2) == 0.0F, "streaming segment supports zero vectors");
    segment.validate_full();
    check(true, "streaming segment full payload validation succeeds");
    check_throws([&] { (void)segment.id(3); }, "streaming segment rejects out-of-range row access");
    check_throws([&] { vectorforge::VectorSegmentWriter overwrite(path, 3); },
                 "immutable segment writer refuses to overwrite existing segments");
    segment = vectorforge::VectorSegment{};

    std::filesystem::copy_file(path, corrupt_path, std::filesystem::copy_options::overwrite_existing);
    {
        std::fstream file(corrupt_path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(128 + 16);
        const char corrupt_value = static_cast<char>(0x7f);
        file.write(&corrupt_value, 1);
    }
    auto corrupt = vectorforge::VectorSegment::open(corrupt_path);
    check(corrupt.is_open(), "structural segment open does not scan every payload byte");
    check_throws([&] { corrupt.validate_full(); },
                 "streaming segment full validation detects payload corruption");
    corrupt = vectorforge::VectorSegment{};

    const auto invalid_path = std::filesystem::temp_directory_path() / "vectorforge-test-streaming-invalid.vfseg";
    std::filesystem::remove(invalid_path, ignored);
    check_throws([&] {
        vectorforge::VectorSegmentWriter invalid(invalid_path, 3, vectorforge::Metric::cosine, 2);
        const std::array<std::uint64_t, 1> bad_id{1};
        const std::array<float, 3> bad_vector{1.0F, NAN, 2.0F};
        invalid.append(bad_id, bad_vector);
    }, "streaming segment writer rejects non-finite vector values");

    std::filesystem::remove(path, ignored);
    std::filesystem::remove(corrupt_path, ignored);
    std::filesystem::remove(invalid_path, ignored);
}

void test_persistence() {
    const auto path = std::filesystem::temp_directory_path() / "vectorforge-test-index.vfidx";
    vectorforge::FlatIndex index(3, vectorforge::Metric::cosine);
    index.insert(42, std::array<float, 3>{0.25F, 0.5F, 0.75F});
    index.insert(99, std::array<float, 3>{1.0F, 0.0F, 0.0F});
    index.save(path);
    const auto restored = vectorforge::FlatIndex::load(path);
    check(restored.size() == 2 && restored.dimension() == 3, "persistence restores index metadata");
    check(restored.contains(42) && restored.contains(99), "persistence restores IDs");
    const auto before = index.search(std::array<float, 3>{0.2F, 0.4F, 0.6F}, 2);
    const auto after = restored.search(std::array<float, 3>{0.2F, 0.4F, 0.6F}, 2);
    check(before.size() == after.size() && before[0].id == after[0].id, "persistence preserves search behavior");

    const auto corrupt_path = std::filesystem::temp_directory_path() / "vectorforge-corrupt-index.vfidx";
    {
        std::ofstream corrupt(corrupt_path, std::ios::binary | std::ios::trunc);
        corrupt << "VFORGE1";
    }
    check_throws([&] { (void)vectorforge::FlatIndex::load(corrupt_path); },
                 "loader rejects truncated index files");
    std::filesystem::remove(corrupt_path);
    std::filesystem::remove(path);
}

std::filesystem::path unique_temp(const std::string& name) {
    return std::filesystem::temp_directory_path() /
        ("vectorforge-" + std::to_string(::getpid()) + "-" + name);
}

// Deterministic Gaussian-mixture dataset (clustered, closer to real embeddings
// than i.i.d. noise).
std::vector<float> clustered_vectors(std::size_t rows, std::size_t dimension, std::size_t clusters,
                                     std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> unit(0.0F, 1.0F);
    std::vector<float> centers(clusters * dimension);
    for (auto& value : centers) value = unit(generator) * 4.0F;
    std::vector<float> vectors(rows * dimension);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t cluster = row % clusters;
        for (std::size_t d = 0; d < dimension; ++d) {
            vectors[row * dimension + d] = centers[cluster * dimension + d] + unit(generator);
        }
    }
    return vectors;
}

double recall_at_k(const vectorforge::VamanaIndex& graph, const vectorforge::FlatIndex& exact,
                   const std::vector<float>& queries, std::size_t dimension, std::size_t k,
                   std::size_t search_list) {
    const std::size_t count = queries.size() / dimension;
    double total = 0.0;
    for (std::size_t q = 0; q < count; ++q) {
        const std::span<const float> query(queries.data() + q * dimension, dimension);
        const auto truth = exact.search(query, k);
        const auto approximate = graph.search(query, k, search_list);
        std::size_t hits = 0;
        for (const auto& result : approximate) {
            for (const auto& expected : truth) {
                if (expected.id == result.id) { ++hits; break; }
            }
        }
        total += static_cast<double>(hits) / static_cast<double>(k);
    }
    return total / static_cast<double>(count);
}

void test_distance_kernels() {
    std::mt19937 generator(5);
    std::uniform_real_distribution<float> uniform(-3.0F, 3.0F);
    bool accurate = true;
    for (std::size_t dimension = 1; dimension <= 77; ++dimension) {
        std::vector<float> a(dimension), b(dimension);
        for (std::size_t d = 0; d < dimension; ++d) { a[d] = uniform(generator); b[d] = uniform(generator); }
        double l2_reference = 0.0, dot_reference = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            const double delta = static_cast<double>(a[d]) - static_cast<double>(b[d]);
            l2_reference += delta * delta;
            dot_reference += static_cast<double>(a[d]) * static_cast<double>(b[d]);
        }
        const double l2 = vectorforge::kernels::l2_squared(a.data(), b.data(), dimension);
        const double dot = vectorforge::kernels::dot(a.data(), b.data(), dimension);
        const double scale = 1e-5 * static_cast<double>(dimension) * 9.0;
        if (std::abs(l2 - l2_reference) > scale + 1e-5 * l2_reference ||
            std::abs(dot - dot_reference) > scale) {
            accurate = false;
        }
    }
    check(accurate, "SIMD distance kernels match double-precision reference for dimensions 1..77");
    const auto kernel = vectorforge::kernels::active_kernel();
    check(kernel == "avx2-fma" || kernel == "scalar", "distance kernel dispatch reports a known implementation");
}

void test_graph_analysis() {
    // 0 -> 1 -> 2, 3 isolated with a self loop, 1 has a duplicate edge.
    const std::vector<std::vector<std::uint32_t>> adjacency{{1}, {2, 2}, {}, {3}};
    const auto stats = vectorforge::analyze_graph(adjacency.size(), 0,
        [&](std::size_t row) -> const std::vector<std::uint32_t>& { return adjacency[row]; });
    check(stats.reachable == 3 && !stats.fully_reachable(), "graph analysis counts nodes reachable from the entry");
    check(stats.self_loops == 1 && stats.duplicate_edges == 1 && !stats.well_formed(),
          "graph analysis detects self loops and duplicate edges");
    check(stats.zero_in_degree == 1 && stats.max_out_degree == 2 && stats.min_out_degree == 0,
          "graph analysis reports in/out degree statistics");
}

void test_vamana_builder() {
    using vectorforge::Metric;
    constexpr std::size_t rows = 4000;
    constexpr std::size_t dimension = 16;
    // Queries are drawn from the same mixture (same seed) but are not indexed.
    auto vectors = clustered_vectors(rows + 100, dimension, 24, 1234);
    const std::vector<float> queries(vectors.begin() + static_cast<std::ptrdiff_t>(rows * dimension), vectors.end());
    vectors.resize(rows * dimension);
    std::vector<std::uint64_t> ids(rows);
    for (std::size_t row = 0; row < rows; ++row) ids[row] = 900'000 + row * 7;

    vectorforge::FlatIndex exact(dimension, Metric::l2);
    exact.insert_batch(ids, vectors);

    vectorforge::VamanaIndex vamana(dimension, Metric::l2, 16);
    vectorforge::VamanaBuildParams params;
    params.max_degree = 16;
    params.build_list = 40;
    params.threads = 4;
    vectorforge::VamanaBuildReport report;
    vamana.build_vamana(ids, vectors, params, &report);
    const auto stats = vamana.connectivity();
    check(vamana.built() && vamana.build_algorithm() == vectorforge::GraphBuildAlgorithm::vamana,
          "Vamana builder produces a built index tagged with its algorithm");
    check(stats.fully_reachable() && stats.well_formed() && stats.max_out_degree <= 16,
          "Vamana graph is fully reachable, well formed and respects max_degree");
    check(report.connectivity.reachable == rows && report.pass_seconds.size() == 2 && report.distance_computations > 0,
          "Vamana build report records connectivity, passes and work");

    // Non-exhaustive beams: these exercise approximation quality (beam << rows).
    const double vamana_recall = recall_at_k(vamana, exact, queries, dimension, 10, 32);
    check(vamana_recall >= 0.95, "Vamana recall@10 at L=32 is at least 0.95 on clustered data (got " +
                                 std::to_string(vamana_recall) + ")");

    vectorforge::VamanaIndex legacy(dimension, Metric::l2, 16);
    legacy.build_legacy(ids, vectors, 40, 1.2F, 2, 42);
    const double legacy_recall = recall_at_k(legacy, exact, queries, dimension, 10, 32);
    check(legacy.build_algorithm() == vectorforge::GraphBuildAlgorithm::legacy_refinement,
          "legacy builder remains selectable");
    check(vamana_recall >= legacy_recall, "Vamana recall is not below the legacy builder at equal R/L (" +
                                          std::to_string(vamana_recall) + " vs " + std::to_string(legacy_recall) + ")");

    // Exhaustive beam on the Vamana graph equals exact search.
    const std::span<const float> query(queries.data(), dimension);
    const auto truth = exact.search(query, 10);
    const auto full = vamana.search(query, 10, rows);
    bool exact_match = truth.size() == full.size();
    for (std::size_t i = 0; exact_match && i < truth.size(); ++i) {
        exact_match = truth[i].id == full[i].id && std::abs(truth[i].distance - full[i].distance) < 1e-3F;
    }
    check(exact_match, "exhaustive beam over a Vamana graph matches exact search");

    // Determinism: identical adjacency for 1 and 4 threads.
    const vectorforge::VectorView view{vectors.data(), rows, dimension, Metric::l2, {}};
    const std::size_t entry = vectorforge::approximate_medoid(view, 1);
    check(entry == vectorforge::approximate_medoid(view, 4), "medoid selection is independent of thread count");
    vectorforge::VamanaBuildParams single = params;
    single.threads = 1;
    const auto graph_single = vectorforge::build_vamana_graph(view, entry, single);
    const auto graph_parallel = vectorforge::build_vamana_graph(view, entry, params);
    bool identical = graph_single.rows() == graph_parallel.rows();
    for (std::size_t row = 0; identical && row < rows; ++row) {
        const auto a = graph_single.neighbors(row);
        const auto b = graph_parallel.neighbors(row);
        identical = std::equal(a.begin(), a.end(), b.begin(), b.end());
    }
    check(identical, "Vamana construction is deterministic across thread counts");

    // Persisted Vamana graph searches identically from disk.
    const auto path = unique_temp("vamana.vfidx");
    vectorforge::DiskVamanaIndex::save(vamana, path);
    {
        auto disk = vectorforge::DiskVamanaIndex::open(path, 2);
        disk.validate_full();
        const auto from_disk = disk.search(query, 10, 32);
        const auto in_memory = vamana.search(query, 10, 32);
        bool same = from_disk.size() == in_memory.size();
        for (std::size_t i = 0; same && i < from_disk.size(); ++i) same = from_disk[i].id == in_memory[i].id;
        check(same, "Vamana graph persists to the disk index and searches identically");
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    // Parameter validation and memory budget.
    check_throws([&] {
        vectorforge::VamanaBuildParams bad;
        bad.alpha = 0.9F;
        vectorforge::VamanaIndex index(dimension, Metric::l2, 16);
        index.build_vamana(ids, vectors, bad);
    }, "Vamana builder rejects alpha below 1");
    check_throws([&] {
        vectorforge::VamanaBuildParams bad;
        bad.build_list = 8;
        vectorforge::VamanaIndex index(dimension, Metric::l2, 16);
        index.build_vamana(ids, vectors, bad);
    }, "Vamana builder rejects build_list below max_degree");
    check_throws([&] {
        vectorforge::VamanaBuildParams bad;
        bad.max_degree = 24;
        vectorforge::VamanaIndex index(dimension, Metric::l2, 16);
        index.build_vamana(ids, vectors, bad);
    }, "Vamana builder rejects a max_degree that differs from the index");
    {
        vectorforge::VamanaBuildParams tight;
        tight.memory_budget_bytes = 1024;
        vectorforge::VamanaIndex index(dimension, Metric::l2, 16);
        bool budget_enforced = false;
        try { index.build_vamana(ids, vectors, tight); } catch (const std::length_error&) { budget_enforced = true; }
        check(budget_enforced && !index.built(), "Vamana builder enforces the memory budget before allocating");
        check(index.estimate_vamana_build_bytes(rows, params) > rows * dimension * sizeof(float),
              "Vamana memory estimate covers at least the retained vectors");
    }
}

void test_vamana_edge_cases() {
    using vectorforge::Metric;
    // Tiny datasets, including fewer rows than max_degree.
    for (std::size_t rows : {1U, 2U, 3U, 9U}) {
        std::vector<std::uint64_t> ids(rows);
        std::vector<float> vectors(rows * 4);
        for (std::size_t row = 0; row < rows; ++row) {
            ids[row] = row + 1;
            for (std::size_t d = 0; d < 4; ++d) vectors[row * 4 + d] = static_cast<float>(row * 4 + d);
        }
        vectorforge::VamanaIndex index(4, Metric::l2, 8);
        vectorforge::VamanaBuildParams params;
        params.build_list = 8;
        index.build_vamana(ids, vectors, params);
        const auto stats = index.connectivity();
        const auto results = index.search(std::span<const float>(vectors.data(), 4), rows, 8);
        check(stats.fully_reachable() && stats.well_formed() && results.size() == rows,
              "Vamana handles a " + std::to_string(rows) + "-row dataset");
    }

    // Many exact duplicates plus cosine zero vectors.
    constexpr std::size_t rows = 1500;
    constexpr std::size_t dimension = 8;
    auto vectors = clustered_vectors(rows, dimension, 6, 77);
    for (std::size_t row = 0; row < 400; ++row) {
        std::copy_n(vectors.begin(), dimension, vectors.begin() + static_cast<std::ptrdiff_t>(row * dimension));
    }
    for (std::size_t row = 400; row < 410; ++row) {
        std::fill_n(vectors.begin() + static_cast<std::ptrdiff_t>(row * dimension), dimension, 0.0F);
    }
    std::vector<std::uint64_t> ids(rows);
    for (std::size_t row = 0; row < rows; ++row) ids[row] = row;
    for (const Metric metric : {Metric::l2, Metric::cosine}) {
        vectorforge::VamanaIndex index(dimension, metric, 12);
        vectorforge::VamanaBuildParams params;
        params.build_list = 32;
        index.build_vamana(ids, vectors, params);
        const auto stats = index.connectivity();
        check(stats.fully_reachable() && stats.well_formed(),
              std::string("Vamana graph with 400 duplicates and zero vectors is connected (") +
              std::string(vectorforge::metric_name(metric)) + ")");
        vectorforge::FlatIndex exact(dimension, metric);
        exact.insert_batch(ids, vectors);
        const std::span<const float> query(vectors.data() + 700 * dimension, dimension);
        const auto truth = exact.search(query, 5);
        const auto full = index.search(query, 5, rows);
        bool distances_match = truth.size() == full.size();
        for (std::size_t i = 0; distances_match && i < truth.size(); ++i) {
            distances_match = std::abs(truth[i].distance - full[i].distance) < 1e-3F;
        }
        check(distances_match, "exhaustive search over duplicate-heavy Vamana graph returns exact distances");
    }
}

void test_vecs_file() {
    const auto fvecs = unique_temp("sample.fvecs");
    const auto ivecs = unique_temp("sample.ivecs");
    const auto bvecs = unique_temp("sample.bvecs");
    {
        std::ofstream f(fvecs, std::ios::binary), i(ivecs, std::ios::binary), b(bvecs, std::ios::binary);
        const std::int32_t dim = 3;
        for (int row = 0; row < 4; ++row) {
            const float fv[3]{static_cast<float>(row), 0.5F, -1.0F};
            const std::int32_t iv[3]{row, row * 10, -row};
            const std::uint8_t bv[3]{static_cast<std::uint8_t>(row), 200, 255};
            f.write(reinterpret_cast<const char*>(&dim), 4); f.write(reinterpret_cast<const char*>(fv), 12);
            i.write(reinterpret_cast<const char*>(&dim), 4); i.write(reinterpret_cast<const char*>(iv), 12);
            b.write(reinterpret_cast<const char*>(&dim), 4); b.write(reinterpret_cast<const char*>(bv), 3);
        }
    }
    const auto f = vectorforge::VecsFile::open(fvecs);
    f.validate_headers();
    std::vector<float> out(2 * 3);
    f.read_rows(2, 2, out);
    check(f.rows() == 4 && f.dimension() == 3 && out[0] == 2.0F && out[3] == 3.0F && out[5] == -1.0F,
          "fvecs reader decodes rows by mmap");
    const auto i = vectorforge::VecsFile::open(ivecs);
    check(i.int_row(3)[1] == 30 && i.int_row(3)[2] == -3, "ivecs reader exposes integer rows");
    const auto b = vectorforge::VecsFile::open(bvecs);
    std::vector<float> bout(3);
    b.read_rows(1, 1, bout);
    check(b.rows() == 4 && bout[0] == 1.0F && bout[1] == 200.0F && bout[2] == 255.0F, "bvecs reader widens bytes to float");
    check_throws([&] { f.read_rows(3, 2, out); }, "vecs reader rejects out-of-range row ranges");

    // Truncated file and inconsistent header are both detected.
    std::filesystem::resize_file(fvecs, 4 * 16 - 5);
    check_throws([&] { (void)vectorforge::VecsFile::open(fvecs); }, "vecs reader rejects a truncated file");
    {
        std::fstream patch(ivecs, std::ios::binary | std::ios::in | std::ios::out);
        patch.seekp(16 * 2);
        const std::int32_t wrong = 7;
        patch.write(reinterpret_cast<const char*>(&wrong), 4);
    }
    const auto corrupt = vectorforge::VecsFile::open(ivecs);
    check_throws([&] { corrupt.validate_headers(); }, "vecs header validation detects an inconsistent record");
    std::error_code ignored;
    std::filesystem::remove(fvecs, ignored);
    std::filesystem::remove(ivecs, ignored);
    std::filesystem::remove(bvecs, ignored);
}

void test_default_builder_selection() {
    using vectorforge::GraphBuildAlgorithm;
    constexpr std::size_t rows = 600;
    constexpr std::size_t dimension = 8;
    const auto vectors = clustered_vectors(rows, dimension, 5, 4242);
    std::vector<std::uint64_t> ids(rows);
    for (std::size_t row = 0; row < rows; ++row) ids[row] = row * 11 + 3;

    vectorforge::VamanaIndex defaulted(dimension, vectorforge::Metric::l2, 12);
    check(defaulted.default_build_algorithm() == GraphBuildAlgorithm::vamana,
          "new indexes default to the Vamana builder");
    defaulted.build(ids, vectors, 32, 1.2F, 2, 7);
    check(defaulted.build_algorithm() == GraphBuildAlgorithm::vamana,
          "default build() constructs the graph with Vamana");

    // build() with default arguments must equal an explicit build_vamana().
    vectorforge::VamanaIndex explicit_vamana(dimension, vectorforge::Metric::l2, 12);
    vectorforge::VamanaBuildParams params;
    params.build_list = 32;
    params.seed = 7;
    explicit_vamana.build_vamana(ids, vectors, params);
    const auto a = unique_temp("default-a.vfidx");
    const auto b = unique_temp("default-b.vfidx");
    vectorforge::DiskVamanaIndex::save(defaulted, a);
    vectorforge::DiskVamanaIndex::save(explicit_vamana, b);
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    const std::string bytes_a((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
    const std::string bytes_b((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
    check(!bytes_a.empty() && bytes_a == bytes_b, "default build() is byte-identical to build_vamana() with the same parameters");

    vectorforge::VamanaIndex legacy_by_constructor(dimension, vectorforge::Metric::l2, 12,
                                                   GraphBuildAlgorithm::legacy_refinement);
    legacy_by_constructor.build(ids, vectors, 32, 1.2F, 2, 7);
    vectorforge::VamanaIndex legacy_by_setter(dimension, vectorforge::Metric::l2, 12);
    legacy_by_setter.set_build_algorithm(GraphBuildAlgorithm::legacy_refinement);
    legacy_by_setter.build(ids, vectors, 32, 1.2F, 2, 7);
    vectorforge::VamanaIndex legacy_explicit(dimension, vectorforge::Metric::l2, 12);
    legacy_explicit.build_legacy(ids, vectors, 32, 1.2F, 2, 7);
    check(legacy_by_constructor.build_algorithm() == GraphBuildAlgorithm::legacy_refinement &&
          legacy_by_setter.build_algorithm() == GraphBuildAlgorithm::legacy_refinement &&
          legacy_explicit.build_algorithm() == GraphBuildAlgorithm::legacy_refinement,
          "legacy builder is selectable by constructor, setter and build_legacy()");
    // Determinism across thread counts through the public default path.
    vectorforge::VamanaIndex one_thread(dimension, vectorforge::Metric::l2, 12);
    params.threads = 1;
    one_thread.build_vamana(ids, vectors, params);
    vectorforge::DiskVamanaIndex::save(one_thread, b);
    std::ifstream fc(b, std::ios::binary);
    const std::string bytes_c((std::istreambuf_iterator<char>(fc)), std::istreambuf_iterator<char>());
    check(bytes_a == bytes_c, "default Vamana construction is identical with 1 thread and all threads");
    std::error_code ignored;
    std::filesystem::remove(a, ignored);
    std::filesystem::remove(b, ignored);
}

void test_v010_compatibility() {
    // Files produced by the v0.10.0 library (tests/fixtures). Opening,
    // validating and searching them must give the results v0.10.0 recorded.
    const std::filesystem::path dir = VECTORFORGE_TEST_FIXTURES;
    std::ifstream expected_file(dir / "v0.10-expected.txt");
    std::vector<std::pair<std::uint64_t, float>> expected_graph, expected_pq;
    std::string kind;
    std::uint64_t id = 0;
    float distance = 0.0F;
    while (expected_file >> kind >> id >> distance) {
        (kind == "graph" ? expected_graph : expected_pq).emplace_back(id, distance);
    }
    check(expected_graph.size() == 10 && expected_pq.size() == 10, "v0.10 fixture expectations load");
    const std::array<float, 8> query{0.3F, -1.2F, 0.5F, 0.9F, -0.1F, 0.4F, 1.1F, -0.7F};
    const auto matches = [](const std::vector<vectorforge::SearchResult>& got,
                            const std::vector<std::pair<std::uint64_t, float>>& want) {
        if (got.size() != want.size()) return false;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i].id != want[i].first ||
                std::abs(got[i].distance - want[i].second) > 1e-5F * std::max(1.0F, want[i].second)) return false;
        }
        return true;
    };
    auto graph = vectorforge::DiskVamanaIndex::open(dir / "v0.10-graph-cosine.vfidx", 1);
    graph.validate_full();
    check(matches(graph.search(query, 10, 64), expected_graph), "v0.10 graph index opens and searches identically");
    auto pq = vectorforge::DiskVamanaIndex::open(dir / "v0.10-graph-pq-cosine.vfidx", 1);
    pq.validate_full();
    check(pq.has_pq() && matches(pq.search_pq(query, 10, 64, 32), expected_pq),
          "v0.10 PQ graph index opens and searches identically");
    auto segment = vectorforge::VectorSegment::open(dir / "v0.10-segment-cosine.vfseg");
    segment.validate_full();
    check(segment.size() == 300 && segment.dimension() == 8 && segment.id(0) == 50'000 && segment.id(299) == 50'000 + 299 * 13,
          "v0.10 vector segment opens and validates");
}

std::string file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void test_io_primitives() {
    const char* text = "123456789";
    check(vectorforge::io::crc32c(0, text, 9) == 0xE3069283U, "CRC-32C matches the standard check value");
    check(vectorforge::io::crc32c(vectorforge::io::crc32c(0, text, 4), text + 4, 5) == 0xE3069283U,
          "CRC-32C can be computed incrementally");

    const auto dir = unique_temp("io");
    std::filesystem::create_directories(dir);
    const auto target = dir / "published.bin";
    {
        vectorforge::io::BufferedWriter out(vectorforge::io::File::create_truncate(dir / "a.tmp"), 4096);
        for (std::uint32_t i = 0; i < 5000; ++i) out.write_value(i);
        const auto crc = out.finish(true);
        vectorforge::io::publish_file(dir / "a.tmp", target, false);
        const auto digest = vectorforge::io::digest_file(target);
        check(digest.size == 20000 && digest.crc == crc, "buffered writer CRC equals the published file digest");
    }
    {
        vectorforge::io::BufferedWriter out(vectorforge::io::File::create_truncate(dir / "b.tmp"), 4096);
        out.write_value(std::uint32_t{7});
        (void)out.finish(true);
        check_throws([&] { vectorforge::io::publish_file(dir / "b.tmp", target, false); },
                     "no-replace publication refuses to overwrite an existing file");
        check(vectorforge::io::digest_file(target).size == 20000, "failed no-replace publication leaves the target intact");
    }
    vectorforge::io::BufferedReader reader(vectorforge::io::File::open_read(target), 4096);
    std::uint32_t value = 0, expected = 0;
    bool sequential = true;
    while (reader.read_value(value)) sequential = sequential && value == expected++;
    check(sequential && expected == 5000, "buffered reader returns the written sequence");
    std::filesystem::remove_all(dir);

    vectorforge::MemoryBudget budget(1000);
    auto a = budget.reserve(600, "a");
    bool exceeded = false;
    try { auto b = budget.reserve(500, "b"); } catch (const vectorforge::MemoryBudgetExceeded&) { exceeded = true; }
    check(exceeded && budget.reserved() == 600, "memory budget rejects over-limit reservations without side effects");
    a.release();
    auto c = budget.reserve(1000, "c");
    check(budget.reserved() == 1000 && budget.peak() == 1000, "memory budget releases and tracks the peak");
}

struct SegmentDataset {
    std::filesystem::path dir;
    std::vector<std::filesystem::path> segments;
    std::vector<std::uint64_t> ids;
    std::vector<float> vectors;
    std::size_t dimension = 0;
};

SegmentDataset make_segment_dataset(const std::string& name, std::size_t rows, std::size_t dimension,
                                    vectorforge::Metric metric, std::size_t per_segment, std::uint32_t seed) {
    SegmentDataset data;
    data.dir = unique_temp(name);
    std::filesystem::remove_all(data.dir);
    std::filesystem::create_directories(data.dir);
    data.dimension = dimension;
    data.vectors = clustered_vectors(rows, dimension, 20, seed);
    if (metric == vectorforge::Metric::cosine) {
        for (std::size_t row = 3; row < rows; row += 997) {
            std::fill_n(data.vectors.begin() + static_cast<std::ptrdiff_t>(row * dimension), dimension, 0.0F);
        }
    }
    data.ids.resize(rows);
    for (std::size_t row = 0; row < rows; ++row) data.ids[row] = 7'000'000 + row * 3;
    for (std::size_t begin = 0, index = 0; begin < rows; begin += per_segment, ++index) {
        const std::size_t count = std::min(per_segment, rows - begin);
        const auto path = data.dir / ("seg-" + std::to_string(index) + ".vfseg");
        vectorforge::VectorSegmentWriter writer(path, dimension, metric, 256);
        writer.append(std::span<const std::uint64_t>(data.ids.data() + begin, count),
                      std::span<const float>(data.vectors.data() + begin * dimension, count * dimension));
        writer.finalize();
        data.segments.push_back(path);
    }
    return data;
}

vectorforge::OutOfCoreBuildParams small_ooc_params(std::uint64_t budget) {
    vectorforge::OutOfCoreBuildParams params;
    params.graph.max_degree = 16;
    params.graph.build_list = 32;
    params.graph.threads = 2;
    params.memory_budget_bytes = budget;
    params.io_buffer_bytes = 64U << 10U;
    params.read_chunk_rows = 512;
    params.sample_rows = 4000;
    return params;
}

void test_out_of_core_builder() {
    using vectorforge::Metric;
    constexpr std::size_t rows = 6000;
    constexpr std::size_t dimension = 16;

    // 1. Single partition (generous budget) is byte-identical to the in-memory
    //    Vamana build saved with DiskVamanaIndex::save (cosine with zero vectors).
    {
        auto data = make_segment_dataset("ooc-single", rows, dimension, Metric::cosine, 2500, 31);
        auto params = small_ooc_params(256ULL << 20U);
        const auto output = data.dir / "ooc.vfidx";
        const auto report = vectorforge::build_out_of_core_graph(data.segments, output, data.dir / "work", params);
        vectorforge::VamanaIndex memory(dimension, Metric::cosine, 16);
        vectorforge::VamanaBuildParams graph = params.graph;
        memory.build_vamana(data.ids, data.vectors, graph);
        const auto reference = data.dir / "memory.vfidx";
        vectorforge::DiskVamanaIndex::save(memory, reference);
        check(report.partitions == 1 && report.connectivity.fully_reachable(),
              "out-of-core build with an ample budget uses a single partition");
        check(file_bytes(output) == file_bytes(reference),
              "single-partition out-of-core output is byte-identical to the in-memory Vamana build");
        std::filesystem::remove_all(data.dir);
    }

    // 2. Constrained budget: several partitions, budget respected, good recall.
    auto data = make_segment_dataset("ooc-multi", rows + 100, dimension, Metric::l2, 2500, 47);
    const std::vector<float> queries(data.vectors.end() - static_cast<std::ptrdiff_t>(100 * dimension), data.vectors.end());
    // Segments hold rows + 100 vectors; rebuild them without the query tail.
    std::filesystem::remove_all(data.dir);
    data.vectors.resize(rows * dimension);
    data.ids.resize(rows);
    std::filesystem::create_directories(data.dir);
    data.segments.clear();
    for (std::size_t begin = 0, index = 0; begin < rows; begin += 2500, ++index) {
        const std::size_t count = std::min<std::size_t>(2500, rows - begin);
        const auto path = data.dir / ("seg-" + std::to_string(index) + ".vfseg");
        vectorforge::VectorSegmentWriter writer(path, dimension, Metric::l2, 256);
        writer.append(std::span<const std::uint64_t>(data.ids.data() + begin, count),
                      std::span<const float>(data.vectors.data() + begin * dimension, count * dimension));
        writer.finalize();
        data.segments.push_back(path);
    }
    constexpr std::uint64_t kBudget = 3ULL << 20U;
    const auto params = small_ooc_params(kBudget);
    const auto baseline = data.dir / "baseline.vfidx";
    const auto report = vectorforge::build_out_of_core_graph(data.segments, baseline, data.dir / "work-baseline", params);
    check(report.partitions >= 3 && report.overlap == 2 && report.multi_partition_rows > 0,
          "constrained budget partitions the data with overlap (" + std::to_string(report.partitions) + " partitions)");
    check(report.peak_reserved_bytes <= kBudget, "out-of-core reservations stay within the memory budget");
    check(report.connectivity.fully_reachable(), "out-of-core graph is fully reachable from its entry point");
    std::size_t shard_total = 0;
    for (const auto count : report.shard_rows) {
        shard_total += count;
        check(count <= report.max_shard_rows, "every partition respects the planned capacity");
    }
    check(shard_total >= rows, "every row is assigned to at least one partition");
    {
        auto disk = vectorforge::DiskVamanaIndex::open(baseline, 1);
        disk.validate_full();
        vectorforge::FlatIndex exact(dimension, Metric::l2);
        exact.insert_batch(data.ids, data.vectors);
        vectorforge::VamanaIndex memory(dimension, Metric::l2, 16);
        vectorforge::VamanaBuildParams graph = params.graph;
        memory.build_vamana(data.ids, data.vectors, graph);
        double ooc_recall = 0.0;
        for (std::size_t q = 0; q < 100; ++q) {
            const std::span<const float> query(queries.data() + q * dimension, dimension);
            const auto truth = exact.search(query, 10);
            for (const auto& result : disk.search(query, 10, 32)) {
                for (const auto& expected : truth) if (expected.id == result.id) ooc_recall += 0.001;
            }
        }
        const double memory_recall = recall_at_k(memory, exact, queries, dimension, 10, 32);
        check(ooc_recall >= memory_recall - 0.03, "out-of-core recall@10 is within 3 points of in-memory (" +
              std::to_string(ooc_recall) + " vs " + std::to_string(memory_recall) + ")");
    }
    const std::string baseline_bytes = file_bytes(baseline);

    // 3. Thread-count independence.
    {
        auto single = params;
        single.graph.threads = 1;
        const auto out = data.dir / "threads1.vfidx";
        (void)vectorforge::build_out_of_core_graph(data.segments, out, data.dir / "work-t1", single);
        check(file_bytes(out) == baseline_bytes, "out-of-core output is identical with 1 and 2 threads");
    }

    // 4. Interruption at every checkpoint, then resume: byte-identical output.
    std::vector<std::string> checkpoints{"plan", "centroids", "assign", "entry", "shard:0",
                                         "shard:" + std::to_string(report.partitions - 1),
                                         "merge", "connectivity", "output"};
    bool all_identical = true;
    bool all_resumed = true;
    for (const auto& stop_at : checkpoints) {
        const auto work = data.dir / ("work-" + std::to_string(std::hash<std::string>{}(stop_at)));
        const auto out = data.dir / "resumed.vfidx";
        std::filesystem::remove(out);
        bool interrupted = false;
        try {
            (void)vectorforge::build_out_of_core_graph(data.segments, out, work, params, [&](const std::string& name) {
                if (name == stop_at) throw std::runtime_error("simulated interruption");
            });
        } catch (const std::runtime_error&) {
            interrupted = true;
        }
        // Leave a stale temporary behind as a crash would.
        { std::ofstream stale(work / "vectors.bin.tmp"); stale << "garbage"; }
        const auto resumed = vectorforge::build_out_of_core_graph(data.segments, out, work, params);
        all_identical = all_identical && interrupted && file_bytes(out) == baseline_bytes;
        all_resumed = all_resumed && resumed.resumed &&
                      std::find(resumed.skipped_checkpoints.begin(), resumed.skipped_checkpoints.end(), stop_at) !=
                          resumed.skipped_checkpoints.end();
        all_resumed = all_resumed && !std::filesystem::exists(work / "vectors.bin.tmp");
    }
    check(all_identical, "builds interrupted at every checkpoint resume to byte-identical output");
    check(all_resumed, "resumed builds skip completed checkpoints and discard stale temporaries");

    // 5. Corrupted artifact is detected on resume and rebuilt.
    {
        const auto work = data.dir / "work-corrupt";
        const auto out = data.dir / "corrupt.vfidx";
        auto keep = params;
        keep.keep_work_files = true;
        try {
            (void)vectorforge::build_out_of_core_graph(data.segments, out, work, keep, [](const std::string& name) {
                if (name == "merge") throw std::runtime_error("stop");
            });
        } catch (const std::runtime_error&) {}
        {
            std::fstream shard(work / "shard-1.adj", std::ios::binary | std::ios::in | std::ios::out);
            shard.seekp(40);
            const char flip = 0x55;
            shard.write(&flip, 1);
        }
        (void)vectorforge::build_out_of_core_graph(data.segments, out, work, keep);
        check(file_bytes(out) == baseline_bytes, "a corrupted intermediate artifact is detected and rebuilt on resume");
    }

    // 6. Process killed at random points (SIGKILL), then resumed.
    {
        const auto work = data.dir / "work-kill";
        const auto out = data.dir / "killed.vfidx";
        std::mt19937 generator(99);
        std::uniform_int_distribution<int> delay_us(500, 60'000);
        int kills = 0;
        bool child_finished = false;
        for (int attempt = 0; attempt < 12 && !child_finished; ++attempt) {
            const pid_t child = ::fork();
            if (child == 0) {
                try {
                    (void)vectorforge::build_out_of_core_graph(data.segments, out, work, params);
                    ::_exit(0);
                } catch (...) {
                    ::_exit(3);
                }
            }
            ::usleep(static_cast<useconds_t>(delay_us(generator)));
            if (::kill(child, SIGKILL) == 0) ++kills;
            int status = 0;
            ::waitpid(child, &status, 0);
            child_finished = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        }
        (void)vectorforge::build_out_of_core_graph(data.segments, out, work, params);
        check(kills > 0 && file_bytes(out) == baseline_bytes,
              "builds killed with SIGKILL (" + std::to_string(kills) + "x) resume to byte-identical output");
    }

    // 7. Completed build: re-running is a no-op; config mismatch and overwrite are refused.
    {
        const auto again = vectorforge::build_out_of_core_graph(data.segments, baseline, data.dir / "work-baseline", params);
        check(again.resumed && file_bytes(baseline) == baseline_bytes, "re-running a completed build is a verified no-op");
        auto different = params;
        different.graph.build_list = 40;
        check_throws([&] {
            (void)vectorforge::build_out_of_core_graph(data.segments, data.dir / "other.vfidx", data.dir / "work-baseline", different);
        }, "resuming with a different configuration is refused");
        check_throws([&] {
            (void)vectorforge::build_out_of_core_graph(data.segments, baseline, data.dir / "work-fresh", params);
        }, "a fresh build refuses to replace an existing output file");
        bool budget_error = false;
        try {
            (void)vectorforge::build_out_of_core_graph(data.segments, data.dir / "tiny.vfidx", data.dir / "work-tiny",
                                                       small_ooc_params(2ULL << 20U));
        } catch (const vectorforge::MemoryBudgetExceeded&) {
            budget_error = true;
        }
        check(budget_error, "an infeasible memory budget is rejected at planning time");
        const auto other_dim = data.dir / "dim8.vfseg";
        {
            vectorforge::VectorSegmentWriter writer(other_dim, 8, Metric::l2, 4);
            const std::array<std::uint64_t, 1> id{1};
            const std::array<float, 8> vector{};
            writer.append(id, vector);
            writer.finalize();
        }
        auto mixed = data.segments;
        mixed.push_back(other_dim);
        check_throws([&] {
            (void)vectorforge::build_out_of_core_graph(mixed, data.dir / "mixed.vfidx", data.dir / "work-mixed", params);
        }, "segments with different dimensions are rejected");
    }
    std::filesystem::remove_all(data.dir);
}

void test_streaming_disk_writer() {
    // save_streaming() must produce the same bytes as save().
    constexpr std::size_t rows = 900;
    constexpr std::size_t dimension = 12;
    const auto vectors = clustered_vectors(rows, dimension, 7, 5);
    std::vector<std::uint64_t> ids(rows);
    for (std::size_t row = 0; row < rows; ++row) ids[row] = row * 5 + 1;
    vectorforge::VamanaIndex index(dimension, vectorforge::Metric::l2, 12);
    index.build(ids, vectors, 32);
    const auto direct = unique_temp("direct.vfidx");
    const auto streamed = unique_temp("streamed.vfidx");
    std::filesystem::remove(streamed);
    vectorforge::DiskVamanaIndex::save(index, direct);
    auto disk = vectorforge::DiskVamanaIndex::open(direct, 1);

    // Re-derive adjacency from the saved file by searching is not possible, so
    // rebuild the same in-memory graph and stream it via a small adapter.
    struct Adapter final : vectorforge::DiskIndexRowSource {
        const std::vector<std::uint64_t>& ids;
        const std::vector<float>& vectors;
        std::size_t dimension;
        std::vector<std::vector<std::uint32_t>> graph;
        Adapter(const std::vector<std::uint64_t>& i, const std::vector<float>& v, std::size_t d) : ids(i), vectors(v), dimension(d) {}
        void read_ids(std::size_t begin, std::span<std::uint64_t> out) override { std::copy_n(ids.begin() + static_cast<std::ptrdiff_t>(begin), out.size(), out.begin()); }
        void read_vectors(std::size_t begin, std::size_t count, std::span<float> out) override {
            std::copy_n(vectors.begin() + static_cast<std::ptrdiff_t>(begin * dimension), count * dimension, out.begin());
        }
        void read_norms(std::size_t, std::span<float> out) override { std::fill(out.begin(), out.end(), 1.0F); }
        std::size_t read_neighbors(std::size_t row, std::span<std::uint32_t> out) override {
            std::copy(graph[row].begin(), graph[row].end(), out.begin());
            return graph[row].size();
        }
    } adapter(ids, vectors, dimension);
    const vectorforge::VectorView view{vectors.data(), rows, dimension, vectorforge::Metric::l2, {}};
    vectorforge::VamanaBuildParams params;
    params.max_degree = 12;
    params.build_list = 32;
    // Entry point identical to VamanaIndex (mean-closest row) via disk header.
    const std::size_t entry = [&] {
        std::vector<double> mean(dimension, 0.0);
        for (std::size_t r = 0; r < rows; ++r) for (std::size_t d = 0; d < dimension; ++d) mean[d] += vectors[r * dimension + d];
        for (auto& m : mean) m /= static_cast<double>(rows);
        double best = 1e300; std::size_t arg = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            double dist = 0.0;
            for (std::size_t d = 0; d < dimension; ++d) { const double delta = vectors[r * dimension + d] - mean[d]; dist += delta * delta; }
            if (dist < best) { best = dist; arg = r; }
        }
        return arg;
    }();
    const auto flat = vectorforge::build_vamana_graph(view, entry, params);
    adapter.graph.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) adapter.graph[r].assign(flat.neighbors(r).begin(), flat.neighbors(r).end());
    vectorforge::DiskVamanaIndex::save_streaming({rows, dimension, 12, entry, vectorforge::Metric::l2}, adapter, streamed, 100);
    check(file_bytes(direct) == file_bytes(streamed), "streaming disk index writer is byte-identical to save()");
    check_throws([&] {
        vectorforge::DiskVamanaIndex::save_streaming({rows, dimension, 12, entry, vectorforge::Metric::l2}, adapter, streamed, 100);
    }, "streaming disk index writer refuses to replace an existing file by default");
    std::error_code ignored;
    std::filesystem::remove(direct, ignored);
    std::filesystem::remove(streamed, ignored);
}
}
int main() {
    test_distances(); test_cosine_search_and_ties(); test_l2_search(); test_validation_and_batch();
    test_product_quantizer(); test_ivf_pq_index(); test_vamana_graph_index(); test_disk_vamana_index(); test_streaming_segment(); test_persistence();
    test_distance_kernels(); test_graph_analysis(); test_vamana_builder(); test_vamana_edge_cases(); test_vecs_file();
    test_default_builder_selection(); test_v010_compatibility();
    test_io_primitives(); test_streaming_disk_writer(); test_out_of_core_builder();
    if (failures != 0) { std::cerr << failures << " test(s) failed\n"; return 1; }
    std::cout << "All VectorForge tests passed.\n";
    return 0;
}
