#pragma once

#include "vectorforge/types.hpp"
#include "vectorforge/vamana_index.hpp"
#include "vectorforge/product_quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace vectorforge {

// Selects how full-precision vectors are fetched during PQ shortlist reranking.
enum class RerankBackend {
    mmap,
    io_uring
};

// Read-only, memory-mapped representation of a built VamanaIndex.
// The file stores IDs, normalized vectors, cosine zero-norm flags, and a
// flattened CSR adjacency array. On Linux, pages are faulted in on demand;
// mmap does not imply that the entire index is resident in RAM.
class DiskVamanaIndex {
public:
    DiskVamanaIndex() noexcept;
    ~DiskVamanaIndex();

    DiskVamanaIndex(const DiskVamanaIndex&) = delete;
    DiskVamanaIndex& operator=(const DiskVamanaIndex&) = delete;
    DiskVamanaIndex(DiskVamanaIndex&&) noexcept;
    DiskVamanaIndex& operator=(DiskVamanaIndex&&) noexcept;

    // Persist a completed in-memory graph to one versioned, aligned file.
    // Writes to a temporary sibling and renames it into place on success.
    static void save(const VamanaIndex& index, const std::filesystem::path& path);

    // Persist an additional PQ code for every vector. Codebooks are trained on
    // a deterministic sample (up to 100k rows); original FP32 vectors remain
    // in the file for exact reranking of a bounded candidate set.
    static void save_pq(const VamanaIndex& index,
                        const std::filesystem::path& path,
                        std::size_t subquantizers = 16,
                        std::size_t centroids = 256,
                        std::size_t iterations = 12,
                        std::uint32_t seed = 42);

    // Open a previously saved index. On POSIX systems this uses read-only mmap.
    // Opening validates the header and section layout but deliberately does not
    // scan every payload page; call validate_full() for an exhaustive offline pass.
    // io_threads controls the bounded worker pool used by search_async().
    [[nodiscard]] static DiskVamanaIndex open(const std::filesystem::path& path,
                                              std::size_t io_threads = 4);

    // Perform an exhaustive payload validation pass. open() validates the
    // header and section layout without touching every payload page; call this
    // explicitly for offline integrity checks before serving queries.
    void validate_full() const;

    [[nodiscard]] std::vector<SearchResult> search(
        std::span<const float> query,
        std::size_t top_k,
        std::size_t search_list = 64) const;

    // Batched graph traversal. On POSIX, adjacency and vector extents are read
    // concurrently with pread() on a bounded worker pool. io_batch controls how
    // many frontier nodes are expanded together. Non-POSIX builds fall back to mmap search.
    // PQ-guided graph traversal. Approximate distances use compact codes;
    // the best rerank_candidates are then rescored from full-precision vectors.
    [[nodiscard]] std::vector<SearchResult> search_pq(
        std::span<const float> query,
        std::size_t top_k,
        std::size_t search_list = 256,
        std::size_t rerank_candidates = 128,
        RerankBackend rerank_backend = RerankBackend::mmap) const;

    [[nodiscard]] bool has_pq() const noexcept;
    [[nodiscard]] std::size_t pq_code_size() const noexcept;

    [[nodiscard]] std::vector<SearchResult> search_async(
        std::span<const float> query,
        std::size_t top_k,
        std::size_t search_list = 64,
        std::size_t io_batch = 8) const;

    [[nodiscard]] bool async_io_enabled() const noexcept;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] std::size_t max_degree() const noexcept;
    [[nodiscard]] std::size_t edge_count() const noexcept;
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] Metric metric() const noexcept;

private:
    struct Mapping;
    explicit DiskVamanaIndex(std::unique_ptr<Mapping> mapping) noexcept;
    static void save_impl(const VamanaIndex& index,
                          const std::filesystem::path& path,
                          const ProductQuantizer* pq,
                          std::span<const std::uint8_t> codes);

    std::unique_ptr<Mapping> mapping_;
};

} // namespace vectorforge
