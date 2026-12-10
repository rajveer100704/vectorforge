#pragma once

#include "vectorforge/types.hpp"
#include "vectorforge/vamana_index.hpp"
#include "vectorforge/product_quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace vectorforge {

// Selects how full-precision vectors are fetched during PQ shortlist reranking.
enum class RerankBackend {
    mmap,
    io_uring
};

// Row source for DiskVamanaIndex::save_streaming(). Sections are requested in
// file order (IDs, vectors, norms, then adjacency twice: once for degrees,
// once for neighbor lists), each in ascending row order.
class DiskIndexRowSource {
public:
    virtual ~DiskIndexRowSource() = default;
    // Rows [begin, begin + ids.size()).
    virtual void read_ids(std::size_t begin, std::span<std::uint64_t> ids) = 0;
    // Stored-form vectors (L2-normalized for cosine), count rows.
    virtual void read_vectors(std::size_t begin, std::size_t count, std::span<float> vectors) = 0;
    // Stored norms: 1 for L2 rows and non-zero cosine rows, 0 for zero cosine vectors.
    virtual void read_norms(std::size_t begin, std::span<float> norms) = 0;
    // Writes row's neighbors to `out` (capacity max_degree) and returns the degree.
    virtual std::size_t read_neighbors(std::size_t row, std::span<std::uint32_t> out) = 0;
    // Degrees of rows [begin, begin + out.size()). The default reads full
    // neighbor lists; sources with a cheaper degree column should override.
    virtual void read_degrees(std::size_t begin, std::span<std::uint32_t> out);
};

struct DiskIndexLayout {
    std::size_t rows = 0;
    std::size_t dimension = 0;
    std::size_t max_degree = 0;
    std::size_t entrypoint = 0;
    Metric metric = Metric::l2;
    // Total edge count if known (saves a pass over the adjacency); 0 = compute.
    std::uint64_t edges = 0;
};

struct StreamedFile {
    std::uint64_t bytes = 0;
    std::uint32_t crc32c = 0; // CRC-32C of the complete file, computed while writing.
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

    // Write the same v2 format as save() from a streaming source, with memory
    // bounded by chunk_rows (vectors) plus I/O buffers. The output is
    // byte-identical to save() for the same graph. The file is written to a
    // unique temporary, fsynced, and published without replacing an existing
    // file unless replace_existing is true; the directory is fsynced.
    // save_streaming_memory_bytes() is the transient memory it allocates.
    static StreamedFile save_streaming(const DiskIndexLayout& layout,
                               DiskIndexRowSource& source,
                               const std::filesystem::path& path,
                               std::size_t chunk_rows = 16384,
                               bool replace_existing = false,
                               std::size_t write_buffer_bytes = 1U << 20U);
    [[nodiscard]] static std::uint64_t save_streaming_memory_bytes(const DiskIndexLayout& layout,
                                                                    std::size_t chunk_rows = 16384,
                                                                    std::size_t write_buffer_bytes = 1U << 20U);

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

    struct RowHit {
        std::uint32_t row = 0;
        std::uint64_t id = 0;
        float distance = 0.0F;
    };
    // Beam search like search(), but rows for which `accept(row)` is false are
    // still traversed (they keep the graph navigable) and never returned.
    // Returns up to top_k accepted rows, closest first, with row numbers.
    [[nodiscard]] std::vector<RowHit> search_rows(std::span<const float> query, std::size_t top_k,
                                                  std::size_t search_list,
                                                  const std::function<bool(std::uint32_t)>& accept) const;

    // Copy IDs and stored-form vectors of rows [begin, begin + count)
    // (vectors are L2-normalized for cosine indexes). Either span may be empty.
    void read_rows(std::size_t begin, std::size_t count, std::span<std::uint64_t> ids, std::span<float> vectors) const;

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
