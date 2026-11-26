#pragma once

#include "vectorforge/product_quantizer.hpp"
#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vectorforge {

// In-memory IVF-PQ prototype. Vectors are assigned to coarse inverted lists;
// residuals are encoded with Product Quantization. Search probes selected lists,
// scores PQ codes approximately, then reranks a small candidate set against the
// retained full-precision vectors.
//
// This is an ANN search milestone, not yet a disk-backed or billion-scale index.
class IvfPqIndex {
public:
    IvfPqIndex(std::size_t dimension,
               std::size_t nlist,
               std::size_t subquantizers,
               std::size_t pq_centroids = 256,
               Metric metric = Metric::cosine);

    void build(std::span<const std::uint64_t> ids,
               std::span<const float> flattened_vectors,
               std::size_t coarse_iterations = 10,
               std::size_t pq_iterations = 8,
               std::uint32_t seed = 42);

    [[nodiscard]] std::vector<SearchResult> search(
        std::span<const float> query,
        std::size_t top_k,
        std::size_t nprobe = 8,
        std::size_t rerank_factor = 4) const;

    [[nodiscard]] bool trained() const noexcept { return trained_; }
    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t nlist() const noexcept { return nlist_; }
    [[nodiscard]] std::size_t subquantizers() const noexcept { return subquantizers_; }
    [[nodiscard]] std::size_t code_size() const noexcept { return subquantizers_; }
    [[nodiscard]] Metric metric() const noexcept { return metric_; }

private:
    struct InvertedList {
        std::vector<std::size_t> row_indices;
        std::vector<std::uint8_t> codes; // Row-major: [vector][subquantizer].
    };

    void validate_query(std::span<const float> query) const;

    std::size_t dimension_;
    std::size_t nlist_;
    std::size_t subquantizers_;
    std::size_t pq_centroids_;
    Metric metric_;
    bool trained_{false};
    std::vector<std::uint64_t> ids_;
    std::vector<float> vectors_; // Full-precision, normalized for cosine.
    std::vector<float> coarse_centroids_;
    std::vector<InvertedList> lists_;
    ProductQuantizer pq_;
};

} // namespace vectorforge
