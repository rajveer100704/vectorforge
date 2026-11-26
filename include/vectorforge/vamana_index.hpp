#pragma once

#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vectorforge {

// In-memory Vamana-style graph ANN prototype.
//
// The builder starts from a connected random graph, refines neighborhoods
// using 2-hop candidates, and applies alpha-based robust pruning. Search uses
// best-first beam traversal. This is intentionally a Vamana-inspired research
// implementation; it is not the full DiskANN implementation and is not yet
// disk-backed.
class VamanaIndex {
public:
    explicit VamanaIndex(std::size_t dimension,
                         Metric metric = Metric::cosine,
                         std::size_t max_degree = 32);

    void build(std::span<const std::uint64_t> ids,
               std::span<const float> flattened_vectors,
               std::size_t build_list = 96,
               float alpha = 1.2F,
               std::size_t refinement_passes = 2,
               std::uint32_t seed = 42);

    [[nodiscard]] std::vector<SearchResult> search(
        std::span<const float> query,
        std::size_t top_k,
        std::size_t search_list = 64) const;

    [[nodiscard]] bool built() const noexcept { return built_; }
    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t max_degree() const noexcept { return max_degree_; }
    [[nodiscard]] std::size_t entrypoint() const noexcept { return entrypoint_; }
    [[nodiscard]] double average_degree() const noexcept;

private:
    friend class DiskVamanaIndex;

    void validate_vector(std::span<const float> vector) const;
    [[nodiscard]] float distance_rows(std::size_t lhs, std::size_t rhs) const;
    [[nodiscard]] float distance_query(std::span<const float> query,
                                       std::size_t row,
                                       float query_norm) const;
    [[nodiscard]] std::vector<std::uint32_t> robust_prune(
        std::size_t source,
        const std::vector<std::uint32_t>& candidates,
        float alpha,
        std::size_t build_list) const;

    std::size_t dimension_;
    Metric metric_;
    std::size_t max_degree_;
    bool built_{false};
    std::size_t entrypoint_{0};
    std::vector<std::uint64_t> ids_;
    std::vector<float> vectors_; // Contiguous row-major; normalized for cosine.
    std::vector<float> norms_;   // 0 for zero vectors, otherwise 1 for cosine.
    std::vector<std::vector<std::uint32_t>> graph_;
};

} // namespace vectorforge
