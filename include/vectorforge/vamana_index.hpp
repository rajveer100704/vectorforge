#pragma once

#include "vectorforge/types.hpp"
#include "vectorforge/vamana_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vectorforge {

enum class GraphBuildAlgorithm : std::uint32_t {
    // v0.10 builder: connected ring + random edges refined with 2-hop
    // candidates. Kept for comparison and backward compatibility.
    legacy_refinement = 0,
    // Vamana: greedy-search insertion, robust pruning, reverse edges
    // (see vamana_builder.hpp).
    vamana = 1
};

// In-memory graph ANN index with best-first beam search.
//
// Graph construction algorithm selection (v0.12):
//   * build() uses the index's default algorithm, which is Vamana unless the
//     index was constructed (or set_build_algorithm() was called) with
//     GraphBuildAlgorithm::legacy_refinement.
//   * build_vamana() always runs Vamana with full parameter control.
//   * build_legacy() always runs the v0.10 refinement builder (byte-identical
//     to v0.10.0 output for the same inputs).
// All builders produce the same in-memory representation and on-disk format,
// so search() and DiskVamanaIndex::save()/open() work with either; existing
// v0.10 index files remain readable unchanged.
class VamanaIndex {
public:
    explicit VamanaIndex(std::size_t dimension,
                         Metric metric = Metric::cosine,
                         std::size_t max_degree = 32,
                         GraphBuildAlgorithm default_algorithm = GraphBuildAlgorithm::vamana);

    // Build with the default algorithm (see above). For Vamana, build_list is
    // L, refinement_passes is the number of insertion passes (1..8), all
    // hardware threads are used and the result is thread-count independent.
    void build(std::span<const std::uint64_t> ids,
               std::span<const float> flattened_vectors,
               std::size_t build_list = 96,
               float alpha = 1.2F,
               std::size_t refinement_passes = 2,
               std::uint32_t seed = 42);

    // v0.10 legacy refinement builder, kept for comparison and compatibility.
    void build_legacy(std::span<const std::uint64_t> ids,
                      std::span<const float> flattened_vectors,
                      std::size_t build_list = 96,
                      float alpha = 1.2F,
                      std::size_t refinement_passes = 2,
                      std::uint32_t seed = 42);

    void set_build_algorithm(GraphBuildAlgorithm algorithm);
    [[nodiscard]] GraphBuildAlgorithm default_build_algorithm() const noexcept { return default_algorithm_; }

    // Build with the Vamana algorithm. params.max_degree must be 0 (use this
    // index's max_degree) or equal to max_degree(). The estimate checked
    // against params.memory_budget_bytes includes this index's own copy of
    // the vectors but not the caller's input buffer.
    void build_vamana(std::span<const std::uint64_t> ids,
                      std::span<const float> flattened_vectors,
                      VamanaBuildParams params = {},
                      VamanaBuildReport* report = nullptr);

    // Estimated peak bytes of build_vamana() for `rows` vectors, including the
    // index's retained vectors/IDs/graph but excluding the caller's input.
    [[nodiscard]] std::uint64_t estimate_vamana_build_bytes(std::size_t rows,
                                                            const VamanaBuildParams& params) const;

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
    // Algorithm that produced the current graph.
    [[nodiscard]] GraphBuildAlgorithm build_algorithm() const noexcept { return algorithm_; }
    // Reachability from the entry point and degree statistics of the built graph.
    [[nodiscard]] GraphConnectivity connectivity() const;

private:
    friend class DiskVamanaIndex;

    void validate_vector(std::span<const float> vector) const;
    // Validates and stores IDs/vectors (normalizing for cosine); resets graph state.
    void prepare_rows(std::span<const std::uint64_t> ids, std::span<const float> flattened_vectors);
    [[nodiscard]] std::size_t mean_closest_row() const;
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
    GraphBuildAlgorithm algorithm_{GraphBuildAlgorithm::vamana};
    GraphBuildAlgorithm default_algorithm_{GraphBuildAlgorithm::vamana};
    std::size_t entrypoint_{0};
    std::vector<std::uint64_t> ids_;
    std::vector<float> vectors_; // Contiguous row-major; normalized for cosine.
    std::vector<float> norms_;   // 0 for zero vectors, otherwise 1 for cosine.
    std::vector<std::vector<std::uint32_t>> graph_;
};

} // namespace vectorforge
