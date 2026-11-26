#pragma once

#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vectorforge {

// Parameters for the Vamana graph builder (Subramanya et al., "DiskANN",
// NeurIPS 2019): greedy-search insertion, alpha robust pruning and
// reverse-edge maintenance.
struct VamanaBuildParams {
    // Maximum out-degree R. Zero (the default) means "use the owning index's
    // max_degree" when called through VamanaIndex::build_vamana; the
    // standalone build_vamana_graph() requires an explicit value.
    std::size_t max_degree = 0;
    // Greedy-search list size L used during insertion. Must be >= max_degree.
    std::size_t build_list = 64;
    // Final pruning parameter (>= 1). Larger values keep more long edges.
    float alpha = 1.2F;
    // Number of insertion passes. With two or more passes the first uses
    // alpha = 1.0 and later passes use `alpha` (as in the original paper).
    // A single pass uses `alpha` directly. Valid range: 1..10.
    std::size_t passes = 2;
    // Worker threads; 0 selects std::thread::hardware_concurrency().
    std::size_t threads = 0;
    // Seed for the insertion order.
    std::uint32_t seed = 42;
    // Points are inserted in batches. Within a batch every point searches the
    // graph as it was before the batch (batch-synchronous parallelism), which
    // makes the output independent of thread count and scheduling. Batch sizes
    // double from 1 up to max(1, rows * max_batch_fraction).
    double max_batch_fraction = 0.02;
    // After construction, verify that every node is reachable from the entry
    // point and add edges for any node that is not.
    bool repair_connectivity = true;
    // If non-zero, construction fails before allocating when the estimated
    // peak memory exceeds this many bytes.
    std::uint64_t memory_budget_bytes = 0;
};

// Reachability and degree statistics of a directed graph from its entry point.
struct GraphConnectivity {
    std::size_t rows = 0;
    std::size_t reachable = 0;          // Nodes reachable from the entry point.
    std::size_t zero_in_degree = 0;     // Nodes (other than the entry) with no in-edges.
    std::size_t min_out_degree = 0;
    std::size_t max_out_degree = 0;
    double average_out_degree = 0.0;
    std::uint64_t edges = 0;
    std::size_t self_loops = 0;
    std::size_t duplicate_edges = 0;
    std::size_t invalid_edges = 0;      // Out-of-range neighbor ids.

    [[nodiscard]] bool fully_reachable() const noexcept { return reachable == rows; }
    [[nodiscard]] bool well_formed() const noexcept {
        return self_loops == 0 && duplicate_edges == 0 && invalid_edges == 0;
    }
};

struct VamanaBuildReport {
    std::size_t threads = 0;
    std::size_t batches = 0;
    std::size_t max_batch = 0;
    std::uint64_t distance_computations = 0;
    std::uint64_t estimated_peak_bytes = 0;
    std::size_t repaired_nodes = 0;
    std::vector<double> pass_seconds;
    double repair_seconds = 0.0;
    double total_seconds = 0.0;
    GraphConnectivity connectivity;
};

// Fixed-capacity adjacency: max_degree slots per node plus a per-node degree.
class FlatGraph {
public:
    FlatGraph() = default;
    FlatGraph(std::size_t rows, std::size_t max_degree);

    [[nodiscard]] std::size_t rows() const noexcept { return degrees_.size(); }
    [[nodiscard]] std::size_t max_degree() const noexcept { return max_degree_; }
    [[nodiscard]] std::size_t degree(std::size_t row) const noexcept { return degrees_[row]; }
    [[nodiscard]] std::span<const std::uint32_t> neighbors(std::size_t row) const noexcept {
        return {slots_.data() + row * max_degree_, degrees_[row]};
    }
    void set_neighbors(std::size_t row, std::span<const std::uint32_t> neighbors);
    [[nodiscard]] std::uint64_t edge_count() const noexcept;
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return slots_.capacity() * sizeof(std::uint32_t) + degrees_.capacity() * sizeof(std::uint32_t);
    }

private:
    std::size_t max_degree_ = 0;
    std::vector<std::uint32_t> slots_;
    std::vector<std::uint32_t> degrees_;
};

// Read-only view of the vectors a graph is built over. For cosine, vectors
// must already be L2-normalized; `zero_vector` marks rows whose original norm
// was zero (distance 0 to another zero vector, 1 to anything else). It may be
// empty for L2 or when no row is a zero vector.
struct VectorView {
    const float* data = nullptr;
    std::size_t rows = 0;
    std::size_t dimension = 0;
    Metric metric = Metric::l2;
    std::span<const std::uint8_t> zero_vector{};
};

// Distance used by the Vamana builder (FP32 kernels). For cosine, inputs must
// be L2-normalized; zero flags mark original zero vectors.
[[nodiscard]] float vamana_distance(Metric metric, const float* a, bool a_zero,
                                    const float* b, bool b_zero, std::size_t dimension) noexcept;

// Row closest to the arithmetic mean (deterministic medoid approximation).
[[nodiscard]] std::size_t approximate_medoid(const VectorView& vectors, std::size_t threads = 0);

// Estimated peak bytes allocated by build_vamana_graph() for these inputs,
// excluding the caller-owned vectors.
[[nodiscard]] std::uint64_t estimate_vamana_build_bytes(std::size_t rows,
                                                        std::size_t dimension,
                                                        const VamanaBuildParams& params);

// Build a Vamana graph. The result is deterministic for a given input, params
// and distance-kernel implementation, independent of params.threads.
[[nodiscard]] FlatGraph build_vamana_graph(const VectorView& vectors,
                                           std::size_t entrypoint,
                                           const VamanaBuildParams& params,
                                           VamanaBuildReport* report = nullptr);

// Breadth-first reachability from `entrypoint` plus degree/well-formedness
// statistics. `neighbors(row)` must return an iterable range of row ids.
template <typename NeighborFn>
[[nodiscard]] GraphConnectivity analyze_graph(std::size_t rows, std::size_t entrypoint,
                                              NeighborFn&& neighbors);

[[nodiscard]] GraphConnectivity analyze_graph(const FlatGraph& graph, std::size_t entrypoint);

} // namespace vectorforge

#include "vectorforge/detail/graph_analysis.hpp"
