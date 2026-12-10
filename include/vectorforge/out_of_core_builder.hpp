#pragma once

#include "vectorforge/types.hpp"
#include "vectorforge/vamana_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace vectorforge {

// Out-of-core (bounded-memory) Vamana construction from immutable vector
// segments, following the DiskANN partitioned build:
//
//   plan -> sample + k-means partition centroids -> streaming assignment of
//   every row to its `overlap` nearest partitions (capacity-capped) -> exact
//   medoid entry point -> per-partition in-memory Vamana build -> k-way merge
//   of partition graphs by global row -> reachability check + add-only repair
//   -> streaming write of the standard v2 disk index (DiskVamanaIndex).
//
// Every large allocation is reserved against `memory_budget_bytes` first, and
// partition sizes are derived from the budget. Intermediate data lives in
// `work_directory`. Each step publishes its artifacts atomically and records
// them (size + CRC-32C) in a checksummed BUILD_STATE file. Calling the
// function again with the same work directory resumes after the last durable
// checkpoint. The output is deterministic for a given input, configuration
// and distance-kernel implementation, independent of thread count and of
// where (or how often) the build was interrupted.
// How a row's neighbor lists from several partitions are combined into at
// most R edges during the merge.
enum class MergeStrategy : std::uint32_t {
    // Round-robin over the partitions' lists in their builder (prune) order;
    // preserves each list's diversity. Needs no vectors.
    interleave = 0,
    // Union sorted by distance, closest R kept.
    nearest = 1,
    // Full RobustPrune of the union with exact distances. Holds all vectors
    // in memory during the merge (rows * dim * 4 bytes), so it is only
    // feasible when they fit the budget; intended as a quality reference.
    exact_prune = 2
};

struct OutOfCoreBuildParams {
    // Graph parameters. graph.max_degree (R) must be set (>= 4, the disk
    // format minimum). graph.memory_budget_bytes is ignored (the budget below
    // governs). graph.threads also sets k-means/assignment parallelism.
    VamanaBuildParams graph{};
    // Hard budget for reserved memory (required, > 0).
    std::uint64_t memory_budget_bytes = 0;
    // Number of partitions each vector is assigned to (cross-partition edges).
    std::size_t overlap = 2;
    // k-means sample size (capped by rows and by a quarter of the budget).
    std::size_t sample_rows = 100'000;
    std::size_t kmeans_iterations = 10;
    // Target partition size as a fraction of the largest shard the budget allows.
    double partition_fill = 0.75;
    std::size_t max_partitions = 4096;
    // Rows per streaming read during assignment and output.
    std::size_t read_chunk_rows = 8192;
    std::size_t io_buffer_bytes = 1U << 20U;
    MergeStrategy merge_strategy = MergeStrategy::interleave;
    // Re-verify sizes and CRCs of completed artifacts before resuming.
    bool verify_artifacts_on_resume = true;
    // Keep intermediate files after a successful build.
    bool keep_work_files = false;
};

struct OutOfCoreBuildReport {
    std::size_t rows = 0;
    std::size_t dimension = 0;
    Metric metric = Metric::l2;
    std::size_t partitions = 0;
    std::size_t overlap = 0;
    std::size_t max_shard_rows = 0;
    std::vector<std::size_t> shard_rows;
    std::size_t multi_partition_rows = 0;   // Rows assigned to more than one partition.
    std::size_t spilled_rows = 0;           // Rows not placed in their nearest partitions (capacity).
    std::size_t entrypoint = 0;
    std::size_t truncated_rows = 0;         // Merged rows whose union exceeded R.
    std::size_t repaired_nodes = 0;
    GraphConnectivity connectivity;          // Of the final graph (after repair).
    std::uint64_t memory_budget_bytes = 0;
    std::uint64_t peak_reserved_bytes = 0;   // Peak of budget reservations in this run.
    std::uint64_t output_bytes = 0;
    std::uint64_t work_bytes_written = 0;    // Intermediate bytes written in this run.
    bool resumed = false;
    std::vector<std::string> skipped_checkpoints; // Already complete when this run started.
    std::vector<std::pair<std::string, double>> step_seconds;      // Wall clock per step.
    std::vector<std::pair<std::string, double>> step_cpu_seconds;  // Process user+sys CPU per step.
    std::vector<std::pair<std::string, double>> step_sys_seconds;  // Kernel (sys) CPU per step.
    double total_seconds = 0.0;
};

// Called after each durable checkpoint ("plan", "centroids", "assign",
// "entry", "shard:<p>", "merge", "connectivity", "output", "complete").
// Throwing from the hook aborts the build at that point (used by tests to
// simulate interruption).
using BuildCheckpointHook = std::function<void(const std::string& checkpoint)>;

// Builds (or resumes) and publishes `output_index` (refusing to replace an
// existing file that this build did not produce). All segments must share
// dimension and metric; global row order is the concatenation of segments in
// the given order. Throws MemoryBudgetExceeded when the budget cannot hold
// even a minimal partition.
[[nodiscard]] OutOfCoreBuildReport build_out_of_core_graph(
    const std::vector<std::filesystem::path>& segments,
    const std::filesystem::path& output_index,
    const std::filesystem::path& work_directory,
    const OutOfCoreBuildParams& params,
    const BuildCheckpointHook& hook = {});

} // namespace vectorforge
