#pragma once

// VectorForge v0.12 storage engine.
//
// Durability: a write call returns only after its WAL record has been written
// and fdatasync'ed (WalSyncMode::sync, the default). Concurrent writers are
// group-committed: one leader appends every queued batch and issues a single
// fdatasync for the group. A batch is atomic: after a crash it is either fully
// applied or absent.
//
// Concurrency: one process per database directory (exclusive flock). Within
// the process, writes are serialized (single active writer), any number of
// threads may search, and every search runs against a consistent snapshot
// (it observes exactly the writes with LSN <= its snapshot LSN). Background
// flush and compaction never block readers and never invalidate snapshots;
// files are reclaimed only when no snapshot references them and a durable
// manifest no longer lists them.
//
// Memory: the active memtable is bounded by memtable_max_rows, at most one
// frozen memtable exists at a time (writers wait for its flush), ID lookups
// use per-segment sorted ID files with a bounded LRU block cache (no
// in-memory map of all IDs), delete bitmaps are memory-mapped, and graph
// construction for flushed or compacted segments runs under
// build_memory_budget_bytes.
//
// See docs/storage-engine.md for formats, recovery and guarantees.

#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vectorforge {

enum class WalSyncMode : std::uint32_t {
    sync = 0,    // fdatasync before acknowledging (durable).
    no_sync = 1  // Acknowledge after the write() system call (benchmarks only; not crash-durable).
};

struct DatabaseOptions {
    // Required when creating a database; checked against the stored value when opening.
    std::size_t dimension = 0;
    Metric metric = Metric::cosine;
    bool create_if_missing = true;
    bool error_if_exists = false;

    WalSyncMode wal_sync = WalSyncMode::sync;
    // Active memtable capacity (rows). Reaching it freezes the memtable and
    // schedules a flush to an immutable segment.
    std::size_t memtable_max_rows = 50'000;
    // Pending deletes against existing segments that also trigger a flush.
    std::size_t max_pending_deletes = 200'000;
    // Segments with at least this many rows get a Vamana graph index;
    // smaller ones are searched exhaustively.
    std::size_t index_min_rows = 20'000;
    std::size_t graph_max_degree = 32;
    std::size_t graph_build_list = 64;
    float graph_alpha = 1.2F;
    std::size_t graph_threads = 0;
    std::uint64_t build_memory_budget_bytes = 512ULL << 20U;
    // Bounded cache for ID-file blocks shared by all segments.
    std::uint64_t id_block_cache_bytes = 32ULL << 20U;

    // Background maintenance (flush + compaction thread).
    bool background_maintenance = true;
    // Compact when more than this many segments exist (size-tiered, contiguous runs).
    std::size_t max_segments = 8;
    std::size_t compaction_fan_in = 4;
    // Rewrite a segment once this fraction of its rows is deleted.
    double compaction_delete_ratio = 0.3;

    // Verify full segment payload checksums when opening.
    bool paranoid_checks = false;
};

struct SearchOptions {
    std::size_t search_list = 64;  // Beam width L per indexed segment (scaled up by deleted fraction).
    // When true every segment is searched exhaustively (exact results; testing/ground truth).
    bool exact = false;
    // Threads used to search one query's segments in parallel (1 = sequential).
    // Results are identical for any value; useful when many segments exist.
    std::size_t segment_threads = 1;
};

// An ordered, atomic group of operations.
class WriteBatch {
public:
    explicit WriteBatch(std::size_t dimension = 0) : dimension_(dimension) {}
    void upsert(std::uint64_t id, std::span<const float> vector);
    void remove(std::uint64_t id);
    void clear() noexcept { kinds_.clear(); ids_.clear(); vectors_.clear(); }
    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] bool empty() const noexcept { return ids_.empty(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }

    // Raw access (used by the engine and WAL encoding).
    enum Kind : std::uint8_t { kUpsert = 1, kRemove = 2 };
    [[nodiscard]] const std::vector<std::uint8_t>& kinds() const noexcept { return kinds_; }
    [[nodiscard]] const std::vector<std::uint64_t>& ids() const noexcept { return ids_; }
    [[nodiscard]] const std::vector<float>& vectors() const noexcept { return vectors_; }
    void set_dimension(std::size_t dimension);

private:
    std::size_t dimension_;
    std::vector<std::uint8_t> kinds_;
    std::vector<std::uint64_t> ids_;
    std::vector<float> vectors_; // Upsert payloads, in operation order.
};

struct DatabaseStats {
    std::uint64_t last_lsn = 0;
    std::uint64_t flushed_lsn = 0;
    std::size_t memtable_rows = 0;
    std::size_t frozen_memtables = 0;
    std::size_t segments = 0;
    std::uint64_t segment_rows = 0;
    std::uint64_t deleted_rows = 0;      // Physically present but deleted (reclaimed by compaction).
    std::uint64_t live_rows = 0;         // Visible records (memtable + segments).
    std::uint64_t disk_bytes = 0;        // Segment, index, ID, delete, WAL and manifest files.
    std::uint64_t wal_bytes = 0;
    std::uint64_t flushes = 0;
    std::uint64_t compactions = 0;
    std::uint64_t group_commits = 0;     // fdatasync calls for writes.
    std::uint64_t batches_written = 0;
    std::uint64_t id_cache_hits = 0;
    std::uint64_t id_cache_misses = 0;
    std::uint64_t manifest_generation = 0;
    // Recovery report from open().
    std::uint64_t recovered_wal_records = 0;
    std::uint64_t recovery_truncated_bytes = 0; // Torn WAL tail discarded.
    std::size_t orphan_files_removed = 0;
};

struct SearchHit {
    std::uint64_t id = 0;
    float distance = 0.0F;
};

class Database;

// A consistent read view. Holding it keeps the referenced files alive.
class Snapshot {
public:
    Snapshot() = default;
    [[nodiscard]] std::uint64_t lsn() const noexcept;
    [[nodiscard]] std::vector<SearchHit> search(std::span<const float> query, std::size_t top_k,
                                                const SearchOptions& options = {}) const;
    [[nodiscard]] std::optional<std::vector<float>> get(std::uint64_t id) const;
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(state_); }

    struct State; // Opaque; defined by the engine.

private:
    friend class Database;
    explicit Snapshot(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
};

class Database {
public:
    // Creates or recovers the database in `directory`.
    [[nodiscard]] static std::unique_ptr<Database> open(const std::filesystem::path& directory,
                                                        const DatabaseOptions& options);
    ~Database(); // Stops background work and closes files (pending frozen memtables stay in the WAL).
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    // Each call is durable on return (WalSyncMode::sync). Returns the batch's last LSN.
    std::uint64_t write(const WriteBatch& batch);
    std::uint64_t upsert(std::uint64_t id, std::span<const float> vector);
    std::uint64_t remove(std::uint64_t id);

    [[nodiscard]] Snapshot snapshot() const;
    [[nodiscard]] std::vector<SearchHit> search(std::span<const float> query, std::size_t top_k,
                                                const SearchOptions& options = {}) const;
    [[nodiscard]] std::optional<std::vector<float>> get(std::uint64_t id) const;

    // Flush the active memtable to a segment and wait for it.
    void flush();
    // Run compaction until the policy is satisfied; `force` merges all segments into one.
    void compact(bool force = false);
    [[nodiscard]] DatabaseStats stats() const;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] Metric metric() const noexcept;

    struct Impl;

private:
    explicit Database(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace vectorforge
