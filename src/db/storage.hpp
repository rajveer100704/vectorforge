#pragma once

// Segment-side storage objects used by the engine (internal).

#include "id_index.hpp"
#include "manifest.hpp"

#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/io/file.hpp"
#include "vectorforge/segment.hpp"
#include "vectorforge/types.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <cstring>
#include <optional>
#include <span>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace vectorforge::db {

[[nodiscard]] std::filesystem::path segment_file(const std::filesystem::path& dir, std::uint64_t id, const char* extension);
[[nodiscard]] std::filesystem::path delete_file(const std::filesystem::path& dir, std::uint64_t id, std::uint64_t generation);
[[nodiscard]] std::filesystem::path wal_file(const std::filesystem::path& dir, std::uint64_t sequence);

// Stored-form helpers shared by memtable, segment scans and graph indexes.
// Cosine rows are normalized exactly like VamanaIndex (double math, float
// result); rows with norm^2 <= 1e-30 are "zero vectors".
struct StoredQuery {
    std::vector<float> values;
    bool zero = false;
};
[[nodiscard]] StoredQuery make_stored_query(Metric metric, std::span<const float> query);
// Same arithmetic as VamanaIndex/DiskVamanaIndex search (double accumulation).
[[nodiscard]] float exact_distance(Metric metric, const StoredQuery& query, const float* stored_row, bool row_zero,
                                   std::size_t dimension) noexcept;
// Writes the stored form of `raw` into `out`; returns the zero flag.
bool to_stored(Metric metric, const float* raw, float* out, std::size_t dimension) noexcept;

// Immutable persisted delete bitmap (1 bit per row), memory-mapped.
// File: 32-byte header (magic "VFDEL01\0", u64 rows, u64 count, u32 bitmap
// CRC, u32 header CRC) followed by the bitmap words.
class DeleteGeneration {
public:
    static std::shared_ptr<DeleteGeneration> none(std::uint64_t rows);
    static std::shared_ptr<DeleteGeneration> open(const std::filesystem::path& path, std::uint64_t generation,
                                                  std::uint64_t rows);
    // Writes a new generation file (temporary + fsync + no-replace publish).
    static FileRecord write(const std::filesystem::path& path, std::uint64_t rows, const std::vector<std::uint64_t>& bits);
    ~DeleteGeneration();

    [[nodiscard]] bool test(std::uint64_t row) const noexcept {
        if (words_ == nullptr) return false;
        std::uint64_t word = 0;
        std::memcpy(&word, words_ + (row >> 6U) * sizeof(std::uint64_t), sizeof(word)); // words_ is a byte pointer
        return (word & (std::uint64_t{1} << (row & 63U))) != 0;
    }
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
    void copy_bits(std::vector<std::uint64_t>& out) const;
    // Deletes the file when the last reference goes away (after it left the manifest).
    void mark_obsolete() noexcept { obsolete_.store(true); }

private:
    DeleteGeneration() = default;
    io::MappedFile mapping_;
    const std::byte* words_ = nullptr;
    std::uint64_t rows_ = 0;
    std::uint64_t count_ = 0;
    std::uint64_t generation_ = 0;
    std::filesystem::path path_;
    std::atomic<bool> obsolete_{false};
};

// Deletes not yet folded into a generation: row -> delete LSN. Shared by all
// Versions until the next fold; snapshots filter entries by LSN.
class DeleteOverlay {
public:
    void add(std::uint32_t row, std::uint64_t lsn) {
        std::unique_lock lock(mutex_);
        entries_.emplace(row, lsn); // The first (oldest) delete of a row wins.
    }
    [[nodiscard]] std::optional<std::uint64_t> find(std::uint32_t row) const {
        std::shared_lock lock(mutex_);
        const auto it = entries_.find(row);
        if (it == entries_.end()) return std::nullopt;
        return it->second;
    }
    [[nodiscard]] std::vector<std::pair<std::uint32_t, std::uint64_t>> entries() const {
        std::shared_lock lock(mutex_);
        return {entries_.begin(), entries_.end()};
    }
    [[nodiscard]] std::size_t size() const {
        std::shared_lock lock(mutex_);
        return entries_.size();
    }

private:
    mutable std::shared_mutex mutex_;
    std::unordered_map<std::uint32_t, std::uint64_t> entries_;
};

// An opened immutable segment: vectors (.vfseg), ID file (.vfid) and an
// optional graph index (.vfidx). Files are removed when the last reference
// drops after mark_obsolete() (i.e. after a durable manifest stopped listing them).
class SegmentData {
public:
    SegmentData(const std::filesystem::path& dir, const SegmentMeta& meta, Metric metric,
                std::shared_ptr<IdBlockCache> cache, bool paranoid);
    ~SegmentData();
    SegmentData(const SegmentData&) = delete;
    SegmentData& operator=(const SegmentData&) = delete;

    [[nodiscard]] const SegmentMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] std::uint64_t id() const noexcept { return meta_.id; }
    [[nodiscard]] std::uint64_t rows() const noexcept { return meta_.rows; }
    [[nodiscard]] const VectorSegment& vectors() const noexcept { return vectors_; }
    [[nodiscard]] const IdFileReader& ids() const noexcept { return *ids_; }
    [[nodiscard]] const DiskVamanaIndex* graph() const noexcept { return graph_ ? &*graph_ : nullptr; }
    void mark_obsolete() noexcept { obsolete_.store(true); }

private:
    std::filesystem::path dir_;
    SegmentMeta meta_;
    VectorSegment vectors_;
    std::unique_ptr<IdFileReader> ids_;
    std::optional<DiskVamanaIndex> graph_;
    std::shared_ptr<IdBlockCache> cache_;
    std::atomic<bool> obsolete_{false};
};

// Active / frozen in-memory table. Rows are appended in LSN order; a row is
// visible at snapshot S iff lsn <= S < dead_lsn. Bounded by the engine's
// memtable_max_rows (writers wait for the previous flush before freezing).
class MemTable {
public:
    MemTable(std::size_t dimension, Metric metric) : dimension_(dimension), metric_(metric) {}

    // Writer side (caller holds the engine's writer mutex).
    std::uint32_t append(std::uint64_t id, const float* raw, std::uint64_t lsn);
    // Latest slot for id (alive or dead), if the id was written to this table.
    [[nodiscard]] std::optional<std::uint32_t> latest(std::uint64_t id) const;
    void mark_dead(std::uint32_t slot, std::uint64_t lsn);

    [[nodiscard]] std::size_t rows() const;
    [[nodiscard]] std::uint64_t dead_lsn(std::uint32_t slot) const;
    [[nodiscard]] std::uint64_t lsn(std::uint32_t slot) const;
    [[nodiscard]] std::uint64_t id(std::uint32_t slot) const;
    void copy_raw(std::uint32_t slot, float* out) const;
    [[nodiscard]] std::uint64_t memory_bytes() const;

    // Reader side: append visible rows' (distance, id) into `out`.
    template <typename Fn>
    void scan_visible(std::uint64_t snapshot, Fn&& fn) const {
        std::shared_lock lock(mutex_);
        for (std::uint32_t slot = 0; slot < ids_.size(); ++slot) {
            if (lsns_[slot] > snapshot || dead_[slot] <= snapshot) continue;
            fn(slot, ids_[slot], stored_.data() + static_cast<std::size_t>(slot) * dimension_, zero_[slot] != 0);
        }
    }
    [[nodiscard]] std::optional<std::vector<float>> get_visible(std::uint64_t id, std::uint64_t snapshot) const;

private:
    std::size_t dimension_;
    Metric metric_;
    mutable std::shared_mutex mutex_;
    std::vector<std::uint64_t> ids_;
    std::vector<std::uint64_t> lsns_;
    std::vector<std::uint64_t> dead_;
    std::vector<float> raw_;
    std::vector<float> stored_;
    std::vector<std::uint8_t> zero_;
    std::unordered_map<std::uint64_t, std::uint32_t> latest_;
};

} // namespace vectorforge::db
