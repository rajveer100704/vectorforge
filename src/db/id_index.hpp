#pragma once

// Per-segment sorted ID file (internal), "seg-<n>.vfid".
//
//   header (64 bytes, CRC) | blocks | fences | bloom | trailer CRC(fences+bloom)
//
// A block is 4096 bytes: up to 341 entries of (u64 id, u32 row) sorted by
// (id, row), zero padded, with a CRC-32C of its first 4092 bytes in the last
// 4 bytes. Fences hold the first id of every block (8 bytes per 341 rows,
// ~23 MB per billion rows) and are the only per-row structure kept in RAM.
// The Bloom filter (10 bits/key, 7 probes) is memory-mapped, so it is paged
// by the OS rather than pinned. Blocks are read with pread and kept in a
// shared, byte-bounded LRU cache.

#include "vectorforge/io/file.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vectorforge::db {

struct IdEntry {
    std::uint64_t id;
    std::uint32_t row;
    friend bool operator<(const IdEntry& a, const IdEntry& b) noexcept {
        return a.id != b.id ? a.id < b.id : a.row < b.row;
    }
};

constexpr std::size_t kIdBlockBytes = 4096;
constexpr std::size_t kIdEntriesPerBlock = (kIdBlockBytes - 4) / 12; // 341

// Streaming writer; entries must arrive sorted by (id, row).
class IdFileWriter {
public:
    IdFileWriter(const std::filesystem::path& temporary, std::uint64_t expected_entries);
    void add(std::uint64_t id, std::uint32_t row);
    // Finishes and fsyncs; returns {file size, 0}. The whole-file CRC for the
    // manifest is taken by the caller with io::digest_file() after publishing.
    std::pair<std::uint64_t, std::uint32_t> finish();

private:
    void flush_block();
    io::File file_;
    std::uint64_t expected_;
    std::uint64_t count_ = 0;
    std::uint64_t offset_;
    std::vector<std::byte> block_;
    std::size_t in_block_ = 0;
    std::vector<std::uint64_t> fences_;
    std::vector<std::uint64_t> bloom_;
    std::uint64_t bloom_bits_;
    std::uint64_t min_id_ = UINT64_MAX;
    std::uint64_t max_id_ = 0;
    std::optional<IdEntry> previous_;
};

// Shared LRU cache of decoded, CRC-verified blocks with a byte budget.
class IdBlockCache {
public:
    explicit IdBlockCache(std::uint64_t capacity_bytes) : capacity_(capacity_bytes) {}
    using Block = std::shared_ptr<const std::vector<IdEntry>>;
    Block get(std::uint64_t file, std::uint64_t block);
    void put(std::uint64_t file, std::uint64_t block, Block value);
    void erase_file(std::uint64_t file);
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_.load(); }
    [[nodiscard]] std::uint64_t misses() const noexcept { return misses_.load(); }
    [[nodiscard]] std::uint64_t used_bytes() const;

private:
    struct Key {
        std::uint64_t file, block;
        bool operator==(const Key& other) const noexcept { return file == other.file && block == other.block; }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept { return std::hash<std::uint64_t>{}(k.file * 0x9E3779B97F4A7C15ULL ^ k.block); }
    };
    using Entry = std::pair<Key, Block>;
    mutable std::mutex mutex_;
    std::uint64_t capacity_;
    std::uint64_t used_ = 0;
    std::list<Entry> lru_;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> index_;
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
};

class IdFileReader {
public:
    IdFileReader(const std::filesystem::path& path, std::uint64_t file_number, std::shared_ptr<IdBlockCache> cache);
    // Highest row stored for `id` (the newest version within the segment).
    [[nodiscard]] std::optional<std::uint32_t> lookup(std::uint64_t id) const;
    [[nodiscard]] std::uint64_t entries() const noexcept { return count_; }
    // Visit every entry in (id, row) order (sequential reads, bypasses the cache).
    template <typename Fn>
    void for_each(Fn&& fn) const {
        std::vector<IdEntry> block;
        for (std::uint64_t b = 0; b < blocks_; ++b) {
            read_block(b, block);
            for (const auto& e : block) fn(e);
        }
    }

private:
    void read_block(std::uint64_t block, std::vector<IdEntry>& out) const;
    [[nodiscard]] bool bloom_may_contain(std::uint64_t id) const noexcept;
    io::File file_;
    io::MappedFile mapping_;
    std::uint64_t file_number_;
    std::shared_ptr<IdBlockCache> cache_;
    std::uint64_t count_ = 0;
    std::uint64_t blocks_ = 0;
    std::uint64_t bloom_bits_ = 0;
    std::uint64_t bloom_offset_ = 0;
    std::uint64_t min_id_ = 0;
    std::uint64_t max_id_ = 0;
    std::vector<std::uint64_t> fences_;
};

// External sort for building an ID file from unsorted (id, row) pairs with
// bounded memory: runs of `run_entries` are sorted and spilled to temporary
// files in `work`, then k-way merged into the writer.
class IdSorter {
public:
    IdSorter(std::filesystem::path work, std::size_t run_entries);
    ~IdSorter();
    void add(std::uint64_t id, std::uint32_t row);
    std::pair<std::uint64_t, std::uint32_t> write(const std::filesystem::path& temporary);

private:
    void spill();
    std::filesystem::path work_;
    std::size_t run_entries_;
    std::vector<IdEntry> buffer_;
    std::vector<std::filesystem::path> runs_;
    std::uint64_t total_ = 0;
};

} // namespace vectorforge::db
