#pragma once

// Catalog / manifest (internal). Each commit writes a complete new
// MANIFEST-<generation> (text, CRC-32C protected) and then atomically
// replaces CURRENT, which names it:
//
//   1. write MANIFEST-<g>.tmp, fsync, rename -> MANIFEST-<g> (no-replace), fsync dir
//   2. write CURRENT.tmp ("MANIFEST-<g> <crc>"), fsync, rename -> CURRENT, fsync dir
//
// A crash before (2) completes leaves CURRENT naming the previous manifest,
// which is still complete. If CURRENT itself is unreadable, recovery falls
// back to the highest-generation manifest whose checksum verifies.

#include "vectorforge/types.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vectorforge::db {

struct FileRecord {
    std::uint64_t size = 0;
    std::uint32_t crc = 0;
};

struct SegmentMeta {
    std::uint64_t id = 0;            // File number of the segment.
    std::uint64_t rows = 0;
    std::uint64_t min_lsn = 0;
    std::uint64_t max_lsn = 0;
    FileRecord vectors;              // seg-<id>.vfseg
    FileRecord ids;                  // seg-<id>.vfid
    bool has_graph = false;
    FileRecord graph;                // seg-<id>.vfidx (v2 DiskVamanaIndex)
    std::uint64_t delete_generation = 0;  // 0 = no persisted deletes; else seg-<id>.del-<gen>
    FileRecord deletes;
    std::uint64_t deleted_rows = 0;  // Rows set in the persisted delete bitmap.
};

struct Manifest {
    std::uint64_t generation = 0;
    std::string uuid;
    std::size_t dimension = 0;
    Metric metric = Metric::cosine;
    std::uint64_t next_file_number = 1;  // Segments, WAL files and delete generations share this counter.
    std::uint64_t flushed_lsn = 0;       // Every op with LSN <= flushed_lsn is reflected in segment files.
    std::uint64_t wal_min_sequence = 0;  // WAL files with sequence >= this may hold unflushed ops.
    std::vector<SegmentMeta> segments;   // Oldest first.
    std::uint64_t flushes = 0;
    std::uint64_t compactions = 0;
};

[[nodiscard]] std::string encode_manifest(const Manifest& manifest);
[[nodiscard]] std::optional<Manifest> decode_manifest(const std::string& text);

[[nodiscard]] std::filesystem::path manifest_path(const std::filesystem::path& directory, std::uint64_t generation);

// Writes generation `manifest.generation` and points CURRENT at it.
void commit_manifest(const std::filesystem::path& directory, const Manifest& manifest);

struct LoadedManifest {
    Manifest manifest;
    bool used_fallback = false;  // CURRENT was missing or corrupt.
};
// Returns nullopt when the directory holds no manifest at all (new database).
[[nodiscard]] std::optional<LoadedManifest> load_manifest(const std::filesystem::path& directory);

} // namespace vectorforge::db
