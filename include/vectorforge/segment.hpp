#pragma once

#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace vectorforge {

// Append-only, immutable vector segment writer. Input is accepted in batches;
// only a bounded staging buffer is retained by the writer. Segment IDs are
// opaque 64-bit keys. Uniqueness across batches/segments is the responsibility
// of the catalog/manifest layer that will be added by the database milestone.
class VectorSegmentWriter {
public:
    VectorSegmentWriter(const std::filesystem::path& path,
                        std::size_t dimension,
                        Metric metric = Metric::cosine,
                        std::size_t buffer_rows = 4096);
    ~VectorSegmentWriter();

    VectorSegmentWriter(const VectorSegmentWriter&) = delete;
    VectorSegmentWriter& operator=(const VectorSegmentWriter&) = delete;
    VectorSegmentWriter(VectorSegmentWriter&&) = delete;
    VectorSegmentWriter& operator=(VectorSegmentWriter&&) = delete;

    void append(std::span<const std::uint64_t> ids,
                std::span<const float> flattened_vectors);
    void finalize();

    [[nodiscard]] std::size_t rows_written() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] std::size_t buffer_rows() const noexcept;
    [[nodiscard]] bool finalized() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Read-only immutable vector segment. POSIX uses mmap; non-POSIX platforms
// load the segment into a byte buffer. Opening validates the header and exact
// file layout. validate_full() additionally scans payload bytes and checks the
// persisted FNV-1a checksum.
class VectorSegment {
public:
    VectorSegment() noexcept;
    ~VectorSegment();
    VectorSegment(const VectorSegment&) = delete;
    VectorSegment& operator=(const VectorSegment&) = delete;
    VectorSegment(VectorSegment&&) noexcept;
    VectorSegment& operator=(VectorSegment&&) noexcept;

    [[nodiscard]] static VectorSegment open(const std::filesystem::path& path);
    void validate_full() const;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] Metric metric() const noexcept;
    [[nodiscard]] std::size_t record_stride() const noexcept;
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] std::uint64_t id(std::size_t row) const;
    [[nodiscard]] float norm(std::size_t row) const;
    [[nodiscard]] std::span<const float> vector(std::size_t row) const;

    // Copy rows [begin, begin + count) with positioned reads (pread on POSIX)
    // instead of through the mapping, so bulk scans do not fault mapped pages
    // into the process RSS. `ids` (count entries) and `vectors` (count *
    // dimension floats) may each be empty to skip that column. Uses a
    // transient buffer of count * record_stride() bytes.
    void read_records(std::size_t begin, std::size_t count,
                      std::span<std::uint64_t> ids, std::span<float> vectors) const;
    // Payload checksum recorded in the segment header (identifies its content).
    [[nodiscard]] std::uint64_t payload_checksum() const noexcept;

private:
    struct Impl;
    explicit VectorSegment(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

} // namespace vectorforge
