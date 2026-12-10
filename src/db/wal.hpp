#pragma once

// Write-ahead log (internal).
//
// File:   header (40 bytes: magic "VFWAL01\0", u32 version, u32 dimension,
//         u64 sequence, u64 start_lsn, u32 crc32c(header[0..32)), u32 zero)
//         followed by records.
// Record: u32 crc32c(len..body) | u32 len | body[len]
//         body = u64 first_lsn | u32 op_count | ops...
//         op   = u8 kind | u64 id | float[dimension] (upserts only)
// The LSN of op i is first_lsn + i. A record holds one WriteBatch, so a
// batch is atomic: either the whole record is valid or none of it is.

#include "vectorforge/database.hpp"
#include "vectorforge/io/file.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace vectorforge::db {

constexpr std::size_t kWalHeaderBytes = 40;

class WalWriter {
public:
    // Creates a new WAL file (O_EXCL), writes and fsyncs its header, fsyncs the directory.
    static WalWriter create(const std::filesystem::path& path, std::uint64_t sequence, std::size_t dimension,
                            std::uint64_t start_lsn);
    WalWriter() = default;
    WalWriter(WalWriter&&) noexcept = default;
    WalWriter& operator=(WalWriter&&) noexcept = default;

    // Encodes a batch into the pending buffer (not yet written).
    void append(const WriteBatch& batch, std::uint64_t first_lsn);
    // Writes pending records; with sync, fdatasyncs before returning.
    void commit(bool sync);
    [[nodiscard]] std::uint64_t size() const noexcept { return offset_; }
    [[nodiscard]] std::uint64_t sequence() const noexcept { return sequence_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] bool is_open() const noexcept { return file_.is_open(); }
    void close() { if (file_.is_open()) file_.close(); }

private:
    io::File file_;
    std::filesystem::path path_;
    std::uint64_t sequence_ = 0;
    std::size_t dimension_ = 0;
    std::uint64_t offset_ = 0;
    std::vector<std::byte> pending_;
};

struct WalReadResult {
    std::uint64_t sequence = 0;
    std::uint64_t start_lsn = 0;
    std::uint64_t records = 0;
    std::uint64_t valid_bytes = 0;   // Offset just past the last valid record.
    std::uint64_t file_bytes = 0;
    bool invalid_tail = false;       // An invalid record was found (and everything after it ignored).
};

// Reads every valid record in order. When an invalid record is found:
//   allow_invalid_tail == true  (newest WAL): stop there (point-in-time recovery);
//   allow_invalid_tail == false (older WALs): throw std::runtime_error (corruption).
WalReadResult read_wal(const std::filesystem::path& path, std::size_t dimension, bool allow_invalid_tail,
                       const std::function<void(std::uint64_t first_lsn, const WriteBatch& batch)>& apply);

} // namespace vectorforge::db
