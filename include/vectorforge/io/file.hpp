#pragma once

// Minimal POSIX file layer used by construction and (from M3) the storage
// engine. All platform calls are confined to src/io/file.cpp so a future
// Windows implementation only replaces that file.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace vectorforge::io {

class File {
public:
    File() noexcept = default;
    ~File();
    File(File&& other) noexcept;
    File& operator=(File&& other) noexcept;
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    [[nodiscard]] static File open_read(const std::filesystem::path& path);
    // Opens for read/write, creating it if missing; never truncates.
    [[nodiscard]] static File open_read_write(const std::filesystem::path& path);
    // Creates a new file; fails if it already exists (O_EXCL).
    [[nodiscard]] static File create_exclusive(const std::filesystem::path& path);
    // Creates or truncates.
    [[nodiscard]] static File create_truncate(const std::filesystem::path& path);

    void pread_exact(void* destination, std::size_t bytes, std::uint64_t offset) const;
    void pwrite_exact(const void* source, std::size_t bytes, std::uint64_t offset);
    void sync();                 // fsync (data + metadata).
    void sync_data();            // fdatasync (data + size), used for WAL commits.
    void truncate(std::uint64_t size);
    void advise_dontneed() const noexcept; // Drop this file's pages from the page cache.
    [[nodiscard]] std::uint64_t size() const;
    [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    void close();

private:
    File(int fd, std::filesystem::path path) noexcept : fd_(fd), path_(std::move(path)) {}
    [[nodiscard]] static File open_flags(const std::filesystem::path& path, int flags, const char* what);
    int fd_ = -1;
    std::filesystem::path path_;
};

// fsync a directory so that creations, renames and deletions inside it are durable.
void sync_directory(const std::filesystem::path& directory);

// Atomically publish `temporary` as `destination` (same directory): the
// temporary is fsynced, renamed, and the directory fsynced. With
// replace_existing == false the rename fails if `destination` exists
// (renameat2 RENAME_NOREPLACE, falling back to link()+unlink()).
void publish_file(const std::filesystem::path& temporary,
                  const std::filesystem::path& destination,
                  bool replace_existing);

// Write `bytes` to `destination` atomically and durably (temp + fsync + rename + dir fsync).
void write_file_atomic(const std::filesystem::path& destination, std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> read_file(const std::filesystem::path& path);

// Sequential writer with a fixed-size buffer and running CRC-32C over every
// byte written. finish() flushes, optionally fsyncs, and returns the CRC.
class BufferedWriter {
public:
    BufferedWriter(File file, std::size_t buffer_bytes, std::uint64_t start_offset = 0);
    ~BufferedWriter() = default;
    BufferedWriter(BufferedWriter&&) noexcept = default;
    BufferedWriter& operator=(BufferedWriter&&) noexcept = default;

    void write(const void* data, std::size_t bytes);
    template <typename T>
    void write_value(const T& value) { write(&value, sizeof(T)); }
    void flush();
    std::uint32_t finish(bool sync_to_disk);
    [[nodiscard]] std::uint64_t bytes_written() const noexcept { return written_; }
    [[nodiscard]] std::uint32_t crc() const noexcept { return crc_; }
    [[nodiscard]] std::size_t buffer_capacity() const noexcept { return buffer_.size(); }
    File& file() noexcept { return file_; }

private:
    File file_;
    std::vector<std::byte> buffer_;
    std::size_t used_ = 0;
    std::uint64_t offset_ = 0;
    std::uint64_t written_ = 0;
    std::uint32_t crc_ = 0;
};

// Sequential reader with a fixed-size buffer (pread-based; no mmap, so pages
// are not charged to the process RSS).
class BufferedReader {
public:
    BufferedReader(File file, std::size_t buffer_bytes, std::uint64_t start_offset = 0,
                   std::uint64_t end_offset = UINT64_MAX);
    // Returns false at end of range; throws on a partial read of `bytes`.
    bool read(void* destination, std::size_t bytes);
    template <typename T>
    bool read_value(T& value) { return read(&value, sizeof(T)); }
    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }
    [[nodiscard]] std::size_t buffer_capacity() const noexcept { return buffer_.size(); }

private:
    void refill();
    File file_;
    std::vector<std::byte> buffer_;
    std::size_t begin_ = 0;
    std::size_t end_ = 0;
    std::uint64_t file_offset_ = 0; // Next offset to fetch.
    std::uint64_t limit_ = 0;
    std::uint64_t position_ = 0;    // Logical bytes consumed.
};

// CRC-32C and size of a whole file, streamed with a bounded buffer.
struct FileDigest {
    std::uint64_t size = 0;
    std::uint32_t crc = 0;
};
[[nodiscard]] FileDigest digest_file(const std::filesystem::path& path, std::size_t buffer_bytes = 1U << 20U);

// Read-only memory mapping of a whole file (pages fault in on demand).
class MappedFile {
public:
    MappedFile() noexcept = default;
    ~MappedFile();
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    [[nodiscard]] static MappedFile open(const std::filesystem::path& path);
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};

// Exclusive advisory lock on a file (flock). Fails immediately if another
// process holds it; released on destruction or process exit.
class FileLock {
public:
    FileLock() noexcept = default;
    ~FileLock();
    FileLock(FileLock&& other) noexcept;
    FileLock& operator=(FileLock&& other) noexcept;
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    [[nodiscard]] static FileLock acquire(const std::filesystem::path& path);

private:
    int fd_ = -1;
};

// Named fault-injection points for crash-consistency tests. Production code
// calls fault_point("name") at critical steps; a test installs a handler
// (e.g. one that calls _exit) to simulate a crash exactly there. With no
// handler installed this is a single relaxed atomic load.
using FaultHandler = void (*)(const char* point);
void set_fault_handler(FaultHandler handler) noexcept;
void fault_point(const char* point);

} // namespace vectorforge::io
