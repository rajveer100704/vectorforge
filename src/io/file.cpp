#include "vectorforge/io/file.hpp"

#include "vectorforge/io/crc32c.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

#include <atomic>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/fs.h>
#endif

namespace vectorforge::io {
namespace {

[[noreturn]] void fail(const std::string& what, const std::filesystem::path& path, int error) {
    throw std::system_error(error, std::generic_category(), what + ": " + path.string());
}

void check_offset(std::uint64_t offset, std::size_t bytes) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - offset) {
        throw std::overflow_error("file offset exceeds the platform off_t range");
    }
}

} // namespace

File File::open_flags(const std::filesystem::path& path, int flags, const char* what) {
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags | O_CLOEXEC, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) fail(what, path, errno);
    return File(fd, path);
}

File File::open_read(const std::filesystem::path& path) { return open_flags(path, O_RDONLY, "cannot open file for reading"); }
File File::open_read_write(const std::filesystem::path& path) { return open_flags(path, O_RDWR | O_CREAT, "cannot open file for writing"); }
File File::create_exclusive(const std::filesystem::path& path) {
    return open_flags(path, O_RDWR | O_CREAT | O_EXCL, "cannot create file (exclusive)");
}
File File::create_truncate(const std::filesystem::path& path) {
    return open_flags(path, O_RDWR | O_CREAT | O_TRUNC, "cannot create file");
}

File::~File() {
    if (fd_ >= 0) (void)::close(fd_);
}

File::File(File&& other) noexcept : fd_(other.fd_), path_(std::move(other.path_)) { other.fd_ = -1; }

File& File::operator=(File&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) (void)::close(fd_);
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
    }
    return *this;
}

void File::close() {
    if (fd_ < 0) return;
    const int fd = fd_;
    fd_ = -1;
    if (::close(fd) != 0 && errno != EINTR) fail("close failed", path_, errno);
}

void File::pread_exact(void* destination, std::size_t bytes, std::uint64_t offset) const {
    if (fd_ < 0) throw std::logic_error("pread on a closed file");
    check_offset(offset, bytes);
    auto* out = static_cast<std::byte*>(destination);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t got = ::pread(fd_, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            fail("pread failed", path_, errno);
        }
        if (got == 0) throw std::runtime_error("unexpected end of file: " + path_.string());
        done += static_cast<std::size_t>(got);
    }
}

void File::pwrite_exact(const void* source, std::size_t bytes, std::uint64_t offset) {
    if (fd_ < 0) throw std::logic_error("pwrite on a closed file");
    check_offset(offset, bytes);
    const auto* in = static_cast<const std::byte*>(source);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t put = ::pwrite(fd_, in + done, bytes - done, static_cast<off_t>(offset + done));
        if (put < 0) {
            if (errno == EINTR) continue;
            fail("pwrite failed", path_, errno);
        }
        done += static_cast<std::size_t>(put);
    }
}

void File::sync() {
    if (fd_ < 0) throw std::logic_error("fsync on a closed file");
    if (::fsync(fd_) != 0) fail("fsync failed", path_, errno);
}

void File::sync_data() {
    if (fd_ < 0) throw std::logic_error("fdatasync on a closed file");
    if (::fdatasync(fd_) != 0) fail("fdatasync failed", path_, errno);
}

void File::truncate(std::uint64_t size) {
    check_offset(size, 0);
    if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) fail("ftruncate failed", path_, errno);
}

void File::advise_dontneed() const noexcept {
    if (fd_ >= 0) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

std::uint64_t File::size() const {
    struct stat status {};
    if (::fstat(fd_, &status) != 0) fail("fstat failed", path_, errno);
    return static_cast<std::uint64_t>(status.st_size);
}

void sync_directory(const std::filesystem::path& directory) {
    const auto target = directory.empty() ? std::filesystem::path(".") : directory;
    const int fd = ::open(target.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) fail("cannot open directory for fsync", target, errno);
    const int result = ::fsync(fd);
    const int error = errno;
    (void)::close(fd);
    if (result != 0) fail("directory fsync failed", target, error);
}

void publish_file(const std::filesystem::path& temporary,
                  const std::filesystem::path& destination,
                  bool replace_existing) {
    {
        File file = File::open_read(temporary);
        file.sync();
    }
    if (replace_existing) {
        if (::rename(temporary.c_str(), destination.c_str()) != 0) fail("rename failed", destination, errno);
    } else {
#if defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_NOREPLACE)
        const long result = ::syscall(SYS_renameat2, AT_FDCWD, temporary.c_str(), AT_FDCWD,
                                      destination.c_str(), RENAME_NOREPLACE);
        if (result != 0) {
            const int error = errno;
            if (error != EINVAL && error != ENOSYS) fail("rename (no-replace) failed", destination, error);
            // Filesystem without RENAME_NOREPLACE: link() refuses existing targets.
            if (::link(temporary.c_str(), destination.c_str()) != 0) fail("link (no-replace) failed", destination, errno);
            (void)::unlink(temporary.c_str());
        }
#else
        if (::link(temporary.c_str(), destination.c_str()) != 0) fail("link (no-replace) failed", destination, errno);
        (void)::unlink(temporary.c_str());
#endif
    }
    sync_directory(destination.parent_path());
}

void write_file_atomic(const std::filesystem::path& destination, std::span<const std::byte> bytes) {
    auto temporary = destination;
    temporary += ".tmp";
    {
        File file = File::create_truncate(temporary);
        file.pwrite_exact(bytes.data(), bytes.size(), 0);
        file.sync();
    }
    publish_file(temporary, destination, true);
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    File file = File::open_read(path);
    const std::uint64_t size = file.size();
    if (size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::length_error("file too large to read into memory");
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) file.pread_exact(bytes.data(), bytes.size(), 0);
    return bytes;
}

BufferedWriter::BufferedWriter(File file, std::size_t buffer_bytes, std::uint64_t start_offset)
    : file_(std::move(file)), buffer_(std::max<std::size_t>(buffer_bytes, 4096)), offset_(start_offset) {}

void BufferedWriter::write(const void* data, std::size_t bytes) {
    const auto* in = static_cast<const std::byte*>(data);
    crc_ = crc32c(crc_, in, bytes);
    written_ += bytes;
    while (bytes > 0) {
        if (used_ == 0 && bytes >= buffer_.size()) {
            // Large write: bypass the buffer.
            file_.pwrite_exact(in, bytes, offset_);
            offset_ += bytes;
            return;
        }
        const std::size_t take = std::min(bytes, buffer_.size() - used_);
        std::memcpy(buffer_.data() + used_, in, take);
        used_ += take;
        in += take;
        bytes -= take;
        if (used_ == buffer_.size()) flush();
    }
}

void BufferedWriter::flush() {
    if (used_ == 0) return;
    file_.pwrite_exact(buffer_.data(), used_, offset_);
    offset_ += used_;
    used_ = 0;
}

std::uint32_t BufferedWriter::finish(bool sync_to_disk) {
    flush();
    if (sync_to_disk) file_.sync();
    file_.close();
    std::vector<std::byte>().swap(buffer_);
    return crc_;
}

BufferedReader::BufferedReader(File file, std::size_t buffer_bytes, std::uint64_t start_offset, std::uint64_t end_offset)
    : file_(std::move(file)), buffer_(std::max<std::size_t>(buffer_bytes, 4096)), file_offset_(start_offset) {
    limit_ = std::min(end_offset, file_.size());
    if (file_offset_ > limit_) throw std::out_of_range("reader start offset beyond end of file");
}

void BufferedReader::refill() {
    const std::uint64_t remaining = limit_ - file_offset_;
    const auto chunk = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffer_.size()));
    if (chunk > 0) file_.pread_exact(buffer_.data(), chunk, file_offset_);
    file_offset_ += chunk;
    begin_ = 0;
    end_ = chunk;
}

bool BufferedReader::read(void* destination, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    std::size_t done = 0;
    while (done < bytes) {
        if (begin_ == end_) {
            refill();
            if (begin_ == end_) {
                if (done == 0) return false;
                throw std::runtime_error("truncated record in " + file_.path().string());
            }
        }
        const std::size_t take = std::min(bytes - done, end_ - begin_);
        std::memcpy(out + done, buffer_.data() + begin_, take);
        begin_ += take;
        done += take;
    }
    position_ += bytes;
    return true;
}

FileDigest digest_file(const std::filesystem::path& path, std::size_t buffer_bytes) {
    File file = File::open_read(path);
    FileDigest digest;
    digest.size = file.size();
    std::vector<std::byte> buffer(std::max<std::size_t>(buffer_bytes, 4096));
    for (std::uint64_t offset = 0; offset < digest.size;) {
        const auto chunk = static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), digest.size - offset));
        file.pread_exact(buffer.data(), chunk, offset);
        digest.crc = crc32c(digest.crc, buffer.data(), chunk);
        offset += chunk;
    }
    return digest;
}

MappedFile MappedFile::open(const std::filesystem::path& path) {
    File file = File::open_read(path);
    MappedFile mapped;
    mapped.size_ = static_cast<std::size_t>(file.size());
    if (mapped.size_ == 0) return mapped;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open file for mapping", path, errno);
    void* address = ::mmap(nullptr, mapped.size_, PROT_READ, MAP_SHARED, fd, 0);
    const int error = errno;
    (void)::close(fd);
    if (address == MAP_FAILED) fail("mmap failed", path, error);
    mapped.data_ = static_cast<const std::byte*>(address);
    return mapped;
}

MappedFile::~MappedFile() {
    if (data_ != nullptr) (void)::munmap(const_cast<std::byte*>(data_), size_);
}

MappedFile::MappedFile(MappedFile&& other) noexcept : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) (void)::munmap(const_cast<std::byte*>(data_), size_);
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

FileLock FileLock::acquire(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) fail("cannot open lock file", path, errno);
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int error = errno;
        (void)::close(fd);
        if (error == EWOULDBLOCK) {
            throw std::runtime_error("database is locked by another process: " + path.string());
        }
        fail("flock failed", path, error);
    }
    FileLock lock;
    lock.fd_ = fd;
    return lock;
}

FileLock::~FileLock() {
    if (fd_ >= 0) (void)::close(fd_); // Closing releases the flock.
}

FileLock::FileLock(FileLock&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }

FileLock& FileLock::operator=(FileLock&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) (void)::close(fd_);
        fd_ = other.fd_;
        other.fd_ = -1;
    }
    return *this;
}

namespace {
std::atomic<FaultHandler> g_fault_handler{nullptr};
}

void set_fault_handler(FaultHandler handler) noexcept { g_fault_handler.store(handler, std::memory_order_release); }

void fault_point(const char* point) {
    if (const FaultHandler handler = g_fault_handler.load(std::memory_order_acquire); handler != nullptr) handler(point);
}

} // namespace vectorforge::io
