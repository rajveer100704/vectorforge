#include "vectorforge/segment.hpp"
#include "vectorforge/io/file.hpp"

#include <algorithm>
#include <cerrno>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vectorforge {
namespace {

constexpr std::array<char, 8> kSegmentMagic{'V','F','S','E','G','0','1','\0'};
constexpr std::uint32_t kSegmentVersion = 1;
constexpr std::uint64_t kHeaderBytes = 128;
constexpr std::uint64_t kAlignment = 64;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct SegmentHeader {
    char magic[8]{};
    std::uint32_t version{};
    std::uint32_t metric{};
    std::uint32_t dimension{};
    std::uint32_t flags{};
    std::uint64_t rows{};
    std::uint64_t records_offset{};
    std::uint64_t record_stride{};
    std::uint64_t file_size{};
    std::uint64_t payload_checksum{};
    std::uint64_t header_checksum{};
    std::uint8_t reserved[56]{};
};
static_assert(sizeof(SegmentHeader) == kHeaderBytes);
static_assert(std::is_trivially_copyable_v<SegmentHeader>);
static_assert(std::endian::native == std::endian::little,
              "VectorForge segment format currently requires a little-endian host");

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error(std::string("overflow computing ") + what);
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error(std::string("overflow computing ") + what);
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value) {
    const auto remainder = value % kAlignment;
    return remainder == 0 ? value : checked_add(value, kAlignment - remainder, "record alignment");
}

std::uint64_t hash_bytes(std::uint64_t hash, const std::byte* data, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<unsigned char>(data[i]));
        hash *= kFnvPrime;
    }
    return hash;
}

std::uint64_t header_checksum(SegmentHeader header) noexcept {
    header.header_checksum = 0;
    return hash_bytes(kFnvOffset, reinterpret_cast<const std::byte*>(&header), sizeof(header));
}

std::uint64_t expected_stride(std::uint32_t dimension) {
    const auto bytes = checked_add(16, checked_mul(dimension, sizeof(float), "vector record bytes"),
                                   "vector record bytes");
    return align_up(bytes);
}

void write_exact(std::ofstream& out, const char* data, std::size_t bytes) {
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::overflow_error("segment write exceeds stream size limit");
    }
    out.write(data, static_cast<std::streamsize>(bytes));
    if (!out) throw std::runtime_error("failed writing VectorForge segment");
}

} // namespace

struct VectorSegmentWriter::Impl {
    std::filesystem::path final_path;
    std::filesystem::path temporary_path;
    std::ofstream output;
    std::size_t dimension{};
    Metric metric{Metric::cosine};
    std::size_t configured_buffer_rows{};
    std::uint64_t stride{};
    std::uint64_t rows{};
    std::uint64_t payload_hash{kFnvOffset};
    bool is_finalized{false};
    std::vector<std::byte> staging;

    ~Impl() {
        if (output.is_open()) output.close();
        if (!is_finalized && !temporary_path.empty()) {
            std::error_code ignored;
            std::filesystem::remove(temporary_path, ignored);
        }
    }
};

VectorSegmentWriter::VectorSegmentWriter(const std::filesystem::path& path,
                                         std::size_t dimension,
                                         Metric metric,
                                         std::size_t buffer_rows)
    : impl_(std::make_unique<Impl>()) {
    if (path.empty()) throw std::invalid_argument("segment path cannot be empty");
    if (dimension == 0 || dimension > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("segment dimension must fit a non-zero uint32 value");
    }
    if (metric != Metric::l2 && metric != Metric::cosine) {
        throw std::invalid_argument("unsupported segment metric");
    }
    if (buffer_rows == 0) throw std::invalid_argument("buffer_rows must be greater than zero");
    if (std::filesystem::exists(path)) {
        throw std::filesystem::filesystem_error("refusing to overwrite an existing immutable segment",
                                                path, std::make_error_code(std::errc::file_exists));
    }

    impl_->final_path = path;
    impl_->temporary_path = path;
    impl_->temporary_path += ".tmp";
    impl_->dimension = dimension;
    impl_->metric = metric;
    impl_->configured_buffer_rows = buffer_rows;
    impl_->stride = expected_stride(static_cast<std::uint32_t>(dimension));

    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    if (std::filesystem::exists(impl_->temporary_path)) {
        throw std::filesystem::filesystem_error("temporary segment path already exists",
                                                impl_->temporary_path,
                                                std::make_error_code(std::errc::file_exists));
    }
    impl_->output.open(impl_->temporary_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!impl_->output) throw std::runtime_error("cannot create temporary VectorForge segment");

    SegmentHeader placeholder{};
    placeholder.magic[0] = 'V';
    write_exact(impl_->output, reinterpret_cast<const char*>(&placeholder), sizeof(placeholder));

    const auto max_size = std::numeric_limits<std::size_t>::max();
    if (impl_->stride > max_size / buffer_rows) {
        throw std::length_error("configured segment staging buffer exceeds addressable memory");
    }
    impl_->staging.resize(static_cast<std::size_t>(impl_->stride) * buffer_rows);
}

VectorSegmentWriter::~VectorSegmentWriter() = default;

void VectorSegmentWriter::append(std::span<const std::uint64_t> ids,
                                 std::span<const float> flattened_vectors) {
    if (!impl_ || impl_->is_finalized) throw std::logic_error("cannot append to a finalized segment");
    if (ids.size() > std::numeric_limits<std::size_t>::max() / impl_->dimension ||
        flattened_vectors.size() != ids.size() * impl_->dimension) {
        throw std::invalid_argument("segment batch size must equal ids * dimension");
    }
    if (ids.size() > std::numeric_limits<std::uint64_t>::max() - impl_->rows) {
        throw std::overflow_error("segment row count overflow");
    }

    // Validate the whole batch before writing anything, so a rejected batch
    // leaves the segment unchanged (v0.10 wrote earlier chunks first).
    for (const float value : flattened_vectors) {
        if (!std::isfinite(value)) throw std::invalid_argument("segment vectors cannot contain NaN or infinity");
    }
    const auto stride = static_cast<std::size_t>(impl_->stride);
    std::vector<std::byte>& buffer = impl_->staging;
    const std::size_t capacity_rows = impl_->configured_buffer_rows;

    for (std::size_t base = 0; base < ids.size();) {
        const std::size_t chunk_rows = std::min(capacity_rows, ids.size() - base);
        const std::size_t bytes = chunk_rows * stride;
        std::fill(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(bytes), std::byte{0});

        for (std::size_t local = 0; local < chunk_rows; ++local) {
            const std::size_t row = base + local;
            const auto vector = flattened_vectors.subspan(row * impl_->dimension, impl_->dimension);
            double norm_squared = 0.0;
            for (const float value : vector) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("segment vectors cannot contain NaN or infinity");
                }
                norm_squared += static_cast<double>(value) * static_cast<double>(value);
            }
            const float norm = static_cast<float>(std::sqrt(norm_squared));
            std::byte* record = buffer.data() + local * stride;
            std::memcpy(record, &ids[row], sizeof(std::uint64_t));
            std::memcpy(record + 8, &norm, sizeof(float));
            const std::uint32_t reserved = 0;
            std::memcpy(record + 12, &reserved, sizeof(reserved));
            std::memcpy(record + 16, vector.data(), impl_->dimension * sizeof(float));
        }

        impl_->payload_hash = hash_bytes(impl_->payload_hash, buffer.data(), bytes);
        write_exact(impl_->output, reinterpret_cast<const char*>(buffer.data()), bytes);
        base += chunk_rows;
        impl_->rows += chunk_rows;
    }
}

void VectorSegmentWriter::finalize() {
    if (!impl_ || impl_->is_finalized) throw std::logic_error("segment has already been finalized");
    if (impl_->rows == 0) throw std::logic_error("cannot finalize an empty vector segment");

    const std::uint64_t file_size = checked_add(
        kHeaderBytes,
        checked_mul(impl_->rows, impl_->stride, "segment payload size"),
        "segment file size");
    SegmentHeader header{};
    std::copy(kSegmentMagic.begin(), kSegmentMagic.end(), header.magic);
    header.version = kSegmentVersion;
    header.metric = static_cast<std::uint32_t>(impl_->metric);
    header.dimension = static_cast<std::uint32_t>(impl_->dimension);
    header.rows = impl_->rows;
    header.records_offset = kHeaderBytes;
    header.record_stride = impl_->stride;
    header.file_size = file_size;
    header.payload_checksum = impl_->payload_hash;
    header.header_checksum = header_checksum(header);

    impl_->output.seekp(0, std::ios::beg);
    write_exact(impl_->output, reinterpret_cast<const char*>(&header), sizeof(header));
    impl_->output.flush();
    if (!impl_->output) throw std::runtime_error("failed to flush VectorForge segment");
    impl_->output.close();
    if (!impl_->output) throw std::runtime_error("failed to close VectorForge segment");

    // Durable, no-replace publication: fsync the file, rename only if the
    // destination does not exist (RENAME_NOREPLACE), fsync the directory.
    try {
        io::publish_file(impl_->temporary_path, impl_->final_path, false);
    } catch (const std::system_error& error) {
        throw std::filesystem::filesystem_error("failed to publish immutable segment",
                                                impl_->temporary_path, impl_->final_path, error.code());
    }
    impl_->is_finalized = true;
}

std::size_t VectorSegmentWriter::rows_written() const noexcept {
    return impl_ ? static_cast<std::size_t>(impl_->rows) : 0;
}
std::size_t VectorSegmentWriter::dimension() const noexcept { return impl_ ? impl_->dimension : 0; }
std::size_t VectorSegmentWriter::buffer_rows() const noexcept { return impl_ ? impl_->configured_buffer_rows : 0; }
bool VectorSegmentWriter::finalized() const noexcept { return impl_ && impl_->is_finalized; }

struct VectorSegment::Impl {
    SegmentHeader header{};
    const std::byte* data{};
    std::size_t mapped_size{};
    std::vector<std::byte> owned;
#if defined(__unix__) || defined(__APPLE__)
    int fd{-1};
#endif

    ~Impl() {
#if defined(__unix__) || defined(__APPLE__)
        if (data != nullptr && mapped_size > 0) {
            (void)::munmap(const_cast<std::byte*>(data), mapped_size);
        }
        if (fd >= 0) (void)::close(fd);
#endif
    }
};

VectorSegment::VectorSegment() noexcept = default;
VectorSegment::~VectorSegment() = default;
VectorSegment::VectorSegment(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
VectorSegment::VectorSegment(VectorSegment&&) noexcept = default;
VectorSegment& VectorSegment::operator=(VectorSegment&&) noexcept = default;

VectorSegment VectorSegment::open(const std::filesystem::path& path) {
    auto impl = std::make_unique<Impl>();
#if defined(__unix__) || defined(__APPLE__)
    impl->fd = ::open(path.c_str(), O_RDONLY);
    if (impl->fd < 0) throw std::system_error(errno, std::generic_category(), "cannot open vector segment");
    struct stat st{};
    if (::fstat(impl->fd, &st) != 0) throw std::system_error(errno, std::generic_category(), "cannot stat vector segment");
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) < kHeaderBytes) {
        throw std::runtime_error("vector segment is truncated");
    }
    if (static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("vector segment exceeds this process address space");
    }
    impl->mapped_size = static_cast<std::size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, impl->mapped_size, PROT_READ, MAP_PRIVATE, impl->fd, 0);
    if (mapped == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "cannot mmap vector segment");
    impl->data = static_cast<const std::byte*>(mapped);
#else
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open vector segment");
    const auto end = input.tellg();
    if (end < static_cast<std::streamoff>(kHeaderBytes)) throw std::runtime_error("vector segment is truncated");
    impl->owned.resize(static_cast<std::size_t>(end));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(impl->owned.data()), static_cast<std::streamsize>(impl->owned.size()));
    if (!input) throw std::runtime_error("cannot read vector segment");
    impl->mapped_size = impl->owned.size();
    impl->data = impl->owned.data();
#endif

    std::memcpy(&impl->header, impl->data, sizeof(SegmentHeader));
    const auto& h = impl->header;
    if (!std::equal(kSegmentMagic.begin(), kSegmentMagic.end(), h.magic)) {
        throw std::runtime_error("invalid VectorForge segment magic");
    }
    if (h.version != kSegmentVersion) throw std::runtime_error("unsupported VectorForge segment version");
    if (h.metric > static_cast<std::uint32_t>(Metric::cosine)) throw std::runtime_error("invalid segment metric");
    if (h.dimension == 0 || h.rows == 0) throw std::runtime_error("invalid empty segment metadata");
    if (h.header_checksum != header_checksum(h)) throw std::runtime_error("VectorForge segment header checksum mismatch");
    if (h.records_offset != kHeaderBytes || h.record_stride != expected_stride(h.dimension)) {
        throw std::runtime_error("invalid VectorForge segment record layout");
    }
    const std::uint64_t expected_size = checked_add(
        h.records_offset, checked_mul(h.rows, h.record_stride, "segment declared payload size"),
        "segment declared file size");
    if (h.file_size != expected_size || h.file_size != impl->mapped_size) {
        throw std::runtime_error("VectorForge segment file size does not match header");
    }
    return VectorSegment(std::move(impl));
}

void VectorSegment::validate_full() const {
    if (!impl_) throw std::logic_error("vector segment is not open");
    const auto& h = impl_->header;
    const auto* payload = impl_->data + h.records_offset;
    const std::uint64_t payload_bytes_u64 = checked_mul(h.rows, h.record_stride, "segment validation bytes");
    if (payload_bytes_u64 > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("segment payload cannot be addressed by this process");
    }
    const auto payload_bytes = static_cast<std::size_t>(payload_bytes_u64);
    const std::uint64_t actual_hash = hash_bytes(kFnvOffset, payload, payload_bytes);
    if (actual_hash != h.payload_checksum) throw std::runtime_error("VectorForge segment payload checksum mismatch");

    for (std::uint64_t row = 0; row < h.rows; ++row) {
        const std::byte* record = payload + static_cast<std::size_t>(row * h.record_stride);
        float stored_norm = 0.0F;
        std::memcpy(&stored_norm, record + 8, sizeof(float));
        if (!std::isfinite(stored_norm) || stored_norm < 0.0F) {
            throw std::runtime_error("VectorForge segment contains an invalid stored norm");
        }
        const auto* values = reinterpret_cast<const float*>(record + 16);
        double norm_squared = 0.0;
        for (std::uint32_t d = 0; d < h.dimension; ++d) {
            if (!std::isfinite(values[d])) throw std::runtime_error("VectorForge segment contains a non-finite vector value");
            norm_squared += static_cast<double>(values[d]) * static_cast<double>(values[d]);
        }
        const float expected_norm = static_cast<float>(std::sqrt(norm_squared));
        if (std::abs(expected_norm - stored_norm) > std::max(1e-5F, expected_norm * 1e-5F)) {
            throw std::runtime_error("VectorForge segment stored norm does not match vector payload");
        }
    }
}

bool VectorSegment::is_open() const noexcept { return static_cast<bool>(impl_); }
std::size_t VectorSegment::size() const noexcept { return impl_ ? static_cast<std::size_t>(impl_->header.rows) : 0; }
std::size_t VectorSegment::dimension() const noexcept { return impl_ ? impl_->header.dimension : 0; }
Metric VectorSegment::metric() const noexcept { return impl_ ? static_cast<Metric>(impl_->header.metric) : Metric::cosine; }
std::size_t VectorSegment::record_stride() const noexcept { return impl_ ? static_cast<std::size_t>(impl_->header.record_stride) : 0; }
std::size_t VectorSegment::mapped_bytes() const noexcept { return impl_ ? impl_->mapped_size : 0; }

std::uint64_t VectorSegment::id(std::size_t row) const {
    if (!impl_ || row >= size()) throw std::out_of_range("vector segment row is out of range");
    const std::byte* record = impl_->data + impl_->header.records_offset + row * impl_->header.record_stride;
    std::uint64_t value = 0;
    std::memcpy(&value, record, sizeof(value));
    return value;
}

float VectorSegment::norm(std::size_t row) const {
    if (!impl_ || row >= size()) throw std::out_of_range("vector segment row is out of range");
    const std::byte* record = impl_->data + impl_->header.records_offset + row * impl_->header.record_stride;
    float value = 0.0F;
    std::memcpy(&value, record + 8, sizeof(value));
    return value;
}

void VectorSegment::read_records(std::size_t begin, std::size_t count,
                                 std::span<std::uint64_t> ids, std::span<float> vectors) const {
    if (!impl_) throw std::logic_error("vector segment is not open");
    const auto& h = impl_->header;
    if (begin > h.rows || count > h.rows - begin) throw std::out_of_range("vector segment row range is out of range");
    if (!ids.empty() && ids.size() != count) throw std::invalid_argument("ids span must have count entries");
    if (!vectors.empty() && vectors.size() != count * h.dimension) {
        throw std::invalid_argument("vectors span must have count * dimension entries");
    }
    if (count == 0) return;
    const auto stride = static_cast<std::size_t>(h.record_stride);
    std::vector<std::byte> buffer(count * stride);
    const std::uint64_t offset = h.records_offset + static_cast<std::uint64_t>(begin) * h.record_stride;
#if defined(__unix__) || defined(__APPLE__)
    std::size_t done = 0;
    while (done < buffer.size()) {
        const ssize_t got = ::pread(impl_->fd, buffer.data() + done, buffer.size() - done,
                                    static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "pread vector segment");
        }
        if (got == 0) throw std::runtime_error("vector segment truncated during read");
        done += static_cast<std::size_t>(got);
    }
#else
    std::memcpy(buffer.data(), impl_->data + offset, buffer.size());
#endif
    for (std::size_t i = 0; i < count; ++i) {
        const std::byte* record = buffer.data() + i * stride;
        if (!ids.empty()) std::memcpy(&ids[i], record, sizeof(std::uint64_t));
        if (!vectors.empty()) std::memcpy(vectors.data() + i * h.dimension, record + 16, h.dimension * sizeof(float));
    }
}

std::uint64_t VectorSegment::payload_checksum() const noexcept {
    return impl_ ? impl_->header.payload_checksum : 0;
}

std::span<const float> VectorSegment::vector(std::size_t row) const {
    if (!impl_ || row >= size()) throw std::out_of_range("vector segment row is out of range");
    const std::byte* record = impl_->data + impl_->header.records_offset + row * impl_->header.record_stride;
    const auto* values = reinterpret_cast<const float*>(record + 16);
    return std::span<const float>(values, impl_->header.dimension);
}

} // namespace vectorforge
