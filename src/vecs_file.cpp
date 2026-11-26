#include "vectorforge/vecs_file.hpp"

#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vectorforge {
namespace {

static_assert(std::endian::native == std::endian::little,
              "vecs files are little-endian; big-endian hosts are not supported");

std::size_t element_bytes(VecsFormat format) noexcept {
    return format == VecsFormat::bvecs ? 1U : 4U;
}

} // namespace

struct VecsFile::Impl {
    int fd = -1;
    const std::byte* data = nullptr;
    std::size_t size = 0;
    std::size_t rows = 0;
    std::size_t dimension = 0;
    std::size_t record = 0;
    VecsFormat format = VecsFormat::fvecs;

    ~Impl() {
        if (data != nullptr) (void)::munmap(const_cast<std::byte*>(data), size);
        if (fd >= 0) (void)::close(fd);
    }

    [[nodiscard]] const std::byte* record_at(std::size_t row) const noexcept {
        return data + row * record;
    }
};

VecsFile::VecsFile() noexcept = default;
VecsFile::~VecsFile() = default;
VecsFile::VecsFile(VecsFile&&) noexcept = default;
VecsFile& VecsFile::operator=(VecsFile&&) noexcept = default;
VecsFile::VecsFile(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

VecsFile VecsFile::open(const std::filesystem::path& path) {
    const auto extension = path.extension().string();
    if (extension == ".fvecs") return open(path, VecsFormat::fvecs);
    if (extension == ".ivecs") return open(path, VecsFormat::ivecs);
    if (extension == ".bvecs") return open(path, VecsFormat::bvecs);
    throw std::invalid_argument("cannot infer vecs format from extension: " + path.string());
}

VecsFile VecsFile::open(const std::filesystem::path& path, VecsFormat format) {
    auto impl = std::make_unique<Impl>();
    impl->format = format;
    impl->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl->fd < 0) {
        throw std::system_error(errno, std::generic_category(), "cannot open vecs file " + path.string());
    }
    struct stat status {};
    if (::fstat(impl->fd, &status) != 0) {
        throw std::system_error(errno, std::generic_category(), "cannot stat vecs file");
    }
    if (status.st_size < 4) throw std::runtime_error("vecs file is empty or truncated: " + path.string());
    if (static_cast<std::uintmax_t>(status.st_size) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("vecs file exceeds the address space");
    }
    impl->size = static_cast<std::size_t>(status.st_size);
    void* mapped = ::mmap(nullptr, impl->size, PROT_READ, MAP_SHARED, impl->fd, 0);
    if (mapped == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "cannot mmap vecs file");
    impl->data = static_cast<const std::byte*>(mapped);

    std::int32_t dimension = 0;
    std::memcpy(&dimension, impl->data, sizeof(dimension));
    if (dimension <= 0 || dimension > (1 << 20)) {
        throw std::runtime_error("vecs file has an invalid first dimension header");
    }
    impl->dimension = static_cast<std::size_t>(dimension);
    impl->record = 4U + impl->dimension * element_bytes(format);
    if (impl->size % impl->record != 0) {
        throw std::runtime_error("vecs file size is not a multiple of its record size (truncated or wrong format)");
    }
    impl->rows = impl->size / impl->record;
    return VecsFile(std::move(impl));
}

void VecsFile::validate_headers() const {
    if (!impl_) throw std::logic_error("vecs file is not open");
    for (std::size_t row = 0; row < impl_->rows; ++row) {
        std::int32_t dimension = 0;
        std::memcpy(&dimension, impl_->record_at(row), sizeof(dimension));
        if (dimension < 0 || static_cast<std::size_t>(dimension) != impl_->dimension) {
            throw std::runtime_error("vecs record " + std::to_string(row) + " has an inconsistent dimension header");
        }
    }
}

std::size_t VecsFile::rows() const noexcept { return impl_ ? impl_->rows : 0; }
std::size_t VecsFile::dimension() const noexcept { return impl_ ? impl_->dimension : 0; }
VecsFormat VecsFile::format() const noexcept { return impl_ ? impl_->format : VecsFormat::fvecs; }
std::size_t VecsFile::record_bytes() const noexcept { return impl_ ? impl_->record : 0; }

void VecsFile::read_rows(std::size_t begin, std::size_t count, std::span<float> out) const {
    if (!impl_) throw std::logic_error("vecs file is not open");
    if (begin > impl_->rows || count > impl_->rows - begin) throw std::out_of_range("vecs row range out of bounds");
    if (out.size() != count * impl_->dimension) throw std::invalid_argument("output span must hold count * dimension floats");
    const std::size_t dim = impl_->dimension;
    for (std::size_t i = 0; i < count; ++i) {
        const std::byte* record = impl_->record_at(begin + i);
        std::int32_t header = 0;
        std::memcpy(&header, record, sizeof(header));
        if (header < 0 || static_cast<std::size_t>(header) != dim) {
            throw std::runtime_error("vecs record has an inconsistent dimension header");
        }
        const std::byte* payload = record + 4;
        float* destination = out.data() + i * dim;
        switch (impl_->format) {
            case VecsFormat::fvecs:
                std::memcpy(destination, payload, dim * sizeof(float));
                break;
            case VecsFormat::bvecs:
                for (std::size_t d = 0; d < dim; ++d) {
                    destination[d] = static_cast<float>(std::to_integer<unsigned>(payload[d]));
                }
                break;
            case VecsFormat::ivecs:
                for (std::size_t d = 0; d < dim; ++d) {
                    std::int32_t value = 0;
                    std::memcpy(&value, payload + d * 4, sizeof(value));
                    destination[d] = static_cast<float>(value);
                }
                break;
        }
    }
}

std::span<const std::int32_t> VecsFile::int_row(std::size_t row) const {
    if (!impl_) throw std::logic_error("vecs file is not open");
    if (impl_->format != VecsFormat::ivecs) throw std::logic_error("int_row requires an ivecs file");
    if (row >= impl_->rows) throw std::out_of_range("vecs row out of range");
    // Records start at 4-byte aligned offsets (record size is a multiple of 4).
    const auto* values = reinterpret_cast<const std::int32_t*>(impl_->record_at(row) + 4);
    return {values, impl_->dimension};
}

void VecsFile::advise_sequential() const noexcept {
    if (impl_ && impl_->data != nullptr) {
        (void)::madvise(const_cast<std::byte*>(impl_->data), impl_->size, MADV_SEQUENTIAL);
    }
}

void VecsFile::evict_from_page_cache() const noexcept {
    if (impl_ && impl_->fd >= 0) {
        (void)::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
}

} // namespace vectorforge
