#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace vectorforge {

// TEXMEX "vecs" formats (SIFT1M, GIST1M, BIGANN). Every record is a
// little-endian int32 dimension followed by `dimension` elements:
//   fvecs: float32   ivecs: int32   bvecs: uint8
enum class VecsFormat { fvecs, ivecs, bvecs };

// Read-only, memory-mapped vecs file. Nothing is copied at open; rows are
// decoded on demand, so arbitrarily large files can be streamed with bounded
// memory. open() checks that the file size is an exact multiple of the record
// size implied by the first header; validate_headers() additionally verifies
// every record header (an O(rows) integrity scan).
class VecsFile {
public:
    VecsFile() noexcept;
    ~VecsFile();
    VecsFile(VecsFile&&) noexcept;
    VecsFile& operator=(VecsFile&&) noexcept;
    VecsFile(const VecsFile&) = delete;
    VecsFile& operator=(const VecsFile&) = delete;

    [[nodiscard]] static VecsFile open(const std::filesystem::path& path, VecsFormat format);
    // Infers the format from the extension (.fvecs/.ivecs/.bvecs).
    [[nodiscard]] static VecsFile open(const std::filesystem::path& path);

    void validate_headers() const;

    [[nodiscard]] std::size_t rows() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] VecsFormat format() const noexcept;
    [[nodiscard]] std::size_t record_bytes() const noexcept;

    // Decode rows [begin, begin + count) into `out` (count * dimension floats).
    // fvecs is copied, bvecs is widened, ivecs is converted.
    void read_rows(std::size_t begin, std::size_t count, std::span<float> out) const;
    // Integer view of an ivecs row (zero-copy). Throws for other formats.
    [[nodiscard]] std::span<const std::int32_t> int_row(std::size_t row) const;

    // Advise the kernel that rows will be read sequentially / are no longer needed.
    void advise_sequential() const noexcept;
    void evict_from_page_cache() const noexcept;

private:
    struct Impl;
    explicit VecsFile(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

} // namespace vectorforge
