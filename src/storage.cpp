#include "vectorforge/storage.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vectorforge::storage {
namespace {

constexpr std::array<char, 8> kMagic{'V', 'F', 'O', 'R', 'G', 'E', '1', '\0'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint64_t kMaxLoadVectors = 2'000'000'000ULL;

void write_bytes(std::ostream& out, const char* data, std::size_t size) {
    out.write(data, static_cast<std::streamsize>(size));
    if (!out) throw std::runtime_error("failed while writing index file");
}

void read_bytes(std::istream& in, char* data, std::size_t size) {
    in.read(data, static_cast<std::streamsize>(size));
    if (in.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("index file is truncated or unreadable");
    }
}

void write_u32(std::ostream& out, std::uint32_t value) {
    std::array<char, 4> bytes{};
    for (unsigned i = 0; i < 4; ++i) {
        bytes[i] = static_cast<char>((value >> (i * 8U)) & 0xFFU);
    }
    write_bytes(out, bytes.data(), bytes.size());
}

void write_u64(std::ostream& out, std::uint64_t value) {
    std::array<char, 8> bytes{};
    for (unsigned i = 0; i < 8; ++i) {
        bytes[i] = static_cast<char>((value >> (i * 8U)) & 0xFFULL);
    }
    write_bytes(out, bytes.data(), bytes.size());
}

std::uint32_t read_u32(std::istream& in) {
    std::array<unsigned char, 4> bytes{};
    read_bytes(in, reinterpret_cast<char*>(bytes.data()), bytes.size());
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(bytes[i]) << (i * 8U);
    return value;
}

std::uint64_t read_u64(std::istream& in) {
    std::array<unsigned char, 8> bytes{};
    read_bytes(in, reinterpret_cast<char*>(bytes.data()), bytes.size());
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[i]) << (i * 8U);
    return value;
}

} // namespace

void save_index(const FlatIndex& index, const std::filesystem::path& path) {
    if (path.empty()) throw std::invalid_argument("index path cannot be empty");
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());

    auto temporary = path;
    temporary += ".tmp";
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot open temporary index file for writing");

        write_bytes(out, kMagic.data(), kMagic.size());
        write_u32(out, kFormatVersion);
        write_u32(out, static_cast<std::uint32_t>(index.dimension()));
        write_u32(out, static_cast<std::uint32_t>(index.metric()));
        write_u64(out, static_cast<std::uint64_t>(index.size()));

        // Version 1 stores each record as uint64 ID followed by dimension FP32 values.
        // Floats are serialized by their IEEE-754 bit representation in little-endian order.
        const auto& ids = index.ids();
        const auto& vectors = index.raw_vectors();
        for (std::size_t row = 0; row < index.size(); ++row) {
            write_u64(out, ids[row]);
            for (std::size_t d = 0; d < index.dimension(); ++d) {
                write_u32(out, std::bit_cast<std::uint32_t>(vectors[row * index.dimension() + d]));
            }
        }
        out.flush();
        if (!out) throw std::runtime_error("failed to flush index file");
        out.close();
        if (!out) throw std::runtime_error("failed to close index file");

        std::error_code ec;
        std::filesystem::rename(temporary, path, ec);
        if (ec) throw std::filesystem::filesystem_error("atomic index rename failed", temporary, path, ec);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

FlatIndex load_index(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open index file: " + path.string());

    std::array<char, 8> magic{};
    read_bytes(in, magic.data(), magic.size());
    if (magic != kMagic) throw std::runtime_error("invalid VectorForge index magic");

    const std::uint32_t version = read_u32(in);
    if (version != kFormatVersion) throw std::runtime_error("unsupported VectorForge index version");
    const std::uint32_t dimension = read_u32(in);
    const std::uint32_t metric_value = read_u32(in);
    const std::uint64_t count = read_u64(in);

    if (dimension == 0) throw std::runtime_error("invalid zero dimension in index file");
    if (metric_value > static_cast<std::uint32_t>(Metric::cosine)) {
        throw std::runtime_error("unsupported metric in index file");
    }
    if (count > kMaxLoadVectors) throw std::runtime_error("index declares an unreasonable vector count");
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / dimension / sizeof(float))) {
        throw std::runtime_error("index size overflows addressable memory");
    }

    // Validate the declared file length before allocating or decoding records.
    // This catches truncated files and trailing bytes from interrupted/corrupt writes.
    constexpr std::uint64_t header_bytes = 8ULL + 4ULL + 4ULL + 4ULL + 8ULL;
    const std::uint64_t record_bytes = 8ULL + static_cast<std::uint64_t>(dimension) * 4ULL;
    if (count > (std::numeric_limits<std::uint64_t>::max() - header_bytes) / record_bytes) {
        throw std::runtime_error("declared index file size overflows the format limit");
    }
    const std::uint64_t expected_bytes = header_bytes + count * record_bytes;
    std::error_code size_error;
    const std::uint64_t actual_bytes = std::filesystem::file_size(path, size_error);
    if (size_error) throw std::runtime_error("cannot determine index file size: " + size_error.message());
    if (actual_bytes != expected_bytes) {
        throw std::runtime_error("index file size does not match its header");
    }

    FlatIndex index(dimension, static_cast<Metric>(metric_value));
    std::vector<float> vector(dimension);
    for (std::uint64_t row = 0; row < count; ++row) {
        const std::uint64_t id = read_u64(in);
        for (std::uint32_t d = 0; d < dimension; ++d) {
            const std::uint32_t bits = read_u32(in);
            vector[d] = std::bit_cast<float>(bits);
        }
        index.insert(id, vector);
    }

    char trailing{};
    if (in.read(&trailing, 1)) throw std::runtime_error("unexpected trailing data in index file");
    return index;
}

} // namespace vectorforge::storage

namespace vectorforge {

void FlatIndex::save(const std::filesystem::path& path) const {
    storage::save_index(*this, path);
}

FlatIndex FlatIndex::load(const std::filesystem::path& path) {
    return storage::load_index(path);
}

} // namespace vectorforge
