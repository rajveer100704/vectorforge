#include "wal.hpp"

#include "vectorforge/io/crc32c.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace vectorforge::db {
namespace {

constexpr std::array<char, 8> kMagic{'V', 'F', 'W', 'A', 'L', '0', '1', '\0'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kMaxRecordBytes = 1U << 30U;

template <typename T>
void put(std::vector<std::byte>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
T get(const std::byte* data) {
    T value;
    std::memcpy(&value, data, sizeof(T));
    return value;
}

} // namespace

WalWriter WalWriter::create(const std::filesystem::path& path, std::uint64_t sequence, std::size_t dimension,
                            std::uint64_t start_lsn) {
    WalWriter writer;
    writer.path_ = path;
    writer.sequence_ = sequence;
    writer.dimension_ = dimension;
    writer.file_ = io::File::create_exclusive(path);
    std::vector<std::byte> header;
    header.insert(header.end(), reinterpret_cast<const std::byte*>(kMagic.data()),
                  reinterpret_cast<const std::byte*>(kMagic.data()) + kMagic.size());
    put(header, kVersion);
    put(header, static_cast<std::uint32_t>(dimension));
    put(header, sequence);
    put(header, start_lsn);
    put(header, io::crc32c(0, header.data(), header.size()));
    put(header, std::uint32_t{0});
    writer.file_.pwrite_exact(header.data(), header.size(), 0);
    writer.file_.sync();
    io::sync_directory(path.parent_path());
    writer.offset_ = header.size();
    return writer;
}

void WalWriter::append(const WriteBatch& batch, std::uint64_t first_lsn) {
    const std::size_t start = pending_.size();
    put(pending_, std::uint32_t{0}); // crc placeholder
    put(pending_, std::uint32_t{0}); // len placeholder
    const std::size_t body = pending_.size();
    put(pending_, first_lsn);
    put(pending_, static_cast<std::uint32_t>(batch.size()));
    std::size_t vector_index = 0;
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const std::uint8_t kind = batch.kinds()[i];
        put(pending_, kind);
        put(pending_, batch.ids()[i]);
        if (kind == WriteBatch::kUpsert) {
            const auto* bytes = reinterpret_cast<const std::byte*>(batch.vectors().data() + vector_index * dimension_);
            pending_.insert(pending_.end(), bytes, bytes + dimension_ * sizeof(float));
            ++vector_index;
        }
    }
    const std::size_t length = pending_.size() - body;
    if (length > kMaxRecordBytes) throw std::length_error("write batch exceeds the WAL record size limit");
    const auto length32 = static_cast<std::uint32_t>(length);
    std::memcpy(pending_.data() + start + 4, &length32, 4);
    const std::uint32_t crc = io::crc32c(0, pending_.data() + start + 4, length + 4);
    std::memcpy(pending_.data() + start, &crc, 4);
}

void WalWriter::commit(bool sync) {
    if (!pending_.empty()) {
        io::fault_point("wal:before_write");
        file_.pwrite_exact(pending_.data(), pending_.size(), offset_);
        offset_ += pending_.size();
        pending_.clear();
        io::fault_point("wal:after_write");
    }
    if (sync) {
        file_.sync_data();
        io::fault_point("wal:after_sync");
    }
}

WalReadResult read_wal(const std::filesystem::path& path, std::size_t dimension, bool allow_invalid_tail,
                       const std::function<void(std::uint64_t, const WriteBatch&)>& apply) {
    const auto bytes = io::read_file(path);
    WalReadResult result;
    result.file_bytes = bytes.size();
    const auto invalid = [&](std::uint64_t offset, const std::string& reason) {
        if (!allow_invalid_tail) {
            throw std::runtime_error("WAL corruption in " + path.string() + " at offset " + std::to_string(offset) +
                                     ": " + reason);
        }
        result.invalid_tail = true;
        result.valid_bytes = offset;
    };
    if (bytes.size() < kWalHeaderBytes ||
        std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0 ||
        get<std::uint32_t>(bytes.data() + 32) != io::crc32c(0, bytes.data(), 32)) {
        // A header that never became durable can only belong to a WAL created
        // just before a crash, i.e. the newest file; it holds no records.
        invalid(0, "invalid WAL header");
        return result;
    }
    if (get<std::uint32_t>(bytes.data() + 8) != kVersion) throw std::runtime_error("unsupported WAL version: " + path.string());
    if (get<std::uint32_t>(bytes.data() + 12) != dimension) throw std::runtime_error("WAL dimension mismatch: " + path.string());
    result.sequence = get<std::uint64_t>(bytes.data() + 16);
    result.start_lsn = get<std::uint64_t>(bytes.data() + 24);

    std::uint64_t offset = kWalHeaderBytes;
    WriteBatch batch(dimension);
    while (offset < bytes.size()) {
        if (bytes.size() - offset < 8) { invalid(offset, "truncated record header"); return result; }
        const auto crc = get<std::uint32_t>(bytes.data() + offset);
        const auto length = get<std::uint32_t>(bytes.data() + offset + 4);
        if (length < 12 || length > kMaxRecordBytes || length > bytes.size() - offset - 8) {
            invalid(offset, "truncated or oversized record");
            return result;
        }
        if (io::crc32c(0, bytes.data() + offset + 4, static_cast<std::size_t>(length) + 4) != crc) {
            invalid(offset, "record checksum mismatch");
            return result;
        }
        const std::byte* body = bytes.data() + offset + 8;
        const auto first_lsn = get<std::uint64_t>(body);
        const auto count = get<std::uint32_t>(body + 8);
        std::size_t cursor = 12;
        batch.clear();
        bool well_formed = true;
        for (std::uint32_t i = 0; i < count && well_formed; ++i) {
            if (cursor + 9 > length) { well_formed = false; break; }
            const auto kind = get<std::uint8_t>(body + cursor);
            const auto id = get<std::uint64_t>(body + cursor + 1);
            cursor += 9;
            if (kind == WriteBatch::kUpsert) {
                if (cursor + dimension * sizeof(float) > length) { well_formed = false; break; }
                std::vector<float> vector(dimension);
                std::memcpy(vector.data(), body + cursor, dimension * sizeof(float));
                cursor += dimension * sizeof(float);
                batch.upsert(id, vector);
            } else if (kind == WriteBatch::kRemove) {
                batch.remove(id);
            } else {
                well_formed = false;
            }
        }
        if (!well_formed || cursor != length) {
            // CRC matched but content is malformed: never a torn write.
            throw std::runtime_error("malformed WAL record in " + path.string() + " at offset " + std::to_string(offset));
        }
        apply(first_lsn, batch);
        ++result.records;
        offset += 8 + static_cast<std::uint64_t>(length);
        result.valid_bytes = offset;
    }
    result.valid_bytes = offset;
    return result;
}

} // namespace vectorforge::db
