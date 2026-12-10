#include "storage.hpp"

#include "vectorforge/io/crc32c.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vectorforge::db {
namespace {
constexpr std::array<char, 8> kDeleteMagic{'V', 'F', 'D', 'E', 'L', '0', '1', '\0'};
constexpr std::size_t kDeleteHeader = 32;
} // namespace

std::filesystem::path segment_file(const std::filesystem::path& dir, std::uint64_t id, const char* extension) {
    char name[64];
    std::snprintf(name, sizeof(name), "seg-%08llu.%s", static_cast<unsigned long long>(id), extension);
    return dir / "segments" / name;
}

std::filesystem::path delete_file(const std::filesystem::path& dir, std::uint64_t id, std::uint64_t generation) {
    char name[80];
    std::snprintf(name, sizeof(name), "seg-%08llu.del-%08llu", static_cast<unsigned long long>(id),
                  static_cast<unsigned long long>(generation));
    return dir / "segments" / name;
}

std::filesystem::path wal_file(const std::filesystem::path& dir, std::uint64_t sequence) {
    char name[64];
    std::snprintf(name, sizeof(name), "%08llu.wal", static_cast<unsigned long long>(sequence));
    return dir / "wal" / name;
}

bool to_stored(Metric metric, const float* raw, float* out, std::size_t dimension) noexcept {
    std::copy_n(raw, dimension, out);
    if (metric != Metric::cosine) return false;
    double norm_squared = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) norm_squared += static_cast<double>(raw[d]) * static_cast<double>(raw[d]);
    if (norm_squared <= 1e-30) return true;
    const double inverse = 1.0 / std::sqrt(norm_squared);
    for (std::size_t d = 0; d < dimension; ++d) out[d] = static_cast<float>(static_cast<double>(raw[d]) * inverse);
    return false;
}

StoredQuery make_stored_query(Metric metric, std::span<const float> query) {
    StoredQuery stored;
    stored.values.resize(query.size());
    stored.zero = to_stored(metric, query.data(), stored.values.data(), query.size());
    return stored;
}

float exact_distance(Metric metric, const StoredQuery& query, const float* row, bool row_zero,
                     std::size_t dimension) noexcept {
    const float* q = query.values.data();
    if (metric == Metric::l2) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            const double delta = static_cast<double>(q[d]) - static_cast<double>(row[d]);
            sum += delta * delta;
        }
        return static_cast<float>(sum);
    }
    if (query.zero && row_zero) return 0.0F;
    if (query.zero || row_zero) return 1.0F;
    double dot = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(row[d]);
    return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
}

// ------------------------------------------------------------ deletes

std::shared_ptr<DeleteGeneration> DeleteGeneration::none(std::uint64_t rows) {
    auto generation = std::shared_ptr<DeleteGeneration>(new DeleteGeneration());
    generation->rows_ = rows;
    return generation;
}

std::shared_ptr<DeleteGeneration> DeleteGeneration::open(const std::filesystem::path& path, std::uint64_t number,
                                                         std::uint64_t rows) {
    auto generation = std::shared_ptr<DeleteGeneration>(new DeleteGeneration());
    generation->mapping_ = io::MappedFile::open(path);
    const auto& map = generation->mapping_;
    const std::uint64_t words = (rows + 63) / 64;
    if (map.size() != kDeleteHeader + words * 8 || std::memcmp(map.data(), kDeleteMagic.data(), 8) != 0) {
        throw std::runtime_error("delete bitmap has an invalid layout: " + path.string());
    }
    std::uint64_t stored_rows = 0, count = 0;
    std::uint32_t bitmap_crc = 0, header_crc = 0;
    std::memcpy(&stored_rows, map.data() + 8, 8);
    std::memcpy(&count, map.data() + 16, 8);
    std::memcpy(&bitmap_crc, map.data() + 24, 4);
    std::memcpy(&header_crc, map.data() + 28, 4);
    if (stored_rows != rows || header_crc != io::crc32c(0, map.data(), 28) ||
        bitmap_crc != io::crc32c(0, map.data() + kDeleteHeader, words * 8)) {
        throw std::runtime_error("delete bitmap checksum mismatch: " + path.string());
    }
    generation->words_ = map.data() + kDeleteHeader;
    generation->rows_ = rows;
    generation->count_ = count;
    generation->generation_ = number;
    generation->path_ = path;
    return generation;
}

FileRecord DeleteGeneration::write(const std::filesystem::path& path, std::uint64_t rows,
                                   const std::vector<std::uint64_t>& bits) {
    const std::uint64_t words = (rows + 63) / 64;
    if (bits.size() != words) throw std::invalid_argument("delete bitmap size mismatch");
    std::uint64_t count = 0;
    for (const auto word : bits) count += static_cast<std::uint64_t>(__builtin_popcountll(word));
    std::array<std::byte, kDeleteHeader> header{};
    std::memcpy(header.data(), kDeleteMagic.data(), 8);
    std::memcpy(header.data() + 8, &rows, 8);
    std::memcpy(header.data() + 16, &count, 8);
    const std::uint32_t bitmap_crc = io::crc32c(0, bits.data(), words * 8);
    std::memcpy(header.data() + 24, &bitmap_crc, 4);
    const std::uint32_t header_crc = io::crc32c(0, header.data(), 28);
    std::memcpy(header.data() + 28, &header_crc, 4);
    auto temporary = path;
    temporary += ".tmp";
    {
        io::File file = io::File::create_truncate(temporary);
        file.pwrite_exact(header.data(), header.size(), 0);
        file.pwrite_exact(bits.data(), words * 8, kDeleteHeader);
        file.sync();
    }
    io::publish_file(temporary, path, false);
    FileRecord record;
    record.size = kDeleteHeader + words * 8;
    std::uint32_t crc = io::crc32c(0, header.data(), header.size());
    record.crc = io::crc32c(crc, bits.data(), words * 8);
    return record;
}

DeleteGeneration::~DeleteGeneration() {
    if (obsolete_.load() && !path_.empty()) {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
}

void DeleteGeneration::copy_bits(std::vector<std::uint64_t>& out) const {
    const std::uint64_t words = (rows_ + 63) / 64;
    out.assign(words, 0);
    if (words_ != nullptr) std::memcpy(out.data(), words_, words * 8);
}

// ------------------------------------------------------------ segments

SegmentData::SegmentData(const std::filesystem::path& dir, const SegmentMeta& meta, Metric metric,
                         std::shared_ptr<IdBlockCache> cache, bool paranoid)
    : dir_(dir), meta_(meta), cache_(std::move(cache)) {
    const auto vector_path = segment_file(dir, meta.id, "vfseg");
    const auto id_path = segment_file(dir, meta.id, "vfid");
    for (const auto& [path, record] : {std::pair{vector_path, meta.vectors}, std::pair{id_path, meta.ids}}) {
        if (!std::filesystem::exists(path) || std::filesystem::file_size(path) != record.size) {
            throw std::runtime_error("segment file is missing or has the wrong size: " + path.string());
        }
    }
    if (paranoid) {
        for (const auto& [path, record] : {std::pair{vector_path, meta.vectors}, std::pair{id_path, meta.ids}}) {
            if (io::digest_file(path).crc != record.crc) throw std::runtime_error("segment file checksum mismatch: " + path.string());
        }
    }
    vectors_ = VectorSegment::open(vector_path);
    if (vectors_.size() != meta.rows || vectors_.metric() != metric) {
        throw std::runtime_error("segment metadata does not match the manifest: " + vector_path.string());
    }
    ids_ = std::make_unique<IdFileReader>(id_path, meta.id, cache_);
    if (ids_->entries() != meta.rows) throw std::runtime_error("ID file row count mismatch: " + id_path.string());
    if (meta.has_graph) {
        const auto graph_path = segment_file(dir, meta.id, "vfidx");
        if (!std::filesystem::exists(graph_path) || std::filesystem::file_size(graph_path) != meta.graph.size) {
            throw std::runtime_error("segment graph index is missing or has the wrong size: " + graph_path.string());
        }
        graph_.emplace(DiskVamanaIndex::open(graph_path, 1));
        if (graph_->size() != meta.rows) throw std::runtime_error("segment graph row count mismatch");
    }
}

SegmentData::~SegmentData() {
    if (!obsolete_.load()) return;
    if (cache_) cache_->erase_file(meta_.id);
    graph_.reset();
    std::error_code ignored;
    for (const char* extension : {"vfseg", "vfid", "vfidx"}) {
        std::filesystem::remove(segment_file(dir_, meta_.id, extension), ignored);
    }
}

// ------------------------------------------------------------ memtable

std::uint32_t MemTable::append(std::uint64_t id, const float* raw, std::uint64_t lsn) {
    std::unique_lock lock(mutex_);
    const auto slot = static_cast<std::uint32_t>(ids_.size());
    ids_.push_back(id);
    lsns_.push_back(lsn);
    dead_.push_back(UINT64_MAX);
    raw_.insert(raw_.end(), raw, raw + dimension_);
    stored_.resize(stored_.size() + dimension_);
    zero_.push_back(to_stored(metric_, raw, stored_.data() + static_cast<std::size_t>(slot) * dimension_, dimension_) ? 1 : 0);
    latest_[id] = slot;
    return slot;
}

std::optional<std::uint32_t> MemTable::latest(std::uint64_t id) const {
    std::shared_lock lock(mutex_);
    const auto it = latest_.find(id);
    if (it == latest_.end()) return std::nullopt;
    return it->second;
}

void MemTable::mark_dead(std::uint32_t slot, std::uint64_t lsn) {
    std::unique_lock lock(mutex_);
    if (dead_[slot] == UINT64_MAX) dead_[slot] = lsn;
}

std::size_t MemTable::rows() const {
    std::shared_lock lock(mutex_);
    return ids_.size();
}

std::uint64_t MemTable::dead_lsn(std::uint32_t slot) const {
    std::shared_lock lock(mutex_);
    return dead_[slot];
}

std::uint64_t MemTable::lsn(std::uint32_t slot) const {
    std::shared_lock lock(mutex_);
    return lsns_[slot];
}

std::uint64_t MemTable::id(std::uint32_t slot) const {
    std::shared_lock lock(mutex_);
    return ids_[slot];
}

void MemTable::copy_raw(std::uint32_t slot, float* out) const {
    std::shared_lock lock(mutex_);
    std::copy_n(raw_.data() + static_cast<std::size_t>(slot) * dimension_, dimension_, out);
}

std::uint64_t MemTable::memory_bytes() const {
    std::shared_lock lock(mutex_);
    return raw_.capacity() * 4 + stored_.capacity() * 4 + ids_.capacity() * 24 + zero_.capacity() +
           latest_.size() * 32;
}

std::optional<std::vector<float>> MemTable::get_visible(std::uint64_t id, std::uint64_t snapshot) const {
    std::shared_lock lock(mutex_);
    // Newest visible version: scan this id's slots from newest; the latest map
    // only holds the newest slot, so walk back through older slots if needed.
    for (std::size_t slot = ids_.size(); slot-- > 0;) {
        if (ids_[slot] != id) continue;
        if (lsns_[slot] > snapshot) continue;
        if (dead_[slot] <= snapshot) return std::nullopt;
        return std::vector<float>(raw_.begin() + static_cast<std::ptrdiff_t>(slot * dimension_),
                                  raw_.begin() + static_cast<std::ptrdiff_t>((slot + 1) * dimension_));
    }
    return std::nullopt;
}

} // namespace vectorforge::db
