#include "id_index.hpp"

#include "vectorforge/io/crc32c.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>

namespace vectorforge::db {
namespace {

constexpr std::array<char, 8> kMagic{'V', 'F', 'I', 'D', 'F', '0', '1', '\0'};
constexpr std::size_t kHeaderBytes = 64;
constexpr std::uint64_t kBitsPerKey = 10;
constexpr int kProbes = 7;

std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

struct Header {
    char magic[8];
    std::uint32_t version;
    std::uint32_t probes;
    std::uint64_t count;
    std::uint64_t blocks;
    std::uint64_t bloom_bits;
    std::uint64_t min_id;
    std::uint64_t max_id;
    std::uint32_t reserved;
    std::uint32_t crc;
};
static_assert(sizeof(Header) == kHeaderBytes);

} // namespace

// ---------------------------------------------------------------- writer

IdFileWriter::IdFileWriter(const std::filesystem::path& temporary, std::uint64_t expected_entries)
    : file_(io::File::create_truncate(temporary)), expected_(expected_entries), offset_(kHeaderBytes),
      block_(kIdBlockBytes) {
    bloom_bits_ = std::max<std::uint64_t>(64, ((expected_entries * kBitsPerKey) + 63) / 64 * 64);
    bloom_.assign(bloom_bits_ / 64, 0);
}

void IdFileWriter::add(std::uint64_t id, std::uint32_t row) {
    const IdEntry entry{id, row};
    if (previous_ && !(*previous_ < entry)) throw std::logic_error("ID file entries must be strictly increasing");
    previous_ = entry;
    if (count_ >= expected_) throw std::logic_error("ID file received more entries than declared");
    if (in_block_ == 0) fences_.push_back(id);
    std::memcpy(block_.data() + in_block_ * 12, &id, 8);
    std::memcpy(block_.data() + in_block_ * 12 + 8, &row, 4);
    ++in_block_;
    ++count_;
    min_id_ = std::min(min_id_, id);
    max_id_ = std::max(max_id_, id);
    const std::uint64_t h1 = mix(id);
    const std::uint64_t h2 = mix(h1) | 1U;
    for (int i = 0; i < kProbes; ++i) {
        const std::uint64_t bit = (h1 + static_cast<std::uint64_t>(i) * h2) % bloom_bits_;
        bloom_[bit >> 6U] |= std::uint64_t{1} << (bit & 63U);
    }
    if (in_block_ == kIdEntriesPerBlock) flush_block();
}

void IdFileWriter::flush_block() {
    if (in_block_ == 0) return;
    std::fill(block_.begin() + static_cast<std::ptrdiff_t>(in_block_ * 12), block_.end() - 4, std::byte{0});
    const std::uint32_t block_crc = io::crc32c(0, block_.data(), kIdBlockBytes - 4);
    std::memcpy(block_.data() + kIdBlockBytes - 4, &block_crc, 4);
    file_.pwrite_exact(block_.data(), kIdBlockBytes, offset_);
    offset_ += kIdBlockBytes;
    in_block_ = 0;
}

std::pair<std::uint64_t, std::uint32_t> IdFileWriter::finish() {
    if (count_ != expected_) throw std::logic_error("ID file received fewer entries than declared");
    flush_block();
    const std::uint64_t blocks = fences_.size();
    // Fences, bloom, then a CRC over both.
    file_.pwrite_exact(fences_.data(), fences_.size() * 8, offset_);
    offset_ += fences_.size() * 8;
    file_.pwrite_exact(bloom_.data(), bloom_.size() * 8, offset_);
    offset_ += bloom_.size() * 8;
    std::uint32_t tail = io::crc32c(0, fences_.data(), fences_.size() * 8);
    tail = io::crc32c(tail, bloom_.data(), bloom_.size() * 8);
    file_.pwrite_exact(&tail, 4, offset_);
    offset_ += 4;

    Header header{};
    std::memcpy(header.magic, kMagic.data(), kMagic.size());
    header.version = 1;
    header.probes = kProbes;
    header.count = count_;
    header.blocks = blocks;
    header.bloom_bits = bloom_bits_;
    header.min_id = count_ == 0 ? 0 : min_id_;
    header.max_id = max_id_;
    header.crc = io::crc32c(0, &header, kHeaderBytes - 4);
    file_.pwrite_exact(&header, kHeaderBytes, 0);
    file_.sync();
    const std::uint64_t size = offset_;
    file_.close();
    return {size, 0}; // The caller records io::digest_file() of the published file.
}

// ---------------------------------------------------------------- cache

IdBlockCache::Block IdBlockCache::get(std::uint64_t file, std::uint64_t block) {
    std::lock_guard lock(mutex_);
    const auto it = index_.find(Key{file, block});
    if (it == index_.end()) {
        misses_.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    hits_.fetch_add(1, std::memory_order_relaxed);
    return it->second->second;
}

void IdBlockCache::put(std::uint64_t file, std::uint64_t block, Block value) {
    const std::uint64_t bytes = value->size() * sizeof(IdEntry) + 96;
    std::lock_guard lock(mutex_);
    if (bytes > capacity_) return;
    const Key key{file, block};
    if (index_.count(key) != 0) return;
    lru_.emplace_front(key, std::move(value));
    index_[key] = lru_.begin();
    used_ += bytes;
    while (used_ > capacity_ && !lru_.empty()) {
        const auto& victim = lru_.back();
        used_ -= victim.second->size() * sizeof(IdEntry) + 96;
        index_.erase(victim.first);
        lru_.pop_back();
    }
}

void IdBlockCache::erase_file(std::uint64_t file) {
    std::lock_guard lock(mutex_);
    for (auto it = lru_.begin(); it != lru_.end();) {
        if (it->first.file == file) {
            used_ -= it->second->size() * sizeof(IdEntry) + 96;
            index_.erase(it->first);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

std::uint64_t IdBlockCache::used_bytes() const {
    std::lock_guard lock(mutex_);
    return used_;
}

// ---------------------------------------------------------------- reader

IdFileReader::IdFileReader(const std::filesystem::path& path, std::uint64_t file_number,
                           std::shared_ptr<IdBlockCache> cache)
    : file_(io::File::open_read(path)), file_number_(file_number), cache_(std::move(cache)) {
    Header header{};
    const std::uint64_t size = file_.size();
    if (size < kHeaderBytes) throw std::runtime_error("ID file truncated: " + path.string());
    file_.pread_exact(&header, kHeaderBytes, 0);
    if (std::memcmp(header.magic, kMagic.data(), kMagic.size()) != 0 || header.version != 1 ||
        header.crc != io::crc32c(0, &header, kHeaderBytes - 4) || header.probes != kProbes) {
        throw std::runtime_error("ID file header is invalid: " + path.string());
    }
    count_ = header.count;
    blocks_ = header.blocks;
    bloom_bits_ = header.bloom_bits;
    min_id_ = header.min_id;
    max_id_ = header.max_id;
    if (bloom_bits_ == 0 || bloom_bits_ % 64 != 0 ||
        blocks_ != (count_ + kIdEntriesPerBlock - 1) / kIdEntriesPerBlock) {
        throw std::runtime_error("ID file layout is invalid: " + path.string());
    }
    const std::uint64_t fences_offset = kHeaderBytes + blocks_ * kIdBlockBytes;
    bloom_offset_ = fences_offset + blocks_ * 8;
    const std::uint64_t expected = bloom_offset_ + bloom_bits_ / 8 + 4;
    if (size != expected) throw std::runtime_error("ID file size does not match its header: " + path.string());
    fences_.resize(blocks_);
    if (blocks_ != 0) file_.pread_exact(fences_.data(), blocks_ * 8, fences_offset);
    mapping_ = io::MappedFile::open(path);
    std::uint32_t tail = io::crc32c(0, fences_.data(), fences_.size() * 8);
    tail = io::crc32c(tail, mapping_.data() + bloom_offset_, bloom_bits_ / 8);
    std::uint32_t stored = 0;
    std::memcpy(&stored, mapping_.data() + bloom_offset_ + bloom_bits_ / 8, 4);
    if (tail != stored) throw std::runtime_error("ID file fence/bloom checksum mismatch: " + path.string());
}

bool IdFileReader::bloom_may_contain(std::uint64_t id) const noexcept {
    const auto* words = reinterpret_cast<const std::uint64_t*>(mapping_.data() + bloom_offset_);
    const std::uint64_t h1 = mix(id);
    const std::uint64_t h2 = mix(h1) | 1U;
    for (int i = 0; i < kProbes; ++i) {
        const std::uint64_t bit = (h1 + static_cast<std::uint64_t>(i) * h2) % bloom_bits_;
        std::uint64_t word = 0;
        std::memcpy(&word, words + (bit >> 6U), 8);
        if ((word & (std::uint64_t{1} << (bit & 63U))) == 0) return false;
    }
    return true;
}

void IdFileReader::read_block(std::uint64_t block, std::vector<IdEntry>& out) const {
    std::array<std::byte, kIdBlockBytes> raw{};
    file_.pread_exact(raw.data(), kIdBlockBytes, kHeaderBytes + block * kIdBlockBytes);
    std::uint32_t stored = 0;
    std::memcpy(&stored, raw.data() + kIdBlockBytes - 4, 4);
    if (stored != io::crc32c(0, raw.data(), kIdBlockBytes - 4)) {
        throw std::runtime_error("ID file block checksum mismatch (block " + std::to_string(block) + ")");
    }
    const std::uint64_t entries = block + 1 == blocks_ ? count_ - block * kIdEntriesPerBlock : kIdEntriesPerBlock;
    out.resize(static_cast<std::size_t>(entries));
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::memcpy(&out[i].id, raw.data() + i * 12, 8);
        std::memcpy(&out[i].row, raw.data() + i * 12 + 8, 4);
    }
}

std::optional<std::uint32_t> IdFileReader::lookup(std::uint64_t id) const {
    if (count_ == 0 || id < min_id_ || id > max_id_ || !bloom_may_contain(id)) return std::nullopt;
    // Last block whose first id <= id; duplicates of an id can span blocks,
    // so also inspect following blocks that start with the same id.
    auto it = std::upper_bound(fences_.begin(), fences_.end(), id);
    if (it == fences_.begin()) return std::nullopt;
    std::uint64_t block = static_cast<std::uint64_t>(it - fences_.begin()) - 1;
    // Step back over blocks that start with this id (an id's entries may begin earlier).
    while (block > 0 && fences_[block] == id) --block;
    std::optional<std::uint32_t> found;
    for (; block < blocks_ && fences_[block] <= id; ++block) {
        IdBlockCache::Block entries = cache_ ? cache_->get(file_number_, block) : nullptr;
        if (!entries) {
            auto decoded = std::make_shared<std::vector<IdEntry>>();
            read_block(block, *decoded);
            entries = decoded;
            if (cache_) cache_->put(file_number_, block, entries);
        }
        const auto range = std::equal_range(entries->begin(), entries->end(), IdEntry{id, 0},
                                            [](const IdEntry& a, const IdEntry& b) { return a.id < b.id; });
        if (range.first != range.second) found = std::prev(range.second)->row;
    }
    return found;
}

// ---------------------------------------------------------------- sorter

IdSorter::IdSorter(std::filesystem::path work, std::size_t run_entries)
    : work_(std::move(work)), run_entries_(std::max<std::size_t>(run_entries, 1024)) {
    buffer_.reserve(std::min<std::size_t>(run_entries_, 1U << 20U));
}

IdSorter::~IdSorter() {
    for (const auto& run : runs_) {
        std::error_code ignored;
        std::filesystem::remove(run, ignored);
    }
}

void IdSorter::add(std::uint64_t id, std::uint32_t row) {
    buffer_.push_back(IdEntry{id, row});
    ++total_;
    if (buffer_.size() >= run_entries_) spill();
}

void IdSorter::spill() {
    if (buffer_.empty()) return;
    std::sort(buffer_.begin(), buffer_.end());
    const auto path = work_ / ("idsort-run-" + std::to_string(runs_.size()) + ".tmp");
    io::BufferedWriter out(io::File::create_truncate(path), 1U << 16U);
    for (const auto& e : buffer_) {
        out.write_value(e.id);
        out.write_value(e.row);
    }
    (void)out.finish(false);
    runs_.push_back(path);
    buffer_.clear();
}

std::pair<std::uint64_t, std::uint32_t> IdSorter::write(const std::filesystem::path& temporary) {
    IdFileWriter writer(temporary, total_);
    if (runs_.empty()) {
        std::sort(buffer_.begin(), buffer_.end());
        for (const auto& e : buffer_) writer.add(e.id, e.row);
        return writer.finish();
    }
    spill();
    struct Cursor {
        io::BufferedReader reader;
        IdEntry head{};
        bool next() {
            return reader.read_value(head.id) && reader.read_value(head.row);
        }
    };
    std::vector<std::unique_ptr<Cursor>> cursors;
    using Item = std::pair<IdEntry, std::size_t>;
    const auto greater = [](const Item& a, const Item& b) { return b.first < a.first; };
    std::priority_queue<Item, std::vector<Item>, decltype(greater)> heap(greater);
    for (const auto& run : runs_) {
        cursors.push_back(std::make_unique<Cursor>(Cursor{io::BufferedReader(io::File::open_read(run), 1U << 16U)}));
        if (cursors.back()->next()) heap.emplace(cursors.back()->head, cursors.size() - 1);
    }
    while (!heap.empty()) {
        const auto [entry, index] = heap.top();
        heap.pop();
        writer.add(entry.id, entry.row);
        if (cursors[index]->next()) heap.emplace(cursors[index]->head, index);
    }
    return writer.finish();
}

} // namespace vectorforge::db
