#include "vectorforge/database.hpp"

#include "id_index.hpp"
#include "manifest.hpp"
#include "storage.hpp"
#include "wal.hpp"
#include "../parallel.hpp"

#include "vectorforge/io/file.hpp"
#include "vectorforge/out_of_core_builder.hpp"
#include "vectorforge/segment.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace vectorforge {

// ============================================================== WriteBatch

void WriteBatch::set_dimension(std::size_t dimension) {
    if (!ids_.empty() && dimension != dimension_) throw std::logic_error("cannot change the dimension of a non-empty batch");
    dimension_ = dimension;
}

void WriteBatch::upsert(std::uint64_t id, std::span<const float> vector) {
    if (dimension_ == 0) dimension_ = vector.size();
    if (vector.size() != dimension_ || dimension_ == 0) throw std::invalid_argument("upsert vector has the wrong dimension");
    for (const float value : vector) {
        if (!std::isfinite(value)) throw std::invalid_argument("vectors cannot contain NaN or infinity");
    }
    kinds_.push_back(kUpsert);
    ids_.push_back(id);
    vectors_.insert(vectors_.end(), vector.begin(), vector.end());
}

void WriteBatch::remove(std::uint64_t id) {
    kinds_.push_back(kRemove);
    ids_.push_back(id);
}

namespace db {

struct SegmentRef {
    std::shared_ptr<SegmentData> data;
    std::shared_ptr<DeleteGeneration> generation;
    std::shared_ptr<DeleteOverlay> overlay;

    [[nodiscard]] bool deleted_at(std::uint32_t row, std::uint64_t snapshot) const {
        if (generation->test(row)) return true;
        const auto lsn = overlay->find(row);
        return lsn && *lsn <= snapshot;
    }
    [[nodiscard]] bool deleted_now(std::uint32_t row) const {
        return generation->test(row) || overlay->find(row).has_value();
    }
    [[nodiscard]] std::uint64_t deleted_count() const { return generation->count() + overlay->size(); }
};

struct Version {
    std::vector<SegmentRef> segments; // Oldest first.
    std::shared_ptr<MemTable> active;
    std::shared_ptr<MemTable> frozen;
};

} // namespace db

struct Snapshot::State {
    std::shared_ptr<const db::Version> version;
    std::uint64_t lsn = 0;
    std::size_t dimension = 0;
    Metric metric = Metric::cosine;
};

namespace {

std::vector<SearchHit> search_state(const Snapshot::State& state, std::span<const float> query, std::size_t top_k,
                                    const SearchOptions& options);
std::optional<std::vector<float>> get_state(const Snapshot::State& state, std::uint64_t id);

std::string random_uuid() {
    std::random_device device;
    std::ostringstream out;
    out << std::hex;
    for (int i = 0; i < 4; ++i) out << device();
    return out.str();
}

std::optional<std::uint64_t> file_number_of(const std::string& name) {
    static const std::regex pattern(R"(^(?:seg-)?0*([0-9]+)(?:\..*)?$)");
    std::smatch match;
    if (!std::regex_match(name, match, pattern)) return std::nullopt;
    return std::stoull(match[1].str());
}

// Largest number appearing anywhere in a file name (segment ids, delete
// generations and WAL sequences all come from one counter).
std::uint64_t highest_number_in(const std::string& name) {
    static const std::regex digits("[0-9]+");
    std::uint64_t highest = 0;
    for (auto it = std::sregex_iterator(name.begin(), name.end(), digits); it != std::sregex_iterator(); ++it) {
        if (it->str().size() <= 19) highest = std::max<std::uint64_t>(highest, std::stoull(it->str()));
    }
    return highest;
}

} // namespace

// ============================================================== engine

struct Database::Impl {
    struct PendingWrite {
        const WriteBatch* batch = nullptr;
        std::uint64_t last_lsn = 0;
        bool done = false;
        std::exception_ptr error;
    };

    std::filesystem::path dir;
    DatabaseOptions options;
    std::size_t dimension_ = 0;       // Immutable after open().
    Metric metric_value = Metric::cosine;
    io::FileLock directory_lock;
    std::shared_ptr<db::IdBlockCache> cache;

    // Writer state (writer_mutex).
    mutable std::mutex writer_mutex;
    std::condition_variable writer_cv;   // Frozen slot became free / fatal error.
    db::Manifest manifest;
    db::WalWriter wal;
    std::uint64_t next_lsn = 1;
    std::uint64_t frozen_lsn = 0;        // LSN at which the frozen memtable was frozen.
    std::uint64_t frozen_segment_id = 0;
    std::string fatal;                    // Non-empty after an unrecoverable write-path error.

    // Published state (version_mutex).
    mutable std::mutex version_mutex;
    std::shared_ptr<const db::Version> version;
    std::uint64_t visible_lsn = 0;

    // Group commit queue.
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<PendingWrite*> queue;

    // Maintenance thread.
    std::thread maintenance;
    std::mutex maintenance_mutex;
    std::condition_variable maintenance_cv;
    bool stopping = false;
    std::uint64_t requested = 0;   // Request counter for flush()/compact() waiters.
    std::uint64_t completed = 0;
    bool flush_wanted = false;
    bool compact_wanted = false;
    bool compact_force = false;
    std::exception_ptr maintenance_error;

    // Statistics.
    std::atomic<std::uint64_t> group_commits{0};
    std::atomic<std::uint64_t> batches_written{0};
    std::uint64_t recovered_records = 0;
    std::uint64_t truncated_bytes = 0;
    std::size_t orphans_removed = 0;

    // ---------------------------------------------------------- helpers
    std::uint64_t allocate_file_number() { return manifest.next_file_number++; } // writer_mutex held

    void publish(std::shared_ptr<const db::Version> next, std::optional<std::uint64_t> lsn = std::nullopt) {
        std::lock_guard guard(version_mutex);
        version = std::move(next);
        if (lsn) visible_lsn = *lsn;
    }

    std::shared_ptr<Snapshot::State> snapshot_state() const {
        auto state = std::make_shared<Snapshot::State>();
        {
            std::lock_guard guard(version_mutex);
            state->version = version;
            state->lsn = visible_lsn;
        }
        state->dimension = dimension_;
        state->metric = metric_value;
        return state;
    }

    // Applies one operation at `lsn` against the current version (writer_mutex held).
    void apply(std::uint8_t kind, std::uint64_t id, const float* vector, std::uint64_t lsn) {
        const db::Version& current = *version;
        bool older_handled = false;
        for (const auto* table : {current.active.get(), current.frozen.get()}) {
            if (table == nullptr) continue;
            if (const auto slot = table->latest(id)) {
                if (table->dead_lsn(*slot) == UINT64_MAX) const_cast<db::MemTable*>(table)->mark_dead(*slot, lsn);
                older_handled = true;
                break;
            }
        }
        if (!older_handled) {
            for (auto it = current.segments.rbegin(); it != current.segments.rend(); ++it) {
                if (const auto row = it->data->ids().lookup(id)) {
                    if (!it->deleted_now(*row)) it->overlay->add(*row, lsn);
                    break;
                }
            }
        }
        if (kind == WriteBatch::kUpsert) current.active->append(id, vector, lsn);
    }

    void apply_batch(const WriteBatch& batch, std::uint64_t first_lsn) {
        std::size_t vector_index = 0;
        const std::size_t dim = dimension_;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto kind = batch.kinds()[i];
            const float* vector = nullptr;
            if (kind == WriteBatch::kUpsert) vector = batch.vectors().data() + (vector_index++) * dim;
            apply(kind, batch.ids()[i], vector, first_lsn + i);
        }
    }

    std::size_t pending_deletes() const { // writer_mutex held
        std::size_t total = 0;
        for (const auto& segment : version->segments) total += segment.overlay->size();
        return total;
    }

    // Freezes the active memtable and rotates the WAL (writer_mutex held).
    bool freeze_locked() {
        if (version->frozen) return false;
        const auto sequence = allocate_file_number();
        db::WalWriter next = db::WalWriter::create(db::wal_file(dir, sequence), sequence, dimension_, next_lsn);
        wal.close();
        wal = std::move(next);
        frozen_lsn = next_lsn - 1;
        auto updated = std::make_shared<db::Version>(*version);
        updated->frozen = updated->active;
        updated->active = std::make_shared<db::MemTable>(dimension_, metric_value);
        publish(updated);
        {
            std::lock_guard guard(maintenance_mutex);
            flush_wanted = true;
        }
        maintenance_cv.notify_all();
        return true;
    }

    // ---------------------------------------------------------- writes
    std::uint64_t write(const WriteBatch& batch) {
        if (batch.empty()) {
            std::lock_guard guard(version_mutex);
            return visible_lsn;
        }
        if (batch.dimension() != dimension_ && !batch.vectors().empty()) {
            throw std::invalid_argument("write batch dimension does not match the database");
        }
        {
            std::unordered_set<std::uint64_t> seen;
            seen.reserve(batch.size());
            for (const auto id : batch.ids()) {
                if (!seen.insert(id).second) throw std::invalid_argument("a write batch may not contain an id twice");
            }
        }
        PendingWrite self;
        self.batch = &batch;
        std::unique_lock queue_lock(queue_mutex);
        queue.push_back(&self);
        queue_cv.wait(queue_lock, [&] { return self.done || queue.front() == &self; });
        if (self.done) {
            if (self.error) std::rethrow_exception(self.error);
            return self.last_lsn;
        }
        // Leader: take every queued write (bounded) as one group.
        std::vector<PendingWrite*> group;
        std::size_t group_rows = 0;
        for (auto* pending : queue) {
            if (!group.empty() && (group.size() >= 256 || group_rows >= 65536)) break;
            group.push_back(pending);
            group_rows += pending->batch->size();
        }
        queue_lock.unlock();
        std::exception_ptr error;
        try {
            commit_group(group);
        } catch (...) {
            error = std::current_exception();
        }
        queue_lock.lock();
        for (auto* pending : group) {
            pending->done = true;
            pending->error = error;
            queue.pop_front();
        }
        queue_cv.notify_all();
        if (error) std::rethrow_exception(error);
        return self.last_lsn;
    }

    void commit_group(const std::vector<PendingWrite*>& group) {
        std::unique_lock writer(writer_mutex);
        if (!fatal.empty()) throw std::runtime_error("database is in a failed state: " + fatal);
        // Make room: freeze the active memtable when full; wait if the
        // previous frozen memtable is still being flushed (bounded memory).
        const auto full = [&] {
            return version->active->rows() >= options.memtable_max_rows ||
                   pending_deletes() >= options.max_pending_deletes;
        };
        if (full()) {
            writer_cv.wait(writer, [&] { return !version->frozen || !fatal.empty(); });
            if (!fatal.empty()) throw std::runtime_error("database is in a failed state: " + fatal);
            if (full()) freeze_locked();
        }
        std::uint64_t lsn = next_lsn;
        for (auto* pending : group) {
            wal.append(*pending->batch, lsn);
            lsn += pending->batch->size();
            pending->last_lsn = lsn - 1;
        }
        try {
            wal.commit(options.wal_sync == WalSyncMode::sync);
        } catch (const std::exception& error) {
            // The WAL tail is now unknown: refuse further writes; reopening recovers.
            fatal = std::string("WAL write failed: ") + error.what();
            writer_cv.notify_all();
            throw;
        }
        std::uint64_t first = next_lsn;
        for (auto* pending : group) {
            apply_batch(*pending->batch, first);
            first += pending->batch->size();
        }
        next_lsn = lsn;
        {
            std::lock_guard guard(version_mutex);
            visible_lsn = next_lsn - 1;
        }
        group_commits.fetch_add(1);
        batches_written.fetch_add(group.size());
    }

    // ---------------------------------------------------------- flush
    db::FileRecord digest(const std::filesystem::path& path) {
        const auto d = io::digest_file(path);
        return db::FileRecord{d.size, d.crc};
    }

    // Builds the graph index for a published segment file with the
    // bounded-memory builder; returns its record (or nullopt if too small).
    std::optional<db::FileRecord> build_graph(std::uint64_t segment_id, std::uint64_t rows) {
        if (rows < std::max<std::size_t>(options.index_min_rows, options.graph_build_list * 2)) return std::nullopt;
        OutOfCoreBuildParams params;
        params.graph.max_degree = options.graph_max_degree;
        params.graph.build_list = options.graph_build_list;
        params.graph.alpha = options.graph_alpha;
        params.graph.threads = options.graph_threads;
        params.memory_budget_bytes = options.build_memory_budget_bytes;
        params.io_buffer_bytes = 256U << 10U;
        const auto work = dir / "build" / ("graph-" + std::to_string(segment_id));
        std::filesystem::remove_all(work);
        const auto output = db::segment_file(dir, segment_id, "vfidx");
        (void)build_out_of_core_graph({db::segment_file(dir, segment_id, "vfseg")}, output, work, params);
        std::filesystem::remove_all(work);
        return digest(output);
    }

    db::SegmentMeta write_segment_files(std::uint64_t segment_id, std::uint64_t rows, std::uint64_t min_lsn,
                                        std::uint64_t max_lsn,
                                        const std::function<void(VectorSegmentWriter&, db::IdSorter&)>& fill) {
        std::filesystem::create_directories(dir / "build");
        db::SegmentMeta meta;
        meta.id = segment_id;
        meta.rows = rows;
        meta.min_lsn = min_lsn;
        meta.max_lsn = max_lsn;
        const auto run_entries = static_cast<std::size_t>(std::max<std::uint64_t>(options.build_memory_budget_bytes / 32, 4096));
        db::IdSorter sorter(dir / "build", run_entries);
        {
            VectorSegmentWriter writer(db::segment_file(dir, segment_id, "vfseg"), dimension_, metric_value, 4096);
            fill(writer, sorter);
            writer.finalize();
        }
        io::fault_point("segment:after_vectors");
        const auto id_path = db::segment_file(dir, segment_id, "vfid");
        auto id_temporary = id_path;
        id_temporary += ".tmp";
        (void)sorter.write(id_temporary);
        io::publish_file(id_temporary, id_path, false);
        meta.vectors = digest(db::segment_file(dir, segment_id, "vfseg"));
        meta.ids = digest(id_path);
        io::fault_point("segment:after_ids");
        if (const auto graph = build_graph(segment_id, rows)) {
            meta.has_graph = true;
            meta.graph = *graph;
        }
        io::fault_point("segment:after_graph");
        return meta;
    }

    void flush_frozen() {
        std::shared_ptr<const db::Version> base;
        std::uint64_t cut = 0;
        std::uint64_t segment_id = 0;
        std::uint64_t wal_minimum = 0;
        {
            std::lock_guard writer(writer_mutex);
            if (!version->frozen) return;
            base = version;
            cut = frozen_lsn;
            wal_minimum = wal.sequence();
            segment_id = allocate_file_number();
        }
        const auto& frozen = *base->frozen;
        const auto rows = static_cast<std::uint32_t>(frozen.rows());

        // Phase B: write the new segment and the folded delete generations
        // without holding the writer lock.
        std::optional<db::SegmentMeta> meta;
        if (rows > 0) {
            std::uint64_t min_lsn = UINT64_MAX, max_lsn = 0;
            for (std::uint32_t slot = 0; slot < rows; ++slot) {
                min_lsn = std::min(min_lsn, frozen.lsn(slot));
                max_lsn = std::max(max_lsn, frozen.lsn(slot));
            }
            meta = write_segment_files(segment_id, rows, min_lsn, max_lsn,
                [&](VectorSegmentWriter& writer, db::IdSorter& sorter) {
                    const std::size_t dim = dimension_;
                    constexpr std::uint32_t kChunk = 1024;
                    std::vector<float> vectors(kChunk * dim);
                    std::vector<std::uint64_t> ids(kChunk);
                    for (std::uint32_t begin = 0; begin < rows; begin += kChunk) {
                        const std::uint32_t count = std::min(kChunk, rows - begin);
                        for (std::uint32_t i = 0; i < count; ++i) {
                            ids[i] = frozen.id(begin + i);
                            frozen.copy_raw(begin + i, vectors.data() + static_cast<std::size_t>(i) * dim);
                            sorter.add(ids[i], begin + i);
                        }
                        writer.append(std::span<const std::uint64_t>(ids.data(), count),
                                      std::span<const float>(vectors.data(), static_cast<std::size_t>(count) * dim));
                    }
                });
        }
        // Deletes up to `cut` in the frozen rows and in existing segments become
        // new persisted bitmap generations (their WAL is about to be dropped).
        struct Fold {
            std::size_t index;
            std::uint64_t generation;
            db::FileRecord record;
            std::uint64_t count;
        };
        std::vector<Fold> folds;
        std::vector<std::uint64_t> fold_numbers;
        {
            std::lock_guard writer(writer_mutex);
            for (std::size_t i = 0; i < base->segments.size() + 1; ++i) fold_numbers.push_back(allocate_file_number());
        }
        for (std::size_t i = 0; i < base->segments.size(); ++i) {
            const auto& segment = base->segments[i];
            std::vector<std::uint32_t> rows_to_set;
            for (const auto& [row, lsn] : segment.overlay->entries()) {
                if (lsn <= cut) rows_to_set.push_back(row);
            }
            if (rows_to_set.empty()) continue;
            std::vector<std::uint64_t> bits;
            segment.generation->copy_bits(bits);
            for (const auto row : rows_to_set) bits[row >> 6U] |= std::uint64_t{1} << (row & 63U);
            const auto number = fold_numbers[i];
            const auto record = db::DeleteGeneration::write(db::delete_file(dir, segment.data->id(), number),
                                                            segment.data->rows(), bits);
            std::uint64_t count = 0;
            for (const auto w : bits) count += static_cast<std::uint64_t>(__builtin_popcountll(w));
            folds.push_back(Fold{i, number, record, count});
        }
        std::optional<Fold> new_segment_fold;
        if (meta) {
            std::vector<std::uint64_t> bits((rows + 63) / 64, 0);
            std::uint64_t count = 0;
            for (std::uint32_t slot = 0; slot < rows; ++slot) {
                if (frozen.dead_lsn(slot) <= cut) {
                    bits[slot >> 6U] |= std::uint64_t{1} << (slot & 63U);
                    ++count;
                }
            }
            if (count > 0) {
                const auto number = fold_numbers.back();
                new_segment_fold = Fold{0, number, db::DeleteGeneration::write(db::delete_file(dir, segment_id, number), rows, bits), count};
            }
        }
        io::fault_point("flush:before_manifest");

        // Phase C: install under the writer lock.
        std::unique_lock writer(writer_mutex);
        auto updated = std::make_shared<db::Version>(*version);
        db::Manifest next = manifest;
        std::vector<std::shared_ptr<db::DeleteGeneration>> retired;
        for (const auto& fold : folds) {
            auto& ref = updated->segments[fold.index];
            auto overlay = std::make_shared<db::DeleteOverlay>();
            for (const auto& [row, lsn] : ref.overlay->entries()) {
                if (lsn > cut) overlay->add(row, lsn);
            }
            retired.push_back(ref.generation);
            ref.generation = db::DeleteGeneration::open(db::delete_file(dir, ref.data->id(), fold.generation),
                                                        fold.generation, ref.data->rows());
            ref.overlay = std::move(overlay);
            auto& m = next.segments[fold.index];
            m.delete_generation = fold.generation;
            m.deletes = fold.record;
            m.deleted_rows = fold.count;
        }
        if (meta) {
            db::SegmentRef ref;
            ref.data = std::make_shared<db::SegmentData>(dir, *meta, metric_value, cache, false);
            ref.generation = db::DeleteGeneration::none(rows);
            ref.overlay = std::make_shared<db::DeleteOverlay>();
            if (new_segment_fold) {
                ref.generation = db::DeleteGeneration::open(db::delete_file(dir, segment_id, new_segment_fold->generation),
                                                            new_segment_fold->generation, rows);
                meta->delete_generation = new_segment_fold->generation;
                meta->deletes = new_segment_fold->record;
                meta->deleted_rows = new_segment_fold->count;
            }
            for (std::uint32_t slot = 0; slot < rows; ++slot) {
                const auto dead = frozen.dead_lsn(slot);
                if (dead != UINT64_MAX && dead > cut) ref.overlay->add(slot, dead);
            }
            updated->segments.push_back(ref);
            next.segments.push_back(*meta);
        }
        updated->frozen.reset();
        next.generation = manifest.generation + 1;
        next.flushed_lsn = cut;
        next.wal_min_sequence = wal_minimum;
        next.next_file_number = manifest.next_file_number;
        next.flushes = manifest.flushes + 1;
        db::commit_manifest(dir, next);
        manifest = next;
        publish(updated);
        for (auto& generation : retired) generation->mark_obsolete();
        writer.unlock();
        writer_cv.notify_all();
        remove_obsolete_files();
    }

    // Removes WAL files and manifests no longer needed by the durable manifest.
    void remove_obsolete_files() {
        std::uint64_t wal_minimum = 0;
        std::uint64_t generation = 0;
        {
            std::lock_guard writer(writer_mutex);
            wal_minimum = manifest.wal_min_sequence;
            generation = manifest.generation;
        }
        std::error_code ignored;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "wal")) {
            const auto number = file_number_of(entry.path().filename().string());
            if (number && *number < wal_minimum) std::filesystem::remove(entry.path(), ignored);
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("MANIFEST-", 0) == 0 && entry.path() != db::manifest_path(dir, generation)) {
                std::filesystem::remove(entry.path(), ignored);
            }
        }
    }

    // ---------------------------------------------------------- compaction
    // Chooses a contiguous run of segments (keeps newest-to-oldest lookup order valid).
    std::optional<std::pair<std::size_t, std::size_t>> choose_run(const db::Version& v, bool force) const {
        const auto& s = v.segments;
        if (s.empty()) return std::nullopt;
        if (force) {
            std::uint64_t deleted = 0;
            for (const auto& ref : s) deleted += ref.deleted_count();
            if (s.size() >= 2 || deleted > 0) return std::pair{std::size_t{0}, s.size()};
            return std::nullopt;
        }
        if (s.size() > options.max_segments) {
            const std::size_t fan_in = std::clamp<std::size_t>(options.compaction_fan_in, 2, s.size());
            std::size_t best = 0;
            std::uint64_t best_rows = UINT64_MAX;
            for (std::size_t i = 0; i + fan_in <= s.size(); ++i) {
                std::uint64_t total = 0;
                for (std::size_t j = i; j < i + fan_in; ++j) total += s[j].data->rows();
                if (total < best_rows) { best_rows = total; best = i; }
            }
            return std::pair{best, best + fan_in};
        }
        for (std::size_t i = 0; i < s.size(); ++i) {
            const double ratio = static_cast<double>(s[i].deleted_count()) / static_cast<double>(std::max<std::uint64_t>(1, s[i].data->rows()));
            if (ratio >= options.compaction_delete_ratio) return std::pair{i, i + 1};
        }
        return std::nullopt;
    }

    bool compact_once(bool force) {
        std::shared_ptr<const db::Version> base;
        std::uint64_t snapshot = 0;
        std::uint64_t output_id = 0;
        std::pair<std::size_t, std::size_t> run;
        {
            std::lock_guard writer(writer_mutex);
            const auto chosen = choose_run(*version, force);
            if (!chosen) return false;
            run = *chosen;
            base = version;
            {
                std::lock_guard guard(version_mutex);
                snapshot = visible_lsn;
            }
            output_id = allocate_file_number();
        }
        const std::size_t dim = dimension_;
        std::uint64_t live = 0, min_lsn = UINT64_MAX, max_lsn = 0;
        for (std::size_t i = run.first; i < run.second; ++i) {
            const auto& ref = base->segments[i];
            for (std::uint32_t row = 0; row < ref.data->rows(); ++row) live += ref.deleted_at(row, snapshot) ? 0 : 1;
            min_lsn = std::min(min_lsn, ref.data->meta().min_lsn);
            max_lsn = std::max(max_lsn, ref.data->meta().max_lsn);
        }
        std::optional<db::SegmentMeta> meta;
        if (live > 0) {
            meta = write_segment_files(output_id, live, min_lsn, max_lsn,
                [&](VectorSegmentWriter& writer, db::IdSorter& sorter) {
                    constexpr std::size_t kChunk = 2048;
                    std::vector<std::uint64_t> ids(kChunk), out_ids;
                    std::vector<float> vectors(kChunk * dim), out_vectors;
                    std::uint32_t out_row = 0;
                    for (std::size_t i = run.first; i < run.second; ++i) {
                        const auto& ref = base->segments[i];
                        for (std::size_t begin = 0; begin < ref.data->rows(); begin += kChunk) {
                            const std::size_t count = std::min<std::size_t>(kChunk, ref.data->rows() - begin);
                            ref.data->vectors().read_records(begin, count, std::span<std::uint64_t>(ids.data(), count),
                                                             std::span<float>(vectors.data(), count * dim));
                            out_ids.clear();
                            out_vectors.clear();
                            for (std::size_t r = 0; r < count; ++r) {
                                if (ref.deleted_at(static_cast<std::uint32_t>(begin + r), snapshot)) continue;
                                out_ids.push_back(ids[r]);
                                out_vectors.insert(out_vectors.end(), vectors.begin() + static_cast<std::ptrdiff_t>(r * dim),
                                                   vectors.begin() + static_cast<std::ptrdiff_t>((r + 1) * dim));
                                sorter.add(ids[r], out_row++);
                            }
                            if (!out_ids.empty()) writer.append(out_ids, out_vectors);
                        }
                    }
                });
        }
        io::fault_point("compact:before_manifest");

        std::unique_lock writer(writer_mutex);
        // Deletes that arrived after the snapshot move to the output overlay.
        auto updated = std::make_shared<db::Version>(*version);
        std::optional<db::SegmentRef> output;
        if (meta) {
            output.emplace();
            output->data = std::make_shared<db::SegmentData>(dir, *meta, metric_value, cache, false);
            output->generation = db::DeleteGeneration::none(meta->rows);
            output->overlay = std::make_shared<db::DeleteOverlay>();
            std::uint32_t out_row = 0;
            for (std::size_t i = run.first; i < run.second; ++i) {
                const auto& current = version->segments[i]; // Same data/generation as base; overlay may have grown.
                for (std::uint32_t row = 0; row < current.data->rows(); ++row) {
                    if (current.deleted_at(row, snapshot)) continue;
                    if (const auto lsn = current.overlay->find(row)) output->overlay->add(out_row, *lsn);
                    ++out_row;
                }
            }
        }
        std::vector<db::SegmentRef> retired(updated->segments.begin() + static_cast<std::ptrdiff_t>(run.first),
                                            updated->segments.begin() + static_cast<std::ptrdiff_t>(run.second));
        updated->segments.erase(updated->segments.begin() + static_cast<std::ptrdiff_t>(run.first),
                                updated->segments.begin() + static_cast<std::ptrdiff_t>(run.second));
        db::Manifest next = manifest;
        next.segments.erase(next.segments.begin() + static_cast<std::ptrdiff_t>(run.first),
                            next.segments.begin() + static_cast<std::ptrdiff_t>(run.second));
        if (output) {
            updated->segments.insert(updated->segments.begin() + static_cast<std::ptrdiff_t>(run.first), *output);
            next.segments.insert(next.segments.begin() + static_cast<std::ptrdiff_t>(run.first), *meta);
        }
        next.generation = manifest.generation + 1;
        next.next_file_number = manifest.next_file_number;
        next.compactions = manifest.compactions + 1;
        db::commit_manifest(dir, next);
        manifest = next;
        publish(updated);
        // Files of the inputs disappear when the last snapshot releases them.
        for (auto& ref : retired) {
            ref.data->mark_obsolete();
            ref.generation->mark_obsolete();
        }
        writer.unlock();
        remove_obsolete_files();
        return true;
    }

    // ---------------------------------------------------------- maintenance
    void maintenance_loop() {
        std::unique_lock lock(maintenance_mutex);
        while (!stopping) {
            maintenance_cv.wait_for(lock, std::chrono::milliseconds(200),
                                    [&] { return stopping || flush_wanted || compact_wanted || completed < requested; });
            if (stopping) break;
            const std::uint64_t target = requested;
            const bool force = compact_force;
            const bool explicit_compact = compact_wanted;
            flush_wanted = false;
            compact_wanted = false;
            compact_force = false;
            lock.unlock();
            try {
                flush_frozen();
                if (explicit_compact || options.background_maintenance) {
                    while (compact_once(force && explicit_compact)) {
                        if (force && explicit_compact) break;
                    }
                }
                lock.lock();
                if (target > completed) completed = target;
            } catch (...) {
                const auto error = std::current_exception();
                std::string message = "background maintenance failed";
                try {
                    std::rethrow_exception(error);
                } catch (const std::exception& e) {
                    message += std::string(": ") + e.what();
                } catch (...) {
                }
                {
                    // Lock order is writer -> maintenance; never take the
                    // writer mutex while holding the maintenance mutex.
                    std::lock_guard writer(writer_mutex);
                    fatal = message;
                }
                writer_cv.notify_all();
                lock.lock();
                maintenance_error = error;
                completed = target;
            }
            maintenance_cv.notify_all();
        }
    }

    void run_request(bool flush_first, bool compact, bool force) {
        if (flush_first) {
            std::lock_guard writer(writer_mutex);
            if (!fatal.empty()) throw std::runtime_error("database is in a failed state: " + fatal);
            if (version->active->rows() > 0 || pending_deletes() > 0) {
                if (version->frozen) {
                    // A flush is already pending; the request below waits for it, then flushes again.
                } else {
                    freeze_locked();
                }
            }
        }
        std::unique_lock lock(maintenance_mutex);
        const std::uint64_t ticket = ++requested;
        if (compact) {
            compact_wanted = true;
            compact_force = force;
        }
        maintenance_cv.notify_all();
        maintenance_cv.wait(lock, [&] { return completed >= ticket || stopping; });
        if (maintenance_error) {
            auto error = maintenance_error;
            std::rethrow_exception(error);
        }
    }

    void flush() {
        // Two rounds handle a flush that was already in progress.
        run_request(true, false, false);
        std::shared_ptr<const db::Version> current;
        {
            std::lock_guard guard(version_mutex);
            current = version;
        }
        if (current->active->rows() > 0 || current->frozen) run_request(true, false, false);
    }

    // ---------------------------------------------------------- open/recovery
    void open() {
        std::filesystem::create_directories(dir / "segments");
        std::filesystem::create_directories(dir / "wal");
        directory_lock = io::FileLock::acquire(dir / "LOCK");
        cache = std::make_shared<db::IdBlockCache>(options.id_block_cache_bytes);

        const auto loaded = db::load_manifest(dir);
        bool fresh = false;
        if (!loaded) {
            if (!options.create_if_missing) throw std::runtime_error("database does not exist: " + dir.string());
            if (options.dimension == 0) throw std::invalid_argument("DatabaseOptions::dimension is required to create a database");
            if (options.metric != Metric::l2 && options.metric != Metric::cosine) throw std::invalid_argument("unsupported metric");
            manifest.generation = 0;
            manifest.uuid = random_uuid();
            manifest.dimension = options.dimension;
            manifest.metric = options.metric;
            fresh = true;
        } else {
            if (options.error_if_exists) throw std::runtime_error("database already exists: " + dir.string());
            manifest = loaded->manifest;
            if (options.dimension != 0 && options.dimension != manifest.dimension) {
                throw std::invalid_argument("database dimension differs from DatabaseOptions::dimension");
            }
            if (options.metric != manifest.metric && options.dimension != 0) {
                throw std::invalid_argument("database metric differs from DatabaseOptions::metric");
            }
        }
        dimension_ = manifest.dimension;
        metric_value = manifest.metric;
        options.dimension = dimension_;
        options.metric = metric_value;

        // Segments and their persisted delete generations.
        auto initial = std::make_shared<db::Version>();
        std::set<std::string> referenced;
        for (const auto& meta : manifest.segments) {
            db::SegmentRef ref;
            ref.data = std::make_shared<db::SegmentData>(dir, meta, metric_value, cache, options.paranoid_checks);
            ref.generation = meta.delete_generation == 0
                ? db::DeleteGeneration::none(meta.rows)
                : db::DeleteGeneration::open(db::delete_file(dir, meta.id, meta.delete_generation), meta.delete_generation, meta.rows);
            ref.overlay = std::make_shared<db::DeleteOverlay>();
            initial->segments.push_back(ref);
            for (const char* ext : {"vfseg", "vfid", "vfidx"}) referenced.insert(db::segment_file(dir, meta.id, ext).filename().string());
            if (meta.delete_generation != 0) referenced.insert(db::delete_file(dir, meta.id, meta.delete_generation).filename().string());
        }
        initial->active = std::make_shared<db::MemTable>(dimension_, metric_value);
        version = initial;

        // Orphans from interrupted flushes/compactions and stale temporaries.
        std::uint64_t highest = manifest.next_file_number;
        std::error_code ignored;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "segments")) {
            const std::string name = entry.path().filename().string();
            highest = std::max(highest, highest_number_in(name) + 1);
            if (referenced.count(name) == 0) {
                std::filesystem::remove(entry.path(), ignored);
                ++orphans_removed;
            }
        }
        std::filesystem::remove_all(dir / "build", ignored);
        std::vector<std::pair<std::uint64_t, std::filesystem::path>> wals;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "wal")) {
            const std::string name = entry.path().filename().string();
            const auto number = file_number_of(name);
            if (!number || name.find(".tmp") != std::string::npos) {
                std::filesystem::remove(entry.path(), ignored);
                continue;
            }
            highest = std::max(highest, *number + 1);
            if (*number < manifest.wal_min_sequence) {
                std::filesystem::remove(entry.path(), ignored);
                ++orphans_removed;
            } else {
                wals.emplace_back(*number, entry.path());
            }
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            if (name.find(".tmp") != std::string::npos) std::filesystem::remove(entry.path(), ignored);
        }
        manifest.next_file_number = highest;
        // A crash between writing MANIFEST-<g> and switching CURRENT leaves a
        // complete but uncommitted manifest; never reuse its generation.
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("MANIFEST-", 0) == 0) manifest.generation = std::max(manifest.generation, highest_number_in(name));
        }

        // Replay unflushed operations.
        std::sort(wals.begin(), wals.end());
        next_lsn = manifest.flushed_lsn + 1;
        for (std::size_t i = 0; i < wals.size(); ++i) {
            const bool newest = i + 1 == wals.size();
            const auto result = db::read_wal(wals[i].second, dimension_, newest,
                [&](std::uint64_t first_lsn, const WriteBatch& batch) {
                    const std::uint64_t last = first_lsn + batch.size() - 1;
                    if (last <= manifest.flushed_lsn) return;
                    if (first_lsn <= manifest.flushed_lsn) throw std::runtime_error("WAL batch straddles the flushed LSN");
                    if (first_lsn < next_lsn) throw std::runtime_error("WAL LSNs are not increasing");
                    apply_batch(batch, first_lsn);
                    next_lsn = last + 1;
                    ++recovered_records;
                });
            if (result.invalid_tail) {
                // Point-in-time recovery: drop the torn tail (never acknowledged:
                // acknowledgements follow fdatasync of everything before them).
                truncated_bytes += result.file_bytes - result.valid_bytes;
                if (result.valid_bytes < db::kWalHeaderBytes) {
                    std::filesystem::remove(wals[i].second, ignored);
                } else {
                    io::File file = io::File::open_read_write(wals[i].second);
                    file.truncate(result.valid_bytes);
                    file.sync();
                }
            }
        }
        const auto sequence = manifest.next_file_number++;
        wal = db::WalWriter::create(db::wal_file(dir, sequence), sequence, dimension_, next_lsn);
        if (fresh) manifest.wal_min_sequence = sequence;
        manifest.generation += 1;
        db::commit_manifest(dir, manifest);
        visible_lsn = next_lsn - 1;
        remove_obsolete_files();
        maintenance = std::thread([this] { maintenance_loop(); });
        std::lock_guard writer(writer_mutex);
        if (version->active->rows() >= options.memtable_max_rows) freeze_locked();
    }

    void close() {
        {
            std::lock_guard lock_guard(maintenance_mutex);
            stopping = true;
        }
        maintenance_cv.notify_all();
        if (maintenance.joinable()) maintenance.join();
        std::lock_guard writer(writer_mutex);
        writer_cv.notify_all();
        wal.close();
    }

    DatabaseStats stats() const {
        DatabaseStats s;
        const auto state = snapshot_state();
        s.last_lsn = state->lsn;
        {
            std::lock_guard writer(writer_mutex);
            s.flushed_lsn = manifest.flushed_lsn;
            s.manifest_generation = manifest.generation;
            s.flushes = manifest.flushes;
            s.compactions = manifest.compactions;
        }
        const auto& v = *state->version;
        s.memtable_rows = v.active->rows();
        s.frozen_memtables = v.frozen ? 1 : 0;
        s.segments = v.segments.size();
        for (const auto& ref : v.segments) {
            s.segment_rows += ref.data->rows();
            s.deleted_rows += ref.deleted_count();
        }
        std::uint64_t live = s.segment_rows - s.deleted_rows;
        for (const auto* table : {v.active.get(), v.frozen.get()}) {
            if (table == nullptr) continue;
            table->scan_visible(state->lsn, [&](std::uint32_t, std::uint64_t, const float*, bool) { ++live; });
        }
        s.live_rows = live;
        std::error_code ignored;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ignored)) {
            if (!entry.is_regular_file(ignored)) continue;
            const auto size = entry.file_size(ignored);
            s.disk_bytes += size;
            if (entry.path().parent_path().filename() == "wal") s.wal_bytes += size;
        }
        s.group_commits = group_commits.load();
        s.batches_written = batches_written.load();
        s.id_cache_hits = cache->hits();
        s.id_cache_misses = cache->misses();
        s.recovered_wal_records = recovered_records;
        s.recovery_truncated_bytes = truncated_bytes;
        s.orphan_files_removed = orphans_removed;
        return s;
    }
};

// ============================================================== search

namespace {

struct Candidate {
    float distance;
    std::uint64_t id;
    std::size_t source; // 0 = newest source.
};

std::vector<SearchHit> search_state(const Snapshot::State& state, std::span<const float> query, std::size_t top_k,
                                    const SearchOptions& options) {
    if (query.size() != state.dimension) throw std::invalid_argument("query dimension does not match the database");
    for (const float value : query) {
        if (!std::isfinite(value)) throw std::invalid_argument("query cannot contain NaN or infinity");
    }
    if (top_k == 0) return {};
    const auto& v = *state.version;
    const db::StoredQuery stored = db::make_stored_query(state.metric, query);
    std::vector<Candidate> candidates;
    std::size_t source = 0;
    const auto keep_best = [&](std::vector<Candidate>& local) {
        if (local.size() > top_k) {
            std::nth_element(local.begin(), local.begin() + static_cast<std::ptrdiff_t>(top_k), local.end(),
                             [](const Candidate& a, const Candidate& b) {
                                 return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
                             });
            local.resize(top_k);
        }
        candidates.insert(candidates.end(), local.begin(), local.end());
    };
    // Memtables (newest first).
    for (const auto* table : {v.active.get(), v.frozen.get()}) {
        if (table != nullptr) {
            std::vector<Candidate> local;
            table->scan_visible(state.lsn, [&](std::uint32_t, std::uint64_t id, const float* row, bool zero) {
                local.push_back(Candidate{db::exact_distance(state.metric, stored, row, zero, state.dimension), id, source});
            });
            keep_best(local);
        }
        ++source;
    }
    // Segments, newest first. Each segment's candidates go to its own slot,
    // so the merged result does not depend on segment_threads.
    const std::size_t segment_count = v.segments.size();
    const std::size_t first_segment_source = source;
    std::vector<std::vector<Candidate>> per_segment(segment_count);
    detail::parallel_for(0, segment_count, std::max<std::size_t>(options.segment_threads, 1), 1,
                         [&](std::size_t index, std::size_t) {
        const auto& ref = v.segments[segment_count - 1 - index];
        const std::size_t segment_source = first_segment_source + index;
        std::vector<float> scratch(state.dimension);
        const auto rows = ref.data->rows();
        auto& local = per_segment[index];
        const auto* graph = ref.data->graph();
        if (graph != nullptr && !options.exact) {
            // Widen the beam in proportion to the deleted fraction (bounded).
            const double deleted = static_cast<double>(ref.deleted_count()) / static_cast<double>(std::max<std::uint64_t>(rows, 1));
            const double widen = std::min(4.0, 1.0 / std::max(0.25, 1.0 - deleted));
            const auto list = static_cast<std::size_t>(std::ceil(static_cast<double>(std::max(options.search_list, top_k)) * widen));
            const auto hits = graph->search_rows(query, top_k, std::min<std::size_t>(list, rows),
                                                 [&](std::uint32_t row) { return !ref.deleted_at(row, state.lsn); });
            for (const auto& hit : hits) local.push_back(Candidate{hit.distance, hit.id, segment_source});
        } else {
            for (std::uint32_t row = 0; row < rows; ++row) {
                if (ref.deleted_at(row, state.lsn)) continue;
                const auto raw = ref.data->vectors().vector(row);
                const bool zero = db::to_stored(state.metric, raw.data(), scratch.data(), state.dimension);
                local.push_back(Candidate{db::exact_distance(state.metric, stored, scratch.data(), zero, state.dimension),
                                          ref.data->vectors().id(row), segment_source});
            }
        }
    });
    for (auto& local : per_segment) keep_best(local);
    // Defensive deduplication: at most one visible version per id should
    // exist; if not, keep the newest source's.
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.id != b.id ? a.id < b.id : a.source < b.source;
    });
    candidates.erase(std::unique(candidates.begin(), candidates.end(),
                                 [](const Candidate& a, const Candidate& b) { return a.id == b.id; }),
                     candidates.end());
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
    });
    if (candidates.size() > top_k) candidates.resize(top_k);
    std::vector<SearchHit> hits;
    hits.reserve(candidates.size());
    for (const auto& c : candidates) hits.push_back(SearchHit{c.id, c.distance});
    return hits;
}

std::optional<std::vector<float>> get_state(const Snapshot::State& state, std::uint64_t id) {
    const auto& v = *state.version;
    for (const auto* table : {v.active.get(), v.frozen.get()}) {
        if (table == nullptr) continue;
        if (auto found = table->get_visible(id, state.lsn)) return found;
    }
    for (auto it = v.segments.rbegin(); it != v.segments.rend(); ++it) {
        if (const auto row = it->data->ids().lookup(id)) {
            if (it->deleted_at(*row, state.lsn)) return std::nullopt;
            const auto raw = it->data->vectors().vector(*row);
            return std::vector<float>(raw.begin(), raw.end());
        }
    }
    return std::nullopt;
}

} // namespace

// ============================================================== public API

std::uint64_t Snapshot::lsn() const noexcept { return state_ ? state_->lsn : 0; }

std::vector<SearchHit> Snapshot::search(std::span<const float> query, std::size_t top_k, const SearchOptions& options) const {
    if (!state_) throw std::logic_error("snapshot is empty");
    return search_state(*state_, query, top_k, options);
}

std::optional<std::vector<float>> Snapshot::get(std::uint64_t id) const {
    if (!state_) throw std::logic_error("snapshot is empty");
    return get_state(*state_, id);
}

Database::Database(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Database::~Database() {
    if (impl_) impl_->close();
}

std::unique_ptr<Database> Database::open(const std::filesystem::path& directory, const DatabaseOptions& options) {
    if (options.memtable_max_rows == 0) throw std::invalid_argument("memtable_max_rows must be positive");
    auto impl = std::make_unique<Impl>();
    impl->dir = directory;
    impl->options = options;
    impl->open();
    return std::unique_ptr<Database>(new Database(std::move(impl)));
}

std::uint64_t Database::write(const WriteBatch& batch) { return impl_->write(batch); }

std::uint64_t Database::upsert(std::uint64_t id, std::span<const float> vector) {
    WriteBatch batch(impl_->dimension_);
    batch.upsert(id, vector);
    return impl_->write(batch);
}

std::uint64_t Database::remove(std::uint64_t id) {
    WriteBatch batch(impl_->dimension_);
    batch.remove(id);
    return impl_->write(batch);
}

Snapshot Database::snapshot() const { return Snapshot(impl_->snapshot_state()); }

std::vector<SearchHit> Database::search(std::span<const float> query, std::size_t top_k, const SearchOptions& options) const {
    return search_state(*impl_->snapshot_state(), query, top_k, options);
}

std::optional<std::vector<float>> Database::get(std::uint64_t id) const { return get_state(*impl_->snapshot_state(), id); }

void Database::flush() { impl_->flush(); }

void Database::compact(bool force) {
    impl_->flush();
    impl_->run_request(false, true, force);
}

DatabaseStats Database::stats() const { return impl_->stats(); }
std::size_t Database::dimension() const noexcept { return impl_->dimension_; }
Metric Database::metric() const noexcept { return impl_->metric_value; }

} // namespace vectorforge
