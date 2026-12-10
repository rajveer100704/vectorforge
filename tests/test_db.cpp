// Storage engine tests (WAL, manifest, ID files, engine, recovery, crashes).
// In-repo framework, same conventions as test_main.cpp.

#include "vectorforge/database.hpp"
#include "vectorforge/io/file.hpp"

#include "../src/db/id_index.hpp"
#include "../src/db/manifest.hpp"
#include "../src/db/storage.hpp"
#include "../src/db/wal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace vectorforge;

namespace {

int failures = 0;
void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
template <typename Fn>
void check_throws(Fn&& fn, const std::string& message) {
    try { fn(); check(false, message); } catch (const std::exception&) { check(true, message); }
}

fs::path temp_dir(const std::string& name) {
    const auto path = fs::temp_directory_path() / ("vectorforge-db-" + std::to_string(::getpid()) + "-" + name);
    fs::remove_all(path);
    fs::create_directories(path);
    return path;
}

constexpr std::size_t kDim = 8;

std::vector<float> vector_for(std::uint64_t id, std::uint64_t version) {
    std::mt19937_64 generator(id * 1000003ULL + version);
    std::normal_distribution<float> unit(0.0F, 1.0F);
    std::vector<float> v(kDim);
    for (auto& x : v) x = unit(generator);
    return v;
}

double l2(const std::vector<float>& a, std::span<const float> b) {
    double sum = 0.0;
    for (std::size_t d = 0; d < a.size(); ++d) {
        const double delta = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        sum += delta * delta;
    }
    return sum;
}

DatabaseOptions small_options() {
    DatabaseOptions options;
    options.dimension = kDim;
    options.metric = Metric::l2;
    options.memtable_max_rows = 300;
    options.max_pending_deletes = 400;
    options.index_min_rows = 400;
    options.graph_max_degree = 12;
    options.graph_build_list = 32;
    options.graph_threads = 2;
    options.build_memory_budget_bytes = 64ULL << 20U;
    options.max_segments = 4;
    options.compaction_fan_in = 3;
    return options;
}

using Model = std::map<std::uint64_t, std::vector<float>>;

// Deterministic op stream: op i -> (upsert or remove, id, version).
struct Op {
    bool upsert;
    std::uint64_t id;
    std::uint64_t version;
};
std::vector<Op> make_ops(std::size_t count, std::uint64_t seed, std::uint64_t id_space) {
    std::mt19937_64 generator(seed);
    std::vector<Op> ops;
    for (std::size_t i = 0; i < count; ++i) {
        const bool upsert = generator() % 100 < 75;
        ops.push_back(Op{upsert, generator() % id_space, i});
    }
    return ops;
}
void apply_model(Model& model, const Op& op) {
    if (op.upsert) model[op.id] = vector_for(op.id, op.version);
    else model.erase(op.id);
}

// Full consistency check of a database (or snapshot) against a model.
template <typename Source>
bool matches_model(const Source& source, const Model& model, std::uint64_t id_space, std::string& why) {
    for (std::uint64_t id = 0; id < id_space; ++id) {
        const auto got = source.get(id);
        const auto it = model.find(id);
        if (static_cast<bool>(got) != (it != model.end())) {
            why = "get(" + std::to_string(id) + ") presence mismatch";
            return false;
        }
        if (got && *got != it->second) {
            why = "get(" + std::to_string(id) + ") value mismatch";
            return false;
        }
    }
    // Exact search must equal brute force over the model.
    for (int q = 0; q < 5; ++q) {
        const auto query = vector_for(999'999 + static_cast<std::uint64_t>(q), 7);
        const std::size_t k = 10;
        SearchOptions exact;
        exact.exact = true;
        const auto hits = source.search(query, k, exact);
        std::vector<std::pair<double, std::uint64_t>> truth;
        for (const auto& [id, v] : model) truth.emplace_back(l2(v, query), id);
        std::sort(truth.begin(), truth.end());
        if (truth.size() > k) truth.resize(k);
        if (hits.size() != truth.size()) {
            why = "exact search size mismatch";
            return false;
        }
        for (std::size_t i = 0; i < hits.size(); ++i) {
            if (std::abs(hits[i].distance - truth[i].first) > 1e-3 * std::max(1.0, truth[i].first)) {
                why = "exact search distance mismatch";
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------- WAL

void test_wal() {
    const auto dir = temp_dir("wal");
    const auto path = dir / "00000001.wal";
    std::vector<std::uint64_t> record_ends;
    {
        auto wal = db::WalWriter::create(path, 1, kDim, 1);
        std::uint64_t lsn = 1;
        for (int b = 0; b < 6; ++b) {
            WriteBatch batch(kDim);
            for (int i = 0; i < 3; ++i) batch.upsert(static_cast<std::uint64_t>(b * 10 + i), vector_for(b, i));
            batch.remove(static_cast<std::uint64_t>(b * 10 + 9));
            wal.append(batch, lsn);
            lsn += batch.size();
            wal.commit(true);
            record_ends.push_back(wal.size());
        }
    }
    std::size_t applied = 0;
    const auto full = db::read_wal(path, kDim, false, [&](std::uint64_t, const WriteBatch& b) { applied += b.size(); });
    check(full.records == 6 && applied == 24 && !full.invalid_tail, "WAL round-trips every record");

    // Truncate at every byte offset inside the last record: earlier records survive, never an exception.
    const auto bytes = io::read_file(path);
    bool all_ok = true;
    for (std::uint64_t cut = record_ends[4]; cut < record_ends[5]; ++cut) {
        const auto torn = dir / "torn.wal";
        {
            io::File out = io::File::create_truncate(torn);
            out.pwrite_exact(bytes.data(), cut, 0);
        }
        std::uint64_t records = 0;
        try {
            const auto r = db::read_wal(torn, kDim, true, [&](std::uint64_t, const WriteBatch&) { ++records; });
            all_ok = all_ok && records == 5 && (cut == record_ends[4] ? !r.invalid_tail : r.invalid_tail) &&
                     r.valid_bytes == record_ends[4];
        } catch (const std::exception&) {
            all_ok = false;
        }
    }
    check(all_ok, "a WAL torn at any byte of its last record recovers every complete record");

    // A flipped bit inside an earlier record: tolerated as a tail only in the newest WAL.
    auto corrupt = bytes;
    corrupt[static_cast<std::size_t>(record_ends[1] + 20)] ^= std::byte{0x10};
    {
        io::File out = io::File::create_truncate(dir / "corrupt.wal");
        out.pwrite_exact(corrupt.data(), corrupt.size(), 0);
    }
    check_throws([&] { (void)db::read_wal(dir / "corrupt.wal", kDim, false, [](std::uint64_t, const WriteBatch&) {}); },
                 "corruption in a non-newest WAL is reported, not silently dropped");
    std::uint64_t kept = 0;
    const auto r = db::read_wal(dir / "corrupt.wal", kDim, true, [&](std::uint64_t, const WriteBatch&) { ++kept; });
    check(kept == 2 && r.invalid_tail, "newest WAL recovers to the last valid record before corruption");
    fs::remove_all(dir);
}

// ---------------------------------------------------------------- manifest

void test_manifest() {
    const auto dir = temp_dir("manifest");
    db::Manifest m;
    m.uuid = "abc";
    m.dimension = kDim;
    m.metric = Metric::l2;
    m.generation = 1;
    m.flushed_lsn = 10;
    db::SegmentMeta s;
    s.id = 4;
    s.rows = 100;
    s.vectors = {123, 456};
    s.ids = {7, 8};
    s.has_graph = true;
    s.graph = {9, 10};
    s.delete_generation = 6;
    s.deletes = {11, 12};
    s.deleted_rows = 3;
    m.segments.push_back(s);
    db::commit_manifest(dir, m);
    m.generation = 2;
    m.flushed_lsn = 20;
    db::commit_manifest(dir, m);
    auto loaded = db::load_manifest(dir);
    check(loaded && !loaded->used_fallback && loaded->manifest.generation == 2 && loaded->manifest.flushed_lsn == 20 &&
              loaded->manifest.segments.size() == 1 && loaded->manifest.segments[0].deleted_rows == 3 &&
              loaded->manifest.segments[0].has_graph,
          "manifest commit/load round-trips every field");
    { std::ofstream current(dir / "CURRENT", std::ios::trunc); current << "garbage"; }
    loaded = db::load_manifest(dir);
    check(loaded && loaded->used_fallback && loaded->manifest.generation == 2,
          "corrupt CURRENT falls back to the newest valid manifest");
    { std::ofstream newest(db::manifest_path(dir, 3)); newest << "VFMANIFEST 1\ngeneration 3\ncrc 1\n"; }
    loaded = db::load_manifest(dir);
    check(loaded && loaded->manifest.generation == 2, "a partially written newer manifest is ignored");
    fs::remove_all(dir);
}

// ---------------------------------------------------------------- ID files

void test_id_files() {
    const auto dir = temp_dir("ids");
    std::mt19937_64 generator(3);
    std::vector<db::IdEntry> entries;
    for (std::uint32_t row = 0; row < 5000; ++row) entries.push_back(db::IdEntry{generator() % 3000, row});
    // Force an id whose versions span a block boundary.
    for (std::uint32_t row = 5000; row < 5800; ++row) entries.push_back(db::IdEntry{1500, row});
    db::IdSorter sorter(dir, 1024); // Small runs exercise the external merge.
    for (const auto& e : entries) sorter.add(e.id, e.row);
    (void)sorter.write(dir / "ids.vfid");
    auto cache = std::make_shared<db::IdBlockCache>(16 * 4096);
    db::IdFileReader reader(dir / "ids.vfid", 1, cache);
    std::map<std::uint64_t, std::uint32_t> newest;
    for (const auto& e : entries) newest[e.id] = std::max(newest[e.id], e.row);
    bool all = reader.entries() == entries.size();
    for (const auto& [id, row] : newest) all = all && reader.lookup(id) == row;
    for (std::uint64_t id = 3000; id < 3200; ++id) all = all && !reader.lookup(id);
    check(all, "ID file lookups return the newest row and reject absent ids (external sort, spanning blocks)");
    check(cache->used_bytes() <= 16 * 4096, "ID block cache stays within its byte budget");
    check(cache->hits() + cache->misses() > 0, "ID lookups go through the block cache");
    {
        std::fstream file(dir / "ids.vfid", std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(64 + 4096 * 2 + 100);
        file.put('\x7f');
    }
    db::IdFileReader damaged(dir / "ids.vfid", 2, nullptr);
    bool detected = false;
    for (const auto& [id, row] : newest) {
        try { (void)damaged.lookup(id); } catch (const std::runtime_error&) { detected = true; break; }
    }
    check(detected, "a corrupted ID block is detected by its checksum");
    fs::remove_all(dir);
}

// ---------------------------------------------------------------- engine

void test_model_workload() {
    const auto dir = temp_dir("model");
    const std::uint64_t id_space = 1500;
    const auto ops = make_ops(6000, 11, id_space);
    Model model;
    {
        auto database = Database::open(dir, small_options());
        std::size_t i = 0;
        while (i < ops.size()) {
            WriteBatch batch(kDim);
            std::set<std::uint64_t> ids;
            const std::size_t end = std::min(ops.size(), i + 1 + (i % 7));
            for (; i < end; ++i) {
                if (!ids.insert(ops[i].id).second) break;
                if (ops[i].upsert) batch.upsert(ops[i].id, vector_for(ops[i].id, ops[i].version));
                else batch.remove(ops[i].id);
                apply_model(model, ops[i]);
            }
            database->write(batch);
            if (i % 1700 < 7) database->flush();
        }
        std::string why;
        { const bool ok_ = matches_model(*database, model, id_space, why); check(ok_, "engine matches the model during a mixed workload: " + why); }
        const auto stats = database->stats();
        check(stats.segments >= 1 && stats.flushes >= 1, "workload produced flushed segments");
        database->compact(false);
        { const bool ok_ = matches_model(*database, model, id_space, why); check(ok_, "engine matches the model after policy compaction: " + why); }
        database->compact(true);
        { const bool ok_ = database->stats().segments <= 1 && matches_model(*database, model, id_space, why);
          check(ok_, "engine matches the model after a full compaction: " + why); }
        // Approximate search quality on the compacted (graph-indexed) segment.
        double recall = 0.0;
        for (int q = 0; q < 20; ++q) {
            const auto query = vector_for(777'000 + static_cast<std::uint64_t>(q), 3);
            SearchOptions exact;
            exact.exact = true;
            const auto truth = database->search(query, 10, exact);
            const auto approx = database->search(query, 10);
            for (const auto& a : approx) {
                for (const auto& t : truth) recall += a.id == t.id ? 0.005 : 0.0;
            }
        }
        check(recall >= 0.9, "approximate multi-segment search has recall@10 >= 0.9 (" + std::to_string(recall) + ")");
    }
    {
        auto reopened = Database::open(dir, small_options());
        std::string why;
        { const bool ok_ = matches_model(*reopened, model, id_space, why); check(ok_, "reopened database matches the model: " + why); }
        // More writes after reopen, then reopen without flushing (WAL replay).
        for (std::uint64_t id = 0; id < 50; ++id) {
            reopened->upsert(id, vector_for(id, 123'456));
            model[id] = vector_for(id, 123'456);
        }
        reopened->remove(60);
        model.erase(60);
    }
    {
        auto replayed = Database::open(dir, small_options());
        std::string why;
        { const bool ok_ = matches_model(*replayed, model, id_space, why); check(ok_, "WAL replay restores unflushed writes: " + why); }
        check(replayed->stats().recovered_wal_records > 0, "recovery reports replayed WAL records");
    }
    fs::remove_all(dir);
}

void test_snapshots_and_reclamation() {
    const auto dir = temp_dir("snap");
    auto database = Database::open(dir, small_options());
    Model model;
    for (std::uint64_t id = 0; id < 900; ++id) {
        database->upsert(id, vector_for(id, 1));
        model[id] = vector_for(id, 1);
    }
    database->flush();
    const Snapshot before = database->snapshot();
    const Model model_before = model;
    for (std::uint64_t id = 0; id < 900; id += 3) {
        database->upsert(id, vector_for(id, 2));
        model[id] = vector_for(id, 2);
    }
    for (std::uint64_t id = 1; id < 900; id += 7) {
        database->remove(id);
        model.erase(id);
    }
    std::set<std::string> files_before;
    for (const auto& e : fs::directory_iterator(dir / "segments")) files_before.insert(e.path().filename().string());
    database->compact(true);
    std::string why;
    { const bool ok_ = matches_model(before, model_before, 900, why); check(ok_, "a snapshot is unaffected by later writes, flushes and compaction: " + why); }
    { const bool ok_ = matches_model(*database, model, 900, why); check(ok_, "current view reflects all writes after compaction: " + why); }
    std::size_t still_present = 0;
    for (const auto& name : files_before) still_present += fs::exists(dir / "segments" / name) ? 1 : 0;
    check(still_present > 0, "compacted input files survive while a snapshot references them");
    { const Snapshot released = before; (void)released; }
    const_cast<Snapshot&>(before) = Snapshot{};
    std::size_t remaining = 0;
    for (const auto& name : files_before) {
        if (name.find(".vfseg") != std::string::npos) remaining += fs::exists(dir / "segments" / name) ? 1 : 0;
    }
    check(remaining == 0, "compacted input files are reclaimed once no snapshot references them");
    check_throws([&] { auto second = Database::open(dir, small_options()); }, "a second open of the same directory is refused (lock)");
    database.reset();
    { std::ofstream orphan(dir / "segments" / "seg-99999999.vfseg"); orphan << "orphan"; }
    auto reopened = Database::open(dir, small_options());
    check(!fs::exists(dir / "segments" / "seg-99999999.vfseg") && reopened->stats().orphan_files_removed >= 1,
          "orphan segment files are removed at open");
    { const bool ok_ = matches_model(*reopened, model, 900, why); check(ok_, "state is intact after orphan cleanup: " + why); }
    fs::remove_all(dir);
}

void test_concurrent_readers() {
    const auto dir = temp_dir("concurrent");
    auto options = small_options();
    auto database = Database::open(dir, options);
    for (std::uint64_t id = 0; id < 600; ++id) database->upsert(id, vector_for(id, 0));
    std::atomic<bool> stop{false};
    std::atomic<std::size_t> violations{0};
    std::atomic<std::size_t> reads{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) {
        readers.emplace_back([&, t] {
            std::uint64_t q = static_cast<std::uint64_t>(t);
            while (!stop.load()) {
                const Snapshot snap = database->snapshot();
                const auto query = vector_for(500'000 + (q++ % 50), 1);
                SearchOptions parallel;
                parallel.segment_threads = 3;
                const auto first = snap.search(query, 10);
                const auto second = snap.search(query, 10, parallel); // Must equal the sequential result.
                std::set<std::uint64_t> ids;
                bool ok = first.size() == second.size();
                for (std::size_t i = 0; ok && i < first.size(); ++i) {
                    ok = first[i].id == second[i].id && first[i].distance == second[i].distance && ids.insert(first[i].id).second;
                    if (ok) {
                        const auto stored = snap.get(first[i].id);
                        ok = stored && std::abs(l2(*stored, query) - first[i].distance) < 1e-3;
                    }
                }
                if (!ok) violations.fetch_add(1);
                reads.fetch_add(1);
            }
        });
    }
    std::mt19937_64 generator(5);
    for (int i = 0; i < 3000; ++i) {
        const std::uint64_t id = generator() % 900;
        if (generator() % 4 == 0) database->remove(id);
        else database->upsert(id, vector_for(id, static_cast<std::uint64_t>(i) + 10));
        if (i % 1000 == 999) database->compact(false);
    }
    database->compact(true);
    stop.store(true);
    for (auto& r : readers) r.join();
    check(violations.load() == 0 && reads.load() > 0,
          "concurrent snapshot readers see stable, unique, self-consistent results during writes and compaction (" +
              std::to_string(reads.load()) + " reads)");
    fs::remove_all(dir);
}

void test_group_commit() {
    const auto dir = temp_dir("group");
    auto database = Database::open(dir, small_options());
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t] {
            for (std::uint64_t i = 0; i < 100; ++i) {
                database->upsert(static_cast<std::uint64_t>(t) * 1000 + i, vector_for(i, static_cast<std::uint64_t>(t)));
            }
        });
    }
    for (auto& w : writers) w.join();
    const auto stats = database->stats();
    check(stats.batches_written == 400 && stats.live_rows == 400, "concurrent writers all commit");
    check(stats.group_commits <= stats.batches_written, "group commit never syncs more than once per batch");
    std::cout << "group commit: " << stats.batches_written << " batches in " << stats.group_commits << " fdatasync groups\n";
    check_throws([&] {
        WriteBatch duplicate(kDim);
        duplicate.upsert(1, vector_for(1, 1));
        duplicate.remove(1);
        database->write(duplicate);
    }, "a batch containing the same id twice is rejected");
    check_throws([&] { database->upsert(1, std::vector<float>(kDim + 1, 0.0F)); }, "wrong-dimension upserts are rejected");
    fs::remove_all(dir);
}

// ---------------------------------------------------------------- crashes

// Child: runs the deterministic workload, reporting each acknowledged op
// index through `fd`; may be killed at any time or exit at a fault point.
[[noreturn]] void crash_child(const fs::path& dir, const std::vector<Op>& ops, int fd, bool explicit_maintenance) {
    try {
        auto database = Database::open(dir, small_options());
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].upsert) database->upsert(ops[i].id, vector_for(ops[i].id, ops[i].version));
            else database->remove(ops[i].id);
            const auto acked = static_cast<std::uint32_t>(i + 1);
            if (::write(fd, &acked, sizeof(acked)) != sizeof(acked)) ::_exit(4);
            if (explicit_maintenance && i % 400 == 399) {
                database->flush();
                if (i % 1200 == 1199) database->compact(i % 2400 == 2399);
            }
        }
        ::_exit(0);
    } catch (...) {
        ::_exit(3);
    }
}

std::uint32_t read_acked(int fd) {
    std::uint32_t last = 0, value = 0;
    while (::read(fd, &value, sizeof(value)) == sizeof(value)) last = value;
    return last;
}

// After recovery the state must equal the model after `acked` or `acked + 1`
// ops (the op in flight when the crash happened may or may not be durable).
bool recovered_correctly(const fs::path& dir, const std::vector<Op>& ops, std::uint32_t acked, std::uint64_t id_space,
                         std::string& why) {
    auto database = Database::open(dir, small_options());
    Model model;
    for (std::uint32_t i = 0; i < acked; ++i) apply_model(model, ops[i]);
    if (matches_model(*database, model, id_space, why)) return true;
    if (acked < ops.size()) {
        apply_model(model, ops[acked]);
        std::string second;
        if (matches_model(*database, model, id_space, second)) return true;
    }
    return false;
}

const char* g_crash_point = nullptr;
int g_crash_countdown = 0;
void crash_handler(const char* point) {
    if (g_crash_point != nullptr && std::strcmp(point, g_crash_point) == 0 && --g_crash_countdown <= 0) ::_exit(0);
}

void test_crash_recovery() {
    const std::uint64_t id_space = 700;
    const auto ops = make_ops(3000, 21, id_space);

    // Random SIGKILLs across repeated restarts of the same directory.
    {
        const auto dir = temp_dir("kill");
        std::mt19937 generator(8);
        std::uniform_int_distribution<int> delay(2'000, 120'000);
        bool all_ok = true;
        int kills = 0;
        std::string why;
        for (int round = 0; round < 8; ++round) {
            fs::remove_all(dir);
            int pipe_fds[2];
            if (::pipe(pipe_fds) != 0) throw std::runtime_error("pipe");
            const pid_t child = ::fork();
            if (child == 0) {
                ::close(pipe_fds[0]);
                crash_child(dir, ops, pipe_fds[1], true);
            }
            ::close(pipe_fds[1]);
            ::usleep(static_cast<useconds_t>(delay(generator)));
            if (::kill(child, SIGKILL) == 0) ++kills;
            int status = 0;
            ::waitpid(child, &status, 0);
            const auto acked = read_acked(pipe_fds[0]);
            ::close(pipe_fds[0]);
            if (!recovered_correctly(dir, ops, acked, id_space, why)) {
                all_ok = false;
                std::cerr << "  kill round " << round << " acked=" << acked << ": " << why << '\n';
            }
        }
        check(all_ok && kills > 0, "every acknowledged write survives SIGKILL at random points (" + std::to_string(kills) + " kills)");
        fs::remove_all(dir);
    }

    // Crash exactly at each named fault point (process exits there).
    const std::vector<std::pair<const char*, int>> points{
        {"wal:after_write", 37}, {"wal:after_sync", 61}, {"segment:after_vectors", 1}, {"segment:after_ids", 1},
        {"segment:after_graph", 2}, {"flush:before_manifest", 2}, {"manifest:before_write", 3},
        {"manifest:after_manifest", 3}, {"manifest:after_current", 4}, {"compact:before_manifest", 1}};
    bool all_points_ok = true;
    for (const auto& [point, countdown] : points) {
        const auto dir = temp_dir(std::string("fault-") + std::to_string(std::hash<std::string>{}(point)));
        int pipe_fds[2];
        if (::pipe(pipe_fds) != 0) throw std::runtime_error("pipe");
        const pid_t child = ::fork();
        if (child == 0) {
            ::close(pipe_fds[0]);
            g_crash_point = point;
            g_crash_countdown = countdown;
            io::set_fault_handler(crash_handler);
            crash_child(dir, ops, pipe_fds[1], true);
        }
        ::close(pipe_fds[1]);
        int status = 0;
        ::waitpid(child, &status, 0);
        const auto acked = read_acked(pipe_fds[0]);
        ::close(pipe_fds[0]);
        std::string why;
        const bool ok = recovered_correctly(dir, ops, acked, id_space, why);
        if (!ok) std::cerr << "  fault point " << point << " acked=" << acked << ": " << why << '\n';
        all_points_ok = all_points_ok && ok && acked < ops.size();
        fs::remove_all(dir);
    }
    check(all_points_ok, "crashes at every WAL, segment, flush, manifest and compaction fault point recover all acknowledged writes");

    // Manifest publication failure (I/O error, not a crash): the database
    // refuses further writes; reopening recovers every acknowledged write.
    {
        const auto dir = temp_dir("manifest-failure");
        Model model;
        {
            auto database = Database::open(dir, small_options());
            for (std::uint64_t id = 0; id < 200; ++id) {
                database->upsert(id, vector_for(id, 5));
                model[id] = vector_for(id, 5);
            }
            g_crash_point = "manifest:before_write";
            io::set_fault_handler([](const char* p) {
                if (std::strcmp(p, "manifest:before_write") == 0) throw std::runtime_error("injected manifest I/O error");
            });
            bool failed = false;
            try { database->flush(); } catch (const std::exception&) { failed = true; }
            io::set_fault_handler(nullptr);
            check(failed, "a failed manifest publication surfaces as an error");
            check_throws([&] { database->upsert(5000, vector_for(5000, 1)); }, "writes are refused after a failed manifest publication");
        }
        auto reopened = Database::open(dir, small_options());
        std::string why;
        { const bool ok_ = matches_model(*reopened, model, 300, why); check(ok_, "reopen after a failed manifest publication recovers all writes: " + why); }
        fs::remove_all(dir);
    }

    // Torn WAL tail and older-WAL corruption on disk.
    {
        const auto dir = temp_dir("torn");
        Model model;
        {
            auto database = Database::open(dir, small_options());
            for (std::uint64_t id = 0; id < 50; ++id) {
                database->upsert(id, vector_for(id, 9));
                model[id] = vector_for(id, 9);
            }
        }
        fs::path newest;
        for (const auto& e : fs::directory_iterator(dir / "wal")) {
            if (newest.empty() || e.path().filename() > newest.filename()) newest = e.path();
        }
        // Reopening created an empty newest WAL; tear the one holding records.
        std::vector<fs::path> wals;
        for (const auto& e : fs::directory_iterator(dir / "wal")) wals.push_back(e.path());
        std::sort(wals.begin(), wals.end());
        fs::path with_records;
        for (const auto& w : wals) {
            if (fs::file_size(w) > db::kWalHeaderBytes) with_records = w;
        }
        const auto size = fs::file_size(with_records);
        { std::ofstream append(with_records, std::ios::binary | std::ios::app); append << "torn-partial-record"; }
        auto database = Database::open(dir, small_options());
        std::string why;
        check(database->stats().recovery_truncated_bytes > 0 || fs::file_size(with_records) == size,
              "a torn WAL tail is detected and truncated");
        { const bool ok_ = matches_model(*database, model, 60, why); check(ok_, "all acknowledged writes survive a torn WAL tail: " + why); }
        database.reset();
        // Corrupt a record in the middle of a WAL that is no longer the newest.
        {
            std::fstream file(with_records, std::ios::binary | std::ios::in | std::ios::out);
            file.seekp(static_cast<std::streamoff>(db::kWalHeaderBytes + 30));
            file.put('\x55');
        }
        check_throws([&] { auto broken = Database::open(dir, small_options()); },
                     "corruption inside an older WAL is reported at open instead of silently losing writes");
        fs::remove_all(dir);
    }
}


// ---------------------------------------------------------------- targeted audits

void test_delete_bitmap_boundaries() {
    const auto dir = temp_dir("bitmap");
    for (const std::uint64_t rows : {1ULL, 63ULL, 64ULL, 65ULL, 200ULL, 4097ULL}) {
        std::vector<std::uint64_t> bits((rows + 63) / 64, 0);
        std::set<std::uint64_t> expected;
        for (const std::uint64_t row : {0ULL, 1ULL, 62ULL, 63ULL, 64ULL, 65ULL, 127ULL, 128ULL, 129ULL, 4095ULL, 4096ULL}) {
            if (row >= rows) continue;
            bits[row >> 6U] |= std::uint64_t{1} << (row & 63U);
            expected.insert(row);
        }
        const auto path = dir / ("del-" + std::to_string(rows));
        const auto record = db::DeleteGeneration::write(path, rows, bits);
        const auto generation = db::DeleteGeneration::open(path, 1, rows);
        bool exact = generation->count() == expected.size() && record.size == std::filesystem::file_size(path);
        for (std::uint64_t row = 0; row < rows; ++row) exact = exact && generation->test(row) == (expected.count(row) != 0);
        std::vector<std::uint64_t> copy;
        generation->copy_bits(copy);
        exact = exact && copy == bits;
        check(exact, "delete bitmap with " + std::to_string(rows) + " rows reads back exactly at word boundaries");
        check_throws([&] { (void)db::DeleteGeneration::open(path, 1, rows + 64); }, "delete bitmap rejects a row-count mismatch");
    }
    {
        std::fstream file(dir / "del-200", std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(32 + 9);
        file.put('\x42');
    }
    check_throws([&] { (void)db::DeleteGeneration::open(dir / "del-200", 1, 200); }, "a corrupted delete bitmap is rejected");
    fs::remove_all(dir);
}

std::set<std::string> segment_file_names(const fs::path& dir) {
    std::set<std::string> names;
    for (const auto& e : fs::directory_iterator(dir / "segments")) names.insert(e.path().filename().string());
    return names;
}

void test_file_number_and_generation_recovery() {
    const auto dir = temp_dir("filenumbers");
    const auto ops = make_ops(1200, 33, 400);
    // Crash after a manifest is written but before CURRENT switches, twice.
    for (int round = 0; round < 2; ++round) {
        int pipe_fds[2];
        if (::pipe(pipe_fds) != 0) throw std::runtime_error("pipe");
        const pid_t child = ::fork();
        if (child == 0) {
            ::close(pipe_fds[0]);
            g_crash_point = "manifest:after_manifest";
            g_crash_countdown = 2;
            io::set_fault_handler(crash_handler);
            crash_child(dir, ops, pipe_fds[1], true);
        }
        ::close(pipe_fds[1]);
        int status = 0;
        ::waitpid(child, &status, 0);
        (void)read_acked(pipe_fds[0]);
        ::close(pipe_fds[0]);
    }
    std::uint64_t highest_manifest = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("MANIFEST-", 0) == 0) highest_manifest = std::max<std::uint64_t>(highest_manifest, std::stoull(name.substr(9)));
    }
    bool ok = true;
    try {
        auto database = Database::open(dir, small_options());
        const auto generation_at_open = database->stats().manifest_generation;
        ok = generation_at_open > highest_manifest;
        const auto before = segment_file_names(dir);
        for (std::uint64_t id = 0; id < 700; ++id) database->upsert(id, vector_for(id, 77));
        database->flush();
        database->compact(true);
        const auto after = segment_file_names(dir);
        ok = ok && database->stats().manifest_generation > generation_at_open;
        // The compaction output is a brand-new file number: its name never existed before.
        std::size_t new_segments = 0;
        for (const auto& name : after) {
            if (name.find(".vfseg") != std::string::npos && before.count(name) == 0) ++new_segments;
        }
        ok = ok && database->stats().segments == 1 && new_segments == 1;
    } catch (const std::exception& error) {
        std::cerr << "  " << error.what() << '\n';
        ok = false;
    }
    check(ok, "after interrupted manifest publications, generations and file numbers keep increasing without reuse");
    fs::remove_all(dir);
}

void test_replay_idempotency() {
    const auto dir = temp_dir("idempotent");
    Model model;
    {
        auto database = Database::open(dir, small_options());
        for (std::uint64_t id = 0; id < 250; ++id) {
            database->upsert(id, vector_for(id, 1));
            model[id] = vector_for(id, 1);
        }
        for (std::uint64_t id = 0; id < 250; id += 5) {
            database->remove(id);
            model.erase(id);
        }
    }
    bool same = true;
    for (int reopen = 0; reopen < 3; ++reopen) {
        auto database = Database::open(dir, small_options());
        std::string why;
        same = same && matches_model(*database, model, 260, why) && database->stats().live_rows == model.size();
    }
    check(same, "replaying the same WAL across repeated reopens is idempotent");
    fs::remove_all(dir);
}

void test_search_through_deleted_graph_rows() {
    const auto dir = temp_dir("graph-deletes");
    auto options = small_options();
    options.memtable_max_rows = 2500;
    options.index_min_rows = 1000;
    options.max_pending_deletes = 1'000'000;
    auto database = Database::open(dir, options);
    Model model;
    for (std::uint64_t id = 0; id < 2400; ++id) {
        database->upsert(id, vector_for(id, 3));
        model[id] = vector_for(id, 3);
    }
    database->flush();
    // Delete 70% of the indexed segment: deleted rows stay in the graph as
    // waypoints but must never be returned.
    for (std::uint64_t id = 0; id < 2400; ++id) {
        if (id % 10 < 7) {
            database->remove(id);
            model.erase(id);
        }
    }
    bool none_deleted = true;
    double recall = 0.0;
    for (int q = 0; q < 30; ++q) {
        const auto query = vector_for(880'000 + static_cast<std::uint64_t>(q), 1);
        const auto approx = database->search(query, 10);
        SearchOptions exact;
        exact.exact = true;
        const auto truth = database->search(query, 10, exact);
        for (const auto& hit : approx) {
            none_deleted = none_deleted && model.count(hit.id) != 0;
            for (const auto& t : truth) recall += hit.id == t.id ? 1.0 / 300.0 : 0.0;
        }
    }
    check(none_deleted, "graph search never returns deleted rows while traversing through them");
    check(recall >= 0.85, "graph search through a 70%-deleted segment keeps recall@10 >= 0.85 (" + std::to_string(recall) + ")");
    fs::remove_all(dir);
}
} // namespace

int main() {
    test_wal();
    test_manifest();
    test_id_files();
    test_group_commit();
    test_model_workload();
    test_snapshots_and_reclamation();
    test_concurrent_readers();
    test_crash_recovery();
    test_delete_bitmap_boundaries();
    test_file_number_and_generation_recovery();
    test_replay_idempotency();
    test_search_through_deleted_graph_rows();
    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All VectorForge storage engine tests passed.\n";
    return 0;
}
