// VectorForge v0.12 database quick start: durable writes, upserts, deletes,
// snapshot-consistent search, flush/compaction and reopen-time recovery.
//
//   ./vectorforge_database_example /tmp/vectorforge-example-db

#include "vectorforge/database.hpp"

#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const std::filesystem::path dir = argc > 1 ? argv[1] : "vectorforge-example-db";
    constexpr std::size_t kDim = 16;
    std::mt19937 generator(7);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto random_vector = [&] {
        std::vector<float> v(kDim);
        for (auto& x : v) x = normal(generator);
        return v;
    };

    vectorforge::DatabaseOptions options;
    options.dimension = kDim;
    options.metric = vectorforge::Metric::cosine;
    options.memtable_max_rows = 2'000;  // Small, so this example produces segments.
    options.index_min_rows = 1'000;     // Segments this large get a Vamana graph.

    {
        auto db = vectorforge::Database::open(dir, options);

        // Batches are atomic and durable when write() returns (WAL + fdatasync).
        vectorforge::WriteBatch batch(kDim);
        for (std::uint64_t id = 1; id <= 5'000; ++id) {
            batch.upsert(id, random_vector());
            if (batch.size() == 500) {
                db->write(batch);
                batch.clear();
            }
        }
        db->upsert(42, random_vector());  // Replaces id 42: the newest version wins.
        db->remove(7);                    // Tombstone: id 7 is never returned again.

        const vectorforge::Snapshot before = db->snapshot();  // Consistent read view.
        db->remove(42);
        std::cout << "snapshot still sees id 42: " << before.get(42).has_value()
                  << ", current view: " << db->get(42).has_value() << '\n';

        const auto query = random_vector();
        for (const auto& hit : db->search(query, 5)) {
            std::cout << "id=" << hit.id << " distance=" << hit.distance << '\n';
        }
        db->compact(true);  // Merge segments and drop deleted rows (snapshots stay valid).
        const auto stats = db->stats();
        std::cout << "live_rows=" << stats.live_rows << " segments=" << stats.segments
                  << " disk_bytes=" << stats.disk_bytes << '\n';
    }  // Closing does not need a flush: unflushed writes are in the WAL.

    auto reopened = vectorforge::Database::open(dir, options);  // Recovery replays the WAL.
    std::cout << "after reopen: live_rows=" << reopened->stats().live_rows
              << " id 7 present=" << reopened->get(7).has_value() << '\n';
    return 0;
}
