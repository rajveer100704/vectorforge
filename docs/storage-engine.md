# VectorForge v0.12 storage engine

API: `include/vectorforge/database.hpp` (`Database`, `WriteBatch`, `Snapshot`).
CLI: `vectorforge_db`. Example: `examples/database_example.cpp`.

## 1. Directory layout

```
<db>/
  LOCK                       flock()ed by the opening process (one process per database)
  CURRENT                    "MANIFEST-<g> <crc32c>" — names the committed manifest
  MANIFEST-<g>               complete catalog snapshot (text, CRC-32C)
  wal/<seq>.wal              write-ahead log files
  segments/seg-<n>.vfseg     immutable vectors + IDs (v0.10 segment format, now fsync'd)
  segments/seg-<n>.vfid      sorted ID index for the segment
  segments/seg-<n>.vfidx     Vamana graph (v2 disk index), segments >= index_min_rows only
  segments/seg-<n>.del-<g>   delete bitmap generation (1 bit per row)
  build/                     scratch space for graph builds (removed at open)
```

Segment ids, WAL sequences and delete generations all draw from a single counter (`next_file_number`). At open it is set above every number found in any file name, so a number is never reused, even after a crash left uncommitted files behind.

## 2. File formats

All formats are little-endian. All checksums are CRC-32C (Castagnoli).

| File | Layout | Integrity |
|---|---|---|
| WAL | 40-byte header (`VFWAL01\0`, version, dimension, sequence, start LSN, header CRC), then records `u32 crc \| u32 len \| u64 first_lsn \| u32 op_count \| ops` where op = `u8 kind \| u64 id \| float[dim]` (upserts only) | CRC per record covers len+body; one record = one `WriteBatch` (atomic) |
| Manifest | Text: `VFMANIFEST 1`, key/value lines, one `segment` line per segment (id, rows, LSN range, size+CRC of each file, delete generation, deleted count), trailing `crc` line | CRC over the whole body; published by temp + fsync + no-replace rename + directory fsync |
| CURRENT | `MANIFEST-<g> <crc32c of the name>` | CRC; replaced atomically (temp + fsync + rename + directory fsync) |
| `.vfseg` | v0.10 segment format (128-byte header, 64-byte-aligned rows: `u64 id \| f32 norm \| u32 0 \| f32[dim]`) | Header checksum + payload checksum. Size + CRC are also recorded in the manifest. v0.12 adds fsync and no-replace publication |
| `.vfid` | 64-byte header (`VFIDF01\0`, count, blocks, Bloom size, min/max id, header CRC); 4096-byte blocks of up to 341 `(u64 id, u32 row)` sorted by (id, row) with a CRC in the last 4 bytes; fences (first id per block); Bloom filter (10 bits/key, 7 probes); trailing CRC over fences + Bloom | Per-block CRC on every read; header and fence/Bloom CRC at open |
| `.del-<g>` | 32-byte header (`VFDEL01\0`, rows, set-bit count, bitmap CRC, header CRC) + bitmap words | CRCs verified at open |
| `.vfidx` | v2 `DiskVamanaIndex` (unchanged; v0.10 readers open it) | Header checksum; `validate_full()` on demand |

## 3. Write path, durability and commit ordering

1. **Validation.** `write(batch)` rejects wrong dimensions, non-finite values and an id repeated within one batch.
2. **Group commit.** Writers queue up. The writer at the head of the queue (the leader) takes up to 256 queued batches (≤ 65,536 ops), assigns consecutive LSNs, appends one WAL record per batch, issues **one `fdatasync`**, applies every batch to the memtable, and publishes the new visible LSN. Only then are the group's callers released.
3. **Acknowledgement means durable.** A write call returns only after the `fdatasync` covering its record has completed (`WalSyncMode::sync`, the default). `WalSyncMode::no_sync` is for benchmarks only and is not crash-durable.
4. **Apply.** For each op, the previous version of the id is located: first in the active memtable, then the frozen memtable, then segments newest to oldest via the ID files (range check → Bloom → fence → one cached block). It is marked deleted at the op's LSN: memtable `dead_lsn`, or the segment's delete overlay. An upsert then appends the new version to the active memtable.
5. **Failure.** If the WAL write or sync fails, the tail of the WAL is unknown. The database refuses further writes (*failed state*); reopening recovers.

## 4. Flush (memtable → segment)

1. **Freeze** (writer lock). When the active memtable reaches `memtable_max_rows`, or pending deletes reach `max_pending_deletes`, it becomes the frozen memtable, a new WAL file is created, and the freeze LSN *F* is recorded. If a frozen memtable already exists, writers wait for its flush. This backpressure keeps memory bounded.
2. **Write** (no lock). The flush writes:
   - the segment's `.vfseg` and `.vfid`;
   - a `.vfidx` graph, if the segment has ≥ `index_min_rows` rows, built with the bounded-memory out-of-core builder under `build_memory_budget_bytes`;
   - delete generations folding every delete with LSN ≤ *F*, both those in the frozen rows and those recorded against existing segments.

   Each file is fsync'd and published with no-replace semantics.
3. **Install** (writer lock). Deletes newer than *F* move to fresh overlays. The new manifest is committed with `flushed_lsn = F` and `wal_min_sequence` = the new WAL, then the new version is published.
4. **Cleanup.** WAL files below `wal_min_sequence`, superseded manifests, and delete generations no longer referenced by any version are removed.

## 5. Deletes, upserts and snapshot visibility

- A **segment row** is invisible to snapshot *S* if its bit is set in the snapshot's pinned delete generation, **or** its overlay entry has delete LSN ≤ *S*. Every row of a segment present in a version has insert LSN ≤ any snapshot taken with that version.
- A **memtable row** is visible to *S* iff `lsn ≤ S < dead_lsn`.
- **Upserts** never leave two visible versions of an id: the previous version is tombstoned at the new version's LSN. The search merge still deduplicates by id as a defensive measure, preferring the newest source.
- **Deleted graph rows are traversed but never returned** (`DiskVamanaIndex::search_rows`), so heavy deletion does not disconnect the graph. The per-segment beam widens by 1 / (live fraction), capped at 4×.

## 6. Compaction and reclamation

- **Policy** (background thread, also `compact()`):
  - merge the contiguous run of `compaction_fan_in` segments with the fewest rows when there are more than `max_segments`;
  - rewrite any segment whose deleted fraction is ≥ `compaction_delete_ratio`;
  - `compact(true)` merges everything.
- **Contiguous runs only.** Runs are always contiguous in age order, so the newest-to-oldest ID lookup remains correct.
- **Procedure.**
  1. Copy every row visible at snapshot *S* into a new segment (with ID file and graph).
  2. Under the writer lock, carry over deletes that arrived after *S* (overlay entries with LSN > *S*), remapped to output rows.
  3. Commit the manifest and publish.
- **Reclamation.** Input segment files and delete generations are marked obsolete *after* the manifest that drops them is durable. They are physically deleted when the last `Version` or `Snapshot` referencing them is released. Files left behind by a crash are deleted at the next open as orphans.

## 7. Concurrency guarantees

| Guarantee | Mechanism |
|---|---|
| One process per database | `flock(LOCK_EX \| LOCK_NB)` on `LOCK`; a second open fails immediately |
| One active writer | Group-commit leader + writer mutex; batches are applied in LSN order |
| Many concurrent readers | `Version` objects are immutable and shared through `shared_ptr`; memtables use shared locks; ID-cache and overlay access are synchronized |
| Snapshot consistency | `snapshot()` captures (version, visible LSN) atomically; a search sees exactly the writes with LSN ≤ its LSN |
| Background work never blocks readers | Flush and compaction build files without locks, then swap versions in O(segments) |
| Lock order | queue → writer → version, and writer → maintenance; never maintenance → writer |

## 8. Recovery (open)

1. Acquire `LOCK`. Load `CURRENT` → manifest. If `CURRENT` is missing or corrupt, use the highest-generation manifest whose CRC verifies.
2. Open segments. Check sizes against the manifest, and CRCs too when `paranoid_checks` is set. Map the delete generations.
3. Delete orphans: unreferenced segment, ID, graph and delete files; `*.tmp`; `build/`; WAL files below `wal_min_sequence`; superseded manifests. Set `next_file_number` above every existing file number, and the next manifest generation above every manifest file present (an uncommitted manifest's generation is never reused).
4. Replay WAL files with sequence ≥ `wal_min_sequence` in order, applying batches with LSN > `flushed_lsn`:
   - **Newest WAL:** an invalid record (torn write) ends replay and the file is truncated there (*point-in-time recovery*). This is safe because acknowledgements only follow an `fdatasync` of everything before them.
   - **Older WALs:** an invalid record is **corruption**, and open fails rather than silently dropping acknowledged writes.
5. Create a new WAL, commit a new manifest generation, and start the maintenance thread.

Replay is idempotent. Reopening repeatedly without new writes yields the same state (tested).

## 9. Memory model

| Component | Memory |
|---|---|
| Active + frozen memtable | ≤ 2 × `memtable_max_rows` × (2 × dim × 4 + ~40) bytes |
| ID lookups | Fences: 8 bytes per 341 rows (~23 MB per billion rows); Bloom filters are mmap'd; blocks go through an LRU cache bounded by `id_block_cache_bytes` (default 32 MiB). **No per-row ID map is kept in RAM** |
| Delete state | Bitmaps are mmap'd (paged by the OS); overlays hold only deletes since the last flush (bounded by `max_pending_deletes`) |
| Graph builds | `build_memory_budget_bytes`, enforced by the out-of-core builder |
| Search | Per query: candidate lists (k per source) + one visited set per indexed segment |

## 10. Verified behaviors (test suite `vectorforge_db_tests`)

- **WAL**
  - torn at every byte offset of the last record;
  - corruption in the newest WAL (point-in-time) vs older WALs (error);
  - group commit under 4 concurrent writers.
- **Manifest**
  - round trip;
  - corrupt `CURRENT` → fallback;
  - partially written newer manifest ignored;
  - injected publication failure → failed state, then full recovery on reopen.
- **Crash recovery:** every acknowledged write survives
  - `SIGKILL` at random points;
  - crashes at each named fault point (WAL write and sync, segment vectors/IDs/graph, flush, manifest before/after, `CURRENT`, compaction);
  - two consecutive interrupted manifest publications (generation and file-number uniqueness).
- **Model-checked workloads** (upserts, deletes, batches, flushes, policy and full compaction, reopen, WAL replay):
  - `get()` matches the reference model;
  - exact search matches brute force over the model;
  - approximate recall@10 ≥ 0.9.
- **Snapshots and reclamation**
  - snapshots are unaffected by later writes, flush and compaction;
  - compacted inputs survive while referenced and are deleted after release;
  - orphan cleanup;
  - second-open lock.
- **Concurrent readers** during writes and compaction: stable, unique, self-consistent results.
- **Delete bitmaps** at word boundaries (rows 63/64/65/127/128/4095/4096), with corruption detection.
- **Search through a 70%-deleted indexed segment:** never returns deleted ids; recall@10 ≥ 0.85.

## 11. Limitations

- **Single process, single active writer.** Multi-process writers are rejected by the lock.
- **Crash testing covers process death, not power loss.** It uses `SIGKILL` and `_exit` at fault points; the page cache survives. The fsync ordering follows the protocol above but has not been tested against real power failure or a block-level crash simulator.
- **Recovery reads each WAL file fully into memory.** Size is bounded by unflushed data: about one or two memtables.
- **Per-query search is sequential across segments.** Concurrency comes from running many queries in parallel.
- **Graph search uses the v2 index layout** (separate vector and adjacency sections; warm page cache assumed in benchmarks).
- **Old versions are not retained beyond live snapshots.** There is no time-travel API beyond explicit `Snapshot` objects.
