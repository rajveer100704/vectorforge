# Changelog

## Unreleased (v0.12.0 development)

### M1 — Vamana graph builder

- Added `VamanaIndex::build_vamana()` and the standalone `build_vamana_graph()` (`vamana_builder.hpp`). Construction uses greedy-search insertion, DiskANN RobustPrune with progressive alpha, reverse-edge maintenance, a medoid entry point, and two passes (alpha = 1, then the configured alpha).
- Construction is batch-synchronous and parallel. Its output is identical for any thread count, and the insertion order is drawn from a portable SplitMix64 shuffle.
- Added connectivity validation (`analyze_graph`, `VamanaIndex::connectivity()`) and an add-only reachability repair pass.
- Added memory estimation (`estimate_vamana_build_bytes`) and an optional hard memory budget that is checked before any allocation.
- Added AVX2/FMA distance kernels with runtime dispatch and a scalar fallback (`distance_kernels.hpp`). Setting `VECTORFORGE_DISABLE_SIMD=1` forces the scalar path.
- Added `VecsFile`, a memory-mapped, integrity-checked reader for fvecs/ivecs/bvecs datasets.
- Added `vectorforge_vamana_compare` and `benchmarks/scripts/run_m1_sift.sh`, which produce reproducible SIFT1M comparisons as JSON lines.
- **Vamana is now the default builder** (approved at the M1 review). `VamanaIndex::build()` uses it. The legacy refinement builder stays available through `build_legacy()`, the `GraphBuildAlgorithm` constructor argument, or `set_build_algorithm()`, and its output is byte-identical to v0.10.0. See `docs/graph-builders.md`.
- v0.10 compatibility fixtures (`tests/fixtures/`), produced by the v0.10.0 library, are opened, validated and searched by the test suite.
- Tests: kernel accuracy, graph analysis, recall at non-exhaustive beams, identical output across thread counts, tiny, duplicate-heavy and zero-vector datasets, disk round-trip, memory-budget enforcement, and vecs-reader integrity.

### M2 — Out-of-core graph construction

- Added `build_out_of_core_graph()` and the `vectorforge_build_graph` CLI for bounded-memory Vamana construction directly from immutable segments. The pipeline: k-means partitioning sized from a sample, overlapping assignment, per-partition builds, k-way merge, reachability repair, and streaming v2 index output. See `docs/out-of-core-build.md`.
- Added `MemoryBudget`, with RAII reservations, plan-time feasibility checks for every step, and peak tracking. Added `read_process_memory()`/`reset_peak_rss()`.
- Added checkpoint/resume through a CRC-protected `BUILD_STATE` and atomically published, CRC-verified artifacts. Output is byte-identical after interruption at any checkpoint or `SIGKILL`, and independent of thread count.
- Added the `vectorforge::io` layer: CRC-32C (SSE4.2), `File`, `BufferedWriter`/`BufferedReader`, fsync'd atomic publish with no-replace semantics.
- Added `DiskVamanaIndex::save_streaming()`, whose output is byte-identical to `save()`.
- Added `VectorSegment::read_records()`, a pread bulk read that keeps segment pages out of RSS.
- Added tools `vectorforge_vecs_to_segments` and `vectorforge_disk_index_eval`, and `benchmarks/scripts/run_m2_sift.sh`.

### M3–M5: storage engine and integrated query path

- Added `vectorforge::Database` (`database.hpp`), a single-process, single-writer, multi-reader vector database:
  - durable, atomic `WriteBatch` writes (upsert and remove);
  - `get`;
  - snapshot-consistent `search` across the memtable and all segments, with global top-K and per-id deduplication;
  - explicit `Snapshot` objects;
  - `flush`, `compact` and `stats`.
- **Write-ahead log** with CRC-32C records and group commit: one `fdatasync` per group, and writes are acknowledged only after it. Recovery truncates a torn tail of the newest WAL (point-in-time) and reports corruption in older WALs.
- **Catalog:** full-snapshot text manifests with CRC-32C, published through `CURRENT` with fsync, no-replace rename and directory fsync. Recovery falls back to the newest valid manifest. Manifest generations and file numbers are never reused after interrupted publications.
- **Disk-backed ID lookup.** There is no resident O(N) ID map. Each segment gets a sorted `.vfid` file (4 KiB CRC blocks, in-memory fences, mmap'd Bloom filter) read through a byte-bounded LRU block cache. An external sort builds large ID files within the build budget.
- **Deletes and upserts:**
  - immutable, mmap'd delete-bitmap generations, plus LSN-tagged overlays for snapshot-exact visibility;
  - the previous version of an id is tombstoned at the new version's LSN;
  - deleted graph rows are traversed but never returned (`DiskVamanaIndex::search_rows`), with the beam widened by the deleted fraction.
- **Flush:** memtable → segment (`.vfseg`, `.vfid`, and a `.vfidx` graph built by the bounded-memory out-of-core builder), with backpressure. Deletes are folded into new bitmap generations at the freeze LSN.
- **Compaction:** contiguous-run, size-tiered and delete-ratio policies, plus forced full compaction. Rows are copied at snapshot S, and deletes that arrived after S are carried over.
- **Reclamation:** refcounted; files are removed only after a durable manifest drops them **and** no snapshot references them. Orphans are cleaned up at open.
- **I/O layer:** `MappedFile`, `FileLock` (flock), `fdatasync`, and named fault-injection points for crash testing.
- **Segment writer fixes:**
  - batches are validated before any write (B4);
  - fsync and directory fsync (B5);
  - no-replace publication (B6).
- `DiskVamanaIndex::read_rows()`.
- **Tools:** `vectorforge_db` (create/ingest/churn/bench/stats/flush/compact/verify/migrate). Migration is copy-only from v0.10 segments, FlatIndex files and graph indexes.
- **Tests:** `vectorforge_db_tests`:
  - WAL torn at every byte offset;
  - corrupt WAL, manifest, ID-file and bitmap files;
  - model-checked workloads including reopen and replay;
  - snapshot isolation through compaction;
  - reclamation, orphan cleanup and the single-process lock;
  - concurrent readers;
  - group commit;
  - `SIGKILL` and named-fault-point crash recovery;
  - manifest publication failure;
  - delete-bitmap word boundaries;
  - file-number and generation uniqueness;
  - replay idempotency;
  - search through a 70%-deleted graph.
- Bugs found and fixed during validation:
  - **Delete-bitmap word indexing:** a byte pointer was indexed by word.
  - **Manifest generation reuse** after a crash between the manifest and `CURRENT` publications.

### Benchmarks and Colab

- `benchmarks/colab/vectorforge_v012_benchmarks.ipynb`, a reproducible Colab notebook. Its parts:
  - **`run_suite.py`:** resumable, with per-step markers on Drive.
  - **`gpu_ground_truth.py`:** exact k-NN with PyTorch CUDA or NumPy; used **only** for ground truth, since VectorForge has no GPU code.
  - **`make_source_archive.sh`:** a checksummed working-tree archive.

## 0.10.0

- Added streaming immutable vector segments (`.vfseg`) with bounded staging buffers.
- Added 64-byte-aligned row records containing ID, FP32 norm and FP32 vector.
- Added atomic same-directory temporary-file publication without overwriting existing segments.
- Added read-only mmap segment access on POSIX and a portable byte-buffer fallback.
- Added structural header/layout validation and exhaustive payload checksum/norm validation.
- Added `vectorforge_segment_bench` for bounded-batch ingestion and validation experiments.
- Added tests for batch appends, move-only reader lifecycle, zero vectors, out-of-range access, overwrite refusal, non-finite input rejection and payload corruption detection.
- Explicitly documented that graph construction remains in-memory; this release provides the storage substrate, not a billion-scale graph builder.

## 0.9.0

- Added optional Linux raw-syscall `io_uring` reads for full-precision PQ shortlist reranking.
- Added row-ordered bounded rerank reads while retaining mmap as the default backend.
- Added hybrid per-query visited tracking: dense bitmap for up to 1M rows and sparse tracking above that threshold.
