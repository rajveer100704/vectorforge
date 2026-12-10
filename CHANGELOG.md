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
