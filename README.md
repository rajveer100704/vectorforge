# VectorForge

Version: **0.12.0 development snapshot** (not yet released; see [docs/STATUS.md](docs/STATUS.md) for completed work, unfinished tasks and how to resume)

VectorForge is a C++20 vector database engine and approximate-nearest-neighbor (ANN) research project. v0.12 integrates three things:

- **a Vamana graph builder** (greedy-search insertion, RobustPrune, reverse edges; deterministic and parallel);
- **bounded-memory out-of-core graph construction** from immutable vector segments, with checkpoint and resume;
- **a durable storage engine**: WAL with group commit, manifest catalog, disk-backed ID index, upserts and deletes, snapshots, flush, compaction, crash recovery, and a snapshot-consistent multi-segment query path.

> **Status:** single-node, single-process engine validated on SIFT 100K/1M on a 4-vCPU / 4.8 GiB development machine (see *Measured results*). The architecture is designed to scale toward billions of vectors; **billion-scale operation has not been measured**.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/vectorforge_database_example /tmp/vf-example
```

```cpp
#include "vectorforge/database.hpp"

vectorforge::DatabaseOptions options;
options.dimension = 128;
options.metric = vectorforge::Metric::l2;
auto db = vectorforge::Database::open("/data/mydb", options);   // creates or recovers

vectorforge::WriteBatch batch(128);
batch.upsert(1, vector_a);
batch.upsert(2, vector_b);
batch.remove(3);
db->write(batch);                       // atomic; durable on return (WAL + fdatasync)

auto hits = db->search(query, 10);      // snapshot-consistent, all segments, global top-k
auto snapshot = db->snapshot();         // stable view across later writes and compaction
db->compact();                          // background policy also runs automatically
```

CLI:

```bash
vectorforge_db ingest  --db DIR --dim 128 --metric l2 --vecs base.fvecs
vectorforge_db bench   --db DIR --query query.fvecs --segment-threads 4
vectorforge_db migrate --db DIR --from-segment old.vfseg   # copy-only
vectorforge_build_graph --segments SEG_DIR --out graph.vfidx --work-dir WORK --budget-mb 256   # out-of-core, resumable
```

## Components

| Area | What it provides | Documentation |
|---|---|---|
| Graph builder | Vamana (default) and the legacy v0.10 builder (selectable, byte-identical to v0.10); AVX2/FMA kernels; connectivity validation and repair | [docs/graph-builders.md](docs/graph-builders.md) |
| Out-of-core build | Partitioned Vamana from segments under an explicit memory budget; checkpoints, byte-identical resume | [docs/out-of-core-build.md](docs/out-of-core-build.md) |
| Storage engine | WAL with group commit; manifest/`CURRENT`; per-segment ID files with LRU block cache; delete bitmaps and LSN overlays; flush, compaction, reclamation; recovery | [docs/storage-engine.md](docs/storage-engine.md) |
| Query path | Memtable + all segments, global top-K, per-id deduplication, tombstone-aware graph traversal, snapshots, optional parallel segment fan-out | [docs/storage-engine.md](docs/storage-engine.md) §5 |
| Compatibility | v0.10 graph indexes, segments and flat indexes readable; copy-only migration | [docs/migration-and-recovery.md](docs/migration-and-recovery.md) |
| Earlier components | Exact flat search, IVF-PQ, PQ-guided disk search, optional io_uring rerank, streaming segments | Sections below |

## Measured results

All numbers come from the reports linked here. Each report records the environment, method and raw JSON data.

| Result | Value | Source |
|---|---|---|
| SIFT1M graph recall@10 (in-memory Vamana, R=32, L=40) | 0.947 (legacy v0.10 builder's best configuration: 0.218) | [M1](docs/benchmarks/m1-vamana-results.md) |
| SIFT1M out-of-core vs in-memory recall gap | ≤ 0.51 points at every search L tested | [M2](docs/benchmarks/m2-out-of-core-results.md) |
| SIFT1M out-of-core peak RSS | 131.5 MiB at a 256 MiB budget, 95.3 MiB at 128 MiB (vectors alone: 488 MiB) | [M2](docs/benchmarks/m2-out-of-core-results.md) |
| Resume after `SIGKILL` (1M) | Byte-identical output (SHA-256) | [M2](docs/benchmarks/m2-out-of-core-results.md) |
| Database: ingest, churn, compaction, recall vs exact search (and any completed larger-scale runs) | See report | [Database & scale results](docs/benchmarks/v0.12-database-results.md) |
| Test and sanitizer record | Release, ASan+UBSan and TSan all clean | [Validation](docs/validation/v0.12-test-results.md) |

Benchmarks are reproducible with `benchmarks/scripts/*.sh` and `benchmarks/colab/run_suite.py`. The Colab notebook [`benchmarks/colab/vectorforge_v012_benchmarks.ipynb`](benchmarks/colab/vectorforge_v012_benchmarks.ipynb) repeats the suite on Colab. VectorForge itself is CPU-only; the notebook uses a GPU only to generate exact ground truth.

## Guarantees and limitations (summary)

- **Durability:** a write returns only after its WAL record is `fdatasync`ed; a batch is atomic. Crash recovery is verified with `SIGKILL` and named fault points. Power loss and block-device faults are **not** simulated.
- **Concurrency:** one process per database (`flock`), one active writer (group-committed), many snapshot-consistent readers. Multi-process writers are rejected.
- **Memory:** bounded memtables (with backpressure), no resident O(N) ID map, mmap'd delete bitmaps, graph builds under `build_memory_budget_bytes`.
- **Scale:** 1M (SIFT1M) is measured end to end. Any 10M result appears only in the database & scale report, and only once a run has completed. Billion-scale is a **design target, not a measured result**. One billion 128-d FP32 vectors alone take about 512 GB.
- **Graph index files** use the v2 layout: up to UINT32_MAX − 1 rows per segment, with vector and adjacency in separate sections. Latency figures are warm page-cache measurements.
- **Not implemented:** metadata filtering, distributed sharding/replication, online backup, GPU execution.

## Build notes

Requirements: CMake ≥ 3.20, a C++20 compiler (GCC 13 and Clang 18 are tested), Linux or POSIX (the storage engine requires POSIX `fsync`/`flock`/`renameat2`). On WSL, build from the Linux filesystem, not `/mnt/c`.

Sanitizer configurations used for validation: [`docs/validation/scripts/run_sanitizers.sh`](docs/validation/scripts/run_sanitizers.sh).

## Earlier components (v0.9–v0.10)

- Exact `FlatIndex` (ground truth) with v1 persistence; cosine and squared L2.
- IVF-PQ prototype; Product Quantization.
- `DiskVamanaIndex`: v2 mmap format, `validate_full()`, PQ-guided traversal with exact rerank, `pread` batched search, optional Linux `io_uring` rerank reads.
- `VectorSegmentWriter` / `VectorSegment`: streaming immutable `.vfseg` segments (v0.12 adds fsync and no-replace publication).

## Benchmark discipline

Every performance claim should state:
- vector count, dimension, metric and top-k;
- recall against exact ground truth;
- P50/P95/P99 latency, QPS and concurrency;
- hardware, storage and cache state;
- dataset.

Do not infer cold-storage behavior from warm page-cache runs, and do not extrapolate small-scale results to billion scale.
