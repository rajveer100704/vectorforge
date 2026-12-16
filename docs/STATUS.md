# Project status: development snapshot (frozen 2026-12-16)

This branch (`feat/v0.11-v0.12-database-engine`) is a **development snapshot** of the integrated v0.12.0 engine, backed up and frozen until more compute and storage are available. **It is not a certified final release.** No tag has been created, and the version in `CMakeLists.txt` is still 0.10.0.

## Completed and verified

| Area | Evidence |
|---|---|
| M1 Vamana builder (default), legacy builder byte-identical to v0.10 | `docs/benchmarks/m1-vamana-results.md`, tests |
| M2 out-of-core build: 1M recall within 0.51 points of in-memory; peak RSS ≤ budget; byte-identical resume after `SIGKILL` | `docs/benchmarks/m2-out-of-core-results.md` |
| M3/M4 storage engine: WAL and group commit, manifest, ID files, deletes, snapshots, flush, compaction, reclamation, recovery | `docs/storage-engine.md`, `vectorforge_db_tests` |
| M5 query path: multi-segment global top-K, deduplication, tombstone-aware traversal, opt-in parallel segment fan-out | Tests (sequential == parallel asserted) |
| Release build and both test suites; ASan+UBSan and TSan clean **on the final code (`96affd9`)** | `docs/validation/v0.12-test-results.md` |
| Database benchmark at SIFT 100K | `docs/benchmarks/v0.12-database-results.md` |
| v0.10 format compatibility; copy-only migration tool | `tests/fixtures`, `docs/migration-and-recovery.md` |

## Unfinished (resume here)

1. **1M database benchmark: not completed.**
   - Re-run with `build-logs`-style detachment so it survives session ends: `benchmarks/colab/run_suite.py --scale 1m --steps db_ingest,db_bench_fresh,db_churn,db_bench_churned,db_compact,db_bench_compacted` (about 45–60 min on 4 vCPUs). The driver restarts an interrupted ingest from an empty database.
   - A partial database from the last attempt is in `data/sift1m/work/db-1m` (gitignored). It is safe to delete or to reopen, which runs recovery.
2. **`segment_threads` latency benchmark:** run `vectorforge_db bench --segment-threads 4` on a multi-segment database.
3. **10M scale experiment (optional): not run.**
   - The data is in `data/bigann/` (gitignored). The query file, the official ground truth (`gnd/idx_10M.ivecs`) and a 1.1 GB compressed base prefix are downloaded.
   - The final decompression was interrupted. Re-running `data/bigann/fetch_base.sh` completes it without re-downloading, then records `SHA256SUMS`.
   - Then run `benchmarks/scripts/run_10m_bigann.sh build-rel 1024`. Estimates (not measured): about 35 GB temporary disk and several hours on 4 vCPUs. The build is resumable.
4. **Colab notebook: not yet executed on Colab.**
   - The CPU ground-truth path and `run_suite.py` are validated locally. The **CUDA ground-truth path has never been executed**.
   - Create the source archive with `benchmarks/colab/make_source_archive.sh`.
5. **Release finalization:**
   - version bump to 0.12.0 (CMake project version);
   - release notes;
   - the final README results table once the 1M database numbers exist;
   - a tag, after approval.

## Known limitations

- **Single process, single active writer.** Crash testing covers process death (`SIGKILL`, fault points), not power loss.
- **Recovery reads each WAL file fully into memory.** WAL size is bounded by unflushed data.
- **Graph index files use the v2 layout** (separate vector and adjacency sections). Latency figures are warm page-cache numbers.
- **I/O timings on WSL2 are erratic** (kernel-time dominated). Do not read them as native-Linux or NVMe performance.
- **Scale:** billion-scale is a design target only. The largest measured graph build is 1M (SIFT1M).
- **No GPU code in VectorForge.** The Colab notebook uses a GPU only to generate ground truth.

## Local-only artifacts (gitignored, intentionally not in the repository)

- `data/`: SIFT1M, BIGANN subset, segments, indexes, work directories.
- `build-*/`: build trees.
- `build-logs/`: logs and run scripts; copies of the validation scripts are in `docs/validation/scripts/`.
- `benchmarks/results/`: raw outputs; curated copies are in `docs/benchmarks/data/`.
- `.venv/`, `dist/`.
