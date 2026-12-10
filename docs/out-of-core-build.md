# Out-of-core graph construction (M2)

`build_out_of_core_graph()` (header `vectorforge/out_of_core_builder.hpp`) and the `vectorforge_build_graph` CLI build a Vamana graph over immutable vector segments within an explicit memory budget. The output is a standard v2 disk index (`DiskVamanaIndex`), the same format produced by in-memory builds and by v0.10.

```bash
vectorforge_vecs_to_segments --input sift_base.fvecs --out-dir segs --rows-per-segment 250000
vectorforge_build_graph --segments segs --out sift.vfidx --work-dir work --budget-mb 256 --R 32 --L 64
# Interrupted? Run the identical command again; it resumes.
```

## Pipeline

| Step (checkpoint) | What it does | Memory reserved |
|---|---|---|
| `plan` | Validates segments (same dimension and metric), derives the largest partition the budget allows from the M1 memory model, and checks every later step against the budget. An infeasible budget throws `MemoryBudgetExceeded` here, before any work. | — |
| `centroids` | Deterministic sample (≤ `sample_rows`, ≤ ¼ of the budget) and Lloyd's k-means. Partition sizes are projected from the sample, with each row counted in its `overlap` nearest partitions; partitions are added until the largest projected one is ≤ 90% of capacity (DiskANN-style sizing). | sample + centroids + per-block sums |
| `assign` | One streaming pass over the segments (pread, `read_chunk_rows` at a time). Normalizes cosine rows exactly as `VamanaIndex` does, writes `vectors.bin`/`zero.bin`, and appends each row to its `overlap` nearest partitions. A hard capacity cap spills a row to the next-nearest partition only as a fallback, and spills are counted. | chunk buffers + one write buffer per partition |
| `entry` | Sequential pass to the row closest to the exact mean (the same rule as `VamanaIndex`). | one chunk |
| `shard:<p>` | Loads partition p, runs the M1 Vamana builder (entry = partition medoid), and writes its adjacency with global neighbor ids and edge distances. One checkpoint per partition. | partition vectors + Vamana estimate |
| `merge` | k-way merge of partition adjacency by global row. Rows in one partition keep their list. Rows in several partitions combine lists by `merge_strategy` (default `interleave`: round-robin over each list's prune order), deduplicated and capped at R. Writes a fixed-stride `graph.adj`. | P read buffers + in-degree bitmap |
| `connectivity` | BFS from the entry over `graph.adj` (pread). Unreachable rows are attached by **add-only** repair edges, which are kept in `repairs.bin` and never written into `graph.adj`. | N/8-byte bitmap + N×4-byte stack |
| `output` | Streams the v2 index (`DiskVamanaIndex::save_streaming`) into the work directory. | chunk buffers + write buffer |
| `complete` | Publishes the index to its destination (no-replace) and records completion. | — |

Cross-partition connectivity comes from the overlapping assignment (`overlap`, default 2: every row in a multi-partition build sits in two partitions), the global entry point, and the explicit reachability repair.

## Memory model and budget enforcement

- Every large allocation is preceded by a `MemoryBudget` reservation computed by the same estimator the planner uses. Peak reservations are reported (`peak_reserved_bytes`) and cannot exceed the budget.
- Partition planning assumes 16 build threads (each Vamana worker keeps O(partition rows) visited state), and builds never use more. The plan, and therefore the output, does not depend on the machine's thread count.
- **Not covered by the budget (documented overhead):** program code and libraries, thread stacks, the allocator's own fragmentation, small bookkeeping allocations, and `std::vector` capacity slack. `vectorforge_build_graph` reports measured peak RSS (`VmHWM`) next to the budget. See the M2 results for measured overhead.
- Input is read with `pread` and never through the segment mmap, so dataset pages stay in the (reclaimable) page cache and are not charged to the process RSS.

## Checkpoints, resume and determinism

- Each step writes its artifacts to `*.tmp`, fsyncs, renames them into place, fsyncs the directory, and only then records them (size + CRC-32C) in `BUILD_STATE`. `BUILD_STATE` is itself CRC-protected and atomically replaced.
- On resume, `BUILD_STATE` must match the exact configuration (input segment sizes and payload checksums, every output-affecting parameter, the distance kernel, and the output path). Otherwise the build refuses to continue, rather than silently mixing two builds.
- Recorded artifacts are re-verified (size + CRC). A missing or corrupted artifact invalidates its own step and every later step, which are then redone. Stale `*.tmp` files are removed.
- Every step is deterministic, so a build interrupted anywhere (exception or `SIGKILL`) resumes to **byte-identical** output. This is tested at every checkpoint and with random `SIGKILL`s, and verified at 1M (see results).
- Re-running a completed build is a verified no-op: the published output's CRC must match the recorded one. An existing output file is never replaced.
- With a budget large enough for one partition, the output is byte-identical to `VamanaIndex::build_vamana` + `DiskVamanaIndex::save` (tested).

## Disk usage

The work directory holds roughly: `vectors.bin` (N×dim×4) + overlap × that in partition vectors + `graph.adj` (N×(R+1)×4) + partition adjacency (≈ overlap×N×R×8) + the staged output. For SIFT1M (R=32) this totals about 2.8 GB, all deleted after success unless `keep_work_files` is set.

## Known limitations

- The output uses the v2 layout (vectors and adjacency in separate sections). The sector-aligned single-read node layout planned as "DiskGraph v3" is deferred to the query-engine milestone (M5), where search I/O is optimized and measured. v2 keeps compatibility with every existing reader.
- `exact_prune` merging holds all vectors in memory. It exists as a quality reference and is rejected by the planner when it does not fit the budget.
- Rows ≤ UINT32_MAX − 1 (v2 format limit).
- `SIGKILL` tests validate step ordering and resume, not power loss: the page cache survives a process kill. fsync ordering follows the documented protocol but has not been tested under real power failure.
