# M2 results: out-of-core Vamana construction

Raw data: [`data/m2_build.jsonl`](data/m2_build.jsonl), [`data/m2_eval.jsonl`](data/m2_eval.jsonl), [`data/m2_inmem.jsonl`](data/m2_inmem.jsonl), [`data/m2_resume.jsonl`](data/m2_resume.jsonl).
Reproduce: `benchmarks/scripts/run_m2_sift.sh <release-build-dir> {100k|1m|1m-resume}`.

## Environment and method

- Same machine as M1 (`m1-vamana-results.md`): Ryzen 5 7530U, 4 vCPUs, about 4.8 GiB RAM, WSL2 ext4 virtual disk, GCC 13.3 `-O3`, `avx2-fma` kernel.
- Dataset: SIFT1M as 4 segments × 250K rows (100K = 2 × 50K), L2, k = 10, 1,000 queries.
- Ground truth: the published `sift_groundtruth.ivecs` at 1M; exact brute force at 100K.
- Graph parameters for every build: R = 32, L = 64, α = 1.2, 2 passes.
- **In-memory and out-of-core graphs are evaluated through the same path:** the saved v2 index is opened with `DiskVamanaIndex` and searched by `vectorforge_disk_index_eval`. Latency is warm (page cache) and single-query; QPS uses 4 threads.
- **Peak RSS** is the builder process's `VmHWM`. Segment data is read with `pread`, so dataset pages sit in the page cache and are not charged to RSS.

## Recall@10 versus in-memory Vamana

| Build | Budget | Partitions | L=10 | L=20 | L=40 | L=80 | L=160 |
|---|---|---|---|---|---|---|---|
| 1M in-memory | — | 1 | 0.7684 | 0.8766 | 0.9467 | 0.9856 | 0.9956 |
| 1M out-of-core | 512 MiB | 7 | 0.7775 | 0.8853 | 0.9503 | 0.9860 | 0.9967 |
| 1M out-of-core | **256 MiB** | 18 | 0.7697 | 0.8772 | **0.9510** | 0.9842 | 0.9956 |
| 1M out-of-core | 128 MiB | 29 | 0.7633 | 0.8735 | 0.9459 | 0.9831 | 0.9955 |
| 100K in-memory | — | 1 | 0.8705 | 0.9489 | 0.9863 | 0.9963 | 0.9997 |
| 100K out-of-core | 64 MiB | 6 | 0.8733 | 0.9533 | 0.9879 | 0.9978 | 1.0000 |
| 100K out-of-core | 32 MiB | 17 | 0.8718 | 0.9480 | 0.9858 | 0.9966 | 0.9999 |

Across all of these configurations, the largest gap to the in-memory build is **−0.51 points** (1M, 128 MiB, L=10). The acceptance criterion was within 1–2 points.

## Memory against the budget

| Build | Budget | Peak reserved | Peak RSS | Rows per partition (min–max) |
|---|---|---|---|---|
| 1M | 512 MiB | 399.5 MiB | 330.7 MiB | 174,901–478,280 |
| 1M | 256 MiB | 138.9 MiB | 131.5 MiB | 21,737–163,038 |
| 1M | 128 MiB | 85.3 MiB | 95.3 MiB | 37,333–98,296 |
| 100K | 64 MiB | 46.1 MiB | 54.1 MiB | 16,360–50,859 |
| 100K | 32 MiB | 18.7 MiB | 23.8 MiB | 8,939–17,695 |
| 100K | 16 MiB | — | — | **rejected at plan time** (the assign step needs 17.5 MiB) |
| 1M in-memory reference | — | — | 1,272 MiB | (includes the 488 MiB input copy) |

- Peak RSS never exceeded the budget. The untracked overhead (RSS above reserved memory) was at most about 10 MiB, which covers code, libraries, thread stacks and allocator slack.
- No build loaded all vectors into RAM. The 1M vectors alone are 488 MiB, more than the 256 and 128 MiB budgets.
- No rows spilled in any build. Every build was 100% reachable from the entry point; the 256 MiB build needed one repair edge.

## Interruption and resume (1M, 256 MiB)

| Test | Result |
|---|---|
| `SIGKILL` after 20 s, 90 s, 240 s and 400 s of wall time, then a final resume | SHA-256 `637a7c07…bd35f`, **byte-identical** to the uninterrupted build |
| Separate run interrupted by session teardown during the output step, then resumed (24 of 26 checkpoints reused) | **Byte-identical** (same SHA-256) |
| Profiled re-build with I/O optimizations (different code path, same configuration) | **Byte-identical** (same SHA-256) |

## Where the time goes (1M, 256 MiB, optimized build, per-step wall vs process CPU)

| Step | Wall | CPU | Classification |
|---|---|---|---|
| shards (18 partition builds, 2M row insertions with overlap 2) | 656 s | 1,744 s | CPU-bound, 2.7 cores |
| assign | 184 s | 154 s | Kernel time dominates (see below) |
| output | 112 s | 88 s | Kernel time dominates |
| centroids | 17.6 s | 18.2 s | Kernel time (sample reads) |
| merge / connectivity / entry | 13 / 3 / 4 s | — | minor |
| **total** | **995 s** | | vs 1,214 s before the I/O optimizations; in-memory build: 333–445 s |

### Profiling findings and changes made

Measured with `getrusage` and `strace -c` (`perf` is not available in this WSL2 image):

- **Kernel time dominates the I/O steps on this WSL2 disk.** In one assign run, 165 s of 181 s CPU was `sys`. A microbenchmark measured a 576-byte `pread` at about 131 µs and sequential reads at about 174 MB/s, nearly all of it kernel time, while `pwrite` reached 530 MB/s. The page cache also shrinks spontaneously (WSL memory reclaim), so data is re-read from the virtual disk. The same step varied up to 5× between identical runs: assign 37–165 s `sys`, output 112–376 s.
- **The k-means sample used 100K single-row reads at about 220 µs each.** It now reads large chunks sequentially when the sample is dense (stride ≤ 32 rows). The sample is identical, so the output is unchanged.
- **The output step re-scanned all 576 MB of segments for IDs, read `graph.adj` three times, and re-read the 650 MB output for its CRC.** Assign now writes `ids.bin`, the merge writes `degrees.bin`, the known edge count skips a pass, and the CRC is computed while writing. The output is unchanged.
- **Small per-partition writer buffers caused many 4 KiB `pwrite`s** (6,632 calls at about 856 µs each). They now scale with `io_buffer_bytes`.

**Every optimization was verified by output SHA-256.** No change affected the graph.

## Known limitations

- **Out-of-core builds are about 2.2–3× slower than in-memory** at 1M: each row is inserted in two partitions, and I/O on WSL2 is kernel-heavy. Build time is not an acceptance criterion; recall and memory are.
- **The shard builder uses about 2.7 of 4 cores.** The serial phases of batch-synchronous construction are the next CPU optimization.
- **I/O timings on WSL2 are erratic.** Wall-clock numbers for I/O steps should not be read as native-Linux or NVMe performance.
- **Latency figures are warm page-cache numbers** through the v2 index (two random reads per hop if cold); no cold-storage claims are made.
- **10M was not attempted in M2.** The method is designed for it (bounded memory per step), but it remains unvalidated at that scale.
