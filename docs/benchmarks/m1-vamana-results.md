# M1 results — Vamana builder vs legacy refinement builder

Raw data: [`data/m1_sift.jsonl`](data/m1_sift.jsonl) (one JSON object per run).
Reproduce: `benchmarks/scripts/run_m1_sift.sh <release-build-dir> {100k|determinism|1m|1m-legacy-best}`.
Code: commit `6955a49`.

## Environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 7530U; WSL2 exposes 4 vCPUs (AVX2 + FMA, no AVX-512) |
| Memory | 4.8 GiB visible to WSL (`MemTotal`), 2 GiB swap |
| OS | WSL2, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Compiler | GCC 13.3, `-O3` (CMake Release), distance kernel `avx2-fma` |
| Storage | WSL2 ext4 virtual disk. All runs are in-memory and warm; no storage I/O is measured here. |

## Method

- Dataset: SIFT1M (see [datasets.md](datasets.md)), squared L2, k = 10. The first 1,000 queries of `sift_query.fvecs` are used.
- Ground truth:
  - 1M: the published `sift_groundtruth.ivecs`. The first 20 queries were re-verified by brute force with 0 mismatches.
  - 100K: exact brute force, cached.
- Recall@10 = |returned ∩ true top-10| / 10, averaged over queries.
- Recall@1 = whether the top result's **id** equals the published nearest id. SIFT contains exact-duplicate vectors, so a correct equal-distance answer with a different id counts as a miss. That is why recall@1 plateaus near 0.99 at 1M. Recall@10 is the primary metric.
- Search for **both** builders uses the unchanged v0.10 `VamanaIndex::search` (scalar double-precision distances, one O(N) visited array allocated per query). Latency and QPS therefore compare graphs on equal footing but do **not** represent the v0.12 query engine. "qps_4t" runs 4 concurrent query threads.
- Build peak RSS = `VmHWM` after resetting it via `/proc/self/clear_refs`. It **includes** the benchmark's own copy of the input vectors (48.8 MiB at 100K, 488 MiB at 1M), which a segment-backed build will not need. Dataset mmaps are unmapped before measuring.
- Legacy builder threads: 1 (it is single-threaded). Vamana threads: 4.

## Results — SIFT 100K (first 100,000 base vectors)

| Builder | R | L | passes | Build s | Peak RSS MiB | Reachable | Avg deg | R@10 L=10 | L=20 | L=40 | L=80 | L=160 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| legacy | 32 | 64 | 2 | 39.3 | 137 | 100% | 13.8 | 0.021 | 0.037 | 0.067 | 0.118 | 0.208 |
| legacy | 64 | 256 | 4 | 220.6 | 163 | 100% | 39.9 | 0.379 | 0.527 | 0.674 | 0.809 | 0.897 |
| vamana | 32 | 64 | 1 | 12.3 | 130 | 100% | 26.6 | 0.851 | 0.931 | 0.978 | 0.995 | 1.000 |
| vamana | 32 | 64 | 2 | 17.9 | 130 | 100% | 26.6 | 0.871 | 0.949 | 0.986 | 0.996 | 1.000 |
| vamana | 64 | 128 | 2 | 42.3 | 148 | 100% | 41.1 | 0.926 | 0.979 | 0.996 | 0.999 | 1.000 |

Search latency at 100K, Vamana R32/L64/p2: L=40 → p50 0.40 ms, p95 0.50 ms, p99 0.55 ms, 2,558 QPS (1 thread), 10,034 QPS (4 threads).

## Results — SIFT1M (full 1,000,000 base vectors)

| Builder | R | L | passes | Build s | Peak RSS MiB | Estimate MiB | Reachable | Avg deg | R@10 L=10 | L=20 | L=40 | L=80 | L=160 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| legacy | 32 | 64 | 2 | 229 | 1,328 | — | 100% | 13.9 | 0.003 | 0.004 | 0.007 | 0.015 | 0.027 |
| legacy | 64 | 256 | 4 | 3,993 | 1,594 | — | 100% | 40.3 | 0.078 | 0.129 | 0.218 | 0.343 | 0.501 |
| vamana | 32 | 64 | 2 | 445 | 1,272 | 807 | 100% | 28.5 | 0.768 | 0.877 | 0.947 | 0.986 | 0.996 |
| vamana | 64 | 128 | 2 | 818 | 1,469 | 1,063 | 100% | 48.2 | 0.862 | 0.946 | 0.984 | 0.996 | 0.999 |

Search latency at 1M (v0.10 search path):

| Builder | L | p50 ms | p95 ms | p99 ms | QPS 1t | QPS 4t |
|---|---|---|---|---|---|---|
| vamana R32 | 40 | 0.79 | 1.28 | 2.08 | 747 | 4,391 |
| vamana R32 | 80 | 1.20 | 1.46 | 1.67 | 704 | 2,524 |
| vamana R64 | 40 | 1.23 | 2.57 | 3.96 | 685 | 2,726 |
| legacy R64 (best) | 160 | 4.40 | 5.75 | 6.50 | 228 | 658 |

**Measurement caveat.** 1M latencies are noisy in this WSL2 environment. The Vamana R64 sweep at L=10 recorded p99 = 97 ms and 230 single-thread QPS. That is inconsistent with its own L=20 result and is treated as an environmental outlier (it ran immediately after the 66-minute legacy build). Single-thread QPS is derived from summed per-query latencies, and some rows disagree with their p50. Treat 1M latency as indicative only. Recall and build figures are not affected.

## Determinism

SIFT 100K, Vamana R32/L64/p2, built with 1 thread (46.8 s) and 4 threads (19.3 s). Both persisted indexes have SHA-256 `a7c84e61…95ce8e`, i.e. they are byte-identical. Speedup from 1 to 4 threads is 2.4×. The serial parts are edge publication and the reverse-edge sort; whether WSL's 4 vCPUs map to 4 physical cores is unknown.

## Memory model check

The Vamana estimate (index-retained vectors, graph, per-thread scratch, batch buffers) compared with the measured increase over the pre-build RSS:

| Run | Estimate | Measured (peak − pre-build RSS) |
|---|---|---|
| 1M R32 | 807 MiB | 771 MiB |
| 1M R64 | 1,063 MiB | 968 MiB |

The estimate is conservative by 5–10%.

## Evidence gate (Decision D1)

| Criterion | Finding |
|---|---|
| Recall | **Vamana is superior in every configuration.** At 1M, R32 Vamana reaches recall@10 = 0.947 at L=40. The best legacy configuration (R64/L256/4 passes) reaches 0.501 at L=160. |
| Connectivity | **Both 100% reachable** on SIFT, with no zero-in-degree nodes for Vamana. Legacy guarantees reachability through its ring. Vamana relies on its repair pass for exact-duplicate clusters: in the 400-duplicate unit test it needed ~400 repair edges, and SIFT needed none. |
| Construction performance | **Time to useful quality: Vamana wins by ≥9×.** Vamana R32 builds 1M in 445 s at 0.95+ recall. Legacy's best takes 3,993 s for 0.50. **At identical R/L parameters, legacy is faster in wall time** (229 s vs 445 s at 1M), but its graph is unusable (recall@10 ≤ 0.03). |

**Recommendation:** make Vamana the default, interpreting "construction performance" as time to a target recall. The default has **not** been switched; the decision is yours.

## Known limitations of M1

- Vamana build throughput at 1M is ~2,250 vectors/s on 4 vCPUs. Thread scaling is 2.4× from 1 to 4 threads, and the serial publish/sort phases are the next optimization target.
- The in-memory builder still needs the vectors resident (an index copy of 512 MB at 1M). Bounded-memory, segment-backed construction is M2.
- `VamanaIndex::search` is unchanged from v0.10. It uses scalar double-precision distances and allocates O(N) per query. The v0.12 query engine (M5) replaces this path.
- Exact-duplicate vectors are pruned during construction (as in DiskANN) and become reachable only through repair edges. Ingestion-level deduplication policy belongs to the storage engine (M3/M4).
- Determinism holds per distance-kernel implementation. AVX2 and scalar builds can produce different graphs because of FP32 rounding.
- Clang reports 3 pre-existing `-Wsign-conversion` warnings in `ivf_pq_index.cpp` (v0.10 code, untouched).
