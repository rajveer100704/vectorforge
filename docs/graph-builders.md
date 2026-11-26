# Graph builders: selection and migration

## Builders

| Builder | API | Status |
|---|---|---|
| **Vamana** (greedy-search insertion, RobustPrune, reverse edges) | `VamanaIndex::build()` (default), `VamanaIndex::build_vamana(ids, vectors, VamanaBuildParams)`, standalone `build_vamana_graph()` | **Default since v0.12** (approved at the M1 review, 2026-11-26) |
| Legacy refinement (v0.10: ring + random edges + 2-hop refinement) | `VamanaIndex::build_legacy(...)`, or `VamanaIndex(dim, metric, R, GraphBuildAlgorithm::legacy_refinement)`, or `set_build_algorithm(GraphBuildAlgorithm::legacy_refinement)` followed by `build()` | Kept for comparison and reproduction; output is byte-identical to v0.10.0 |
| Out-of-core partitioned Vamana | `build_out_of_core_graph()` (M2) | Bounded-memory construction from segments |

Evidence for the default switch: [benchmarks/m1-vamana-results.md](benchmarks/m1-vamana-results.md).

## Parameter mapping for `build()`

`build(ids, vectors, build_list, alpha, refinement_passes, seed)` keeps the v0.10 signature. With the Vamana default:

| Argument | Meaning under Vamana |
|---|---|
| `build_list` | Search list size L used during insertion (must be ≥ max_degree) |
| `alpha` | Final RobustPrune α (≥ 1). Pass 1 uses α = 1 when `refinement_passes` ≥ 2 |
| `refinement_passes` | Number of insertion passes, 1–10 (same range as v0.10) |
| `seed` | Insertion-order seed |
| threads | All hardware threads. The result does not depend on the thread count |

Use `build_vamana()` to control threads, batch size, connectivity repair and the memory budget.

## Migration and compatibility

- **On-disk formats are unchanged.** Graphs from either builder are saved in the same v2 disk index format, so every v0.10 index file opens, validates and searches with v0.12 unchanged. This is enforced by `test_v010_compatibility`, which uses files produced by the v0.10.0 library (`tests/fixtures/`).
- **Existing index files are never rebuilt or modified automatically.** An index built by the legacy builder keeps its graph until the application rebuilds it.
- **Behavior change:** code that calls `VamanaIndex::build()` now gets a Vamana graph. To reproduce v0.10 results exactly, call `build_legacy()` or construct the index with `GraphBuildAlgorithm::legacy_refinement`.
- The disk format does not record which builder produced a graph. `VamanaIndex::build_algorithm()` reports it for in-memory indexes. The v0.12 storage engine manifest (M3) will record build parameters per segment index.

## Determinism

Vamana construction is batch-synchronous: within a batch, every point searches the graph as it was before the batch, and edges are applied in sorted order. For the same input, parameters and distance-kernel implementation, output is identical for any thread count. This is tested at 600 and 4,000 rows and verified byte-identical on SIFT 100K. AVX2 and scalar kernels can round differently, so cross-machine determinism holds only on the same kernel (`kernels::active_kernel()`; `VECTORFORGE_DISABLE_SIMD=1` forces scalar).
