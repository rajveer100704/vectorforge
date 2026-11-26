# VectorForge

Version: **0.10.0**

VectorForge is an experimental C++20 approximate-nearest-neighbor (ANN) and vector-storage research project. It combines a Vamana-inspired graph, read-only memory-mapped persistence, Product Quantization (PQ), bounded shortlist reranking, optional Linux `io_uring` reads, and (new in v0.10) a streaming immutable vector-segment format.

> **Status:** systems research prototype. Billion-vector indexing and sub-100 ms search have not been validated. The graph builder remains in-memory. v0.10 adds bounded-memory vector ingestion, not a complete out-of-core graph builder.

## What's new in v0.10.0

- Added `VectorSegmentWriter`, an append-only writer that accepts batches and retains a fixed-size staging buffer.
- Added a versioned `.vfseg` file format with 64-byte-aligned row records.
- Each row stores a 64-bit ID, precomputed FP32 norm, and FP32 vector payload.
- Added immutable publication via a temporary sibling file followed by rename; an existing segment is never overwritten.
- Added read-only `VectorSegment` access through `mmap` on POSIX systems; non-POSIX builds use a byte-buffer fallback.
- Added a header checksum, exact layout/file-size checks, and an exhaustive payload checksum + vector validation pass.
- Added a streaming segment benchmark that generates and writes batches without materializing the complete dataset in RAM.

## Streaming segment storage

The segment writer is intended to be the ingestion substrate for a later out-of-core index builder. Input arrives as batches:

```cpp
#include "vectorforge/segment.hpp"
#include <array>

int main() {
    vectorforge::VectorSegmentWriter writer(
        "documents-000001.vfseg", 3,
        vectorforge::Metric::cosine,
        4096 // maximum staging rows
    );

    const std::array<std::uint64_t, 2> ids{101, 102};
    const std::array<float, 6> vectors{
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F
    };
    writer.append(ids, vectors);
    writer.finalize();

    auto segment = vectorforge::VectorSegment::open("documents-000001.vfseg");
    segment.validate_full();
    const auto first_id = segment.id(0);
    const auto first_vector = segment.vector(0); // zero-copy view while segment stays open
}
```

`buffer_rows` bounds the writer's staging memory. The caller still owns the input batch passed to `append`; to keep total ingestion memory bounded, callers should also generate/read input in batches no larger than the desired memory budget.

The segment format stores rows as an aligned record:

```text
uint64 id | float norm | uint32 reserved | float[dimension] vector | zero padding
```

`VectorSegment::open()` validates metadata, header checksum, declared offsets, record stride and exact file size. `validate_full()` scans the payload, verifies the FNV-1a payload checksum, checks that vector elements and stored norms are finite, and confirms that the stored norm matches the vector. FNV-1a is an accidental-corruption checksum, not a cryptographic integrity mechanism.

Segments are immutable. The writer refuses to overwrite an existing final path. The segment layer does not enforce ID uniqueness across batches or across segments; that belongs in the future catalog/manifest layer. The current writer publishes a complete file through a same-directory temporary file and rename, but it does not yet promise power-loss durability via `fsync` of file and parent directory.

The current format is little-endian. The build intentionally rejects a big-endian host rather than silently writing an incompatible file.

## Build

Requirements: CMake 3.20+ and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

On WSL, build from the native Linux filesystem (for example `~/Projects`) rather than `/mnt/c`. Building under `/mnt/c` can produce timestamp skew and slower cross-filesystem operations.

## Streaming segment benchmark

```bash
./build/vectorforge_segment_bench vectors dimension buffer_rows [output.vfseg]
```

Example:

```bash
./build/vectorforge_segment_bench 1000000 768 1024
```

The benchmark streams deterministic synthetic vectors in chunks, finalizes the immutable segment, opens it through the read-only segment interface, and runs full payload validation. It reports append/finalize/open/validation time, file size and the configured writer staging-buffer bound.

The benchmark does not build a graph. It is intended to verify that raw vector ingestion and persistence can be performed without holding the complete corpus in RAM.

## Existing ANN functionality

- Exact flat search for ground-truth comparisons.
- Cosine and squared L2 distance.
- IVF-PQ prototype.
- Vamana-inspired in-memory graph construction and beam search.
- CSR disk serialization and read-only mmap.
- Structural index open and exhaustive `validate_full()` validation.
- Hybrid per-query visited tracking (dense bitmap for up to 1M rows; sparse set above that).
- PQ-assisted graph traversal and exact full-precision shortlist reranking.
- Optional Linux `io_uring` buffered reads for rerank vectors; mmap remains the portable/default backend.

## Current limitations

- The graph builder is Vamana-inspired, not a faithful implementation of the complete DiskANN builder. It uses a prototype connected ring, random long-range initialization and local refinement.
- **Graph construction is still in-memory.** The new `.vfseg` format makes input vectors streamable, but the current builder still materializes vectors and adjacency in RAM. An out-of-core graph builder is a future milestone.
- The graph index file stores 32-bit row references and supports at most `UINT32_MAX` rows; 1B is below this identifier limit but format and memory requirements still need large-scale validation.
- PQ training is a basic deterministic k-means implementation.
- Full FP32 vectors remain in the graph index for exact reranking of a bounded shortlist.
- Graph index files are read-only after opening. WAL, incremental inserts/deletes, snapshots, crash recovery and segment compaction are not implemented.
- The new segment layer is an immutable ingestion format, not yet integrated into the graph builder or a multi-segment query engine.
- Segment-level uniqueness across files, catalog/manifest management, crash-durable fsync, metadata filtering, multi-tenant isolation, distributed sharding and replication are not implemented.
- No cold-cache NVMe benchmark on a multi-terabyte dataset has been completed.
- Billion-scale operation and sub-100 ms P95 latency remain unvalidated.

## Benchmark discipline

Every performance claim should include vector count, dimension, metric, top-k, recall, P50/P95/P99, QPS, concurrency, hardware, storage, cache state and dataset details. Synthetic Gaussian vectors provide repeatability but are not a substitute for a representative embedding corpus. Compare ANN results against exact ground truth. Do not infer cold-storage behavior from warm page-cache runs.

## Roadmap

1. Exact baseline, PQ and IVF-PQ prototypes.
2. Vamana-inspired graph and mmap persistence.
3. PQ-guided graph traversal, reranking and optional io_uring.
4. Streaming immutable vector segments (v0.10).
5. External-memory graph construction consuming vector segments.
6. Segment catalog/manifest, WAL, inserts/deletes and compaction.
7. Metadata filtering, concurrent query scheduling, sharding and replication.
8. Billion-vector recall/latency/throughput evaluation on documented hardware.
