# Changelog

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
