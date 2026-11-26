# Benchmark datasets

Datasets are downloaded into `data/` (gitignored) and are never committed. All
ingestion is streaming or memory-mapped (`vectorforge::VecsFile`).

## SIFT1M (ANN_SIFT1M, TEXMEX corpus)

| Item | Value |
|---|---|
| Source | `ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz` (linked from http://corpus-texmex.irisa.fr/) |
| License | The authors (L. Amsaleg, H. Jégou) waived all copyright and related rights (CC0-style waiver on the corpus page). The page asks users to cite: H. Jégou, M. Douze, C. Schmid, "Product quantization for nearest neighbor search", IEEE TPAMI 33(1), 2011. |
| Downloaded | 2026-11-26 |
| Archive SHA-256 | `92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a` (168,280,445 bytes) |
| `sift_base.fvecs` | 1,000,000 × 128 float32 — SHA-256 `21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816` |
| `sift_query.fvecs` | 10,000 × 128 float32 — SHA-256 `f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc` |
| `sift_groundtruth.ivecs` | 10,000 × 100 int32 (exact L2 neighbors over the full base) — SHA-256 `2b71de0a8d5a83e6a84eec3e23fb8b611d8801dd9b3a6cd62f070ab65ea65f4f` |
| `sift_learn.fvecs` | 100,000 × 128 float32 — SHA-256 `331bc82b6a0e89465776a3ba0c2113e0bd0cceaa014ec3ed639bc8b981af72ea` |

**Integrity.** The publisher provides no official checksums, so the SHA-256 values above are what this project downloaded. Each file is checked by `VecsFile::validate_headers()`: every record's dimension header must match and the file size must be an exact multiple of the record size. When the full base is used, the benchmark also recomputes the first 20 queries by brute force and requires the published ground-truth distances to match exactly.

**Subsets.** "SIFT 100K" means the first 100,000 base vectors. Its exact ground truth (1,000 queries, k = 10, L2) is computed by brute force and cached in `data/sift1m/gt_100k_q1000_k10.ivecs`. SIFT values are integers ≤ 255, so FP32 squared-L2 sums stay below 2^24 and are exact.

Reproduce:

```bash
mkdir -p data/sift1m && cd data/sift1m
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
sha256sum sift.tar.gz   # compare with the table above
tar -xzf sift.tar.gz --no-same-owner
```

## BIGANN 10M (planned for M6)

This dataset will be downloaded only after checking disk capacity, licensing and integrity (Decision D3). It is not downloaded yet.
