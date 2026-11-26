#!/usr/bin/env bash
# M1 graph-builder comparison on SIFT1M (legacy refinement vs Vamana).
#
# Usage: benchmarks/scripts/run_m1_sift.sh BUILD_DIR SCALE [OUT_JSONL]
#   SCALE: 100k | 1m | 1m-legacy-best | determinism
# Requires data/sift1m/sift/{sift_base,sift_query}.fvecs and sift_groundtruth.ivecs
# (TEXMEX corpus, CC0: http://corpus-texmex.irisa.fr/).
# Runs sequentially; never run two builds concurrently on a 4 GiB machine.
set -euo pipefail

BUILD_DIR=${1:?build dir}
SCALE=${2:?scale}
OUT=${3:-benchmarks/results/m1_sift.jsonl}
BIN="$BUILD_DIR/vectorforge_vamana_compare"
D=data/sift1m/sift
COMMON=(--base "$D/sift_base.fvecs" --query "$D/sift_query.fvecs" --queries 1000
        --search-lists 10,20,40,80,160 --qps-threads 4 --json "$OUT")

run() { echo "=== $* ==="; "$BIN" "${COMMON[@]}" "$@"; echo; }

case "$SCALE" in
  100k)
    GT=(--rows 100000 --gt-cache data/sift1m/gt_100k_q1000_k10.ivecs)
    run "${GT[@]}" --label sift100k-legacy-R32-L64-p2   --algorithm legacy --R 32 --L 64  --passes 2
    run "${GT[@]}" --label sift100k-legacy-R64-L256-p4  --algorithm legacy --R 64 --L 256 --passes 4
    run "${GT[@]}" --label sift100k-vamana-R32-L64-p1   --algorithm vamana --R 32 --L 64  --passes 1 --alpha 1.2
    run "${GT[@]}" --label sift100k-vamana-R32-L64-p2   --algorithm vamana --R 32 --L 64  --passes 2 --alpha 1.2
    run "${GT[@]}" --label sift100k-vamana-R64-L128-p2  --algorithm vamana --R 64 --L 128 --passes 2 --alpha 1.2
    ;;
  determinism)
    GT=(--rows 100000 --gt-cache data/sift1m/gt_100k_q1000_k10.ivecs --search-lists 40)
    run "${GT[@]}" --label det-t1 --algorithm vamana --R 32 --L 64 --passes 2 --threads 1 --save data/indexes/det-t1.vfidx
    run "${GT[@]}" --label det-t4 --algorithm vamana --R 32 --L 64 --passes 2 --threads 4 --save data/indexes/det-t4.vfidx
    sha256sum data/indexes/det-t1.vfidx data/indexes/det-t4.vfidx
    ;;
  1m)
    GT=(--gt "$D/sift_groundtruth.ivecs")
    run "${GT[@]}" --label sift1m-vamana-R32-L64-p2  --algorithm vamana --R 32 --L 64 --passes 2 --alpha 1.2 --budget-mb 3072
    run "${GT[@]}" --label sift1m-legacy-R32-L64-p2  --algorithm legacy --R 32 --L 64 --passes 2
    ;;
  1m-legacy-best)
    GT=(--gt "$D/sift_groundtruth.ivecs")
    run "${GT[@]}" --label sift1m-legacy-R64-L256-p4 --algorithm legacy --R 64 --L 256 --passes 4
    run "${GT[@]}" --label sift1m-vamana-R64-L128-p2 --algorithm vamana --R 64 --L 128 --passes 2 --alpha 1.2 --budget-mb 3072
    ;;
  *) echo "unknown scale: $SCALE" >&2; exit 2 ;;
esac
