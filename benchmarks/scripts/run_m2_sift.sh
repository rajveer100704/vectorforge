#!/usr/bin/env bash
# M2 out-of-core construction benchmark on SIFT (in-memory Vamana vs out-of-core).
#
# Usage: benchmarks/scripts/run_m2_sift.sh BUILD_DIR {100k|1m|1m-resume}
# Requires segments made with vectorforge_vecs_to_segments:
#   data/sift1m/segments-1m   (4 x 250K)   data/sift1m/segments-100k (2 x 50K)
# Runs strictly sequentially (4 GiB machine). Results: benchmarks/results/m2_*.jsonl
set -euo pipefail

B=${1:?build dir}
MODE=${2:?mode}
D=data/sift1m
Q=$D/sift/sift_query.fvecs
R=benchmarks/results
mkdir -p "$R" data/indexes data/work
COMMON_GRAPH=(--R 32 --L 64 --alpha 1.2 --passes 2)

eval_index() { # label index gt
  "$B/vectorforge_disk_index_eval" --index "$2" --query "$Q" --gt "$3" --queries 1000 \
      --search-lists 10,20,40,80,160 --qps-threads 4 --json "$R/m2_eval.jsonl" --label "$1"
}

ooc() { # label segments budget_mb gt
  local out=data/indexes/$1.vfidx work=data/work/$1
  rm -rf "$work" "$out"
  if ! /usr/bin/time -f "time_maxrss_kib=%M elapsed_s=%e" \
    "$B/vectorforge_build_graph" --segments "$2" --out "$out" --work-dir "$work" --budget-mb "$3" \
      "${COMMON_GRAPH[@]}" --json "$R/m2_build.jsonl" --label "$1"; then
    echo "BUILD REJECTED OR FAILED: $1 (budget $3 MiB)"   # e.g. infeasible budget rejected at plan time
    return 0
  fi
  sha256sum "$out"
  eval_index "$1" "$out" "$4"
}

case "$MODE" in
  100k)
    GT=$D/gt_100k_q1000_k10.ivecs
    rm -f data/indexes/m2-inmem-100k.vfidx
    "$B/vectorforge_vamana_compare" --base $D/sift/sift_base.fvecs --query "$Q" --rows 100000 --queries 1000 \
        --gt-cache "$GT" "${COMMON_GRAPH[@]}" --search-lists 40 --save data/indexes/m2-inmem-100k.vfidx \
        --json "$R/m2_inmem.jsonl" --label m2-inmem-100k
    eval_index m2-inmem-100k data/indexes/m2-inmem-100k.vfidx "$GT"
    for budget in 64 32 16; do ooc "m2-ooc-100k-${budget}mb" $D/segments-100k "$budget" "$GT"; done
    ;;
  1m)
    GT=$D/sift/sift_groundtruth.ivecs
    rm -f data/indexes/m2-inmem-1m.vfidx
    "$B/vectorforge_vamana_compare" --base $D/sift/sift_base.fvecs --query "$Q" --queries 1000 \
        --gt "$GT" "${COMMON_GRAPH[@]}" --search-lists 40 --save data/indexes/m2-inmem-1m.vfidx \
        --json "$R/m2_inmem.jsonl" --label m2-inmem-1m
    eval_index m2-inmem-1m data/indexes/m2-inmem-1m.vfidx "$GT"
    for budget in 512 256 128; do ooc "m2-ooc-1m-${budget}mb" $D/segments-1m "$budget" "$GT"; done
    ;;
  1m-resume)
    # Kill the build with SIGKILL at increasing wall-clock points, resume each
    # time with the identical command, and compare with the uninterrupted
    # 256 MiB build from the "1m" mode.
    out=data/indexes/m2-resume-1m.vfidx work=data/work/m2-resume-1m
    rm -rf "$work" "$out"
    cmd=("$B/vectorforge_build_graph" --segments $D/segments-1m --out "$out" --work-dir "$work" --budget-mb 256
         "${COMMON_GRAPH[@]}" --json "$R/m2_resume.jsonl" --label m2-resume-1m)
    for limit in 20 90 240 400; do
      echo "--- run until SIGKILL after ${limit}s"
      timeout -s KILL "$limit" "${cmd[@]}" && echo "(finished before kill)" || echo "(killed, exit $?)"
      grep -c '^done ' "$work/BUILD_STATE" | sed 's/^/checkpoints_done=/' || true
    done
    echo "--- final resume"
    "${cmd[@]}"
    sha256sum "$out" data/indexes/m2-ooc-1m-256mb.vfidx
    cmp "$out" data/indexes/m2-ooc-1m-256mb.vfidx && echo "RESUMED OUTPUT BYTE-IDENTICAL"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
