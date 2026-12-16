#!/usr/bin/env bash
# 10M out-of-core scale experiment on a BIGANN subset (first 10M base vectors).
#
#   benchmarks/scripts/run_10m_bigann.sh BUILD_DIR [BUDGET_MB=1024]
#
# Inputs (data/bigann/, see docs/benchmarks/datasets.md):
#   base_10M.bvecs (first 10,000,000 records of bigann_base.bvecs),
#   bigann_query.bvecs, gnd/idx_10M.ivecs (official ground truth for the first 10M).
# Each step leaves a marker in benchmarks/results/v012-10m/steps; rerunning
# skips completed steps, and the out-of-core build resumes from its checkpoints.
set -uo pipefail
B=${1:?build dir}
BUDGET=${2:-1024}
D=data/bigann
R=benchmarks/results/v012-10m
mkdir -p "$R/steps" "$R/logs" data/indexes
step() { # name command...
  local name=$1; shift
  if [ -f "$R/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[run ] $name $(date -Is)"
  local start=$(date +%s)
  /usr/bin/time -v "$@" > "$R/logs/$name.log" 2>&1
  local rc=$?
  local rss=$(grep 'Maximum resident' "$R/logs/$name.log" | awk '{print $NF}')
  echo "{\"step\":\"$name\",\"exit\":$rc,\"wall_s\":$(( $(date +%s) - start )),\"peak_rss_kib\":${rss:-0},\"time\":\"$(date -Is)\"}" >> "$R/steps.jsonl"
  if [ $rc -ne 0 ]; then echo "[FAIL] $name (exit $rc) see $R/logs/$name.log"; exit $rc; fi
  touch "$R/steps/$name.done"; echo "[done] $name"
}

[ -f "$D/base_10M.bvecs" ] || { echo "missing $D/base_10M.bvecs"; exit 2; }
echo "resources: $(grep MemAvailable /proc/meminfo) | $(df -h . | tail -1)"

# 1. Integrity: our exact brute force on 20 queries must agree with the official ground truth (tie-aware).
step gt_spot_check .venv/bin/python benchmarks/colab/gpu_ground_truth.py --base "$D/base_10M.bvecs" \
  --query "$D/bigann_query.bvecs" --queries 20 --k 10 --out "$R/gt_spot_20.ivecs" --device cpu \
  --compare "$D/gnd/idx_10M.ivecs" --json "$R/gt_spot_check.json"
# 2. Segments (4 x 2.5M rows, header validation of every record).
step segments "$B/vectorforge_vecs_to_segments" --input "$D/base_10M.bvecs" --out-dir "$D/segments-10m" \
  --rows-per-segment 2500000
# 3. Out-of-core Vamana under the memory budget (resumable).
step ooc_build "$B/vectorforge_build_graph" --segments "$D/segments-10m" --out data/indexes/bigann-10m-${BUDGET}mb.vfidx \
  --work-dir data/work/bigann-10m-${BUDGET}mb --budget-mb "$BUDGET" --R 32 --L 64 --alpha 1.2 --passes 2 \
  --json "$R/ooc_build.jsonl" --label "bigann10m-${BUDGET}mb"
# 4. Recall / latency / QPS against the official ground truth.
step eval "$B/vectorforge_disk_index_eval" --index data/indexes/bigann-10m-${BUDGET}mb.vfidx \
  --query "$D/bigann_query.bvecs" --gt "$D/gnd/idx_10M.ivecs" --queries 1000 --search-lists 20,40,80,160 \
  --qps-threads 4 --json "$R/eval.jsonl" --label "bigann10m-${BUDGET}mb"
echo "ALL_DONE $(date -Is)"
