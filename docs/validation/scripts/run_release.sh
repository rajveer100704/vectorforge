#!/usr/bin/env bash
# Release build + full test run with timings (logs persist across sessions).
set -u
cd ~/Projects/vectorforge-v0.10.0
B=build-rel
{
  echo "start $(date -Is)"
  cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release && cmake --build $B -j2
  echo "build_exit=$?"
  for t in vectorforge_tests vectorforge_db_tests; do
    s=$(date +%s.%N); (cd $B && ./$t); rc=$?; e=$(date +%s.%N)
    echo "TEST $t exit=$rc seconds=$(echo "$e - $s" | bc)"
  done
  (cd $B && ctest --output-on-failure); echo "ctest_exit=$?"
  echo "end $(date -Is)"
} > build-logs/release.log 2>&1
