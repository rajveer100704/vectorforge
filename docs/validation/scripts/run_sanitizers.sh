#!/usr/bin/env bash
# ASan+UBSan and TSan builds (-j1, separate trees) running both test suites.
set -u
cd ~/Projects/vectorforge-v0.10.0
for cfg in "asan:-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined" "tsan:-fsanitize=thread"; do
  name=${cfg%%:*}; flags=${cfg#*:}; B=build-$name; L=build-logs/$name.log
  {
    echo "start $(date -Is) flags=$flags compiler=$(clang++ --version | head -1)"
    cmake -S . -B $B -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++ \
      -DVECTORFORGE_BUILD_BENCHMARKS=OFF -DVECTORFORGE_BUILD_EXAMPLES=OFF -DVECTORFORGE_BUILD_TOOLS=OFF \
      "-DCMAKE_CXX_FLAGS=$flags" && cmake --build $B -j1
    echo "build_exit=$?"
    for t in vectorforge_tests vectorforge_db_tests; do
      s=$(date +%s); (cd $B && ./$t > ../build-logs/$name-$t.out 2>&1); rc=$?; e=$(date +%s)
      reports=$(grep -cE 'ERROR: AddressSanitizer|WARNING: ThreadSanitizer|runtime error:|LeakSanitizer' build-logs/$name-$t.out)
      echo "TEST $name $t exit=$rc seconds=$((e - s)) sanitizer_reports=$reports"
      tail -3 build-logs/$name-$t.out
    done
    echo "end $(date -Is)"
  } > $L 2>&1
done
