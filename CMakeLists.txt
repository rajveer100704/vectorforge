cmake_minimum_required(VERSION 3.20)
project(VectorForge VERSION 0.10.0 LANGUAGES CXX)

option(VECTORFORGE_BUILD_TESTS "Build VectorForge tests" ON)
option(VECTORFORGE_BUILD_EXAMPLES "Build VectorForge examples" ON)
option(VECTORFORGE_BUILD_BENCHMARKS "Build VectorForge benchmarks" ON)

add_library(vectorforge
    src/distance.cpp
    src/flat_index.cpp
    src/storage.cpp
    src/product_quantizer.cpp
    src/ivf_pq_index.cpp
    src/vamana_index.cpp
    src/disk_vamana_index.cpp
    src/segment.cpp
    src/distance_kernels.cpp
    src/vamana_builder.cpp
    src/vecs_file.cpp
    src/io/crc32c.cpp
    src/io/file.cpp
    src/memory_budget.cpp
    src/out_of_core_builder.cpp
    src/db/wal.cpp
    src/db/manifest.cpp
    src/db/id_index.cpp
    src/db/storage.cpp
    src/db/database.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(vectorforge PUBLIC Threads::Threads)
target_include_directories(vectorforge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vectorforge PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(vectorforge PRIVATE /W4 /permissive-)
else()
    target_compile_options(vectorforge PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(VECTORFORGE_BUILD_EXAMPLES)
    add_executable(vectorforge_demo examples/basic.cpp)
    target_link_libraries(vectorforge_demo PRIVATE vectorforge)
    add_executable(vectorforge_segment_ingest examples/segment_ingest.cpp)
    target_link_libraries(vectorforge_segment_ingest PRIVATE vectorforge)
    add_executable(vectorforge_database_example examples/database_example.cpp)
    target_link_libraries(vectorforge_database_example PRIVATE vectorforge)
endif()

if(VECTORFORGE_BUILD_BENCHMARKS)
    add_executable(vectorforge_bench benchmarks/flat_bench.cpp)
    target_link_libraries(vectorforge_bench PRIVATE vectorforge)
    add_executable(vectorforge_ivf_pq_bench benchmarks/ivf_pq_bench.cpp)
    target_link_libraries(vectorforge_ivf_pq_bench PRIVATE vectorforge)
    add_executable(vectorforge_graph_bench benchmarks/graph_bench.cpp)
    target_link_libraries(vectorforge_graph_bench PRIVATE vectorforge)
    add_executable(vectorforge_disk_graph_bench benchmarks/disk_graph_bench.cpp)
    target_link_libraries(vectorforge_disk_graph_bench PRIVATE vectorforge)
    add_executable(vectorforge_async_disk_bench benchmarks/async_disk_bench.cpp)
    target_link_libraries(vectorforge_async_disk_bench PRIVATE vectorforge)
    add_executable(vectorforge_pq_disk_bench benchmarks/pq_disk_bench.cpp)
    target_link_libraries(vectorforge_pq_disk_bench PRIVATE vectorforge)
    add_executable(vectorforge_segment_bench benchmarks/segment_bench.cpp)
    target_link_libraries(vectorforge_segment_bench PRIVATE vectorforge)
    add_executable(vectorforge_vamana_compare benchmarks/vamana_compare_bench.cpp)
    target_link_libraries(vectorforge_vamana_compare PRIVATE vectorforge)
    add_executable(vectorforge_disk_index_eval benchmarks/disk_index_eval.cpp)
    target_link_libraries(vectorforge_disk_index_eval PRIVATE vectorforge)
endif()

option(VECTORFORGE_BUILD_TOOLS "Build VectorForge command-line tools" ON)
if(VECTORFORGE_BUILD_TOOLS)
    add_executable(vectorforge_vecs_to_segments tools/vecs_to_segments.cpp)
    target_link_libraries(vectorforge_vecs_to_segments PRIVATE vectorforge)
    add_executable(vectorforge_build_graph tools/build_graph.cpp)
    target_link_libraries(vectorforge_build_graph PRIVATE vectorforge)
    add_executable(vectorforge_db tools/vectorforge_db.cpp)
    target_link_libraries(vectorforge_db PRIVATE vectorforge)
endif()

if(VECTORFORGE_BUILD_TESTS)
    enable_testing()
    add_executable(vectorforge_tests tests/test_main.cpp)
    target_link_libraries(vectorforge_tests PRIVATE vectorforge)
    target_compile_definitions(vectorforge_tests PRIVATE
        VECTORFORGE_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    add_test(NAME vectorforge_tests COMMAND vectorforge_tests)
    add_executable(vectorforge_db_tests tests/test_db.cpp)
    target_link_libraries(vectorforge_db_tests PRIVATE vectorforge)
    add_test(NAME vectorforge_db_tests COMMAND vectorforge_db_tests)
endif()
