#include "vectorforge/segment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}
std::size_t parse_size(const char* value, const char* name) {
    const std::string text(value);
    std::size_t consumed = 0;
    const auto parsed = std::stoull(text, &consumed);
    if (consumed != text.size() || parsed == 0 || parsed > static_cast<unsigned long long>(SIZE_MAX)) {
        throw std::invalid_argument(std::string("invalid ") + name);
    }
    return static_cast<std::size_t>(parsed);
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 5) {
            std::cerr << "usage: vectorforge_segment_bench vectors dimension buffer_rows [output.vfseg]\n";
            return 2;
        }
        const std::size_t rows = parse_size(argv[1], "vectors");
        const std::size_t dimension = parse_size(argv[2], "dimension");
        const std::size_t buffer_rows = parse_size(argv[3], "buffer_rows");
        const std::filesystem::path path = argc == 5
            ? std::filesystem::path(argv[4])
            : std::filesystem::temp_directory_path() / "vectorforge-streaming-bench.vfseg";
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        auto temporary = path;
        temporary += ".tmp";
        std::filesystem::remove(temporary, ignored);

        std::mt19937 generator(2026);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<std::uint64_t> ids(std::min(rows, buffer_rows));
        std::vector<float> vectors(std::min(rows, buffer_rows) * dimension);

        const auto write_start = Clock::now();
        vectorforge::VectorSegmentWriter writer(path, dimension, vectorforge::Metric::cosine, buffer_rows);
        for (std::size_t base = 0; base < rows;) {
            const std::size_t count = std::min(buffer_rows, rows - base);
            for (std::size_t i = 0; i < count; ++i) {
                ids[i] = static_cast<std::uint64_t>(base + i + 1);
                for (std::size_t d = 0; d < dimension; ++d) {
                    vectors[i * dimension + d] = normal(generator);
                }
            }
            writer.append(std::span<const std::uint64_t>(ids.data(), count),
                          std::span<const float>(vectors.data(), count * dimension));
            base += count;
        }
        const auto append_end = Clock::now();
        writer.finalize();
        const auto finalize_end = Clock::now();

        auto segment = vectorforge::VectorSegment::open(path);
        const auto open_end = Clock::now();
        segment.validate_full();
        const auto validation_end = Clock::now();

        const std::size_t sample = std::min<std::size_t>(rows - 1, rows / 2);
        const auto sample_vector = segment.vector(sample);
        if (segment.id(sample) != static_cast<std::uint64_t>(sample + 1) ||
            sample_vector.size() != dimension || !std::isfinite(segment.norm(sample))) {
            throw std::runtime_error("streamed segment sample verification failed");
        }

        const auto stride = segment.record_stride();
        const auto staging_bytes = buffer_rows * stride;
        std::cout << "VectorForge streaming immutable-segment benchmark (v0.10.0)\n"
                  << "vectors=" << segment.size() << " dimension=" << segment.dimension()
                  << " metric=" << vectorforge::metric_name(segment.metric()) << '\n'
                  << "buffer_rows=" << buffer_rows << '\n'
                  << "record_stride_bytes=" << stride << '\n'
                  << "staging_buffer_bytes=" << staging_bytes << '\n'
                  << "append_ms=" << elapsed_ms(write_start, append_end) << '\n'
                  << "finalize_ms=" << elapsed_ms(append_end, finalize_end) << '\n'
                  << "open_ms=" << elapsed_ms(finalize_end, open_end) << '\n'
                  << "full_validation_ms=" << elapsed_ms(open_end, validation_end) << '\n'
                  << "file_bytes=" << segment.mapped_bytes() << '\n'
                  << "validation=payload_checksum_and_vector_norms_passed\n"
                  << "storage_mode=bounded_batch_writer_plus_read_only_mmap\n"
                  << "note=vector ingestion is out-of-core; graph construction remains in-memory in v0.10\n";
        segment = vectorforge::VectorSegment{};
        std::filesystem::remove(path, ignored);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 1;
    }
}
