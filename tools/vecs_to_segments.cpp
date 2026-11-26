// Stream a TEXMEX vecs file (fvecs/bvecs) into immutable VectorForge segments.
// Memory is bounded by --chunk-rows; IDs are base row numbers (plus --id-offset).
//
//   vectorforge_vecs_to_segments --input sift_base.fvecs --out-dir data/sift1m/segments \
//       --rows-per-segment 250000 [--rows N] [--metric l2|cosine] [--id-offset 0]

#include "vectorforge/segment.hpp"
#include "vectorforge/vecs_file.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i + 1 < argc; i += 2) args[std::string(argv[i]).substr(2)] = argv[i + 1];
        const auto get = [&](const std::string& key, const std::string& fallback) {
            const auto it = args.find(key);
            return it == args.end() ? fallback : it->second;
        };
        if (!args.count("input") || !args.count("out-dir")) {
            std::cerr << "usage: vectorforge_vecs_to_segments --input FILE --out-dir DIR [--rows-per-segment 250000]\n"
                         "       [--rows N] [--metric l2|cosine] [--id-offset 0] [--chunk-rows 8192]\n";
            return 2;
        }
        const auto file = vectorforge::VecsFile::open(get("input", ""));
        file.validate_headers();
        const std::size_t rows = std::min<std::size_t>(std::stoull(get("rows", std::to_string(file.rows()))), file.rows());
        const std::size_t per_segment = std::stoull(get("rows-per-segment", "250000"));
        const std::size_t chunk = std::stoull(get("chunk-rows", "8192"));
        const std::uint64_t id_offset = std::stoull(get("id-offset", "0"));
        const auto metric = get("metric", "l2") == "cosine" ? vectorforge::Metric::cosine : vectorforge::Metric::l2;
        const std::filesystem::path out_dir = get("out-dir", "");
        std::filesystem::create_directories(out_dir);
        const std::size_t dim = file.dimension();

        std::vector<float> vectors(chunk * dim);
        std::vector<std::uint64_t> ids(chunk);
        std::size_t segment_index = 0;
        for (std::size_t begin = 0; begin < rows; begin += per_segment, ++segment_index) {
            char name[64];
            std::snprintf(name, sizeof(name), "seg-%06zu.vfseg", segment_index);
            const std::size_t end = std::min(rows, begin + per_segment);
            vectorforge::VectorSegmentWriter writer(out_dir / name, dim, metric, chunk);
            for (std::size_t row = begin; row < end; row += chunk) {
                const std::size_t count = std::min(chunk, end - row);
                file.read_rows(row, count, std::span<float>(vectors.data(), count * dim));
                for (std::size_t i = 0; i < count; ++i) ids[i] = id_offset + row + i;
                writer.append(std::span<const std::uint64_t>(ids.data(), count),
                              std::span<const float>(vectors.data(), count * dim));
            }
            writer.finalize();
            std::cout << (out_dir / name).string() << " rows=" << (end - begin) << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vecs_to_segments failed: " << error.what() << '\n';
        return 1;
    }
}
