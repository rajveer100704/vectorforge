#include "vectorforge/segment.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>

int main(int argc, char** argv) {
    try {
        const std::filesystem::path output = argc > 1 ? argv[1] : "vectors-000001.vfseg";
        vectorforge::VectorSegmentWriter writer(output, 4, vectorforge::Metric::cosine, 1024);

        const std::array<std::uint64_t, 3> ids{1001, 1002, 1003};
        const std::array<float, 12> vectors{
            1.0F, 0.0F, 0.0F, 0.0F,
            0.0F, 1.0F, 0.0F, 0.0F,
            0.0F, 0.0F, 1.0F, 0.0F
        };
        writer.append(ids, vectors);
        writer.finalize();

        auto segment = vectorforge::VectorSegment::open(output);
        segment.validate_full();
        std::cout << "Wrote and validated " << segment.size()
                  << " vectors in " << output << '\n';
        std::cout << "row0_id=" << segment.id(0)
                  << " row0_norm=" << segment.norm(0)
                  << " dimension=" << segment.vector(0).size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "segment ingest error: " << error.what() << '\n';
        return 1;
    }
}
