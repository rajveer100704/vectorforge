#include "vectorforge/flat_index.hpp"

#include <array>
#include <filesystem>
#include <iomanip>
#include <iostream>

int main() {
    using vectorforge::FlatIndex;
    using vectorforge::Metric;

    FlatIndex db(3, Metric::cosine);
    db.insert(1001, std::array<float, 3>{1.0F, 0.0F, 0.0F});
    db.insert(1002, std::array<float, 3>{0.0F, 1.0F, 0.0F});
    db.insert(1003, std::array<float, 3>{0.9F, 0.1F, 0.0F});

    const auto results = db.search(std::array<float, 3>{1.0F, 0.05F, 0.0F}, 2);
    std::cout << "Top 2 nearest vectors:\n";
    for (const auto& result : results) {
        std::cout << "  id=" << result.id << " distance="
                  << std::fixed << std::setprecision(6) << result.distance << '\n';
    }

    const std::filesystem::path file = "vectorforge-demo.vfidx";
    db.save(file);
    const auto restored = FlatIndex::load(file);
    std::cout << "Persisted and restored " << restored.size()
              << " vectors (dimension " << restored.dimension() << ").\n";
    std::filesystem::remove(file);
    return 0;
}
