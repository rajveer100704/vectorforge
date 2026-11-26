#pragma once

#include <cstdint>
#include <string_view>

namespace vectorforge {

enum class Metric : std::uint32_t {
    l2 = 0,      // Squared Euclidean distance; smaller is better.
    cosine = 1   // 1 - cosine similarity; smaller is better.
};

struct SearchResult {
    std::uint64_t id{};
    float distance{};
};

[[nodiscard]] constexpr std::string_view metric_name(Metric metric) noexcept {
    switch (metric) {
        case Metric::l2: return "l2_squared";
        case Metric::cosine: return "cosine";
    }
    return "unknown";
}

} // namespace vectorforge
