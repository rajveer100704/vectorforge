#pragma once

#include "vectorforge/types.hpp"

#include <span>

namespace vectorforge {

[[nodiscard]] float squared_l2(std::span<const float> a,
                               std::span<const float> b);

[[nodiscard]] float cosine_distance(std::span<const float> a,
                                    std::span<const float> b);

[[nodiscard]] float vector_norm(std::span<const float> values);

} // namespace vectorforge
