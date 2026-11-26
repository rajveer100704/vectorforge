#include "vectorforge/distance.hpp"

#include <cmath>
#include <stdexcept>

namespace vectorforge {
namespace {

void require_same_size(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("vector dimensions do not match");
    }
}

} // namespace

float squared_l2(std::span<const float> a, std::span<const float> b) {
    require_same_size(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += diff * diff;
    }
    return static_cast<float>(sum);
}

float vector_norm(std::span<const float> values) {
    double sum = 0.0;
    for (const float value : values) {
        const double v = static_cast<double>(value);
        sum += v * v;
    }
    return static_cast<float>(std::sqrt(sum));
}

float cosine_distance(std::span<const float> a, std::span<const float> b) {
    require_same_size(a, b);
    double dot = 0.0;
    double norm_a_sq = 0.0;
    double norm_b_sq = 0.0;

    for (std::size_t i = 0; i < a.size(); ++i) {
        const double av = static_cast<double>(a[i]);
        const double bv = static_cast<double>(b[i]);
        dot += av * bv;
        norm_a_sq += av * av;
        norm_b_sq += bv * bv;
    }

    // Define zero-vector behavior explicitly so callers get deterministic results.
    constexpr double epsilon = 1e-30;
    if (norm_a_sq <= epsilon && norm_b_sq <= epsilon) return 0.0F;
    if (norm_a_sq <= epsilon || norm_b_sq <= epsilon) return 1.0F;

    double similarity = dot / std::sqrt(norm_a_sq * norm_b_sq);
    if (similarity > 1.0) similarity = 1.0;
    if (similarity < -1.0) similarity = -1.0;
    return static_cast<float>(1.0 - similarity);
}

} // namespace vectorforge
