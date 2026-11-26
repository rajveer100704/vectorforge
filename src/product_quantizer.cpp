#include "vectorforge/product_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace vectorforge {
namespace {

float squared_distance(const float* a, const float* b, std::size_t dimensions) {
    double distance = 0.0;
    for (std::size_t d = 0; d < dimensions; ++d) {
        const double delta = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        distance += delta * delta;
    }
    return static_cast<float>(distance);
}

} // namespace

ProductQuantizer::ProductQuantizer(std::size_t dimension,
                                   std::size_t subquantizers,
                                   std::size_t centroids)
    : dimension_(dimension),
      subquantizers_(subquantizers),
      subdimension_(subquantizers == 0 ? 0 : dimension / subquantizers),
      centroids_count_(centroids) {
    if (dimension_ == 0 || subquantizers_ == 0 || dimension_ % subquantizers_ != 0) {
        throw std::invalid_argument("dimension must be positive and divisible by subquantizers");
    }
    if (centroids_count_ < 2 || centroids_count_ > 256) {
        throw std::invalid_argument("PQ centroid count must be between 2 and 256");
    }
    if (subquantizers_ > codebooks_.max_size() / centroids_count_ / subdimension_) {
        throw std::length_error("PQ codebook size exceeds addressable memory");
    }
}

void ProductQuantizer::validate_vector(std::span<const float> vector) const {
    if (vector.size() != dimension_) {
        throw std::invalid_argument("vector dimension does not match PQ dimension");
    }
    for (const float value : vector) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("PQ vectors cannot contain NaN or infinity");
        }
    }
}

void ProductQuantizer::require_trained() const {
    if (!trained_) throw std::logic_error("ProductQuantizer must be trained before use");
}

const float* ProductQuantizer::centroid(std::size_t subquantizer,
                                        std::size_t centroid_id) const noexcept {
    const std::size_t offset =
        (subquantizer * centroids_count_ + centroid_id) * subdimension_;
    return codebooks_.data() + offset;
}

void ProductQuantizer::train(std::span<const float> training_vectors,
                             std::size_t iterations,
                             std::uint32_t seed) {
    if (training_vectors.empty() || training_vectors.size() % dimension_ != 0) {
        throw std::invalid_argument("training buffer must contain complete, non-empty vectors");
    }
    if (iterations == 0) throw std::invalid_argument("PQ training iterations must be positive");

    const std::size_t rows = training_vectors.size() / dimension_;
    if (rows < centroids_count_) {
        throw std::invalid_argument("PQ training requires at least as many vectors as centroids");
    }
    for (const float value : training_vectors) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("PQ training data cannot contain NaN or infinity");
        }
    }

    codebooks_.assign(subquantizers_ * centroids_count_ * subdimension_, 0.0F);
    std::vector<std::size_t> sample_order(rows);
    std::iota(sample_order.begin(), sample_order.end(), 0);
    std::mt19937 generator(seed);

    std::vector<std::size_t> assignments(rows, 0);
    std::vector<double> sums(centroids_count_ * subdimension_, 0.0);
    std::vector<std::size_t> counts(centroids_count_, 0);

    for (std::size_t m = 0; m < subquantizers_; ++m) {
        std::shuffle(sample_order.begin(), sample_order.end(), generator);

        // Deterministic random-row initialization gives a reproducible baseline.
        for (std::size_t c = 0; c < centroids_count_; ++c) {
            const float* source = training_vectors.data() + sample_order[c] * dimension_ + m * subdimension_;
            float* destination = codebooks_.data() +
                (m * centroids_count_ + c) * subdimension_;
            std::copy_n(source, subdimension_, destination);
        }

        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0);

            for (std::size_t row = 0; row < rows; ++row) {
                const float* vector = training_vectors.data() + row * dimension_ + m * subdimension_;
                std::size_t best_centroid = 0;
                float best_distance = squared_distance(vector, centroid(m, 0), subdimension_);

                for (std::size_t c = 1; c < centroids_count_; ++c) {
                    const float distance = squared_distance(vector, centroid(m, c), subdimension_);
                    if (distance < best_distance) {
                        best_distance = distance;
                        best_centroid = c;
                    }
                }

                assignments[row] = best_centroid;
                ++counts[best_centroid];
                const std::size_t sum_offset = best_centroid * subdimension_;
                for (std::size_t d = 0; d < subdimension_; ++d) {
                    sums[sum_offset + d] += static_cast<double>(vector[d]);
                }
            }

            bool changed = false;
            for (std::size_t c = 0; c < centroids_count_; ++c) {
                if (counts[c] == 0) continue; // Keep an empty cluster's prior centroid.
                const std::size_t offset = (m * centroids_count_ + c) * subdimension_;
                const double divisor = static_cast<double>(counts[c]);
                for (std::size_t d = 0; d < subdimension_; ++d) {
                    const float updated = static_cast<float>(sums[c * subdimension_ + d] / divisor);
                    if (std::abs(updated - codebooks_[offset + d]) > 1e-6F) changed = true;
                    codebooks_[offset + d] = updated;
                }
            }
            if (!changed) break;
        }
    }

    trained_ = true;
}


void ProductQuantizer::load_codebooks(std::span<const float> values) {
    const std::size_t expected = subquantizers_ * centroids_count_ * subdimension_;
    if (values.size() != expected) {
        throw std::invalid_argument("persisted PQ codebook has an invalid size");
    }
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("persisted PQ codebook contains NaN or infinity");
        }
    }
    codebooks_.assign(values.begin(), values.end());
    trained_ = true;
}

std::vector<std::uint8_t> ProductQuantizer::encode(std::span<const float> vector) const {
    require_trained();
    validate_vector(vector);
    std::vector<std::uint8_t> code(subquantizers_);

    for (std::size_t m = 0; m < subquantizers_; ++m) {
        const float* subvector = vector.data() + m * subdimension_;
        std::size_t best_centroid = 0;
        float best_distance = squared_distance(subvector, centroid(m, 0), subdimension_);
        for (std::size_t c = 1; c < centroids_count_; ++c) {
            const float distance = squared_distance(subvector, centroid(m, c), subdimension_);
            if (distance < best_distance) {
                best_distance = distance;
                best_centroid = c;
            }
        }
        code[m] = static_cast<std::uint8_t>(best_centroid);
    }
    return code;
}

std::vector<float> ProductQuantizer::decode(std::span<const std::uint8_t> code) const {
    require_trained();
    if (code.size() != subquantizers_) {
        throw std::invalid_argument("PQ code length does not match subquantizer count");
    }
    std::vector<float> reconstructed(dimension_);
    for (std::size_t m = 0; m < subquantizers_; ++m) {
        const std::size_t centroid_id = code[m];
        if (centroid_id >= centroids_count_) throw std::invalid_argument("PQ code contains an invalid centroid ID");
        const float* source = centroid(m, centroid_id);
        std::copy_n(source, subdimension_, reconstructed.data() + m * subdimension_);
    }
    return reconstructed;
}

std::vector<float> ProductQuantizer::build_l2_distance_table(
    std::span<const float> query) const {
    require_trained();
    validate_vector(query);
    std::vector<float> table(subquantizers_ * centroids_count_);
    for (std::size_t m = 0; m < subquantizers_; ++m) {
        const float* query_subvector = query.data() + m * subdimension_;
        for (std::size_t c = 0; c < centroids_count_; ++c) {
            table[m * centroids_count_ + c] =
                squared_distance(query_subvector, centroid(m, c), subdimension_);
        }
    }
    return table;
}

float ProductQuantizer::approximate_l2(
    std::span<const std::uint8_t> code,
    std::span<const float> distance_table) const {
    require_trained();
    if (code.size() != subquantizers_) {
        throw std::invalid_argument("PQ code length does not match subquantizer count");
    }
    if (distance_table.size() != subquantizers_ * centroids_count_) {
        throw std::invalid_argument("PQ distance table has an invalid size");
    }

    double distance = 0.0;
    for (std::size_t m = 0; m < subquantizers_; ++m) {
        const std::size_t centroid_id = code[m];
        if (centroid_id >= centroids_count_) throw std::invalid_argument("PQ code contains an invalid centroid ID");
        distance += distance_table[m * centroids_count_ + centroid_id];
    }
    return static_cast<float>(distance);
}

float ProductQuantizer::approximate_l2(
    std::span<const float> query,
    std::span<const std::uint8_t> code) const {
    const auto table = build_l2_distance_table(query);
    return approximate_l2(code, table);
}

} // namespace vectorforge
