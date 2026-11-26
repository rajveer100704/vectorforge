#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vectorforge {

// Product Quantizer (PQ) for compact approximate L2 distance evaluation.
// Each subvector is independently mapped to one of up to 256 learned centroids.
class ProductQuantizer {
public:
    ProductQuantizer(std::size_t dimension,
                     std::size_t subquantizers,
                     std::size_t centroids = 256);

    void train(std::span<const float> training_vectors,
               std::size_t iterations = 20,
               std::uint32_t seed = 42);

    [[nodiscard]] std::vector<std::uint8_t> encode(std::span<const float> vector) const;
    [[nodiscard]] std::vector<float> decode(std::span<const std::uint8_t> code) const;

    // Returns an M x K table of squared distances from each query subvector
    // to each centroid. Approximate query distances then require M additions.
    [[nodiscard]] std::vector<float> build_l2_distance_table(
        std::span<const float> query) const;
    [[nodiscard]] float approximate_l2(
        std::span<const std::uint8_t> code,
        std::span<const float> distance_table) const;
    [[nodiscard]] float approximate_l2(
        std::span<const float> query,
        std::span<const std::uint8_t> code) const;

    [[nodiscard]] bool trained() const noexcept { return trained_; }
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t subquantizers() const noexcept { return subquantizers_; }
    [[nodiscard]] std::size_t subdimension() const noexcept { return subdimension_; }
    [[nodiscard]] std::size_t centroids() const noexcept { return centroids_count_; }
    [[nodiscard]] std::size_t code_size() const noexcept { return subquantizers_; }
    [[nodiscard]] const std::vector<float>& codebooks() const noexcept { return codebooks_; }

    // Restore a trained quantizer from persisted codebook values. The expected
    // layout is [subquantizer][centroid][subdimension], matching codebooks().
    void load_codebooks(std::span<const float> values);

private:
    void validate_vector(std::span<const float> vector) const;
    void require_trained() const;
    [[nodiscard]] const float* centroid(std::size_t subquantizer,
                                        std::size_t centroid_id) const noexcept;

    std::size_t dimension_;
    std::size_t subquantizers_;
    std::size_t subdimension_;
    std::size_t centroids_count_;
    bool trained_{false};
    // Layout: [subquantizer][centroid][subdimension].
    std::vector<float> codebooks_;
};

} // namespace vectorforge
