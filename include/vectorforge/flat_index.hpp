#pragma once

#include "vectorforge/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <unordered_map>
#include <vector>

namespace vectorforge {

// Correctness-first exact nearest-neighbor index. This is the ground-truth
// baseline for later IVF/PQ and disk-backed graph search implementations.
class FlatIndex {
public:
    explicit FlatIndex(std::size_t dimension, Metric metric = Metric::cosine);

    void insert(std::uint64_t id, std::span<const float> vector);
    void insert_batch(std::span<const std::uint64_t> ids,
                      std::span<const float> flattened_vectors);

    [[nodiscard]] std::vector<SearchResult> search(
        std::span<const float> query,
        std::size_t top_k) const;

    [[nodiscard]] bool contains(std::uint64_t id) const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] Metric metric() const noexcept { return metric_; }
    [[nodiscard]] const std::vector<std::uint64_t>& ids() const noexcept { return ids_; }
    [[nodiscard]] const std::vector<float>& raw_vectors() const noexcept { return vectors_; }

    void save(const std::filesystem::path& path) const;
    [[nodiscard]] static FlatIndex load(const std::filesystem::path& path);

private:
    void validate_vector(std::span<const float> vector) const;

    std::size_t dimension_;
    Metric metric_;
    std::vector<std::uint64_t> ids_;
    std::vector<float> vectors_; // Contiguous row-major storage.
    std::vector<float> norms_;   // Cached L2 norms for cosine search.
    std::unordered_map<std::uint64_t, std::size_t> positions_;
};

} // namespace vectorforge
