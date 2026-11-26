#include "vectorforge/flat_index.hpp"

#include "vectorforge/distance.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>

namespace vectorforge {
namespace {

struct WorseFirst {
    // priority_queue puts the element considered "largest" at top. Treat a
    // better candidate as less, leaving the current worst retained result on top.
    bool operator()(const SearchResult& a, const SearchResult& b) const noexcept {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.id < b.id;
    }
};

bool is_better(const SearchResult& a, const SearchResult& b) noexcept {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.id < b.id;
}

} // namespace

FlatIndex::FlatIndex(std::size_t dimension, Metric metric)
    : dimension_(dimension), metric_(metric) {
    if (dimension_ == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    if (dimension_ > static_cast<std::size_t>(UINT32_MAX)) {
        throw std::invalid_argument("dimension exceeds the on-disk format limit");
    }
    if (metric_ != Metric::l2 && metric_ != Metric::cosine) {
        throw std::invalid_argument("unsupported distance metric");
    }
}

void FlatIndex::validate_vector(std::span<const float> vector) const {
    if (vector.size() != dimension_) {
        throw std::invalid_argument("vector dimension does not match collection dimension");
    }
    for (const float value : vector) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("vectors cannot contain NaN or infinity");
        }
    }
}

void FlatIndex::insert(std::uint64_t id, std::span<const float> vector) {
    validate_vector(vector);
    if (positions_.contains(id)) {
        throw std::invalid_argument("duplicate vector id: " + std::to_string(id));
    }

    const std::size_t position = ids_.size();
    if (position == ids_.max_size() || dimension_ > vectors_.max_size() - vectors_.size()) {
        throw std::length_error("index has reached its maximum addressable size");
    }

    // Let the STL containers grow geometrically. Reserving exactly size + 1 here
    // would make repeated single inserts quadratic due to repeated reallocations.
    ids_.push_back(id);
    vectors_.insert(vectors_.end(), vector.begin(), vector.end());
    norms_.push_back(vector_norm(vector));
    positions_.emplace(id, position);
}

void FlatIndex::insert_batch(std::span<const std::uint64_t> ids,
                             std::span<const float> flattened_vectors) {
    if (flattened_vectors.size() != ids.size() * dimension_) {
        throw std::invalid_argument("batch vector buffer size does not match ids * dimension");
    }

    // Validate the whole batch before mutating the index.
    std::unordered_map<std::uint64_t, bool> batch_ids;
    batch_ids.reserve(ids.size());
    for (std::size_t row = 0; row < ids.size(); ++row) {
        if (positions_.contains(ids[row]) || !batch_ids.emplace(ids[row], true).second) {
            throw std::invalid_argument("duplicate vector id in batch or existing index");
        }
        const auto vector = flattened_vectors.subspan(row * dimension_, dimension_);
        validate_vector(vector);
    }

    const std::size_t old_size = ids_.size();
    if (ids.size() > ids_.max_size() - old_size) {
        throw std::length_error("batch exceeds the index ID capacity");
    }
    const std::size_t new_size = old_size + ids.size();
    if (new_size > vectors_.max_size() / dimension_) {
        throw std::length_error("batch exceeds the vector storage capacity");
    }
    ids_.reserve(new_size);
    vectors_.reserve(new_size * dimension_);
    norms_.reserve(new_size);
    positions_.reserve(new_size);

    for (std::size_t row = 0; row < ids.size(); ++row) {
        const auto vector = flattened_vectors.subspan(row * dimension_, dimension_);
        const std::size_t position = ids_.size();
        ids_.push_back(ids[row]);
        vectors_.insert(vectors_.end(), vector.begin(), vector.end());
        norms_.push_back(vector_norm(vector));
        positions_.emplace(ids[row], position);
    }
}

std::vector<SearchResult> FlatIndex::search(std::span<const float> query,
                                            std::size_t top_k) const {
    validate_vector(query);
    if (top_k == 0 || ids_.empty()) return {};

    const std::size_t result_count = std::min(top_k, ids_.size());
    std::priority_queue<SearchResult, std::vector<SearchResult>, WorseFirst> heap;
    const float query_norm = metric_ == Metric::cosine ? vector_norm(query) : 0.0F;

    for (std::size_t row = 0; row < ids_.size(); ++row) {
        const std::span<const float> candidate(vectors_.data() + row * dimension_, dimension_);
        float distance = 0.0F;
        if (metric_ == Metric::l2) {
            distance = squared_l2(query, candidate);
        } else {
            const float candidate_norm = norms_[row];
            if (query_norm <= 1e-15F && candidate_norm <= 1e-15F) {
                distance = 0.0F;
            } else if (query_norm <= 1e-15F || candidate_norm <= 1e-15F) {
                distance = 1.0F;
            } else {
                double dot = 0.0;
                for (std::size_t d = 0; d < dimension_; ++d) {
                    dot += static_cast<double>(query[d]) * static_cast<double>(candidate[d]);
                }
                double similarity = dot /
                    (static_cast<double>(query_norm) * static_cast<double>(candidate_norm));
                similarity = std::clamp(similarity, -1.0, 1.0);
                distance = static_cast<float>(1.0 - similarity);
            }
        }

        const SearchResult result{ids_[row], distance};
        if (heap.size() < result_count) {
            heap.push(result);
        } else if (is_better(result, heap.top())) {
            heap.pop();
            heap.push(result);
        }
    }

    std::vector<SearchResult> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        results.push_back(heap.top());
        heap.pop();
    }
    std::sort(results.begin(), results.end(), is_better);
    return results;
}

bool FlatIndex::contains(std::uint64_t id) const noexcept {
    return positions_.contains(id);
}

} // namespace vectorforge
