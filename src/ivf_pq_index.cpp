#include "vectorforge/ivf_pq_index.hpp"

#include "vectorforge/distance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace vectorforge {
namespace {

float row_distance(const float* a, const float* b, std::size_t dimension) {
    double sum = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
        const double delta = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        sum += delta * delta;
    }
    return static_cast<float>(sum);
}

void normalize_row(float* values, std::size_t dimension) {
    double norm_squared = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
        const double value = static_cast<double>(values[d]);
        norm_squared += value * value;
    }
    if (norm_squared <= 1e-30) return;
    const double inverse_norm = 1.0 / std::sqrt(norm_squared);
    for (std::size_t d = 0; d < dimension; ++d) {
        values[d] = static_cast<float>(static_cast<double>(values[d]) * inverse_norm);
    }
}

std::vector<std::size_t> make_sample(std::size_t rows,
                                     std::size_t minimum,
                                     std::size_t maximum,
                                     std::mt19937& generator) {
    const std::size_t sample_count = std::min(rows, std::max(minimum, maximum));
    std::vector<std::size_t> indices(rows);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), generator);
    indices.resize(sample_count);
    return indices;
}

std::vector<float> train_coarse_codebook(std::span<const float> vectors,
                                         std::size_t rows,
                                         std::size_t dimension,
                                         std::size_t clusters,
                                         std::size_t iterations,
                                         std::uint32_t seed) {
    std::mt19937 generator(seed);
    // A bounded sample keeps coarse k-means practical while the assignment
    // pass below still visits every vector.
    const auto sample = make_sample(rows, clusters, 2048, generator);
    std::vector<float> centroids(clusters * dimension);
    for (std::size_t c = 0; c < clusters; ++c) {
        const float* source = vectors.data() + sample[c] * dimension;
        std::copy_n(source, dimension, centroids.data() + c * dimension);
    }

    std::vector<double> sums(clusters * dimension, 0.0);
    std::vector<std::size_t> counts(clusters, 0);

    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const float* point = vectors.data() + sample[i] * dimension;
            std::size_t best = 0;
            float best_distance = row_distance(point, centroids.data(), dimension);
            for (std::size_t c = 1; c < clusters; ++c) {
                const float distance = row_distance(point, centroids.data() + c * dimension, dimension);
                if (distance < best_distance) {
                    best_distance = distance;
                    best = c;
                }
            }
            ++counts[best];
            const std::size_t offset = best * dimension;
            for (std::size_t d = 0; d < dimension; ++d) {
                sums[offset + d] += static_cast<double>(point[d]);
            }
        }

        bool changed = false;
        for (std::size_t c = 0; c < clusters; ++c) {
            if (counts[c] == 0) continue;
            const double divisor = static_cast<double>(counts[c]);
            for (std::size_t d = 0; d < dimension; ++d) {
                const std::size_t offset = c * dimension + d;
                const float updated = static_cast<float>(sums[offset] / divisor);
                if (std::abs(updated - centroids[offset]) > 1e-6F) changed = true;
                centroids[offset] = updated;
            }
        }
        if (!changed) break;
    }
    return centroids;
}

std::size_t nearest_centroid(const float* vector,
                             const std::vector<float>& centroids,
                             std::size_t clusters,
                             std::size_t dimension) {
    std::size_t best = 0;
    float best_distance = row_distance(vector, centroids.data(), dimension);
    for (std::size_t c = 1; c < clusters; ++c) {
        const float distance = row_distance(vector, centroids.data() + c * dimension, dimension);
        if (distance < best_distance) {
            best_distance = distance;
            best = c;
        }
    }
    return best;
}

struct Candidate {
    std::size_t row{};
    float approximate_distance{};
};

bool candidate_less(const Candidate& a, const Candidate& b,
                    std::span<const std::uint64_t> ids) {
    if (a.approximate_distance != b.approximate_distance) {
        return a.approximate_distance < b.approximate_distance;
    }
    return ids[a.row] < ids[b.row];
}

bool result_less(const SearchResult& a, const SearchResult& b) {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.id < b.id;
}

} // namespace

IvfPqIndex::IvfPqIndex(std::size_t dimension,
                       std::size_t nlist,
                       std::size_t subquantizers,
                       std::size_t pq_centroids,
                       Metric metric)
    : dimension_(dimension),
      nlist_(nlist),
      subquantizers_(subquantizers),
      pq_centroids_(pq_centroids),
      metric_(metric),
      pq_(dimension, subquantizers, pq_centroids) {
    if (dimension_ == 0) throw std::invalid_argument("dimension must be greater than zero");
    if (nlist_ == 0) throw std::invalid_argument("nlist must be greater than zero");
    if (metric_ != Metric::l2 && metric_ != Metric::cosine) {
        throw std::invalid_argument("unsupported distance metric");
    }
}

void IvfPqIndex::validate_query(std::span<const float> query) const {
    if (query.size() != dimension_) throw std::invalid_argument("query dimension does not match index dimension");
    for (const float value : query) {
        if (!std::isfinite(value)) throw std::invalid_argument("query cannot contain NaN or infinity");
    }
}

void IvfPqIndex::build(std::span<const std::uint64_t> ids,
                       std::span<const float> flattened_vectors,
                       std::size_t coarse_iterations,
                       std::size_t pq_iterations,
                       std::uint32_t seed) {
    if (ids.empty()) throw std::invalid_argument("cannot build IVF-PQ from an empty dataset");
    if (dimension_ > std::numeric_limits<std::size_t>::max() / ids.size() ||
        flattened_vectors.size() != ids.size() * dimension_) {
        throw std::invalid_argument("flattened vector buffer size must equal ids * dimension");
    }
    if (nlist_ > ids.size()) throw std::invalid_argument("nlist cannot exceed the number of vectors");
    if (coarse_iterations == 0 || pq_iterations == 0) {
        throw std::invalid_argument("training iteration counts must be positive");
    }
    if (ids.size() < pq_centroids_) {
        throw std::invalid_argument("dataset must contain at least pq_centroids vectors");
    }

    std::unordered_set<std::uint64_t> unique_ids;
    unique_ids.reserve(ids.size());
    for (const auto id : ids) {
        if (!unique_ids.insert(id).second) throw std::invalid_argument("duplicate vector ID");
    }
    for (const float value : flattened_vectors) {
        if (!std::isfinite(value)) throw std::invalid_argument("vectors cannot contain NaN or infinity");
    }

    const std::size_t rows = ids.size();
    std::vector<float> normalized_vectors(flattened_vectors.begin(), flattened_vectors.end());
    if (metric_ == Metric::cosine) {
        for (std::size_t row = 0; row < rows; ++row) {
            normalize_row(normalized_vectors.data() + row * dimension_, dimension_);
        }
    }

    auto coarse = train_coarse_codebook(normalized_vectors, rows, dimension_,
                                        nlist_, coarse_iterations, seed);

    std::vector<std::size_t> assignments(rows, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        assignments[row] = nearest_centroid(normalized_vectors.data() + row * dimension_,
                                            coarse, nlist_, dimension_);
    }

    // Train residual PQ on a deterministic bounded sample. Residuals are
    // vector - assigned_coarse_centroid, as in a conventional IVF-PQ layout.
    std::mt19937 generator(seed ^ 0x9E3779B9U);
    const auto pq_sample = make_sample(rows, pq_centroids_, 2048, generator);
    std::vector<float> residual_training;
    residual_training.resize(pq_sample.size() * dimension_);
    for (std::size_t i = 0; i < pq_sample.size(); ++i) {
        const std::size_t row = pq_sample[i];
        const float* vector = normalized_vectors.data() + row * dimension_;
        const float* center = coarse.data() + assignments[row] * dimension_;
        float* residual = residual_training.data() + i * dimension_;
        for (std::size_t d = 0; d < dimension_; ++d) residual[d] = vector[d] - center[d];
    }

    ProductQuantizer quantizer(dimension_, subquantizers_, pq_centroids_);
    quantizer.train(residual_training, pq_iterations, seed + 1U);

    std::vector<InvertedList> new_lists(nlist_);
    for (std::size_t row = 0; row < rows; ++row) {
        auto& list = new_lists[assignments[row]];
        list.row_indices.push_back(row);
        const float* vector = normalized_vectors.data() + row * dimension_;
        const float* center = coarse.data() + assignments[row] * dimension_;
        std::vector<float> residual(dimension_);
        for (std::size_t d = 0; d < dimension_; ++d) residual[d] = vector[d] - center[d];
        const auto code = quantizer.encode(residual);
        list.codes.insert(list.codes.end(), code.begin(), code.end());
    }

    ids_.assign(ids.begin(), ids.end());
    vectors_ = std::move(normalized_vectors);
    coarse_centroids_ = std::move(coarse);
    lists_ = std::move(new_lists);
    pq_ = std::move(quantizer);
    trained_ = true;
}

std::vector<SearchResult> IvfPqIndex::search(std::span<const float> query,
                                             std::size_t top_k,
                                             std::size_t nprobe,
                                             std::size_t rerank_factor) const {
    validate_query(query);
    if (!trained_) throw std::logic_error("IVF-PQ index must be built before search");
    if (nprobe == 0) throw std::invalid_argument("nprobe must be greater than zero");
    if (top_k == 0 || ids_.empty()) return {};

    std::vector<float> normalized_query(query.begin(), query.end());
    if (metric_ == Metric::cosine) normalize_row(normalized_query.data(), dimension_);

    std::vector<std::pair<float, std::size_t>> centroid_distances;
    centroid_distances.reserve(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const float distance = row_distance(normalized_query.data(),
                                            coarse_centroids_.data() + c * dimension_,
                                            dimension_);
        centroid_distances.emplace_back(distance, c);
    }
    const std::size_t probes = std::min(nprobe, nlist_);
    if (probes < centroid_distances.size()) {
        std::partial_sort(centroid_distances.begin(), centroid_distances.begin() + probes,
                          centroid_distances.end());
    } else {
        std::sort(centroid_distances.begin(), centroid_distances.end());
    }

    // Each vector belongs to exactly one inverted list. Reserve the exact
    // number of candidates that will be scanned to avoid repeated growth.
    std::size_t candidate_capacity = 0;
    for (std::size_t p = 0; p < probes; ++p) {
        const auto list_id = centroid_distances[p].second;
        candidate_capacity += lists_[list_id].row_indices.size();
    }
    std::vector<Candidate> candidates;
    candidates.reserve(candidate_capacity);
    std::vector<float> residual_query(dimension_);

    for (std::size_t p = 0; p < probes; ++p) {
        const std::size_t list_id = centroid_distances[p].second;
        const auto& list = lists_[list_id];
        if (list.row_indices.empty()) continue;

        const float* center = coarse_centroids_.data() + list_id * dimension_;
        for (std::size_t d = 0; d < dimension_; ++d) {
            residual_query[d] = normalized_query[d] - center[d];
        }
        const auto distance_table = pq_.build_l2_distance_table(residual_query);
        const std::size_t code_size = subquantizers_;
        for (std::size_t i = 0; i < list.row_indices.size(); ++i) {
            const auto code = std::span<const std::uint8_t>(
                list.codes.data() + i * code_size, code_size);
            const float approximate = pq_.approximate_l2(code, distance_table);
            candidates.push_back(Candidate{list.row_indices[i], approximate});
        }
    }

    if (candidates.empty()) return {};

    const std::size_t safe_factor = std::max<std::size_t>(1, rerank_factor);
    const std::size_t rerank_limit =
        top_k > std::numeric_limits<std::size_t>::max() / safe_factor
            ? candidates.size()
            : std::min(candidates.size(), top_k * safe_factor);

    const auto candidate_comparator = [this](const Candidate& a, const Candidate& b) {
        return candidate_less(a, b, ids_);
    };

    // Only the best rerank_limit approximate candidates are needed. A full
    // O(N log N) sort of every probed vector was wasteful when rerank_limit is
    // small (e.g. 160 candidates out of tens of thousands). nth_element finds
    // the cutoff in expected linear time; sort only the retained prefix.
    if (rerank_limit < candidates.size()) {
        std::nth_element(candidates.begin(), candidates.begin() + rerank_limit,
                         candidates.end(), candidate_comparator);
    }
    std::sort(candidates.begin(), candidates.begin() + rerank_limit,
              candidate_comparator);

    std::vector<SearchResult> results;
    results.reserve(std::min(top_k, rerank_limit));
    for (std::size_t i = 0; i < rerank_limit; ++i) {
        const std::size_t row = candidates[i].row;
        const std::span<const float> candidate(vectors_.data() + row * dimension_, dimension_);
        const float distance = metric_ == Metric::l2
            ? squared_l2(normalized_query, candidate)
            : cosine_distance(normalized_query, candidate);
        results.push_back(SearchResult{ids_[row], distance});
    }
    std::sort(results.begin(), results.end(), result_less);
    if (results.size() > top_k) results.resize(top_k);
    return results;
}

} // namespace vectorforge
