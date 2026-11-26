#include "vectorforge/vamana_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace vectorforge {
namespace {

struct RowCandidate {
    std::uint32_t row{};
    float distance{};
};

bool candidate_better(const RowCandidate& a,
                      const RowCandidate& b,
                      const std::vector<std::uint64_t>& ids) noexcept {
    if (a.distance != b.distance) return a.distance < b.distance;
    return ids[a.row] < ids[b.row];
}

struct FrontierMin {
    const std::vector<std::uint64_t>* ids{};
    bool operator()(const RowCandidate& a, const RowCandidate& b) const noexcept {
        if (a.distance != b.distance) return a.distance > b.distance;
        return (*ids)[a.row] > (*ids)[b.row];
    }
};

struct BestMax {
    const std::vector<std::uint64_t>* ids{};
    bool operator()(const RowCandidate& a, const RowCandidate& b) const noexcept {
        if (a.distance != b.distance) return a.distance < b.distance;
        return (*ids)[a.row] < (*ids)[b.row];
    }
};

} // namespace

VamanaIndex::VamanaIndex(std::size_t dimension, Metric metric, std::size_t max_degree,
                         GraphBuildAlgorithm default_algorithm)
    : dimension_(dimension), metric_(metric), max_degree_(max_degree), default_algorithm_(default_algorithm) {
    set_build_algorithm(default_algorithm);
    if (dimension_ == 0) throw std::invalid_argument("dimension must be greater than zero");
    if (metric_ != Metric::l2 && metric_ != Metric::cosine) {
        throw std::invalid_argument("unsupported distance metric");
    }
    if (max_degree_ < 4) throw std::invalid_argument("max_degree must be at least 4");
    if (max_degree_ > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("max_degree exceeds graph format limit");
    }
}

void VamanaIndex::validate_vector(std::span<const float> vector) const {
    if (vector.size() != dimension_) {
        throw std::invalid_argument("vector dimension does not match graph dimension");
    }
    for (const float value : vector) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("vectors cannot contain NaN or infinity");
        }
    }
}

float VamanaIndex::distance_rows(std::size_t lhs, std::size_t rhs) const {
    const float* a = vectors_.data() + lhs * dimension_;
    const float* b = vectors_.data() + rhs * dimension_;
    if (metric_ == Metric::l2) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension_; ++d) {
            const double delta = static_cast<double>(a[d]) - static_cast<double>(b[d]);
            sum += delta * delta;
        }
        return static_cast<float>(sum);
    }

    if (norms_[lhs] == 0.0F && norms_[rhs] == 0.0F) return 0.0F;
    if (norms_[lhs] == 0.0F || norms_[rhs] == 0.0F) return 1.0F;
    double dot = 0.0;
    for (std::size_t d = 0; d < dimension_; ++d) {
        dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
}

float VamanaIndex::distance_query(std::span<const float> query,
                                  std::size_t row,
                                  float query_norm) const {
    const float* candidate = vectors_.data() + row * dimension_;
    if (metric_ == Metric::l2) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension_; ++d) {
            const double delta = static_cast<double>(query[d]) - static_cast<double>(candidate[d]);
            sum += delta * delta;
        }
        return static_cast<float>(sum);
    }
    if (query_norm == 0.0F && norms_[row] == 0.0F) return 0.0F;
    if (query_norm == 0.0F || norms_[row] == 0.0F) return 1.0F;
    double dot = 0.0;
    for (std::size_t d = 0; d < dimension_; ++d) {
        dot += static_cast<double>(query[d]) * static_cast<double>(candidate[d]);
    }
    return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
}

std::vector<std::uint32_t> VamanaIndex::robust_prune(
    std::size_t source,
    const std::vector<std::uint32_t>& candidates,
    float alpha,
    std::size_t build_list) const {
    const std::size_t rows = ids_.size();
    const std::size_t degree_limit = std::min(max_degree_, rows > 1 ? rows - 1 : 0);
    if (degree_limit == 0) return {};

    std::vector<RowCandidate> ordered;
    ordered.reserve(std::min(candidates.size(), build_list));
    for (const std::uint32_t candidate : candidates) {
        if (candidate == source || static_cast<std::size_t>(candidate) >= rows) continue;
        ordered.push_back(RowCandidate{candidate, distance_rows(source, candidate)});
    }
    std::sort(ordered.begin(), ordered.end(), [this](const RowCandidate& a, const RowCandidate& b) {
        return candidate_better(a, b, ids_);
    });

    std::vector<std::uint32_t> selected;
    selected.reserve(degree_limit);

    // Keep a bidirectional ring backbone. It guarantees graph reachability even
    // before the learned proximity edges become useful.
    if (rows > 1) {
        const auto previous = static_cast<std::uint32_t>((source + rows - 1) % rows);
        const auto next = static_cast<std::uint32_t>((source + 1) % rows);
        selected.push_back(previous);
        if (next != previous && selected.size() < degree_limit) selected.push_back(next);
    }

    const std::size_t scan_limit = std::min(ordered.size(), build_list);
    for (std::size_t i = 0; i < scan_limit && selected.size() < degree_limit; ++i) {
        const std::uint32_t candidate = ordered[i].row;
        if (std::find(selected.begin(), selected.end(), candidate) != selected.end()) continue;

        bool occluded = false;
        for (const std::uint32_t chosen : selected) {
            const float chosen_to_candidate = distance_rows(chosen, candidate);
            if (alpha * chosen_to_candidate <= ordered[i].distance) {
                occluded = true;
                break;
            }
        }
        if (!occluded) selected.push_back(candidate);
    }

    // If pruning was too aggressive, fill remaining slots with the nearest
    // candidates to avoid a sparse graph on clustered or degenerate datasets.
    if (selected.size() < std::min<std::size_t>(degree_limit, 4)) {
        for (const auto& item : ordered) {
            if (selected.size() >= std::min<std::size_t>(degree_limit, 4)) break;
            if (std::find(selected.begin(), selected.end(), item.row) == selected.end()) {
                selected.push_back(item.row);
            }
        }
    }
    return selected;
}

void VamanaIndex::prepare_rows(std::span<const std::uint64_t> ids,
                               std::span<const float> flattened_vectors) {
    if (ids.empty()) throw std::invalid_argument("cannot build graph from an empty dataset");
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("this in-memory graph prototype supports at most UINT32_MAX rows");
    }
    if (dimension_ > std::numeric_limits<std::size_t>::max() / ids.size() ||
        flattened_vectors.size() != ids.size() * dimension_) {
        throw std::invalid_argument("flattened vector buffer size must equal ids * dimension");
    }

    std::unordered_set<std::uint64_t> unique_ids;
    unique_ids.reserve(ids.size());
    for (const auto id : ids) {
        if (!unique_ids.insert(id).second) throw std::invalid_argument("duplicate vector ID");
    }
    for (const float value : flattened_vectors) {
        if (!std::isfinite(value)) throw std::invalid_argument("vectors cannot contain NaN or infinity");
    }

    std::vector<std::uint64_t> new_ids(ids.begin(), ids.end());
    std::vector<float> new_vectors(flattened_vectors.begin(), flattened_vectors.end());
    std::vector<float> new_norms(ids.size(), 1.0F);
    if (metric_ == Metric::cosine) {
        for (std::size_t row = 0; row < ids.size(); ++row) {
            float* vector = new_vectors.data() + row * dimension_;
            double norm_squared = 0.0;
            for (std::size_t d = 0; d < dimension_; ++d) {
                const double value = static_cast<double>(vector[d]);
                norm_squared += value * value;
            }
            if (norm_squared <= 1e-30) {
                new_norms[row] = 0.0F;
            } else {
                const double inverse_norm = 1.0 / std::sqrt(norm_squared);
                for (std::size_t d = 0; d < dimension_; ++d) {
                    vector[d] = static_cast<float>(static_cast<double>(vector[d]) * inverse_norm);
                }
            }
        }
    }

    // Commit validated vectors before distance helpers are used. If graph
    // construction fails, built_ remains false and no partial graph is exposed.
    ids_ = std::move(new_ids);
    vectors_ = std::move(new_vectors);
    norms_ = std::move(new_norms);
    built_ = false;
    graph_.clear();
    entrypoint_ = 0;
}

std::size_t VamanaIndex::mean_closest_row() const {
    // Deterministic medoid approximation: closest row to the mean.
    const std::size_t rows = ids_.size();
    std::vector<double> mean(dimension_, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* vector = vectors_.data() + row * dimension_;
        for (std::size_t d = 0; d < dimension_; ++d) mean[d] += vector[d];
    }
    for (double& value : mean) value /= static_cast<double>(rows);
    double best_center_distance = std::numeric_limits<double>::infinity();
    std::size_t best = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        const float* vector = vectors_.data() + row * dimension_;
        double distance = 0.0;
        for (std::size_t d = 0; d < dimension_; ++d) {
            const double delta = static_cast<double>(vector[d]) - mean[d];
            distance += delta * delta;
        }
        if (distance < best_center_distance) {
            best_center_distance = distance;
            best = row;
        }
    }
    return best;
}

void VamanaIndex::set_build_algorithm(GraphBuildAlgorithm algorithm) {
    if (algorithm != GraphBuildAlgorithm::vamana && algorithm != GraphBuildAlgorithm::legacy_refinement) {
        throw std::invalid_argument("unknown graph build algorithm");
    }
    default_algorithm_ = algorithm;
}

void VamanaIndex::build(std::span<const std::uint64_t> ids,
                        std::span<const float> flattened_vectors,
                        std::size_t build_list,
                        float alpha,
                        std::size_t refinement_passes,
                        std::uint32_t seed) {
    if (default_algorithm_ == GraphBuildAlgorithm::legacy_refinement) {
        build_legacy(ids, flattened_vectors, build_list, alpha, refinement_passes, seed);
        return;
    }
    VamanaBuildParams params;
    params.max_degree = max_degree_;
    params.build_list = build_list;
    params.alpha = alpha;
    params.passes = refinement_passes;
    params.seed = seed;
    build_vamana(ids, flattened_vectors, params);
}

void VamanaIndex::build_legacy(std::span<const std::uint64_t> ids,
                               std::span<const float> flattened_vectors,
                               std::size_t build_list,
                               float alpha,
                               std::size_t refinement_passes,
                               std::uint32_t seed) {
    if (build_list < max_degree_) {
        throw std::invalid_argument("build_list must be greater than or equal to max_degree");
    }
    if (!std::isfinite(alpha) || alpha < 1.0F) {
        throw std::invalid_argument("alpha must be finite and at least 1.0");
    }
    if (refinement_passes == 0 || refinement_passes > 10) {
        throw std::invalid_argument("refinement_passes must be between 1 and 10");
    }
    prepare_rows(ids, flattened_vectors);
    algorithm_ = GraphBuildAlgorithm::legacy_refinement;

    const std::size_t rows = ids_.size();
    const std::size_t degree = std::min(max_degree_, rows > 1 ? rows - 1 : 0);
    graph_.assign(rows, {});
    entrypoint_ = mean_closest_row();

    if (rows == 1) {
        graph_[0].clear();
        built_ = true;
        return;
    }

    // Seed a connected ring plus deterministic random long-range edges.
    std::mt19937 generator(seed);
    std::uniform_int_distribution<std::uint32_t> random_row(
        0, static_cast<std::uint32_t>(rows - 1));
    for (std::size_t row = 0; row < rows; ++row) {
        auto& neighbors = graph_[row];
        neighbors.reserve(degree);
        const auto previous = static_cast<std::uint32_t>((row + rows - 1) % rows);
        const auto next = static_cast<std::uint32_t>((row + 1) % rows);
        neighbors.push_back(previous);
        if (next != previous && neighbors.size() < degree) neighbors.push_back(next);
        std::size_t attempts = 0;
        while (neighbors.size() < degree && attempts < degree * 16 + 32) {
            ++attempts;
            const std::uint32_t candidate = random_row(generator);
            if (candidate == row ||
                std::find(neighbors.begin(), neighbors.end(), candidate) != neighbors.end()) continue;
            neighbors.push_back(candidate);
        }
    }

    // NN-descent-style 2-hop candidate expansion followed by alpha robust
    // pruning. The connected ring is retained throughout every refinement.
    std::vector<std::uint64_t> marks(rows, 0);
    std::uint64_t epoch = 1;
    for (std::size_t pass = 0; pass < refinement_passes; ++pass) {
        std::vector<std::vector<std::uint32_t>> refined(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            std::vector<std::uint32_t> candidates;
            candidates.reserve(build_list);
            auto add_candidate = [&](std::uint32_t candidate) {
                if (candidate == row || candidates.size() >= build_list) return;
                if (marks[candidate] == epoch) return;
                marks[candidate] = epoch;
                candidates.push_back(candidate);
            };
            for (const std::uint32_t neighbor : graph_[row]) add_candidate(neighbor);
            for (const std::uint32_t neighbor : graph_[row]) {
                for (const std::uint32_t second_hop : graph_[neighbor]) {
                    add_candidate(second_hop);
                    if (candidates.size() >= build_list) break;
                }
                if (candidates.size() >= build_list) break;
            }
            refined[row] = robust_prune(row, candidates, alpha, build_list);
            ++epoch;
            if (epoch == 0) {
                std::fill(marks.begin(), marks.end(), 0);
                epoch = 1;
            }
        }
        graph_ = std::move(refined);
    }

    built_ = true;
}

std::vector<SearchResult> VamanaIndex::search(std::span<const float> query,
                                               std::size_t top_k,
                                               std::size_t search_list) const {
    validate_vector(query);
    if (!built_) throw std::logic_error("Vamana graph must be built before search");
    if (search_list == 0) throw std::invalid_argument("search_list must be greater than zero");
    if (top_k == 0 || ids_.empty()) return {};

    std::vector<float> normalized_query(query.begin(), query.end());
    float query_norm = 1.0F;
    if (metric_ == Metric::cosine) {
        double norm_squared = 0.0;
        for (const float value : normalized_query) {
            const double v = static_cast<double>(value);
            norm_squared += v * v;
        }
        if (norm_squared <= 1e-30) {
            query_norm = 0.0F;
        } else {
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            for (float& value : normalized_query) value = static_cast<float>(value * inverse_norm);
        }
    }

    const std::size_t beam = std::min(std::max(search_list, top_k), ids_.size());
    std::priority_queue<RowCandidate, std::vector<RowCandidate>, FrontierMin> frontier(
        FrontierMin{&ids_});
    std::priority_queue<RowCandidate, std::vector<RowCandidate>, BestMax> best(
        BestMax{&ids_});
    std::vector<std::uint8_t> visited(ids_.size(), 0);

    const auto make_candidate = [&](std::size_t row) {
        return RowCandidate{static_cast<std::uint32_t>(row),
                            distance_query(normalized_query, row, query_norm)};
    };
    const RowCandidate entry = make_candidate(entrypoint_);
    frontier.push(entry);
    best.push(entry);
    visited[entrypoint_] = 1;

    while (!frontier.empty()) {
        const RowCandidate current = frontier.top();
        frontier.pop();
        if (beam < ids_.size() && best.size() >= beam &&
            current.distance > best.top().distance) break;

        for (const std::uint32_t neighbor : graph_[current.row]) {
            if (visited[neighbor] != 0) continue;
            visited[neighbor] = 1;
            const RowCandidate candidate = make_candidate(neighbor);
            const bool worth_expanding = best.size() < beam ||
                candidate.distance < best.top().distance ||
                (candidate.distance == best.top().distance && ids_[candidate.row] < ids_[best.top().row]);
            if (!worth_expanding) continue;
            frontier.push(candidate);
            best.push(candidate);
            if (best.size() > beam) best.pop();
        }
    }

    std::vector<RowCandidate> ordered;
    ordered.reserve(best.size());
    while (!best.empty()) {
        ordered.push_back(best.top());
        best.pop();
    }
    std::sort(ordered.begin(), ordered.end(), [this](const RowCandidate& a, const RowCandidate& b) {
        return candidate_better(a, b, ids_);
    });

    const std::size_t result_count = std::min(top_k, ordered.size());
    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        results.push_back(SearchResult{ids_[ordered[i].row], ordered[i].distance});
    }
    return results;
}

std::uint64_t VamanaIndex::estimate_vamana_build_bytes(std::size_t rows,
                                                       const VamanaBuildParams& params) const {
    VamanaBuildParams effective = params;
    if (effective.max_degree == 0) effective.max_degree = max_degree_;
    const std::uint64_t n = rows;
    const std::uint64_t retained = n * sizeof(std::uint64_t) +                  // IDs
                                   n * dimension_ * sizeof(float) +            // normalized vectors
                                   n * sizeof(float);                          // norms
    const std::uint64_t validation = n * 48U;                                  // unordered_set of IDs (transient)
    const std::uint64_t nested_graph = n * (sizeof(std::vector<std::uint32_t>) +
                                            effective.max_degree * sizeof(std::uint32_t));
    return retained + std::max(validation,
        vectorforge::estimate_vamana_build_bytes(rows, dimension_, effective) + nested_graph);
}

void VamanaIndex::build_vamana(std::span<const std::uint64_t> ids,
                               std::span<const float> flattened_vectors,
                               VamanaBuildParams params,
                               VamanaBuildReport* report) {
    if (params.max_degree == 0) params.max_degree = max_degree_;
    if (params.max_degree != max_degree_) {
        throw std::invalid_argument("VamanaBuildParams::max_degree must be 0 or equal the index max_degree");
    }
    if (params.memory_budget_bytes != 0) {
        const std::uint64_t estimate = estimate_vamana_build_bytes(ids.size(), params);
        if (estimate > params.memory_budget_bytes) {
            throw std::length_error("Vamana build estimate exceeds memory budget");
        }
        // The builder's own check would count only its share; the index-level
        // estimate above is authoritative.
        params.memory_budget_bytes = 0;
    }
    prepare_rows(ids, flattened_vectors);
    algorithm_ = GraphBuildAlgorithm::vamana;
    const std::size_t rows = ids_.size();

    std::vector<std::uint8_t> zero_flags;
    if (metric_ == Metric::cosine) {
        zero_flags.resize(rows);
        bool any_zero = false;
        for (std::size_t row = 0; row < rows; ++row) {
            zero_flags[row] = norms_[row] == 0.0F ? 1 : 0;
            any_zero = any_zero || zero_flags[row] != 0;
        }
        if (!any_zero) zero_flags.clear();
    }

    entrypoint_ = mean_closest_row();
    if (rows == 1) {
        graph_.assign(1, {});
        built_ = true;
        if (report != nullptr) {
            *report = VamanaBuildReport{};
            report->connectivity = connectivity();
        }
        return;
    }

    const VectorView view{vectors_.data(), rows, dimension_, metric_, zero_flags};
    FlatGraph flat = build_vamana_graph(view, entrypoint_, params, report);
    graph_.assign(rows, {});
    for (std::size_t row = 0; row < rows; ++row) {
        const auto neighbors = flat.neighbors(row);
        graph_[row].assign(neighbors.begin(), neighbors.end());
    }
    built_ = true;
}

GraphConnectivity VamanaIndex::connectivity() const {
    if (!built_) throw std::logic_error("Vamana graph must be built before connectivity analysis");
    return analyze_graph(graph_.size(), entrypoint_,
                         [this](std::size_t row) -> const std::vector<std::uint32_t>& { return graph_[row]; });
}

double VamanaIndex::average_degree() const noexcept {
    if (graph_.empty()) return 0.0;
    std::size_t edges = 0;
    for (const auto& neighbors : graph_) edges += neighbors.size();
    return static_cast<double>(edges) / static_cast<double>(graph_.size());
}

} // namespace vectorforge
