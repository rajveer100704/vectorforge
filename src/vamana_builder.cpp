#include "vectorforge/vamana_builder.hpp"

#include "vectorforge/distance_kernels.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace vectorforge {

FlatGraph::FlatGraph(std::size_t rows, std::size_t max_degree)
    : max_degree_(max_degree), degrees_(rows, 0) {
    if (max_degree != 0 && rows > std::numeric_limits<std::size_t>::max() / max_degree) {
        throw std::length_error("flat graph slot count overflows");
    }
    slots_.assign(rows * max_degree, 0);
}

void FlatGraph::set_neighbors(std::size_t row, std::span<const std::uint32_t> neighbors) {
    if (row >= rows()) throw std::out_of_range("flat graph row out of range");
    if (neighbors.size() > max_degree_) throw std::invalid_argument("neighbor list exceeds max_degree");
    std::copy(neighbors.begin(), neighbors.end(), slots_.begin() + static_cast<std::ptrdiff_t>(row * max_degree_));
    degrees_[row] = static_cast<std::uint32_t>(neighbors.size());
}

std::uint64_t FlatGraph::edge_count() const noexcept {
    std::uint64_t total = 0;
    for (const auto degree : degrees_) total += degree;
    return total;
}

float vamana_distance(Metric metric, const float* a, bool a_zero,
                      const float* b, bool b_zero, std::size_t dimension) noexcept {
    if (metric == Metric::l2) return kernels::l2_squared(a, b, dimension);
    if (a_zero && b_zero) return 0.0F;
    if (a_zero || b_zero) return 1.0F;
    return 1.0F - std::clamp(kernels::dot(a, b, dimension), -1.0F, 1.0F);
}

GraphConnectivity analyze_graph(const FlatGraph& graph, std::size_t entrypoint) {
    return analyze_graph(graph.rows(), entrypoint,
                         [&graph](std::size_t row) { return graph.neighbors(row); });
}

namespace {

struct Neighbor {
    float distance;
    std::uint32_t row;
};

inline bool closer(const Neighbor& a, const Neighbor& b) noexcept {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.row < b.row;
}

class Distances {
public:
    explicit Distances(const VectorView& view) : view_(view) {}

    [[nodiscard]] const float* row(std::size_t r) const noexcept { return view_.data + r * view_.dimension; }

    [[nodiscard]] float between(std::size_t a, std::size_t b) const noexcept {
        const bool za = !view_.zero_vector.empty() && view_.zero_vector[a] != 0;
        const bool zb = !view_.zero_vector.empty() && view_.zero_vector[b] != 0;
        return vamana_distance(view_.metric, row(a), za, row(b), zb, view_.dimension);
    }

private:
    VectorView view_;
};

// Per-worker search and pruning scratch space.
struct Scratch {
    std::vector<std::uint32_t> stamp; // Visited marks, versioned by epoch.
    std::uint32_t epoch = 0;
    std::vector<Neighbor> pool;       // Sorted search list of size <= L.
    std::vector<std::uint8_t> expanded_flag;
    std::vector<Neighbor> expanded;   // Nodes expanded by the last search.
    std::vector<Neighbor> candidates;
    std::vector<float> occlusion;
    std::vector<std::uint32_t> selected;
    std::uint64_t distance_computations = 0;

    void next_epoch() {
        if (++epoch == 0) {
            std::fill(stamp.begin(), stamp.end(), 0U);
            epoch = 1;
        }
    }
};

class Builder {
public:
    Builder(const VectorView& view, std::size_t entry, const VamanaBuildParams& params, std::size_t threads)
        : view_(view), distance_(view), entry_(entry), params_(params), threads_(threads),
          graph_(view.rows, params.max_degree), scratch_(threads) {
        for (auto& scratch : scratch_) {
            scratch.stamp.assign(view.rows, 0U);
            scratch.pool.reserve(params.build_list + 1);
            scratch.expanded_flag.reserve(params.build_list + 1);
        }
    }

    FlatGraph take_graph() { return std::move(graph_); }
    [[nodiscard]] std::uint64_t distance_computations() const noexcept {
        std::uint64_t total = 0;
        for (const auto& scratch : scratch_) total += scratch.distance_computations;
        return total;
    }

    // Insert `order` in batches. Returns the number of batches processed.
    std::size_t run_pass(const std::vector<std::uint32_t>& order, float alpha,
                         bool prefix_doubling, std::size_t max_batch) {
        std::size_t batches = 0;
        std::size_t batch_size = prefix_doubling ? 1 : max_batch;
        std::vector<std::uint32_t> new_slots;
        std::vector<std::uint32_t> new_degrees;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> reverse; // (target, source)

        for (std::size_t begin = 0; begin < order.size();) {
            const std::size_t end = std::min(order.size(), begin + batch_size);
            const std::size_t count = end - begin;
            const std::size_t degree_limit = params_.max_degree;
            new_slots.assign(count * degree_limit, 0U);
            new_degrees.assign(count, 0U);

            // Phase 1: every point in the batch searches the frozen graph and
            // prunes its candidate set. Results go to per-point slots.
            detail::parallel_for(0, count, threads_, 1, [&](std::size_t i, std::size_t worker) {
                Scratch& scratch = scratch_[worker];
                const std::uint32_t point = order[begin + i];
                greedy_search(point, scratch);
                scratch.candidates.assign(scratch.expanded.begin(), scratch.expanded.end());
                for (const std::uint32_t existing : graph_.neighbors(point)) {
                    scratch.candidates.push_back(Neighbor{distance(point, existing, scratch), existing});
                }
                robust_prune(point, alpha, scratch);
                std::copy(scratch.selected.begin(), scratch.selected.end(),
                          new_slots.begin() + static_cast<std::ptrdiff_t>(i * degree_limit));
                new_degrees[i] = static_cast<std::uint32_t>(scratch.selected.size());
            });

            // Phase 2: publish out-edges (each point owns its own row).
            reverse.clear();
            for (std::size_t i = 0; i < count; ++i) {
                const std::uint32_t point = order[begin + i];
                const std::span<const std::uint32_t> list(
                    new_slots.data() + i * degree_limit, new_degrees[i]);
                graph_.set_neighbors(point, list);
                for (const std::uint32_t target : list) reverse.emplace_back(target, point);
            }

            // Phase 3: reverse edges, grouped by target in a deterministic order.
            std::sort(reverse.begin(), reverse.end());
            std::vector<std::size_t> group_starts;
            for (std::size_t r = 0; r < reverse.size(); ++r) {
                if (r == 0 || reverse[r].first != reverse[r - 1].first) group_starts.push_back(r);
            }
            group_starts.push_back(reverse.size());
            const std::size_t groups = group_starts.size() - 1;
            detail::parallel_for(0, groups, threads_, 16, [&](std::size_t g, std::size_t worker) {
                add_reverse_edges(reverse, group_starts[g], group_starts[g + 1], alpha, scratch_[worker]);
            });

            ++batches;
            begin = end;
            if (prefix_doubling && batch_size < max_batch) batch_size = std::min(max_batch, batch_size * 2);
        }
        return batches;
    }

    // Make every node reachable from the entry point. Returns nodes repaired.
    std::size_t repair_connectivity(std::size_t max_rounds) {
        std::size_t repaired = 0;
        Scratch& scratch = scratch_[0];
        for (std::size_t round = 0; round < max_rounds; ++round) {
            std::vector<std::uint8_t> reached = reachable_set();
            std::size_t unreachable = 0;
            for (const auto flag : reached) unreachable += flag == 0 ? 1 : 0;
            if (unreachable == 0) return repaired;

            // Repairs only ADD edges from reachable nodes with spare degree, so
            // the reachable set grows monotonically and one round normally
            // suffices. Edge replacement is a last resort (every reachable
            // node full), which is why multiple rounds are allowed.
            std::size_t spare_cursor = 0; // Global fallback scan position.
            for (std::size_t node = 0; node < view_.rows; ++node) {
                if (reached[node] != 0) continue;
                // Expanded nodes of a search from the entry point are reachable.
                greedy_search(static_cast<std::uint32_t>(node), scratch);
                std::sort(scratch.expanded.begin(), scratch.expanded.end(), closer);
                std::optional<std::uint32_t> anchor;
                for (const Neighbor& candidate : scratch.expanded) {
                    if (candidate.row == node || reached[candidate.row] == 0) continue;
                    if (graph_.degree(candidate.row) < params_.max_degree) {
                        anchor = candidate.row;
                        break;
                    }
                }
                while (!anchor && spare_cursor < view_.rows) {
                    if (spare_cursor != node && reached[spare_cursor] != 0 &&
                        graph_.degree(spare_cursor) < params_.max_degree) {
                        anchor = static_cast<std::uint32_t>(spare_cursor);
                    } else {
                        ++spare_cursor;
                    }
                }
                if (!anchor) {
                    for (const Neighbor& candidate : scratch.expanded) {
                        if (candidate.row != node && reached[candidate.row] != 0) {
                            anchor = candidate.row;
                            break;
                        }
                    }
                }
                attach(anchor.value_or(static_cast<std::uint32_t>(entry_)), static_cast<std::uint32_t>(node), scratch);
                ++repaired;
                mark_reachable_from(static_cast<std::uint32_t>(node), reached);
            }
        }
        return repaired;
    }

private:
    float distance(std::size_t a, std::size_t b, Scratch& scratch) const noexcept {
        ++scratch.distance_computations;
        return distance_.between(a, b);
    }

    void greedy_search(std::uint32_t target, Scratch& scratch) const {
        const std::size_t list_size = params_.build_list;
        scratch.next_epoch();
        scratch.pool.clear();
        scratch.expanded_flag.clear();
        scratch.expanded.clear();

        const auto entry = static_cast<std::uint32_t>(entry_);
        scratch.stamp[entry] = scratch.epoch;
        scratch.pool.push_back(Neighbor{distance(target, entry, scratch), entry});
        scratch.expanded_flag.push_back(0);

        std::size_t cursor = 0; // First possibly unexpanded position.
        while (cursor < scratch.pool.size()) {
            if (scratch.expanded_flag[cursor] != 0) { ++cursor; continue; }
            scratch.expanded_flag[cursor] = 1;
            const Neighbor current = scratch.pool[cursor];
            scratch.expanded.push_back(current);
            std::size_t next_cursor = cursor + 1;

            for (const std::uint32_t neighbor : graph_.neighbors(current.row)) {
                if (scratch.stamp[neighbor] == scratch.epoch) continue;
                scratch.stamp[neighbor] = scratch.epoch;
                const Neighbor candidate{distance(target, neighbor, scratch), neighbor};
                if (scratch.pool.size() >= list_size && !closer(candidate, scratch.pool.back())) continue;
                const auto position = static_cast<std::size_t>(
                    std::upper_bound(scratch.pool.begin(), scratch.pool.end(), candidate, closer) -
                    scratch.pool.begin());
                scratch.pool.insert(scratch.pool.begin() + static_cast<std::ptrdiff_t>(position), candidate);
                scratch.expanded_flag.insert(
                    scratch.expanded_flag.begin() + static_cast<std::ptrdiff_t>(position), 0);
                if (scratch.pool.size() > list_size) {
                    scratch.pool.pop_back();
                    scratch.expanded_flag.pop_back();
                }
                if (position < next_cursor) next_cursor = position;
            }
            cursor = next_cursor;
        }
    }

    // DiskANN RobustPrune with progressively relaxed alpha. Input:
    // scratch.candidates (distances to `point`). Output: scratch.selected.
    void robust_prune(std::uint32_t point, float alpha, Scratch& scratch) const {
        auto& candidates = scratch.candidates;
        std::sort(candidates.begin(), candidates.end(), closer);
        // Remove the point itself and duplicate rows (keep the first copy).
        std::size_t write = 0;
        for (std::size_t read = 0; read < candidates.size(); ++read) {
            if (candidates[read].row == point) continue;
            if (write > 0 && candidates[write - 1].row == candidates[read].row) continue;
            bool duplicate = false;
            for (std::size_t k = write; k-- > 0;) {
                if (candidates[k].distance != candidates[read].distance) break;
                if (candidates[k].row == candidates[read].row) { duplicate = true; break; }
            }
            if (!duplicate) candidates[write++] = candidates[read];
        }
        candidates.resize(write);

        auto& selected = scratch.selected;
        selected.clear();
        const std::size_t degree_limit = params_.max_degree;
        if (candidates.size() <= 1) {
            for (const auto& candidate : candidates) selected.push_back(candidate.row);
            return;
        }

        auto& occlusion = scratch.occlusion;
        occlusion.assign(candidates.size(), 0.0F);
        constexpr float kSelected = std::numeric_limits<float>::max();
        float current_alpha = 1.0F;
        while (current_alpha <= alpha && selected.size() < degree_limit) {
            for (std::size_t i = 0; i < candidates.size() && selected.size() < degree_limit; ++i) {
                if (occlusion[i] > current_alpha) continue;
                occlusion[i] = kSelected;
                selected.push_back(candidates[i].row);
                for (std::size_t j = i + 1; j < candidates.size(); ++j) {
                    if (occlusion[j] > alpha) continue;
                    const float between = distance(candidates[i].row, candidates[j].row, scratch);
                    occlusion[j] = between == 0.0F
                        ? kSelected
                        : std::max(occlusion[j], candidates[j].distance / between);
                }
            }
            if (current_alpha == alpha) break;
            current_alpha = std::min(alpha, current_alpha * 1.2F);
        }
    }

    void add_reverse_edges(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& reverse,
                           std::size_t begin, std::size_t end, float alpha, Scratch& scratch) {
        const std::uint32_t target = reverse[begin].first;
        const auto existing = graph_.neighbors(target);
        scratch.selected.assign(existing.begin(), existing.end());
        bool overflow = false;
        for (std::size_t r = begin; r < end; ++r) {
            const std::uint32_t source = reverse[r].second;
            if (source == target) continue;
            if (std::find(scratch.selected.begin(), scratch.selected.end(), source) != scratch.selected.end()) continue;
            scratch.selected.push_back(source);
            if (scratch.selected.size() > params_.max_degree) overflow = true;
        }
        if (!overflow) {
            graph_.set_neighbors(target, scratch.selected);
            return;
        }
        scratch.candidates.clear();
        for (const std::uint32_t neighbor : scratch.selected) {
            scratch.candidates.push_back(Neighbor{distance(target, neighbor, scratch), neighbor});
        }
        robust_prune(target, alpha, scratch);
        graph_.set_neighbors(target, scratch.selected);
    }

    // Add edge anchor -> node, replacing anchor's farthest neighbor if full.
    void attach(std::uint32_t anchor, std::uint32_t node, Scratch& scratch) {
        const auto existing = graph_.neighbors(anchor);
        std::vector<std::uint32_t> list(existing.begin(), existing.end());
        if (std::find(list.begin(), list.end(), node) != list.end()) return;
        if (list.size() < params_.max_degree) {
            list.push_back(node);
        } else {
            std::size_t farthest = 0;
            float farthest_distance = -1.0F;
            for (std::size_t i = 0; i < list.size(); ++i) {
                const float d = distance(anchor, list[i], scratch);
                if (d > farthest_distance) { farthest_distance = d; farthest = i; }
            }
            list[farthest] = node;
        }
        graph_.set_neighbors(anchor, list);
    }

    [[nodiscard]] std::vector<std::uint8_t> reachable_set() const {
        std::vector<std::uint8_t> reached(view_.rows, 0);
        mark_reachable_from(static_cast<std::uint32_t>(entry_), reached);
        return reached;
    }

    void mark_reachable_from(std::uint32_t start, std::vector<std::uint8_t>& reached) const {
        std::vector<std::uint32_t> stack;
        if (reached[start] == 0) {
            reached[start] = 1;
            stack.push_back(start);
        }
        while (!stack.empty()) {
            const std::uint32_t node = stack.back();
            stack.pop_back();
            for (const std::uint32_t neighbor : graph_.neighbors(node)) {
                if (reached[neighbor] != 0) continue;
                reached[neighbor] = 1;
                stack.push_back(neighbor);
            }
        }
    }

    VectorView view_;
    Distances distance_;
    std::size_t entry_;
    VamanaBuildParams params_;
    std::size_t threads_;
    FlatGraph graph_;
    std::vector<Scratch> scratch_;
};

// Deterministic, platform-independent Fisher-Yates shuffle (SplitMix64).
void deterministic_shuffle(std::vector<std::uint32_t>& values, std::uint64_t seed) {
    std::uint64_t state = seed + 0x9e3779b97f4a7c15ULL;
    const auto next = [&state]() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    };
    for (std::size_t i = values.size(); i > 1; --i) {
        // Modulo bias is below 2^-32 for i < 2^32 rows and irrelevant here.
        const auto j = static_cast<std::size_t>(next() % static_cast<std::uint64_t>(i));
        std::swap(values[i - 1], values[j]);
    }
}

void validate_params(const VectorView& view, std::size_t entry, const VamanaBuildParams& params) {
    if (view.data == nullptr || view.rows == 0 || view.dimension == 0) {
        throw std::invalid_argument("Vamana build requires a non-empty vector view");
    }
    if (view.rows >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("Vamana graph rows must be below UINT32_MAX");
    }
    if (view.metric != Metric::l2 && view.metric != Metric::cosine) {
        throw std::invalid_argument("unsupported distance metric");
    }
    if (!view.zero_vector.empty() && view.zero_vector.size() != view.rows) {
        throw std::invalid_argument("zero_vector flags must be empty or have one entry per row");
    }
    if (entry >= view.rows) throw std::invalid_argument("entry point is out of range");
    if (params.max_degree < 2 || params.max_degree > 4096) {
        throw std::invalid_argument("max_degree must be between 2 and 4096 (set it explicitly for build_vamana_graph)");
    }
    if (params.build_list < params.max_degree) {
        throw std::invalid_argument("build_list must be greater than or equal to max_degree");
    }
    if (!std::isfinite(params.alpha) || params.alpha < 1.0F) {
        throw std::invalid_argument("alpha must be finite and at least 1.0");
    }
    if (params.passes == 0 || params.passes > 10) throw std::invalid_argument("passes must be between 1 and 10");
    if (!(params.max_batch_fraction > 0.0) || params.max_batch_fraction > 1.0) {
        throw std::invalid_argument("max_batch_fraction must be in (0, 1]");
    }
}

std::size_t max_batch_for(std::size_t rows, double fraction) {
    const double scaled = static_cast<double>(rows) * fraction;
    return std::max<std::size_t>(1, static_cast<std::size_t>(scaled));
}

} // namespace

std::size_t approximate_medoid(const VectorView& vectors, std::size_t threads) {
    if (vectors.data == nullptr || vectors.rows == 0 || vectors.dimension == 0) {
        throw std::invalid_argument("medoid requires a non-empty vector view");
    }
    const std::size_t dim = vectors.dimension;
    const std::size_t workers = detail::resolve_thread_count(threads);
    constexpr std::size_t kBlock = 4096;
    const std::size_t blocks = (vectors.rows + kBlock - 1) / kBlock;

    // Per-block partial sums combined in block order keep the result
    // independent of the thread count.
    std::vector<double> partial(blocks * dim, 0.0);
    detail::parallel_for(0, blocks, workers, 1, [&](std::size_t block, std::size_t) {
        double* sum = partial.data() + block * dim;
        const std::size_t end = std::min(vectors.rows, (block + 1) * kBlock);
        for (std::size_t row = block * kBlock; row < end; ++row) {
            const float* v = vectors.data + row * dim;
            for (std::size_t d = 0; d < dim; ++d) sum[d] += static_cast<double>(v[d]);
        }
    });
    std::vector<float> mean(dim, 0.0F);
    for (std::size_t d = 0; d < dim; ++d) {
        double total = 0.0;
        for (std::size_t block = 0; block < blocks; ++block) total += partial[block * dim + d];
        mean[d] = static_cast<float>(total / static_cast<double>(vectors.rows));
    }

    std::vector<Neighbor> best(blocks, Neighbor{std::numeric_limits<float>::infinity(), 0});
    detail::parallel_for(0, blocks, workers, 1, [&](std::size_t block, std::size_t) {
        const std::size_t end = std::min(vectors.rows, (block + 1) * kBlock);
        for (std::size_t row = block * kBlock; row < end; ++row) {
            const Neighbor candidate{kernels::l2_squared(vectors.data + row * dim, mean.data(), dim),
                                     static_cast<std::uint32_t>(row)};
            if (closer(candidate, best[block])) best[block] = candidate;
        }
    });
    return std::min_element(best.begin(), best.end(), closer)->row;
}

std::uint64_t estimate_vamana_build_bytes(std::size_t rows, std::size_t dimension,
                                          const VamanaBuildParams& params) {
    (void)dimension; // Vectors are caller-owned and not counted.
    const std::uint64_t n = rows;
    const std::uint64_t degree = params.max_degree;
    const std::uint64_t list = params.build_list;
    const std::uint64_t threads = detail::resolve_thread_count(params.threads);
    const std::uint64_t batch = max_batch_for(rows, params.max_batch_fraction);

    const std::uint64_t graph = n * (degree + 1) * sizeof(std::uint32_t);
    const std::uint64_t per_thread =
        n * sizeof(std::uint32_t) +                    // visited stamps
        (list + 1) * (sizeof(Neighbor) + 1) +          // search pool
        (4 * list + 2 * degree) * (sizeof(Neighbor) + sizeof(float) + sizeof(std::uint32_t));
    const std::uint64_t batch_buffers =
        batch * (degree + 1) * sizeof(std::uint32_t) +            // new out-lists
        batch * degree * (2 * sizeof(std::uint32_t) + sizeof(std::size_t)); // reverse pairs + groups
    const std::uint64_t order = n * sizeof(std::uint32_t);
    const std::uint64_t repair = n * sizeof(std::uint8_t) + n * sizeof(std::uint32_t);
    return graph + threads * per_thread + batch_buffers + order + repair;
}

FlatGraph build_vamana_graph(const VectorView& vectors, std::size_t entrypoint,
                             const VamanaBuildParams& params, VamanaBuildReport* report) {
    validate_params(vectors, entrypoint, params);
    const std::uint64_t estimate = estimate_vamana_build_bytes(vectors.rows, vectors.dimension, params);
    if (params.memory_budget_bytes != 0 && estimate > params.memory_budget_bytes) {
        throw std::length_error("Vamana build estimate (" + std::to_string(estimate) +
                                " bytes) exceeds memory budget (" +
                                std::to_string(params.memory_budget_bytes) + " bytes)");
    }

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const std::size_t threads = detail::resolve_thread_count(params.threads);
    const std::size_t max_batch = max_batch_for(vectors.rows, params.max_batch_fraction);

    VamanaBuildReport local;
    local.threads = threads;
    local.max_batch = max_batch;
    local.estimated_peak_bytes = estimate;

    Builder builder(vectors, entrypoint, params, threads);

    std::vector<std::uint32_t> order;
    order.reserve(vectors.rows);
    for (std::size_t row = 0; row < vectors.rows; ++row) {
        if (row != entrypoint) order.push_back(static_cast<std::uint32_t>(row));
    }
    deterministic_shuffle(order, params.seed);

    for (std::size_t pass = 0; pass < params.passes; ++pass) {
        const auto pass_start = Clock::now();
        const float alpha = (params.passes > 1 && pass == 0) ? 1.0F : params.alpha;
        std::vector<std::uint32_t> pass_order = order;
        if (pass > 0) {
            // Later passes also refine the entry point's own neighborhood.
            pass_order.insert(pass_order.begin(), static_cast<std::uint32_t>(entrypoint));
        }
        local.batches += builder.run_pass(pass_order, alpha, pass == 0, max_batch);
        local.pass_seconds.push_back(std::chrono::duration<double>(Clock::now() - pass_start).count());
    }

    if (params.repair_connectivity) {
        const auto repair_start = Clock::now();
        local.repaired_nodes = builder.repair_connectivity(4);
        local.repair_seconds = std::chrono::duration<double>(Clock::now() - repair_start).count();
    }
    local.distance_computations = builder.distance_computations();

    FlatGraph graph = builder.take_graph();
    local.connectivity = analyze_graph(graph, entrypoint);
    local.total_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (report != nullptr) *report = std::move(local);
    return graph;
}

} // namespace vectorforge
