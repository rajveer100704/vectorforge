#include "vectorforge/out_of_core_builder.hpp"

#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/distance_kernels.hpp"
#include "vectorforge/io/crc32c.hpp"
#include "vectorforge/io/file.hpp"
#include "vectorforge/memory_budget.hpp"
#include "vectorforge/segment.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include <sys/resource.h>

namespace vectorforge {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr const char* kStateMagic = "VFOOCB 1";
constexpr std::size_t kKmeansBlocks = 16;     // Fixed => thread-count independent sums.
constexpr std::size_t kRankExtra = 6;         // Extra ranked partitions for capacity spill.
constexpr std::uint64_t kFixedReserve = 2ULL << 20U; // Small buffers, state, bookkeeping.
// Partition planning assumes this many build threads (each needs O(rows)
// visited state) and builds never use more, so the plan -- and therefore the
// output -- does not depend on the machine's thread count.
constexpr std::size_t kPlanningThreads = 16;

// ---------------------------------------------------------------------------
// Input segments as one logical row space.
// ---------------------------------------------------------------------------
class SegmentSet {
public:
    explicit SegmentSet(const std::vector<fs::path>& paths) {
        if (paths.empty()) throw std::invalid_argument("out-of-core build requires at least one segment");
        std::size_t total = 0;
        for (const auto& path : paths) {
            auto segment = VectorSegment::open(path);
            if (segments_.empty()) {
                dimension_ = segment.dimension();
                metric_ = segment.metric();
            } else if (segment.dimension() != dimension_ || segment.metric() != metric_) {
                throw std::invalid_argument("all segments must share dimension and metric: " + path.string());
            }
            starts_.push_back(total);
            total += segment.size();
            stride_ = segment.record_stride();
            segments_.push_back(std::move(segment));
        }
        starts_.push_back(total);
        rows_ = total;
        if (rows_ >= std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("out-of-core build supports fewer than UINT32_MAX rows");
        }
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] Metric metric() const noexcept { return metric_; }
    [[nodiscard]] std::size_t record_stride() const noexcept { return stride_; }
    [[nodiscard]] const std::vector<VectorSegment>& segments() const noexcept { return segments_; }

    // Read rows [begin, begin+count) across segment boundaries.
    void read(std::size_t begin, std::size_t count, std::span<std::uint64_t> ids, std::span<float> vectors) const {
        std::size_t done = 0;
        while (done < count) {
            const std::size_t row = begin + done;
            const auto it = std::upper_bound(starts_.begin(), starts_.end(), row);
            const auto index = static_cast<std::size_t>(it - starts_.begin()) - 1;
            const std::size_t local = row - starts_[index];
            const std::size_t take = std::min(count - done, segments_[index].size() - local);
            segments_[index].read_records(
                local, take,
                ids.empty() ? std::span<std::uint64_t>{} : ids.subspan(done, take),
                vectors.empty() ? std::span<float>{} : vectors.subspan(done * dimension_, take * dimension_));
            done += take;
        }
    }

private:
    std::vector<VectorSegment> segments_;
    std::vector<std::size_t> starts_;
    std::size_t rows_ = 0;
    std::size_t dimension_ = 0;
    std::size_t stride_ = 0;
    Metric metric_ = Metric::l2;
};

// Stored form, identical to VamanaIndex::prepare_rows: cosine rows are
// normalized in double precision; rows with norm^2 <= 1e-30 stay unchanged
// and are flagged as zero vectors.
void to_stored_form(Metric metric, float* vector, std::size_t dimension, std::uint8_t& zero_flag) {
    for (std::size_t d = 0; d < dimension; ++d) {
        if (!std::isfinite(vector[d])) throw std::invalid_argument("segment contains a non-finite vector value");
    }
    zero_flag = 0;
    if (metric != Metric::cosine) return;
    double norm_squared = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
        const double value = static_cast<double>(vector[d]);
        norm_squared += value * value;
    }
    if (norm_squared <= 1e-30) {
        zero_flag = 1;
        return;
    }
    const double inverse_norm = 1.0 / std::sqrt(norm_squared);
    for (std::size_t d = 0; d < dimension; ++d) {
        vector[d] = static_cast<float>(static_cast<double>(vector[d]) * inverse_norm);
    }
}

// ---------------------------------------------------------------------------
// Durable build state (text, CRC-protected, published atomically).
// ---------------------------------------------------------------------------
struct Artifact {
    std::uint64_t size = 0;
    std::uint32_t crc = 0;
};

struct BuildState {
    std::string configuration;          // Exact description of inputs + output-affecting params.
    std::set<std::string> done;          // Completed checkpoints.
    std::map<std::string, Artifact> artifacts;
    std::map<std::string, std::string> values; // Plan and statistics.

    [[nodiscard]] std::uint64_t get(const std::string& key) const {
        const auto it = values.find(key);
        if (it == values.end()) throw std::runtime_error("build state is missing value: " + key);
        return std::stoull(it->second);
    }
    void set(const std::string& key, std::uint64_t value) { values[key] = std::to_string(value); }
};

std::string serialize(const BuildState& state) {
    std::ostringstream out;
    out << kStateMagic << '\n';
    out << "configuration " << state.configuration << '\n';
    for (const auto& [key, value] : state.values) out << "value " << key << ' ' << value << '\n';
    for (const auto& name : state.done) out << "done " << name << '\n';
    for (const auto& [name, artifact] : state.artifacts) {
        out << "artifact " << name << ' ' << artifact.size << ' ' << artifact.crc << '\n';
    }
    std::string body = out.str();
    const std::uint32_t crc = io::crc32c(0, body.data(), body.size());
    body += "crc " + std::to_string(crc) + "\n";
    return body;
}

std::optional<BuildState> parse_state(const std::string& text) {
    const auto crc_position = text.rfind("crc ");
    if (crc_position == std::string::npos) return std::nullopt;
    const std::string body = text.substr(0, crc_position);
    std::uint32_t stored = 0;
    try {
        stored = static_cast<std::uint32_t>(std::stoul(text.substr(crc_position + 4)));
    } catch (...) {
        return std::nullopt;
    }
    if (io::crc32c(0, body.data(), body.size()) != stored) return std::nullopt;
    std::istringstream in(body);
    std::string line;
    if (!std::getline(in, line) || line != kStateMagic) return std::nullopt;
    BuildState state;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string kind;
        fields >> kind;
        if (kind == "configuration") {
            state.configuration = line.substr(std::string("configuration ").size());
        } else if (kind == "value") {
            std::string key, value;
            fields >> key >> value;
            state.values[key] = value;
        } else if (kind == "done") {
            std::string name;
            fields >> name;
            state.done.insert(name);
        } else if (kind == "artifact") {
            std::string name;
            Artifact artifact;
            fields >> name >> artifact.size >> artifact.crc;
            state.artifacts[name] = artifact;
        }
    }
    return state;
}

// ---------------------------------------------------------------------------
// The builder.
// ---------------------------------------------------------------------------
class OutOfCoreBuilder {
public:
    OutOfCoreBuilder(const std::vector<fs::path>& segments, fs::path output, fs::path work,
                     const OutOfCoreBuildParams& params, const BuildCheckpointHook& hook)
        : input_(segments), output_(std::move(output)), work_(std::move(work)), params_(params), hook_(hook),
          budget_(params.memory_budget_bytes),
          threads_(std::min(detail::resolve_thread_count(params.graph.threads), kPlanningThreads)) {
        validate_params();
        dimension_ = input_.dimension();
        rows_ = input_.rows();
        metric_ = input_.metric();
        degree_ = params_.graph.max_degree;
        adjacency_record_ = (degree_ + 1) * sizeof(std::uint32_t);
    }

    OutOfCoreBuildReport run() {
        const auto start = Clock::now();
        base_reservation_ = budget_.reserve(kFixedReserve, "fixed bookkeeping");
        fs::create_directories(work_);
        load_or_initialize_state();

        step("plan", [&] { plan(); });
        restore_plan();
        step("centroids", [&] { compute_centroids(); });
        restore_plan();
        step("assign", [&] { assign(); });
        step("entry", [&] { compute_entry(); });
        for (std::size_t p = 0; p < partitions_; ++p) {
            step("shard:" + std::to_string(p), [&] { build_shard(p); });
        }
        step("merge", [&] { merge(); });
        step("connectivity", [&] { connectivity(); });
        step("output", [&] { write_output(); });
        step("complete", [&] { publish_output(); });

        fill_report();
        report_.peak_reserved_bytes = budget_.peak();
        report_.total_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (!params_.keep_work_files) remove_work_files();
        return report_;
    }

private:
    // ---- framework --------------------------------------------------------
    void validate_params() const {
        if (params_.memory_budget_bytes == 0) throw std::invalid_argument("out-of-core build requires a memory budget");
        if (params_.graph.max_degree < 4) throw std::invalid_argument("graph.max_degree must be at least 4");
        if (params_.graph.build_list < params_.graph.max_degree) {
            throw std::invalid_argument("graph.build_list must be >= graph.max_degree");
        }
        if (params_.overlap == 0 || params_.overlap > 8) throw std::invalid_argument("overlap must be between 1 and 8");
        if (!(params_.partition_fill > 0.0) || params_.partition_fill > 1.0) {
            throw std::invalid_argument("partition_fill must be in (0, 1]");
        }
        if (params_.kmeans_iterations == 0 || params_.sample_rows == 0 || params_.read_chunk_rows == 0 ||
            params_.max_partitions == 0) {
            throw std::invalid_argument("sample_rows, kmeans_iterations, read_chunk_rows and max_partitions must be positive");
        }
        if (output_.empty() || work_.empty()) throw std::invalid_argument("output and work paths are required");
    }

    [[nodiscard]] fs::path path(const std::string& name) const { return work_ / name; }

    std::string configuration() const {
        std::ostringstream out;
        out << std::setprecision(17) << "v2 kernel=" << kernels::active_kernel() << " metric=" << static_cast<int>(metric_)
            << " dim=" << dimension_ << " rows=" << rows_ << " R=" << params_.graph.max_degree
            << " L=" << params_.graph.build_list << " alpha=" << params_.graph.alpha
            << " passes=" << params_.graph.passes << " seed=" << params_.graph.seed
            << " batch=" << params_.graph.max_batch_fraction << " repair=" << params_.graph.repair_connectivity
            << " budget=" << params_.memory_budget_bytes << " overlap=" << params_.overlap
            << " sample=" << params_.sample_rows << " kmeans=" << params_.kmeans_iterations
            << " fill=" << params_.partition_fill << " maxp=" << params_.max_partitions
            << " merge=" << static_cast<int>(params_.merge_strategy)
            << " output=" << fs::absolute(output_).lexically_normal().string() << " segments=";
        for (const auto& segment : input_.segments()) {
            out << '[' << segment.size() << ':' << segment.payload_checksum() << ']';
        }
        return out.str();
    }

    void load_or_initialize_state() {
        const fs::path state_path = path("BUILD_STATE");
        const std::string expected = configuration();
        if (fs::exists(state_path)) {
            const auto bytes = io::read_file(state_path);
            const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            auto parsed = parse_state(text);
            if (!parsed) throw std::runtime_error("BUILD_STATE is corrupt; remove the work directory to restart: " + work_.string());
            if (parsed->configuration != expected) {
                throw std::runtime_error("work directory belongs to a build with a different configuration or input: " +
                                         work_.string());
            }
            state_ = std::move(*parsed);
            report_.resumed = !state_.done.empty();
            if (state_.done.count("complete") != 0) {
                // Finished earlier: the output must still be the one we produced.
                const auto expected_output = state_.artifacts.at("output.vfidx");
                if (!fs::exists(output_)) {
                    throw std::runtime_error("build already completed but the output is missing; remove the work directory to rebuild: " +
                                             output_.string());
                }
                const auto digest = io::digest_file(output_, params_.io_buffer_bytes);
                if (digest.size != expected_output.size || digest.crc != expected_output.crc) {
                    throw std::runtime_error("output index no longer matches the completed build: " + output_.string());
                }
                return;
            }
            if (params_.verify_artifacts_on_resume) verify_artifacts();
        } else {
            if (fs::exists(output_)) {
                throw std::runtime_error("output index already exists (refusing to replace): " + output_.string());
            }
            state_.configuration = expected;
            save_state();
        }
        remove_temporaries();
    }

    // Any recorded artifact whose size/CRC no longer matches invalidates the
    // step that produced it and every later step.
    void verify_artifacts() {
        const std::vector<std::string> order = checkpoint_order();
        std::optional<std::size_t> first_bad;
        for (const auto& [name, artifact] : state_.artifacts) {
            fs::path file = path(name);
            if (name == "output.vfidx" && !fs::exists(file) && fs::exists(output_)) file = output_; // Already published.
            bool ok = fs::exists(file);
            if (ok) {
                const auto digest = io::digest_file(file, params_.io_buffer_bytes);
                ok = digest.size == artifact.size && digest.crc == artifact.crc;
            }
            if (!ok) {
                const std::string owner = owner_of(name);
                const auto it = std::find(order.begin(), order.end(), owner);
                const auto index = static_cast<std::size_t>(it - order.begin());
                first_bad = first_bad ? std::min(*first_bad, index) : index;
            }
        }
        if (!first_bad) return;
        for (std::size_t i = *first_bad; i < order.size(); ++i) state_.done.erase(order[i]);
        save_state();
    }

    [[nodiscard]] std::vector<std::string> checkpoint_order() const {
        std::vector<std::string> order{"plan", "centroids", "assign", "entry"};
        const std::size_t partitions = state_.values.count("partitions") ? state_.get("partitions") : 0;
        for (std::size_t p = 0; p < partitions; ++p) order.push_back("shard:" + std::to_string(p));
        order.insert(order.end(), {"merge", "connectivity", "output", "complete"});
        return order;
    }

    static std::string owner_of(const std::string& artifact) {
        if (artifact == "centroids.bin") return "centroids";
        if (artifact == "vectors.bin" || artifact == "zero.bin" || artifact == "ids.bin" || artifact.rfind("shard-", 0) == 0) {
            if (artifact.find(".adj") != std::string::npos) {
                const auto begin = std::string("shard-").size();
                return "shard:" + std::to_string(std::stoull(artifact.substr(begin)));
            }
            return "assign";
        }
        if (artifact == "graph.adj" || artifact == "degrees.bin") return "merge";
        if (artifact == "repairs.bin") return "connectivity";
        if (artifact == "output.vfidx") return "output";
        return "plan";
    }

    void save_state() {
        const std::string text = serialize(state_);
        io::write_file_atomic(path("BUILD_STATE"), std::as_bytes(std::span<const char>(text.data(), text.size())));
    }

    void remove_temporaries() {
        for (const auto& entry : fs::directory_iterator(work_)) {
            const std::string name = entry.path().filename().string();
            const bool temporary = (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) ||
                                   name.find(".tmp-") != std::string::npos;
            if (temporary) fs::remove(entry.path());
        }
    }

    // Publish a finished temporary artifact and record its digest.
    void record_artifact(const std::string& name, const Artifact& artifact) {
        io::publish_file(path(name + ".tmp"), path(name), true);
        state_.artifacts[name] = artifact;
        report_.work_bytes_written += artifact.size;
    }

    io::BufferedWriter writer(const std::string& name, std::size_t buffer) {
        return io::BufferedWriter(io::File::create_truncate(path(name + ".tmp")), buffer);
    }

    Artifact finish(io::BufferedWriter& out) {
        Artifact artifact;
        artifact.size = out.bytes_written();
        artifact.crc = out.finish(true);
        return artifact;
    }

    static double cpu_seconds() {
        rusage usage{};
        (void)::getrusage(RUSAGE_SELF, &usage);
        return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
               static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
    }
    static double sys_seconds() {
        rusage usage{};
        (void)::getrusage(RUSAGE_SELF, &usage);
        return static_cast<double>(usage.ru_stime.tv_sec) + static_cast<double>(usage.ru_stime.tv_usec) / 1e6;
    }

    template <typename Body>
    void step(const std::string& name, Body&& body) {
        if (state_.done.count(name) != 0) {
            report_.skipped_checkpoints.push_back(name);
            return;
        }
        const auto start = Clock::now();
        const double cpu_start = cpu_seconds();
        const double sys_start = sys_seconds();
        body();
        state_.done.insert(name);
        save_state();
        report_.step_seconds.emplace_back(name, std::chrono::duration<double>(Clock::now() - start).count());
        report_.step_cpu_seconds.emplace_back(name, cpu_seconds() - cpu_start);
        report_.step_sys_seconds.emplace_back(name, sys_seconds() - sys_start);
        if (hook_) hook_(name);
    }

    // ---- plan ---------------------------------------------------------------
    [[nodiscard]] std::uint64_t shard_bytes(std::size_t rows) const {
        VamanaBuildParams graph = params_.graph;
        graph.threads = kPlanningThreads;
        return static_cast<std::uint64_t>(rows) * (dimension_ * sizeof(float) + sizeof(std::uint32_t) + 1) +
               estimate_vamana_build_bytes(rows, dimension_, graph) +
               static_cast<std::uint64_t>(rows) * adjacency_record_ +  // adjacency write staging
               2 * params_.io_buffer_bytes;
    }

    // Per-step reservation sizes. The same functions size the reservations
    // and are checked together at plan time, so an infeasible budget fails
    // before any work is done.
    [[nodiscard]] std::size_t chunk_rows() const { return std::min(params_.read_chunk_rows, rows_); }
    [[nodiscard]] std::size_t ranked_partitions(std::size_t partitions, std::size_t overlap) const {
        return std::min(partitions, overlap + kRankExtra);
    }
    [[nodiscard]] std::size_t sample_size(std::size_t partitions) const {
        std::size_t sample = std::min(params_.sample_rows, rows_);
        const std::uint64_t quarter = params_.memory_budget_bytes / 4;
        sample = std::min<std::size_t>(sample, static_cast<std::size_t>(quarter / (dimension_ * sizeof(float) + 8)));
        return std::min(rows_, std::max(sample, std::min(partitions, std::size_t{1024})));
    }
    [[nodiscard]] std::uint64_t kmeans_bytes(std::size_t partitions) const {
        if (partitions == 1) return 0;
        const std::uint64_t sample = sample_size(params_.max_partitions);
        return sample * (dimension_ * sizeof(float) + sizeof(std::uint32_t)) + partitions * dimension_ * sizeof(float) +
               kKmeansBlocks * partitions * (dimension_ * sizeof(double) + sizeof(std::size_t)) + input_.record_stride();
    }
    [[nodiscard]] std::size_t shard_vector_buffer() const { return std::max<std::size_t>(4096, params_.io_buffer_bytes / 4); }
    [[nodiscard]] std::size_t small_buffer() const {
        return std::clamp<std::size_t>(params_.io_buffer_bytes / 16, 4096, 64U << 10U);
    }
    [[nodiscard]] std::uint64_t assign_bytes(std::size_t partitions, std::size_t overlap) const {
        const std::uint64_t chunk = chunk_rows();
        return chunk * (dimension_ * sizeof(float) + input_.record_stride() + 1 + sizeof(std::uint64_t) +
                        ranked_partitions(partitions, overlap) * sizeof(std::uint32_t)) +
               partitions * dimension_ * sizeof(float) + partitions * (shard_vector_buffer() + 2 * small_buffer() + 512) +
               2 * static_cast<std::uint64_t>(params_.io_buffer_bytes) + (1U << 16U) + dimension_ * sizeof(double) +
               threads_ * partitions * 8ULL;
    }
    [[nodiscard]] std::uint64_t entry_bytes() const {
        return static_cast<std::uint64_t>(chunk_rows()) * dimension_ * sizeof(float) + params_.io_buffer_bytes;
    }
    [[nodiscard]] std::size_t merge_buffer() const {
        return std::max<std::size_t>(4096, std::min<std::size_t>(params_.io_buffer_bytes, 256U << 10U));
    }
    [[nodiscard]] std::uint64_t merge_bytes(std::size_t partitions, std::size_t overlap) const {
        const std::uint64_t exact = params_.merge_strategy == MergeStrategy::exact_prune
            ? static_cast<std::uint64_t>(rows_) * (dimension_ * sizeof(float) + 1) +
                  (overlap * degree_) * (overlap * degree_ + 16) * sizeof(float)
            : 0;
        return exact + partitions * (2 * merge_buffer() + 256) + params_.io_buffer_bytes + 4096 +
               (overlap * degree_ + degree_ + 1) * (sizeof(std::uint32_t) + sizeof(float)) * 2 +
               (rows_ + 63) / 64 * sizeof(std::uint64_t);
    }
    [[nodiscard]] std::uint64_t connectivity_bytes() const {
        return (rows_ + 63) / 64 * sizeof(std::uint64_t) + static_cast<std::uint64_t>(rows_) * sizeof(std::uint32_t) +
               (params_.graph.build_list * 4 + degree_) * 64 + 4 * static_cast<std::uint64_t>(params_.io_buffer_bytes);
    }
    [[nodiscard]] std::uint64_t output_bytes(std::uint64_t repaired) const {
        const DiskIndexLayout layout{rows_, dimension_, degree_, 0, metric_};
        return DiskVamanaIndex::save_streaming_memory_bytes(layout, chunk_rows(), params_.io_buffer_bytes) +
               params_.io_buffer_bytes + static_cast<std::uint64_t>(chunk_rows()) * (input_.record_stride() + 1) +
               repaired * (degree_ * 4 + 64);
    }

    void plan() {
        const std::uint64_t budget = params_.memory_budget_bytes;
        if (budget <= kFixedReserve + 4 * params_.io_buffer_bytes) {
            throw MemoryBudgetExceeded("memory budget is too small for I/O buffers and bookkeeping");
        }
        const std::uint64_t available = budget - kFixedReserve - 2 * params_.io_buffer_bytes;
        // Largest shard (binary search over the monotone estimate).
        std::size_t low = 0;
        std::size_t high = rows_;
        while (low < high) {
            const std::size_t mid = low + (high - low + 1) / 2;
            if (shard_bytes(mid) <= available) low = mid; else high = mid - 1;
        }
        const std::size_t max_shard = low;
        const std::size_t minimum = std::min<std::size_t>(rows_, std::max<std::size_t>(params_.graph.build_list * 4, 1024));
        if (max_shard < minimum) {
            throw MemoryBudgetExceeded("memory budget cannot hold a minimal partition of " + std::to_string(minimum) +
                                       " rows (largest feasible: " + std::to_string(max_shard) + ")");
        }
        std::size_t partitions = 1;
        std::size_t overlap = 1;
        if (max_shard < rows_) {
            overlap = params_.overlap;
            const double target = static_cast<double>(max_shard) * params_.partition_fill;
            partitions = static_cast<std::size_t>(std::ceil(static_cast<double>(rows_) * static_cast<double>(overlap) / target));
            partitions = std::max<std::size_t>(partitions, overlap + 1);
            if (partitions > params_.max_partitions) {
                throw MemoryBudgetExceeded("memory budget requires " + std::to_string(partitions) +
                                           " partitions, above max_partitions");
            }
        }
        const std::uint64_t usable = budget - kFixedReserve;
        const std::pair<const char*, std::uint64_t> steps[] = {
            {"k-means", kmeans_bytes(partitions)},
            {"assignment", assign_bytes(partitions, overlap)},
            {"entry point", entry_bytes()},
            {"merge", merge_bytes(partitions, overlap)},
            {"connectivity", connectivity_bytes()},
            {"output", output_bytes(0)},
        };
        for (const auto& [name, bytes] : steps) {
            if (bytes > usable) {
                throw MemoryBudgetExceeded(std::string("memory budget cannot hold the ") + name + " step (" +
                                           std::to_string(bytes) + " bytes needed, " + std::to_string(usable) +
                                           " available)");
            }
        }
        state_.set("partitions", partitions);
        state_.set("overlap", overlap);
        state_.set("max_shard_rows", max_shard);
    }

    void restore_plan() {
        partitions_ = static_cast<std::size_t>(state_.get("partitions"));
        overlap_ = static_cast<std::size_t>(state_.get("overlap"));
        max_shard_rows_ = static_cast<std::size_t>(state_.get("max_shard_rows"));
    }

    // ---- k-means partition centroids ----------------------------------------
    void compute_centroids() {
        if (partitions_ == 1) {
            auto out = writer("centroids.bin", 4096);
            record_artifact("centroids.bin", finish(out));
            return;
        }
        const std::size_t dim = dimension_;
        const std::size_t sample = sample_size(params_.max_partitions);
        auto sample_reservation = budget_.reserve(static_cast<std::uint64_t>(sample) * dim * sizeof(float), "k-means sample");
        std::vector<float> data(sample * dim);
        read_sample(sample, data);

        // DiskANN-style partition sizing: cluster, project partition sizes
        // from the sample (each row counted in its `overlap` nearest
        // partitions), and add partitions until the largest projected
        // partition fits the capacity with margin. The hard cap with spill to
        // the next-nearest partition remains as a fallback only.
        std::vector<float> centroids;
        std::size_t partitions = partitions_;
        for (std::size_t attempt = 0;; ++attempt) {
            auto scratch = budget_.reserve(kmeans_bytes(partitions) - static_cast<std::uint64_t>(sample) * dim * sizeof(float) +
                                               sample * static_cast<std::uint64_t>(overlap_) * sizeof(std::uint32_t),
                                           "k-means scratch");
            centroids = kmeans(data, sample, partitions);
            std::vector<std::uint32_t> nearest(sample * overlap_);
            detail::parallel_for(0, sample, threads_, 256, [&](std::size_t i, std::size_t) {
                std::vector<std::pair<float, std::uint32_t>> distances(partitions);
                for (std::size_t c = 0; c < partitions; ++c) {
                    distances[c] = {kernels::l2_squared(data.data() + i * dim, centroids.data() + c * dim, dim),
                                    static_cast<std::uint32_t>(c)};
                }
                std::partial_sort(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(overlap_), distances.end());
                for (std::size_t r = 0; r < overlap_; ++r) nearest[i * overlap_ + r] = distances[r].second;
            });
            std::vector<std::size_t> counts(partitions, 0);
            for (const auto p : nearest) ++counts[p];
            const double projected = static_cast<double>(*std::max_element(counts.begin(), counts.end())) *
                                     static_cast<double>(rows_) / static_cast<double>(sample);
            const double limit = static_cast<double>(max_shard_rows_) * 0.9;
            state_.set("projected_max_partition_rows", static_cast<std::uint64_t>(projected));
            if (projected <= limit || attempt >= 8 || partitions >= params_.max_partitions || partitions >= sample) break;
            auto next = static_cast<std::size_t>(std::ceil(static_cast<double>(partitions) * projected /
                                                           (static_cast<double>(max_shard_rows_) * 0.8)));
            next = std::min({std::max(next, partitions + 1), params_.max_partitions, sample});
            if (assign_bytes(next, overlap_) > params_.memory_budget_bytes - kFixedReserve ||
                merge_bytes(next, overlap_) > params_.memory_budget_bytes - kFixedReserve) {
                break; // Cannot afford more partitions; rely on the capacity cap.
            }
            partitions = next;
        }
        partitions_ = partitions;
        state_.set("partitions", partitions);
        auto out = writer("centroids.bin", 1U << 16U);
        out.write(centroids.data(), centroids.size() * sizeof(float));
        record_artifact("centroids.bin", finish(out));
    }

    // Sample rows are (i * rows) / sample. A dense sample (average stride <=
    // 32 rows) is gathered from large sequential chunk reads; a sparse one by
    // per-row reads. Both produce identical data; profiling on WSL2 showed
    // ~220 us per small pread, making 100K single-row reads the dominant cost.
    void read_sample(std::size_t sample, std::vector<float>& data) {
        const std::size_t dim = dimension_;
        std::uint8_t ignored_flag = 0;
        const auto sample_row = [&](std::size_t i) {
            return static_cast<std::size_t>((static_cast<unsigned long long>(i) * rows_) / sample);
        };
        if (rows_ / sample <= 32) {
            const std::size_t chunk = std::min<std::size_t>(chunk_rows(), rows_);
            auto reservation = budget_.reserve(static_cast<std::uint64_t>(chunk) * (dim * sizeof(float) + input_.record_stride()),
                                               "sample scan");
            std::vector<float> block(chunk * dim);
            std::size_t next = 0;
            for (std::size_t begin = 0; begin < rows_ && next < sample; begin += chunk) {
                const std::size_t count = std::min(chunk, rows_ - begin);
                if (sample_row(next) >= begin + count) continue;
                input_.read(begin, count, {}, std::span<float>(block.data(), count * dim));
                while (next < sample && sample_row(next) < begin + count) {
                    std::copy_n(block.data() + (sample_row(next) - begin) * dim, dim, data.data() + next * dim);
                    to_stored_form(metric_, data.data() + next * dim, dim, ignored_flag);
                    ++next;
                }
            }
            return;
        }
        for (std::size_t i = 0; i < sample; ++i) {
            input_.read(sample_row(i), 1, {}, std::span<float>(data.data() + i * dim, dim));
            to_stored_form(metric_, data.data() + i * dim, dim, ignored_flag);
        }
    }

    // Deterministic Lloyd's k-means (fixed block partition of the sample).
    std::vector<float> kmeans(const std::vector<float>& data, std::size_t sample, std::size_t partitions) const {
        const std::size_t dim = dimension_;
        std::vector<float> centroids(partitions * dim);
        for (std::size_t c = 0; c < partitions; ++c) {
            const std::size_t source = (c * sample) / partitions;
            std::copy_n(data.data() + source * dim, dim, centroids.data() + c * dim);
        }
        std::vector<double> sums(kKmeansBlocks * partitions * dim);
        std::vector<std::size_t> counts(kKmeansBlocks * partitions);
        const std::size_t block_rows = (sample + kKmeansBlocks - 1) / kKmeansBlocks;
        for (std::size_t iteration = 0; iteration < params_.kmeans_iterations; ++iteration) {
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0);
            detail::parallel_for(0, kKmeansBlocks, threads_, 1, [&](std::size_t block, std::size_t) {
                double* block_sums = sums.data() + block * partitions * dim;
                std::size_t* block_counts = counts.data() + block * partitions;
                const std::size_t end = std::min(sample, (block + 1) * block_rows);
                for (std::size_t i = block * block_rows; i < end; ++i) {
                    const float* point = data.data() + i * dim;
                    std::size_t best = 0;
                    float best_distance = kernels::l2_squared(point, centroids.data(), dim);
                    for (std::size_t c = 1; c < partitions; ++c) {
                        const float distance = kernels::l2_squared(point, centroids.data() + c * dim, dim);
                        if (distance < best_distance) { best_distance = distance; best = c; }
                    }
                    ++block_counts[best];
                    for (std::size_t d = 0; d < dim; ++d) block_sums[best * dim + d] += static_cast<double>(point[d]);
                }
            });
            for (std::size_t c = 0; c < partitions; ++c) {
                std::size_t count = 0;
                for (std::size_t block = 0; block < kKmeansBlocks; ++block) count += counts[block * partitions + c];
                if (count == 0) continue; // Keep an empty cluster's previous centroid.
                for (std::size_t d = 0; d < dim; ++d) {
                    double total = 0.0;
                    for (std::size_t block = 0; block < kKmeansBlocks; ++block) total += sums[(block * partitions + c) * dim + d];
                    centroids[c * dim + d] = static_cast<float>(total / static_cast<double>(count));
                }
            }
        }
        return centroids;
    }

    // ---- streaming assignment ------------------------------------------------
    void assign() {
        const std::size_t dim = dimension_;
        const std::size_t chunk = chunk_rows();
        const std::size_t ranked = ranked_partitions(partitions_, overlap_);
        // Per-partition write buffers scale with io_buffer_bytes (P of them are open).
        const std::size_t kVectorBuffer = shard_vector_buffer();
        const std::size_t kSmallBuffer = small_buffer();
        auto reservation = budget_.reserve(assign_bytes(partitions_, overlap_), "assignment pass");

        std::vector<float> centroids(partitions_ * dim);
        if (partitions_ > 1) {
            const auto bytes = io::read_file(path("centroids.bin"));
            if (bytes.size() != centroids.size() * sizeof(float)) throw std::runtime_error("centroids.bin has the wrong size");
            std::memcpy(centroids.data(), bytes.data(), bytes.size());
        }

        auto vectors_out = writer("vectors.bin", params_.io_buffer_bytes);
        auto ids_out = writer("ids.bin", 1U << 16U);
        std::vector<std::uint64_t> ids(chunk);
        auto zero_out = writer("zero.bin", params_.io_buffer_bytes);
        std::vector<io::BufferedWriter> shard_rows_out, shard_vecs_out, shard_zero_out;
        for (std::size_t p = 0; p < partitions_; ++p) {
            shard_rows_out.push_back(writer("shard-" + std::to_string(p) + ".rows", kSmallBuffer));
            shard_vecs_out.push_back(writer("shard-" + std::to_string(p) + ".vecs", kVectorBuffer));
            shard_zero_out.push_back(writer("shard-" + std::to_string(p) + ".zero", kSmallBuffer));
        }
        std::vector<std::uint64_t> shard_count(partitions_, 0);
        std::vector<double> mean(dim, 0.0);
        std::size_t multi = 0;
        std::size_t spilled = 0;

        std::vector<float> vectors(chunk * dim);
        std::vector<std::uint8_t> zero(chunk);
        std::vector<std::uint32_t> ranking(chunk * ranked);
        std::vector<std::vector<std::pair<float, std::uint32_t>>> rank_scratch(threads_);
        std::vector<std::pair<float, std::uint32_t>> full_ranking;
        for (std::size_t begin = 0; begin < rows_; begin += chunk) {
            const std::size_t count = std::min(chunk, rows_ - begin);
            input_.read(begin, count, std::span<std::uint64_t>(ids.data(), count), std::span<float>(vectors.data(), count * dim));
            ids_out.write(ids.data(), count * sizeof(std::uint64_t));
            detail::parallel_for(0, count, threads_, 64, [&](std::size_t i, std::size_t worker) {
                to_stored_form(metric_, vectors.data() + i * dim, dim, zero[i]);
                if (partitions_ == 1) return;
                auto& distances = rank_scratch[worker];
                distances.resize(partitions_);
                for (std::size_t c = 0; c < partitions_; ++c) {
                    distances[c] = {kernels::l2_squared(vectors.data() + i * dim, centroids.data() + c * dim, dim),
                                    static_cast<std::uint32_t>(c)};
                }
                std::partial_sort(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(ranked), distances.end());
                for (std::size_t r = 0; r < ranked; ++r) ranking[i * ranked + r] = distances[r].second;
            });

            for (std::size_t i = 0; i < count; ++i) {
                const float* vector = vectors.data() + i * dim;
                const auto global = static_cast<std::uint32_t>(begin + i);
                for (std::size_t d = 0; d < dim; ++d) mean[d] += vector[d];
                // Choose partitions: nearest first, skipping full ones.
                std::size_t chosen = 0;
                bool spilled_row = false;
                const auto place = [&](std::uint32_t p) {
                    shard_rows_out[p].write_value(global);
                    shard_vecs_out[p].write(vector, dim * sizeof(float));
                    shard_zero_out[p].write_value(zero[i]);
                    ++shard_count[p];
                    ++chosen;
                };
                if (partitions_ == 1) {
                    place(0);
                } else {
                    for (std::size_t r = 0; r < ranked && chosen < overlap_; ++r) {
                        const std::uint32_t p = ranking[i * ranked + r];
                        if (shard_count[p] < max_shard_rows_) {
                            place(p);
                            if (r >= overlap_) spilled_row = true;
                        } else {
                            spilled_row = true;
                        }
                    }
                    if (chosen == 0) {
                        // All ranked partitions are full: fall back to the nearest non-full one.
                        full_ranking.clear();
                        for (std::size_t c = 0; c < partitions_; ++c) {
                            full_ranking.emplace_back(kernels::l2_squared(vector, centroids.data() + c * dim, dim),
                                                      static_cast<std::uint32_t>(c));
                        }
                        std::sort(full_ranking.begin(), full_ranking.end());
                        for (const auto& [distance, p] : full_ranking) {
                            if (shard_count[p] < max_shard_rows_) { place(p); break; }
                        }
                        if (chosen == 0) throw std::logic_error("no partition has capacity (planner invariant violated)");
                    }
                    if (chosen > 1) ++multi;
                    if (spilled_row) ++spilled;
                }
            }
            vectors_out.write(vectors.data(), count * dim * sizeof(float));
            zero_out.write(zero.data(), count);
        }

        record_artifact("vectors.bin", finish(vectors_out));
        record_artifact("ids.bin", finish(ids_out));
        record_artifact("zero.bin", finish(zero_out));
        for (std::size_t p = 0; p < partitions_; ++p) {
            const std::string prefix = "shard-" + std::to_string(p);
            record_artifact(prefix + ".rows", finish(shard_rows_out[p]));
            record_artifact(prefix + ".vecs", finish(shard_vecs_out[p]));
            record_artifact(prefix + ".zero", finish(shard_zero_out[p]));
            state_.set(prefix + ".count", shard_count[p]);
        }
        // Mean in the exact form VamanaIndex uses (double sums in row order).
        std::ostringstream encoded;
        encoded << std::hexfloat;
        for (std::size_t d = 0; d < dim; ++d) encoded << (mean[d] / static_cast<double>(rows_)) << (d + 1 < dim ? "," : "");
        state_.values["mean"] = encoded.str();
        state_.set("multi_partition_rows", multi);
        state_.set("spilled_rows", spilled);
    }

    // ---- entry point: row closest to the mean (VamanaIndex semantics) ------
    void compute_entry() {
        const std::size_t dim = dimension_;
        std::vector<double> mean(dim);
        {
            std::istringstream in(state_.values.at("mean"));
            std::string token;
            for (std::size_t d = 0; d < dim && std::getline(in, token, ','); ++d) mean[d] = std::strtod(token.c_str(), nullptr);
        }
        const std::size_t chunk = chunk_rows();
        auto reservation = budget_.reserve(entry_bytes(), "entry-point pass");
        io::BufferedReader reader(io::File::open_read(path("vectors.bin")), params_.io_buffer_bytes);
        std::vector<float> vectors(chunk * dim);
        double best_distance = std::numeric_limits<double>::infinity();
        std::size_t best = 0;
        for (std::size_t begin = 0; begin < rows_; begin += chunk) {
            const std::size_t count = std::min(chunk, rows_ - begin);
            if (!reader.read(vectors.data(), count * dim * sizeof(float))) throw std::runtime_error("vectors.bin truncated");
            for (std::size_t i = 0; i < count; ++i) {
                double distance = 0.0;
                for (std::size_t d = 0; d < dim; ++d) {
                    const double delta = static_cast<double>(vectors[i * dim + d]) - mean[d];
                    distance += delta * delta;
                }
                if (distance < best_distance) { best_distance = distance; best = begin + i; }
            }
        }
        state_.set("entry", best);
    }

    // ---- per-partition Vamana build ------------------------------------------
    void build_shard(std::size_t p) {
        const std::string prefix = "shard-" + std::to_string(p);
        const auto count = static_cast<std::size_t>(state_.get(prefix + ".count"));
        const std::size_t dim = dimension_;
        auto reservation = budget_.reserve(shard_bytes(count), "partition " + std::to_string(p) + " build");

        std::vector<std::uint32_t> rows(count);
        std::vector<float> vectors(count * dim);
        std::vector<std::uint8_t> zero(count);
        if (count > 0) {
            io::File::open_read(path(prefix + ".rows")).pread_exact(rows.data(), count * sizeof(std::uint32_t), 0);
            io::File::open_read(path(prefix + ".vecs")).pread_exact(vectors.data(), count * dim * sizeof(float), 0);
            io::File::open_read(path(prefix + ".zero")).pread_exact(zero.data(), count, 0);
        }
        bool any_zero = false;
        for (const auto flag : zero) any_zero = any_zero || flag != 0;

        auto out = writer(prefix + ".adj", params_.io_buffer_bytes);
        if (count > 0) {
            const VectorView view{vectors.data(), count, dim, metric_,
                                  any_zero ? std::span<const std::uint8_t>(zero) : std::span<const std::uint8_t>{}};
            std::size_t entry = 0;
            if (partitions_ == 1) {
                entry = static_cast<std::size_t>(state_.get("entry")); // Same as VamanaIndex.
            } else {
                entry = approximate_medoid(view, threads_);
            }
            FlatGraph graph;
            if (count > 1) {
                VamanaBuildParams graph_params = params_.graph;
                graph_params.memory_budget_bytes = 0; // Accounted above.
                graph_params.threads = threads_;
                graph = build_vamana_graph(view, entry, graph_params);
            }
            for (std::size_t local = 0; local < count; ++local) {
                const auto neighbors = count > 1 ? graph.neighbors(local) : std::span<const std::uint32_t>{};
                const auto degree = static_cast<std::uint32_t>(neighbors.size());
                out.write_value(degree);
                for (const std::uint32_t neighbor : neighbors) {
                    const float distance = vamana_distance(metric_, vectors.data() + local * dim, zero[local] != 0,
                                                           vectors.data() + neighbor * dim, zero[neighbor] != 0, dim);
                    out.write_value(rows[neighbor]);
                    out.write_value(distance);
                }
            }
        }
        record_artifact(prefix + ".adj", finish(out));
    }

    // ---- merge partition graphs by global row --------------------------------
    struct ShardCursor {
        std::optional<io::BufferedReader> rows;
        std::optional<io::BufferedReader> adjacency;
        std::uint32_t head = 0;
        bool valid = false;
    };

    // Produces the candidate order for one row; the caller dedupes and caps at R.
    void combine(std::size_t row, std::size_t contributors,
                 std::vector<std::pair<float, std::uint32_t>>& candidates,
                 const std::vector<std::size_t>& starts, std::vector<std::uint32_t>& out,
                 const std::vector<float>& vectors, const std::vector<std::uint8_t>& zero,
                 std::vector<float>& occlusion) const {
        out.clear();
        if (contributors <= 1) {
            for (const auto& candidate : candidates) out.push_back(candidate.second);
            return;
        }
        switch (params_.merge_strategy) {
            case MergeStrategy::interleave: {
                std::vector<std::size_t> cursor(starts.begin(), starts.end() - 1);
                bool progressed = true;
                while (progressed) {
                    progressed = false;
                    for (std::size_t list = 0; list + 1 < starts.size(); ++list) {
                        if (cursor[list] < starts[list + 1]) {
                            out.push_back(candidates[cursor[list]++].second);
                            progressed = true;
                        }
                    }
                }
                return;
            }
            case MergeStrategy::nearest:
                std::sort(candidates.begin(), candidates.end());
                for (const auto& candidate : candidates) out.push_back(candidate.second);
                return;
            case MergeStrategy::exact_prune: {
                std::sort(candidates.begin(), candidates.end());
                candidates.erase(std::unique(candidates.begin(), candidates.end(),
                                             [](const auto& a, const auto& b) { return a.second == b.second; }),
                                 candidates.end());
                const auto vec = [&](std::uint32_t r) { return vectors.data() + static_cast<std::size_t>(r) * dimension_; };
                occlusion.assign(candidates.size(), 0.0F);
                constexpr float kSelected = std::numeric_limits<float>::max();
                const float alpha = params_.graph.alpha;
                float current = 1.0F;
                while (current <= alpha && out.size() < degree_) {
                    for (std::size_t i = 0; i < candidates.size() && out.size() < degree_; ++i) {
                        if (occlusion[i] > current || candidates[i].second == row) continue;
                        occlusion[i] = kSelected;
                        out.push_back(candidates[i].second);
                        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
                            if (occlusion[j] > alpha) continue;
                            const float between = vamana_distance(metric_, vec(candidates[i].second), zero[candidates[i].second] != 0,
                                                                  vec(candidates[j].second), zero[candidates[j].second] != 0, dimension_);
                            occlusion[j] = between == 0.0F ? kSelected : std::max(occlusion[j], candidates[j].first / between);
                        }
                    }
                    if (current == alpha) break;
                    current = std::min(alpha, current * 1.2F);
                }
                return;
            }
        }
    }

    void merge() {
        const std::size_t buffer = merge_buffer();
        auto reservation = budget_.reserve(merge_bytes(partitions_, overlap_), "graph merge");

        std::vector<ShardCursor> cursors(partitions_);
        using HeapItem = std::pair<std::uint32_t, std::uint32_t>; // (global row, shard)
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<>> heap;
        for (std::size_t p = 0; p < partitions_; ++p) {
            const std::string prefix = "shard-" + std::to_string(p);
            cursors[p].rows.emplace(io::File::open_read(path(prefix + ".rows")), buffer);
            cursors[p].adjacency.emplace(io::File::open_read(path(prefix + ".adj")), buffer);
            if (cursors[p].rows->read_value(cursors[p].head)) {
                cursors[p].valid = true;
                heap.emplace(cursors[p].head, static_cast<std::uint32_t>(p));
            }
        }

        auto out = writer("graph.adj", params_.io_buffer_bytes);
        auto degrees_out = writer("degrees.bin", 4096);
        std::vector<std::pair<float, std::uint32_t>> candidates;
        std::vector<std::size_t> list_starts;
        std::vector<std::uint32_t> record(degree_ + 1);
        std::vector<float> all_vectors;
        std::vector<std::uint8_t> all_zero;
        if (params_.merge_strategy == MergeStrategy::exact_prune) {
            all_vectors.resize(rows_ * dimension_);
            all_zero.resize(rows_);
            io::File::open_read(path("vectors.bin")).pread_exact(all_vectors.data(), all_vectors.size() * sizeof(float), 0);
            io::File::open_read(path("zero.bin")).pread_exact(all_zero.data(), all_zero.size(), 0);
        }
        std::vector<std::uint32_t> combined;
        std::vector<float> occlusion;
        std::vector<std::uint64_t> has_in_edge((rows_ + 63) / 64, 0);
        std::size_t truncated = 0;
        std::uint64_t edges = 0;
        std::size_t min_degree = std::numeric_limits<std::size_t>::max();
        std::size_t max_degree = 0;

        for (std::size_t row = 0; row < rows_; ++row) {
            candidates.clear();
            list_starts.clear();
            bool present = false;
            std::size_t contributors = 0;
            while (!heap.empty() && heap.top().first == row) {
                const std::uint32_t p = heap.top().second;
                heap.pop();
                present = true;
                ++contributors;
                ShardCursor& cursor = cursors[p];
                list_starts.push_back(candidates.size());
                std::uint32_t degree = 0;
                if (!cursor.adjacency->read_value(degree)) throw std::runtime_error("partition adjacency truncated");
                for (std::uint32_t e = 0; e < degree; ++e) {
                    std::uint32_t neighbor = 0;
                    float distance = 0.0F;
                    if (!cursor.adjacency->read_value(neighbor) || !cursor.adjacency->read_value(distance)) {
                        throw std::runtime_error("partition adjacency truncated");
                    }
                    candidates.emplace_back(distance, neighbor);
                }
                if (cursor.rows->read_value(cursor.head)) {
                    if (cursor.head <= row) throw std::runtime_error("partition rows are not strictly ascending");
                    heap.emplace(cursor.head, p);
                } else {
                    cursor.valid = false;
                }
            }
            if (!present) throw std::runtime_error("row " + std::to_string(row) + " was assigned to no partition");

            // A row built in one partition keeps that partition's list (and
            // its order) unchanged; otherwise combine per merge_strategy.
            list_starts.push_back(candidates.size());
            combine(row, contributors, candidates, list_starts, combined, all_vectors, all_zero, occlusion);
            std::size_t degree = 0;
            for (std::size_t i = 0; i < combined.size(); ++i) {
                const std::uint32_t neighbor = combined[i];
                if (neighbor == row) continue;
                if (std::find(record.begin() + 1, record.begin() + 1 + static_cast<std::ptrdiff_t>(degree), neighbor) !=
                    record.begin() + 1 + static_cast<std::ptrdiff_t>(degree)) continue;
                if (degree == degree_) { ++truncated; break; }
                record[1 + degree++] = neighbor;
                has_in_edge[neighbor >> 6U] |= std::uint64_t{1} << (neighbor & 63U);
            }
            record[0] = static_cast<std::uint32_t>(degree);
            std::fill(record.begin() + 1 + static_cast<std::ptrdiff_t>(degree), record.end(), 0U);
            out.write(record.data(), record.size() * sizeof(std::uint32_t));
            degrees_out.write_value(record[0]);
            edges += degree;
            min_degree = std::min(min_degree, degree);
            max_degree = std::max(max_degree, degree);
        }
        if (!heap.empty()) throw std::runtime_error("partition rows extend beyond the input");
        for (auto& cursor : cursors) {
            std::uint32_t extra = 0;
            if (cursor.adjacency->read_value(extra)) throw std::runtime_error("partition adjacency has trailing data");
        }
        record_artifact("graph.adj", finish(out));
        record_artifact("degrees.bin", finish(degrees_out));

        const auto entry = static_cast<std::size_t>(state_.get("entry"));
        std::size_t zero_in = 0;
        for (std::size_t row = 0; row < rows_; ++row) {
            if (row != entry && (has_in_edge[row >> 6U] & (std::uint64_t{1} << (row & 63U))) == 0) ++zero_in;
        }
        state_.set("truncated_rows", truncated);
        state_.set("edges", edges);
        state_.set("min_degree", min_degree);
        state_.set("max_degree", max_degree);
        state_.set("zero_in_degree", zero_in);
    }

    // ---- reachability check and add-only repair ------------------------------
    class DiskGraph {
    public:
        DiskGraph(const fs::path& adjacency, const fs::path& vectors, const fs::path& zero,
                  std::size_t degree, std::size_t dimension, Metric metric)
            : adjacency_(io::File::open_read(adjacency)), vectors_(io::File::open_read(vectors)),
              zero_(io::File::open_read(zero)), degree_(degree), dimension_(dimension), metric_(metric),
              record_(degree + 1) {}

        // Neighbors including repair edges.
        std::span<const std::uint32_t> neighbors(std::uint32_t row) {
            if (const auto it = overlay.find(row); it != overlay.end()) return it->second;
            adjacency_.pread_exact(record_.data(), record_.size() * sizeof(std::uint32_t),
                                   static_cast<std::uint64_t>(row) * record_.size() * sizeof(std::uint32_t));
            if (record_[0] > degree_) throw std::runtime_error("graph.adj record exceeds max degree");
            return {record_.data() + 1, record_[0]};
        }
        float distance(std::uint32_t a, std::uint32_t b) {
            load(a, a_);
            load(b, b_);
            return vamana_distance(metric_, a_.data(), zero_flag(a), b_.data(), zero_flag(b), dimension_);
        }
        std::map<std::uint32_t, std::vector<std::uint32_t>> overlay;

    private:
        void load(std::uint32_t row, std::vector<float>& out) {
            out.resize(dimension_);
            vectors_.pread_exact(out.data(), dimension_ * sizeof(float),
                                 static_cast<std::uint64_t>(row) * dimension_ * sizeof(float));
        }
        bool zero_flag(std::uint32_t row) {
            std::uint8_t flag = 0;
            zero_.pread_exact(&flag, 1, row);
            return flag != 0;
        }
        io::File adjacency_;
        io::File vectors_;
        io::File zero_;
        std::size_t degree_;
        std::size_t dimension_;
        Metric metric_;
        std::vector<std::uint32_t> record_;
        std::vector<float> a_, b_;
    };

    static void mark_reachable(DiskGraph& graph, std::uint32_t start, std::vector<std::uint64_t>& reached,
                               std::vector<std::uint32_t>& stack, std::size_t& count) {
        const auto test = [&](std::uint32_t row) { return (reached[row >> 6U] & (std::uint64_t{1} << (row & 63U))) != 0; };
        const auto set = [&](std::uint32_t row) { reached[row >> 6U] |= std::uint64_t{1} << (row & 63U); };
        if (test(start)) return;
        set(start);
        ++count;
        stack.clear();
        stack.push_back(start);
        while (!stack.empty()) {
            const std::uint32_t node = stack.back();
            stack.pop_back();
            const auto list = graph.neighbors(node);
            const std::vector<std::uint32_t> copy(list.begin(), list.end());
            for (const std::uint32_t neighbor : copy) {
                if (test(neighbor)) continue;
                set(neighbor);
                ++count;
                stack.push_back(neighbor);
            }
        }
    }

    void connectivity() {
        auto reservation = budget_.reserve(connectivity_bytes(), "connectivity check");
        DiskGraph graph(path("graph.adj"), path("vectors.bin"), path("zero.bin"), degree_, dimension_, metric_);
        const auto entry = static_cast<std::uint32_t>(state_.get("entry"));
        std::vector<std::uint64_t> reached((rows_ + 63) / 64, 0);
        std::vector<std::uint32_t> stack;
        std::size_t reachable = 0;
        mark_reachable(graph, entry, reached, stack, reachable);

        std::size_t repaired = 0;
        std::optional<MemoryBudget::Reservation> overlay_reservation;
        if (reachable < rows_ && params_.graph.repair_connectivity) {
            std::size_t spare_cursor = 0;
            for (std::uint32_t node = 0; node < rows_; ++node) {
                if ((reached[node >> 6U] & (std::uint64_t{1} << (node & 63U))) != 0) continue;
                // Greedy search from the entry; expanded nodes are reachable.
                const auto expanded = greedy_search(graph, entry, node);
                std::optional<std::uint32_t> anchor;
                for (const auto& [distance, candidate] : expanded) {
                    if (candidate != node && graph.neighbors(candidate).size() < degree_) { anchor = candidate; break; }
                }
                while (!anchor && spare_cursor < rows_) {
                    const auto candidate = static_cast<std::uint32_t>(spare_cursor);
                    if (candidate != node && (reached[candidate >> 6U] & (std::uint64_t{1} << (candidate & 63U))) != 0 &&
                        graph.neighbors(candidate).size() < degree_) {
                        anchor = candidate;
                    } else {
                        ++spare_cursor;
                    }
                }
                if (!anchor) throw std::runtime_error("connectivity repair found no reachable node with spare degree");
                const auto current = graph.neighbors(*anchor);
                std::vector<std::uint32_t> list(current.begin(), current.end());
                list.push_back(node);
                graph.overlay[*anchor] = std::move(list);
                overlay_reservation.reset();
                overlay_reservation.emplace(budget_.reserve(
                    graph.overlay.size() * (degree_ * sizeof(std::uint32_t) + 64), "repair overlay"));
                ++repaired;
                mark_reachable(graph, node, reached, stack, reachable);
            }
        }

        auto out = writer("repairs.bin", 1U << 16U);
        const auto overlay_rows = static_cast<std::uint32_t>(graph.overlay.size());
        out.write_value(overlay_rows);
        for (const auto& [anchor, list] : graph.overlay) {
            out.write_value(anchor);
            const auto degree = static_cast<std::uint32_t>(list.size());
            out.write_value(degree);
            out.write(list.data(), list.size() * sizeof(std::uint32_t));
        }
        record_artifact("repairs.bin", finish(out));
        state_.set("repaired", repaired);
        state_.set("reachable", reachable);
    }

    std::vector<std::pair<float, std::uint32_t>> greedy_search(DiskGraph& graph, std::uint32_t entry, std::uint32_t target) {
        const std::size_t list_size = params_.graph.build_list;
        std::vector<std::pair<float, std::uint32_t>> pool{{graph.distance(target, entry), entry}};
        std::vector<std::uint8_t> expanded_flag{0};
        std::vector<std::pair<float, std::uint32_t>> expanded;
        std::unordered_set<std::uint32_t> visited{entry};
        for (std::size_t cursor = 0; cursor < pool.size();) {
            if (expanded_flag[cursor] != 0) { ++cursor; continue; }
            expanded_flag[cursor] = 1;
            const auto current = pool[cursor];
            expanded.push_back(current);
            std::size_t next = cursor + 1;
            const auto list = graph.neighbors(current.second);
            const std::vector<std::uint32_t> copy(list.begin(), list.end());
            for (const std::uint32_t neighbor : copy) {
                if (!visited.insert(neighbor).second) continue;
                const std::pair<float, std::uint32_t> candidate{graph.distance(target, neighbor), neighbor};
                if (pool.size() >= list_size && !(candidate < pool.back())) continue;
                const auto position = static_cast<std::size_t>(std::upper_bound(pool.begin(), pool.end(), candidate) - pool.begin());
                pool.insert(pool.begin() + static_cast<std::ptrdiff_t>(position), candidate);
                expanded_flag.insert(expanded_flag.begin() + static_cast<std::ptrdiff_t>(position), 0);
                if (pool.size() > list_size) { pool.pop_back(); expanded_flag.pop_back(); }
                next = std::min(next, position);
            }
            cursor = next;
        }
        std::sort(expanded.begin(), expanded.end());
        return expanded;
    }

    // ---- final index ------------------------------------------------------------
    class Source final : public DiskIndexRowSource {
    public:
        Source(const fs::path& work, std::size_t degree, std::size_t dimension, Metric metric, std::size_t buffer)
            : vectors_(io::File::open_read(work / "vectors.bin")), ids_(io::File::open_read(work / "ids.bin")),
              degrees_(io::File::open_read(work / "degrees.bin")),
              zero_(io::File::open_read(work / "zero.bin")), adjacency_path_(work / "graph.adj"),
              degree_(degree), dimension_(dimension), metric_(metric), buffer_(buffer), record_(degree + 1) {
            const auto bytes = io::read_file(work / "repairs.bin");
            std::size_t offset = 0;
            const auto take = [&](void* out, std::size_t size) {
                if (offset + size > bytes.size()) throw std::runtime_error("repairs.bin is truncated");
                std::memcpy(out, bytes.data() + offset, size);
                offset += size;
            };
            std::uint32_t count = 0;
            take(&count, sizeof(count));
            for (std::uint32_t i = 0; i < count; ++i) {
                std::uint32_t anchor = 0, degree_value = 0;
                take(&anchor, sizeof(anchor));
                take(&degree_value, sizeof(degree_value));
                if (degree_value > degree_) throw std::runtime_error("repairs.bin record exceeds max degree");
                std::vector<std::uint32_t> list(degree_value);
                take(list.data(), list.size() * sizeof(std::uint32_t));
                overlay_[anchor] = std::move(list);
            }
        }
        void read_ids(std::size_t begin, std::span<std::uint64_t> ids) override {
            ids_.pread_exact(ids.data(), ids.size() * sizeof(std::uint64_t), begin * sizeof(std::uint64_t));
        }
        void read_degrees(std::size_t begin, std::span<std::uint32_t> out) override {
            degrees_.pread_exact(out.data(), out.size() * sizeof(std::uint32_t), begin * sizeof(std::uint32_t));
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (const auto it = overlay_.find(static_cast<std::uint32_t>(begin + i)); it != overlay_.end()) {
                    out[i] = static_cast<std::uint32_t>(it->second.size());
                }
            }
        }
        void read_vectors(std::size_t begin, std::size_t count, std::span<float> vectors) override {
            vectors_.pread_exact(vectors.data(), count * dimension_ * sizeof(float),
                                 static_cast<std::uint64_t>(begin) * dimension_ * sizeof(float));
        }
        void read_norms(std::size_t begin, std::span<float> norms) override {
            std::vector<std::uint8_t> flags(norms.size());
            zero_.pread_exact(flags.data(), flags.size(), begin);
            for (std::size_t i = 0; i < norms.size(); ++i) {
                norms[i] = (metric_ == Metric::cosine && flags[i] != 0) ? 0.0F : 1.0F;
            }
        }
        std::size_t read_neighbors(std::size_t row, std::span<std::uint32_t> out) override {
            if (row == 0 || !reader_ || row != next_row_) {
                reader_.emplace(io::File::open_read(adjacency_path_), buffer_,
                                static_cast<std::uint64_t>(row) * record_.size() * sizeof(std::uint32_t));
            }
            if (!reader_->read(record_.data(), record_.size() * sizeof(std::uint32_t))) {
                throw std::runtime_error("graph.adj is truncated");
            }
            next_row_ = row + 1;
            if (const auto it = overlay_.find(static_cast<std::uint32_t>(row)); it != overlay_.end()) {
                std::copy(it->second.begin(), it->second.end(), out.begin());
                return it->second.size();
            }
            if (record_[0] > degree_) throw std::runtime_error("graph.adj record exceeds max degree");
            std::copy_n(record_.begin() + 1, record_[0], out.begin());
            return record_[0];
        }

    private:
        io::File vectors_;
        io::File ids_;
        io::File degrees_;
        io::File zero_;
        fs::path adjacency_path_;
        std::size_t degree_;
        std::size_t dimension_;
        Metric metric_;
        std::size_t buffer_;
        std::vector<std::uint32_t> record_;
        std::optional<io::BufferedReader> reader_;
        std::size_t next_row_ = 0;
        std::map<std::uint32_t, std::vector<std::uint32_t>> overlay_;
    };

    void write_output() {
        const DiskIndexLayout layout{rows_, dimension_, degree_, static_cast<std::size_t>(state_.get("entry")), metric_};
        const std::size_t chunk = chunk_rows();
        auto reservation = budget_.reserve(output_bytes(state_.get("repaired")), "output index");
        Source source(work_, degree_, dimension_, metric_, params_.io_buffer_bytes);
        const fs::path staged = path("output.vfidx");
        fs::remove(staged);
        DiskIndexLayout known = layout;
        known.edges = state_.get("edges") + state_.get("repaired");
        const auto written = DiskVamanaIndex::save_streaming(known, source, staged, chunk, false, params_.io_buffer_bytes);
        state_.artifacts["output.vfidx"] = Artifact{written.bytes, written.crc32c};
        report_.work_bytes_written += written.bytes;
    }

    void publish_output() {
        const fs::path staged = path("output.vfidx");
        const Artifact expected = state_.artifacts.at("output.vfidx");
        if (fs::exists(output_) && !fs::exists(staged)) {
            const auto digest = io::digest_file(output_, params_.io_buffer_bytes);
            if (digest.size == expected.size && digest.crc == expected.crc) return;
        }
        if (fs::exists(output_)) {
            // A previous run may have published and then stopped before recording completion.
            const auto digest = io::digest_file(output_, params_.io_buffer_bytes);
            if (digest.size == expected.size && digest.crc == expected.crc) return;
            throw std::runtime_error("output index exists with different content (refusing to replace): " + output_.string());
        }
        if (const auto parent = output_.parent_path(); !parent.empty()) fs::create_directories(parent);
        std::error_code error;
        fs::rename(staged, output_, error);
        if (error) {
            // Different filesystem: copy to a temporary next to the output, then publish.
            fs::path temporary = output_;
            temporary += ".tmp";
            fs::copy_file(staged, temporary, fs::copy_options::overwrite_existing);
            io::publish_file(temporary, output_, false);
            fs::remove(staged);
        } else {
            io::sync_directory(output_.parent_path());
            io::sync_directory(work_);
        }
    }

    void fill_report() {
        report_.rows = rows_;
        report_.dimension = dimension_;
        report_.metric = metric_;
        report_.partitions = partitions_;
        report_.overlap = overlap_;
        report_.max_shard_rows = max_shard_rows_;
        for (std::size_t p = 0; p < partitions_; ++p) {
            report_.shard_rows.push_back(static_cast<std::size_t>(state_.get("shard-" + std::to_string(p) + ".count")));
        }
        report_.multi_partition_rows = static_cast<std::size_t>(state_.get("multi_partition_rows"));
        report_.spilled_rows = static_cast<std::size_t>(state_.get("spilled_rows"));
        report_.entrypoint = static_cast<std::size_t>(state_.get("entry"));
        report_.truncated_rows = static_cast<std::size_t>(state_.get("truncated_rows"));
        report_.repaired_nodes = static_cast<std::size_t>(state_.get("repaired"));
        auto& c = report_.connectivity;
        c.rows = rows_;
        c.reachable = static_cast<std::size_t>(state_.get("reachable"));
        c.edges = state_.get("edges") + report_.repaired_nodes;
        c.zero_in_degree = static_cast<std::size_t>(state_.get("zero_in_degree"));
        c.min_out_degree = static_cast<std::size_t>(state_.get("min_degree"));
        c.max_out_degree = static_cast<std::size_t>(state_.get("max_degree"));
        c.average_out_degree = static_cast<double>(c.edges) / static_cast<double>(rows_);
        report_.memory_budget_bytes = params_.memory_budget_bytes;
        report_.output_bytes = fs::exists(output_) ? fs::file_size(output_) : 0;
    }

    void remove_work_files() {
        for (const auto& [name, artifact] : state_.artifacts) {
            std::error_code ignored;
            fs::remove(path(name), ignored);
        }
        // BUILD_STATE stays: it records completion and makes a re-run a no-op.
    }

    SegmentSet input_;
    fs::path output_;
    fs::path work_;
    OutOfCoreBuildParams params_;
    BuildCheckpointHook hook_;
    MemoryBudget budget_;
    MemoryBudget::Reservation base_reservation_;
    std::size_t threads_;
    std::size_t dimension_ = 0;
    std::size_t rows_ = 0;
    Metric metric_ = Metric::l2;
    std::size_t degree_ = 0;
    std::size_t adjacency_record_ = 0;
    std::size_t partitions_ = 0;
    std::size_t overlap_ = 0;
    std::size_t max_shard_rows_ = 0;
    BuildState state_;
    OutOfCoreBuildReport report_;
};

} // namespace

OutOfCoreBuildReport build_out_of_core_graph(const std::vector<std::filesystem::path>& segments,
                                             const std::filesystem::path& output_index,
                                             const std::filesystem::path& work_directory,
                                             const OutOfCoreBuildParams& params,
                                             const BuildCheckpointHook& hook) {
    OutOfCoreBuilder builder(segments, output_index, work_directory, params, hook);
    return builder.run();
}

} // namespace vectorforge
