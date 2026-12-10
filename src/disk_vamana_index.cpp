#include "vectorforge/disk_vamana_index.hpp"
#include "vectorforge/io/file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <future>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

namespace vectorforge {
namespace {

constexpr std::array<char, 8> kMagic{'V','F','D','I','S','K','0','7'};
constexpr std::uint32_t kFormatVersion = 2;
constexpr std::size_t kHeaderBytes = 192;
constexpr std::uint64_t kAlignment = 64;

// Fixed 192-byte on-disk header. All section offsets are 64-byte aligned.
struct DiskHeader {
    char magic[8]{};
    std::uint32_t version{};
    std::uint32_t metric{};
    std::uint64_t dimension{};
    std::uint64_t rows{};
    std::uint64_t entrypoint{};
    std::uint64_t max_degree{};
    std::uint64_t edges{};
    std::uint64_t ids_offset{};
    std::uint64_t vectors_offset{};
    std::uint64_t norms_offset{};
    std::uint64_t offsets_offset{};
    std::uint64_t neighbors_offset{};
    std::uint64_t file_size{};
    std::uint64_t checksum{};
    std::uint64_t pq_codes_offset{};
    std::uint64_t pq_codebooks_offset{};
    std::uint32_t pq_subquantizers{};
    std::uint32_t pq_centroids{};
    std::uint8_t reserved[56]{};
};
static_assert(sizeof(DiskHeader) == kHeaderBytes);
static_assert(std::is_trivially_copyable_v<DiskHeader>);

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error(std::string("overflow computing ") + what);
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error(std::string("overflow computing ") + what);
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value) {
    const std::uint64_t remainder = value % kAlignment;
    return remainder == 0 ? value : checked_add(value, kAlignment - remainder, "aligned offset");
}

std::uint64_t checksum_header(DiskHeader header) noexcept {
    header.checksum = 0;
    const auto* bytes = reinterpret_cast<const unsigned char*>(&header);
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t i = 0; i < sizeof(header); ++i) {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write_padding(std::ofstream& output, std::uint64_t& position, std::uint64_t target) {
    if (target < position) throw std::logic_error("disk index section offsets are not monotonic");
    constexpr std::array<char, 64> zeros{};
    while (position < target) {
        const auto remaining = target - position;
        const auto count = static_cast<std::streamsize>(std::min<std::uint64_t>(remaining, zeros.size()));
        output.write(zeros.data(), count);
        if (!output) throw std::runtime_error("failed while writing disk index padding");
        position += static_cast<std::uint64_t>(count);
    }
}

template <typename T>
void write_section(std::ofstream& output, std::uint64_t& position,
                   std::uint64_t target, const T* data, std::size_t count) {
    write_padding(output, position, target);
    const std::uint64_t bytes = checked_mul(static_cast<std::uint64_t>(count),
                                            static_cast<std::uint64_t>(sizeof(T)),
                                            "section byte size");
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::overflow_error("disk index section exceeds stream write limit");
    }
    if (bytes != 0) {
        output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!output) throw std::runtime_error("failed while writing disk index section");
    }
    position = checked_add(position, bytes, "file position");
}

struct Candidate {
    std::uint32_t row{};
    float distance{};
};

// Hybrid per-query visited tracking. A bitmap is more efficient for modest
// collections; above the fixed 1M-row threshold, the open-addressed set grows
// only with rows touched by traversal instead of allocating O(total_rows).
class VisitedRows {
public:
    explicit VisitedRows(std::size_t row_count) {
        // A bitmap is faster and smaller for modest collections. Cap it at
        // 1M rows (128 KiB/query); larger collections use memory proportional
        // to the rows reached by traversal rather than the full corpus size.
        if (row_count <= kDenseBitmapRowLimit) {
            dense_words_.assign((row_count + 63U) / 64U, 0U);
            dense_mode_ = true;
        }
    }

    [[nodiscard]] bool insert(std::uint32_t row) {
        if (dense_mode_) {
            const std::size_t word = static_cast<std::size_t>(row) >> 6U;
            const std::uint64_t mask = std::uint64_t{1} << (row & 63U);
            if ((dense_words_[word] & mask) != 0U) return false;
            dense_words_[word] |= mask;
            return true;
        }
        if (slots_.empty()) slots_.assign(kInitialCapacity, kEmpty);
        if (size_ + 1U > (slots_.size() * 7U) / 10U) {
            if (slots_.size() > std::numeric_limits<std::size_t>::max() / 2U) {
                throw std::length_error("visited-row set capacity overflow");
            }
            rehash(slots_.size() * 2U);
        }
        const std::size_t mask = slots_.size() - 1U;
        std::size_t slot = hash(row) & mask;
        for (;;) {
            const std::uint32_t current = slots_[slot];
            if (current == row) return false;
            if (current == kEmpty) {
                slots_[slot] = row;
                ++size_;
                return true;
            }
            slot = (slot + 1U) & mask;
        }
    }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return dense_words_.capacity() * sizeof(std::uint64_t) +
               slots_.capacity() * sizeof(std::uint32_t);
    }

private:
    static constexpr std::uint32_t kEmpty = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::size_t kInitialCapacity = 64U;
    static constexpr std::size_t kDenseBitmapRowLimit = 1U << 20U;

    [[nodiscard]] static std::size_t hash(std::uint32_t value) noexcept {
        std::uint64_t x = static_cast<std::uint64_t>(value) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
        x ^= x >> 31U;
        return static_cast<std::size_t>(x);
    }

    void rehash(std::size_t new_capacity) {
        std::vector<std::uint32_t> replacement(new_capacity, kEmpty);
        const std::size_t mask = new_capacity - 1U;
        for (const std::uint32_t value : slots_) {
            if (value == kEmpty) continue;
            std::size_t slot = hash(value) & mask;
            while (replacement[slot] != kEmpty) slot = (slot + 1U) & mask;
            replacement[slot] = value;
        }
        slots_.swap(replacement);
    }

    std::vector<std::uint64_t> dense_words_;
    std::vector<std::uint32_t> slots_;
    std::size_t size_{0};
    bool dense_mode_{false};
};

bool candidate_better(const Candidate& a, const Candidate& b,
                      const std::uint64_t* ids) noexcept {
    if (a.distance != b.distance) return a.distance < b.distance;
    return ids[a.row] < ids[b.row];
}

struct FrontierMin {
    const std::uint64_t* ids{};
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.distance != b.distance) return a.distance > b.distance;
        return ids[a.row] > ids[b.row];
    }
};

struct BestMax {
    const std::uint64_t* ids{};
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.distance != b.distance) return a.distance < b.distance;
        return ids[a.row] < ids[b.row];
    }
};

#if defined(__unix__) || defined(__APPLE__)
class IoThreadPool {
public:
    explicit IoThreadPool(std::size_t thread_count) {
        if (thread_count == 0 || thread_count > 64) {
            throw std::invalid_argument("io_threads must be between 1 and 64");
        }
        queue_capacity_ = thread_count * 256U;
        workers_.reserve(thread_count);
        try {
            for (std::size_t i = 0; i < thread_count; ++i) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    IoThreadPool(const IoThreadPool&) = delete;
    IoThreadPool& operator=(const IoThreadPool&) = delete;

    ~IoThreadPool() { stop(); }

    template <typename Function>
    auto submit(Function&& function) -> std::future<std::invoke_result_t<Function>> {
        using Result = std::invoke_result_t<Function>;
        auto task = std::make_shared<std::packaged_task<Result()>>(std::forward<Function>(function));
        std::future<Result> future = task->get_future();
        {
            std::unique_lock lock(mutex_);
            not_full_.wait(lock, [this] { return stopping_ || tasks_.size() < queue_capacity_; });
            if (stopping_) throw std::runtime_error("I/O worker pool is stopping");
            tasks_.emplace([task] { (*task)(); });
        }
        condition_.notify_one();
        return future;
    }

private:
    void stop() noexcept {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        condition_.notify_all();
        not_full_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
    }

    void worker_loop() noexcept {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                condition_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            not_full_.notify_one();
            try { task(); } catch (...) { /* packaged_task stores task exceptions */ }
        }
    }

    std::mutex mutex_;
    std::condition_variable condition_;
    std::condition_variable not_full_;
    std::queue<std::function<void()>> tasks_;
    std::vector<std::thread> workers_;
    std::size_t queue_capacity_{0};
    bool stopping_{false};
};

void pread_exact(int fd, void* destination, std::size_t bytes, std::uint64_t offset) {
    auto* output = static_cast<std::byte*>(destination);
    std::size_t completed = 0;
    constexpr std::size_t max_chunk = static_cast<std::size_t>(std::numeric_limits<ssize_t>::max());
    while (completed < bytes) {
        const std::uint64_t current_offset = checked_add(offset, static_cast<std::uint64_t>(completed), "pread offset");
        if (current_offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
            throw std::overflow_error("pread offset exceeds platform file-offset range");
        }
        const std::size_t chunk = std::min(bytes - completed, max_chunk);
        const ssize_t read_bytes = ::pread(fd, output + completed, chunk, static_cast<off_t>(current_offset));
        if (read_bytes < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "pread disk index section");
        }
        if (read_bytes == 0) throw std::runtime_error("unexpected end of disk index during asynchronous read");
        completed += static_cast<std::size_t>(read_bytes);
    }
}
#endif

#if defined(__linux__)
struct VectorReadRequest {
    std::uint64_t offset{};
    float* destination{};
    std::uint32_t byte_count{};
};

// Minimal raw-syscall io_uring reader. One ring is retained per calling thread,
// avoiding setup/teardown for every query. Requests are issued in bounded batches.
class IoUringReader {
public:
    IoUringReader() {
        io_uring_params params{};
        ring_fd_ = static_cast<int>(::syscall(SYS_io_uring_setup, kEntries, &params));
        if (ring_fd_ < 0) {
            throw std::system_error(errno, std::generic_category(),
                                    "io_uring_setup (kernel or WSL policy may disable io_uring)");
        }

        sq_ring_size_ = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_ring_size_ = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        if ((params.features & IORING_FEAT_SINGLE_MMAP) != 0U) {
            sq_ring_size_ = std::max(sq_ring_size_, cq_ring_size_);
            sq_ring_ = ::mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
            if (sq_ring_ == MAP_FAILED) fail_setup("mmap io_uring shared ring");
            cq_ring_ = sq_ring_;
        } else {
            sq_ring_ = ::mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
            if (sq_ring_ == MAP_FAILED) fail_setup("mmap io_uring submission ring");
            cq_ring_ = ::mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ == MAP_FAILED) fail_setup("mmap io_uring completion ring");
        }

        sqes_size_ = params.sq_entries * sizeof(io_uring_sqe);
        sqes_ = static_cast<io_uring_sqe*>(::mmap(
            nullptr, sqes_size_, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            fail_setup("mmap io_uring submission queue entries");
        }

        sq_head_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(sq_ring_) + params.sq_off.head);
        sq_tail_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(sq_ring_) + params.sq_off.tail);
        sq_mask_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(sq_ring_) + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(sq_ring_) + params.sq_off.array);
        cq_head_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(cq_ring_) + params.cq_off.head);
        cq_tail_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(cq_ring_) + params.cq_off.tail);
        cq_mask_ = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(cq_ring_) + params.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(static_cast<std::byte*>(cq_ring_) + params.cq_off.cqes);
        sq_entries_ = params.sq_entries;
    }

    IoUringReader(const IoUringReader&) = delete;
    IoUringReader& operator=(const IoUringReader&) = delete;

    ~IoUringReader() { release(); }

    void read_batch(int source_fd, std::span<const VectorReadRequest> requests) {
        if (source_fd < 0) throw std::invalid_argument("io_uring source file descriptor is invalid");
        std::size_t completed_total = 0;
        while (completed_total < requests.size()) {
            const std::size_t count = std::min<std::size_t>(sq_entries_, requests.size() - completed_total);
            const std::uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            std::uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            const std::uint32_t available = sq_entries_ - (tail - head);
            if (available < count) {
                throw std::runtime_error("io_uring submission queue unexpectedly lacks capacity");
            }

            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t request_index = completed_total + i;
                const VectorReadRequest& request = requests[request_index];
                if (request.destination == nullptr || request.byte_count == 0U ||
                    request.offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
                    throw std::invalid_argument("invalid io_uring vector read request");
                }
                const std::uint32_t slot = tail & *sq_mask_;
                io_uring_sqe& sqe = sqes_[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = source_fd;
                sqe.off = request.offset;
                sqe.addr = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(request.destination));
                sqe.len = request.byte_count;
                sqe.user_data = static_cast<std::uint64_t>(i);
                sq_array_[slot] = slot;
                ++tail;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

            int enter_result = static_cast<int>(::syscall(
                SYS_io_uring_enter, ring_fd_, static_cast<unsigned>(count),
                static_cast<unsigned>(count), IORING_ENTER_GETEVENTS, nullptr, 0));
            if (enter_result < 0 && errno == EINTR) {
                do {
                    enter_result = static_cast<int>(::syscall(
                        SYS_io_uring_enter, ring_fd_, 0U, static_cast<unsigned>(count),
                        IORING_ENTER_GETEVENTS, nullptr, 0));
                } while (enter_result < 0 && errno == EINTR);
            }
            if (enter_result < 0) {
                throw std::system_error(errno, std::generic_category(), "io_uring_enter submit/wait");
            }

            std::size_t batch_completed = 0;
            while (batch_completed < count) {
                std::uint32_t cq_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
                const std::uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                while (cq_head != cq_tail) {
                    const io_uring_cqe& cqe = cqes_[cq_head & *cq_mask_];
                    if (cqe.user_data >= count) {
                        throw std::runtime_error("io_uring returned an unknown completion token");
                    }
                    const VectorReadRequest& request = requests[completed_total +
                        static_cast<std::size_t>(cqe.user_data)];
                    if (cqe.res < 0) {
                        throw std::system_error(-cqe.res, std::generic_category(), "io_uring vector read");
                    }
                    if (static_cast<std::uint32_t>(cqe.res) != request.byte_count) {
                        throw std::runtime_error("io_uring returned a short vector read");
                    }
                    ++batch_completed;
                    ++cq_head;
                }
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
                if (batch_completed < count) {
                    int wait_result;
                    do {
                        wait_result = static_cast<int>(::syscall(
                            SYS_io_uring_enter, ring_fd_, 0U,
                            static_cast<unsigned>(count - batch_completed),
                            IORING_ENTER_GETEVENTS, nullptr, 0));
                    } while (wait_result < 0 && errno == EINTR);
                    if (wait_result < 0) {
                        throw std::system_error(errno, std::generic_category(), "io_uring_enter wait");
                    }
                }
            }
            completed_total += count;
        }
    }

private:
    [[noreturn]] void fail_setup(const char* operation) {
        const int error = errno;
        release();
        throw std::system_error(error, std::generic_category(), operation);
    }

    void release() noexcept {
        const bool rings_share_mapping = cq_ring_ == sq_ring_;
        if (sqes_ != nullptr && sqes_ != MAP_FAILED) {
            (void)::munmap(sqes_, sqes_size_);
            sqes_ = nullptr;
        }
        if (sq_ring_ != nullptr && sq_ring_ != MAP_FAILED) {
            (void)::munmap(sq_ring_, sq_ring_size_);
            sq_ring_ = nullptr;
        }
        if (!rings_share_mapping && cq_ring_ != nullptr && cq_ring_ != MAP_FAILED) {
            (void)::munmap(cq_ring_, cq_ring_size_);
        }
        cq_ring_ = nullptr;
        if (ring_fd_ >= 0) {
            (void)::close(ring_fd_);
            ring_fd_ = -1;
        }
    }

    static constexpr unsigned kEntries = 128U;
    int ring_fd_{-1};
    void* sq_ring_{MAP_FAILED};
    void* cq_ring_{MAP_FAILED};
    std::size_t sq_ring_size_{0};
    std::size_t cq_ring_size_{0};
    io_uring_sqe* sqes_{nullptr};
    std::size_t sqes_size_{0};
    std::uint32_t sq_entries_{0};
    std::uint32_t* sq_head_{nullptr};
    std::uint32_t* sq_tail_{nullptr};
    std::uint32_t* sq_mask_{nullptr};
    std::uint32_t* sq_array_{nullptr};
    std::uint32_t* cq_head_{nullptr};
    std::uint32_t* cq_tail_{nullptr};
    std::uint32_t* cq_mask_{nullptr};
    io_uring_cqe* cqes_{nullptr};
};

IoUringReader& thread_local_io_uring_reader() {
    thread_local IoUringReader reader;
    return reader;
}
#endif

} // namespace

struct DiskVamanaIndex::Mapping {
    std::vector<std::byte> owned;
    const std::byte* base{};
    std::size_t length{};
    DiskHeader header{};
    std::unique_ptr<ProductQuantizer> pq;
#if defined(__unix__) || defined(__APPLE__)
    void* mapped{MAP_FAILED};
    int fd{-1};
    std::unique_ptr<IoThreadPool> io_pool;
#endif

    ~Mapping() {
#if defined(__unix__) || defined(__APPLE__)
        // Stop workers before unmapping or closing the descriptor they use.
        io_pool.reset();
        if (mapped != MAP_FAILED && mapped != nullptr) {
            (void)::munmap(mapped, length);
        }
        if (fd >= 0) (void)::close(fd);
#endif
    }

    [[nodiscard]] const std::uint64_t* ids() const noexcept {
        return reinterpret_cast<const std::uint64_t*>(base + header.ids_offset);
    }
    [[nodiscard]] const float* vectors() const noexcept {
        return reinterpret_cast<const float*>(base + header.vectors_offset);
    }
    [[nodiscard]] const float* norms() const noexcept {
        return reinterpret_cast<const float*>(base + header.norms_offset);
    }
    [[nodiscard]] const std::uint64_t* offsets() const noexcept {
        return reinterpret_cast<const std::uint64_t*>(base + header.offsets_offset);
    }
    [[nodiscard]] const std::uint32_t* neighbors() const noexcept {
        return reinterpret_cast<const std::uint32_t*>(base + header.neighbors_offset);
    }
    [[nodiscard]] const std::uint8_t* pq_codes() const noexcept {
        return header.pq_subquantizers == 0 ? nullptr :
            reinterpret_cast<const std::uint8_t*>(base + header.pq_codes_offset);
    }
    [[nodiscard]] const float* pq_codebooks() const noexcept {
        return header.pq_subquantizers == 0 ? nullptr :
            reinterpret_cast<const float*>(base + header.pq_codebooks_offset);
    }
};

DiskVamanaIndex::DiskVamanaIndex() noexcept = default;
DiskVamanaIndex::~DiskVamanaIndex() = default;
DiskVamanaIndex::DiskVamanaIndex(std::unique_ptr<Mapping> mapping) noexcept
    : mapping_(std::move(mapping)) {}
DiskVamanaIndex::DiskVamanaIndex(DiskVamanaIndex&&) noexcept = default;
DiskVamanaIndex& DiskVamanaIndex::operator=(DiskVamanaIndex&&) noexcept = default;

void DiskVamanaIndex::save(const VamanaIndex& index, const std::filesystem::path& path) {
    save_impl(index, path, nullptr, {});
}

void DiskVamanaIndex::save_pq(const VamanaIndex& index,
                              const std::filesystem::path& path,
                              std::size_t subquantizers,
                              std::size_t centroids,
                              std::size_t iterations,
                              std::uint32_t seed) {
    if (!index.built_) throw std::logic_error("cannot persist a graph that has not been built");
    if (subquantizers == 0 || index.dimension_ % subquantizers != 0) {
        throw std::invalid_argument("PQ subquantizers must be positive and divide the vector dimension");
    }
    if (centroids < 2 || centroids > 256) {
        throw std::invalid_argument("PQ centroids must be between 2 and 256");
    }
    if (iterations == 0) throw std::invalid_argument("PQ training iterations must be positive");

    // Training on every row is wasteful at scale. Use a deterministic uniform
    // sample of at most 100k rows, while encoding every row after training.
    constexpr std::size_t kMaxTrainingRows = 100'000;
    const std::size_t rows = index.ids_.size();
    const std::size_t sample_rows = std::min(rows, kMaxTrainingRows);
    if (sample_rows < centroids) {
        throw std::invalid_argument("PQ training sample must contain at least as many rows as centroids");
    }
    std::vector<float> training;
    training.reserve(sample_rows * index.dimension_);
    for (std::size_t sample = 0; sample < sample_rows; ++sample) {
        const std::size_t row = (sample * rows) / sample_rows;
        const float* begin = index.vectors_.data() + row * index.dimension_;
        training.insert(training.end(), begin, begin + index.dimension_);
    }

    ProductQuantizer pq(index.dimension_, subquantizers, centroids);
    pq.train(training, iterations, seed);
    if (rows > std::numeric_limits<std::size_t>::max() / subquantizers) {
        throw std::length_error("PQ code array exceeds addressable size");
    }
    std::vector<std::uint8_t> codes(rows * subquantizers);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto code = pq.encode(std::span<const float>(
            index.vectors_.data() + row * index.dimension_, index.dimension_));
        std::copy(code.begin(), code.end(), codes.begin() +
                  static_cast<std::ptrdiff_t>(row * subquantizers));
    }
    save_impl(index, path, &pq, codes);
}

void DiskVamanaIndex::save_impl(const VamanaIndex& index,
                                const std::filesystem::path& path,
                                const ProductQuantizer* pq,
                                std::span<const std::uint8_t> codes) {
    if (!index.built_) throw std::logic_error("cannot persist a graph that has not been built");
    if (std::endian::native != std::endian::little) {
        throw std::runtime_error("VectorForge disk format currently requires a little-endian host");
    }
    if (path.empty()) throw std::invalid_argument("disk index path cannot be empty");

    const std::uint64_t rows = static_cast<std::uint64_t>(index.ids_.size());
    const std::uint64_t dimension = static_cast<std::uint64_t>(index.dimension_);
    const std::uint64_t edges = [&] {
        std::uint64_t total = 0;
        for (const auto& list : index.graph_) {
            total = checked_add(total, static_cast<std::uint64_t>(list.size()), "edge count");
        }
        return total;
    }();

    const std::size_t pq_m = pq == nullptr ? 0 : pq->subquantizers();
    const std::size_t pq_k = pq == nullptr ? 0 : pq->centroids();
    if (pq != nullptr) {
        if (pq_m > std::numeric_limits<std::uint32_t>::max() ||
            pq_k > std::numeric_limits<std::uint32_t>::max() ||
            index.ids_.size() > std::numeric_limits<std::size_t>::max() / pq_m ||
            !pq->trained() || pq->dimension() != index.dimension_ ||
            codes.size() != index.ids_.size() * pq_m) {
            throw std::invalid_argument("PQ metadata or encoded rows do not match graph");
        }
    }

    std::vector<std::uint64_t> offsets(index.ids_.size() + 1, 0);
    std::vector<std::uint32_t> neighbors;
    if (edges > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("graph edge count exceeds addressable memory");
    }
    neighbors.reserve(static_cast<std::size_t>(edges));
    for (std::size_t row = 0; row < index.graph_.size(); ++row) {
        for (const std::uint32_t neighbor : index.graph_[row]) {
            if (neighbor >= rows || neighbor == row) {
                throw std::runtime_error("graph contains an invalid adjacency entry");
            }
            neighbors.push_back(neighbor);
        }
        offsets[row + 1] = static_cast<std::uint64_t>(neighbors.size());
    }

    DiskHeader header{};
    std::copy(kMagic.begin(), kMagic.end(), header.magic);
    header.version = kFormatVersion;
    header.metric = static_cast<std::uint32_t>(index.metric_);
    header.dimension = dimension;
    header.rows = rows;
    header.entrypoint = static_cast<std::uint64_t>(index.entrypoint_);
    header.max_degree = static_cast<std::uint64_t>(index.max_degree_);
    header.edges = edges;
    header.pq_subquantizers = static_cast<std::uint32_t>(pq_m);
    header.pq_centroids = static_cast<std::uint32_t>(pq_k);

    std::uint64_t cursor = kHeaderBytes;
    header.ids_offset = align_up(cursor);
    cursor = checked_add(header.ids_offset,
        checked_mul(rows, sizeof(std::uint64_t), "ID bytes"), "after IDs");
    header.vectors_offset = align_up(cursor);
    const std::uint64_t vector_count = checked_mul(rows, dimension, "vector element count");
    cursor = checked_add(header.vectors_offset,
        checked_mul(vector_count, sizeof(float), "vector bytes"), "after vectors");
    header.norms_offset = align_up(cursor);
    cursor = checked_add(header.norms_offset,
        checked_mul(rows, sizeof(float), "norm bytes"), "after norms");
    header.offsets_offset = align_up(cursor);
    cursor = checked_add(header.offsets_offset,
        checked_mul(rows + 1, sizeof(std::uint64_t), "adjacency offset bytes"), "after offsets");
    header.neighbors_offset = align_up(cursor);
    cursor = checked_add(header.neighbors_offset,
        checked_mul(edges, sizeof(std::uint32_t), "neighbor bytes"), "after neighbors");
    if (pq != nullptr) {
        header.pq_codes_offset = align_up(cursor);
        cursor = checked_add(header.pq_codes_offset,
            checked_mul(rows, static_cast<std::uint64_t>(pq_m), "PQ code bytes"), "after PQ codes");
        header.pq_codebooks_offset = align_up(cursor);
        const std::uint64_t codebook_values = checked_mul(
            checked_mul(static_cast<std::uint64_t>(pq_m), static_cast<std::uint64_t>(pq_k), "PQ codebook count"),
            static_cast<std::uint64_t>(pq->subdimension()), "PQ codebook values");
        cursor = checked_add(header.pq_codebooks_offset,
            checked_mul(codebook_values, sizeof(float), "PQ codebook bytes"), "after PQ codebooks");
    }
    header.file_size = cursor;
    header.checksum = checksum_header(header);

    std::filesystem::path temporary = path;
    temporary += ".tmp";
    if (const auto parent = path.parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);

    try {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot create temporary disk index file: " + temporary.string());
        output.write(reinterpret_cast<const char*>(&header), static_cast<std::streamsize>(sizeof(header)));
        if (!output) throw std::runtime_error("failed to write disk index header");
        std::uint64_t position = sizeof(header);
        write_section(output, position, header.ids_offset, index.ids_.data(), index.ids_.size());
        write_section(output, position, header.vectors_offset, index.vectors_.data(), index.vectors_.size());
        write_section(output, position, header.norms_offset, index.norms_.data(), index.norms_.size());
        write_section(output, position, header.offsets_offset, offsets.data(), offsets.size());
        write_section(output, position, header.neighbors_offset, neighbors.data(), neighbors.size());
        if (pq != nullptr) {
            write_section(output, position, header.pq_codes_offset, codes.data(), codes.size());
            write_section(output, position, header.pq_codebooks_offset,
                          pq->codebooks().data(), pq->codebooks().size());
        }
        output.flush();
        if (!output) throw std::runtime_error("failed to flush disk index file");
        output.close();
        if (!output) throw std::runtime_error("failed to close disk index file");
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}


std::uint64_t DiskVamanaIndex::save_streaming_memory_bytes(const DiskIndexLayout& layout, std::size_t chunk_rows,
                                                            std::size_t write_buffer_bytes) {
    const std::uint64_t chunk = std::max<std::size_t>(chunk_rows, 1);
    return chunk * (sizeof(std::uint64_t) + 2 * sizeof(float) + layout.dimension * sizeof(float)) +
           layout.max_degree * sizeof(std::uint32_t) + std::max<std::size_t>(write_buffer_bytes, 4096);
}

void DiskIndexRowSource::read_degrees(std::size_t begin, std::span<std::uint32_t> out) {
    std::vector<std::uint32_t> scratch(4096);
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (;;) {
            try {
                out[i] = static_cast<std::uint32_t>(read_neighbors(begin + i, scratch));
                break;
            } catch (const std::out_of_range&) {
                scratch.resize(scratch.size() * 2);
            }
        }
    }
}

StreamedFile DiskVamanaIndex::save_streaming(const DiskIndexLayout& layout,
                                     DiskIndexRowSource& source,
                                     const std::filesystem::path& path,
                                     std::size_t chunk_rows,
                                     bool replace_existing,
                                     std::size_t write_buffer_bytes) {
    if (std::endian::native != std::endian::little) {
        throw std::runtime_error("VectorForge disk format currently requires a little-endian host");
    }
    if (path.empty()) throw std::invalid_argument("disk index path cannot be empty");
    if (layout.rows == 0 || layout.dimension == 0 || layout.max_degree < 4 ||
        layout.rows > std::numeric_limits<std::uint32_t>::max() || layout.entrypoint >= layout.rows ||
        (layout.metric != Metric::l2 && layout.metric != Metric::cosine)) {
        throw std::invalid_argument("invalid streaming disk index layout");
    }
    chunk_rows = std::max<std::size_t>(chunk_rows, 1);
    const std::uint64_t rows = layout.rows;
    const std::uint64_t dimension = layout.dimension;
    std::vector<std::uint32_t> neighbor_buffer(layout.max_degree);

    // Edge count (needed for the header): from the layout if the caller knows
    // it, otherwise from one pass over the degrees.
    std::vector<std::uint32_t> degrees(chunk_rows);
    std::uint64_t edges = layout.edges;
    if (edges == 0) {
        for (std::size_t begin = 0; begin < layout.rows; begin += chunk_rows) {
            const std::size_t count = std::min(chunk_rows, layout.rows - begin);
            source.read_degrees(begin, std::span<std::uint32_t>(degrees.data(), count));
            for (std::size_t i = 0; i < count; ++i) {
                if (degrees[i] > layout.max_degree) throw std::runtime_error("streamed row exceeds max_degree");
                edges = checked_add(edges, degrees[i], "edge count");
            }
        }
    }

    DiskHeader header{};
    std::copy(kMagic.begin(), kMagic.end(), header.magic);
    header.version = kFormatVersion;
    header.metric = static_cast<std::uint32_t>(layout.metric);
    header.dimension = dimension;
    header.rows = rows;
    header.entrypoint = layout.entrypoint;
    header.max_degree = layout.max_degree;
    header.edges = edges;
    std::uint64_t cursor = kHeaderBytes;
    header.ids_offset = align_up(cursor);
    cursor = checked_add(header.ids_offset, checked_mul(rows, sizeof(std::uint64_t), "ID bytes"), "after IDs");
    header.vectors_offset = align_up(cursor);
    cursor = checked_add(header.vectors_offset,
        checked_mul(checked_mul(rows, dimension, "vector element count"), sizeof(float), "vector bytes"), "after vectors");
    header.norms_offset = align_up(cursor);
    cursor = checked_add(header.norms_offset, checked_mul(rows, sizeof(float), "norm bytes"), "after norms");
    header.offsets_offset = align_up(cursor);
    cursor = checked_add(header.offsets_offset, checked_mul(rows + 1, sizeof(std::uint64_t), "adjacency offset bytes"), "after offsets");
    header.neighbors_offset = align_up(cursor);
    cursor = checked_add(header.neighbors_offset, checked_mul(edges, sizeof(std::uint32_t), "neighbor bytes"), "after neighbors");
    header.file_size = cursor;
    header.checksum = checksum_header(header);

    if (const auto parent = path.parent_path(); !parent.empty()) std::filesystem::create_directories(parent);
    std::filesystem::path temporary = path;
    temporary += ".tmp-" + std::to_string(::getpid());
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    try {
        io::BufferedWriter out(io::File::create_exclusive(temporary), write_buffer_bytes);
        std::uint64_t position = 0;
        const auto pad_to = [&](std::uint64_t target) {
            static constexpr std::array<char, 64> zeros{};
            while (position < target) {
                const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(zeros.size(), target - position));
                out.write(zeros.data(), count);
                position += count;
            }
        };
        out.write(&header, sizeof(header));
        position = sizeof(header);

        pad_to(header.ids_offset);
        {
            std::vector<std::uint64_t> ids(chunk_rows);
            for (std::size_t begin = 0; begin < layout.rows; begin += chunk_rows) {
                const std::size_t count = std::min(chunk_rows, layout.rows - begin);
                source.read_ids(begin, std::span<std::uint64_t>(ids.data(), count));
                out.write(ids.data(), count * sizeof(std::uint64_t));
                position += count * sizeof(std::uint64_t);
            }
        }
        pad_to(header.vectors_offset);
        {
            std::vector<float> vectors(chunk_rows * layout.dimension);
            for (std::size_t begin = 0; begin < layout.rows; begin += chunk_rows) {
                const std::size_t count = std::min(chunk_rows, layout.rows - begin);
                source.read_vectors(begin, count, std::span<float>(vectors.data(), count * layout.dimension));
                out.write(vectors.data(), count * layout.dimension * sizeof(float));
                position += count * layout.dimension * sizeof(float);
            }
        }
        pad_to(header.norms_offset);
        {
            std::vector<float> norms(chunk_rows);
            for (std::size_t begin = 0; begin < layout.rows; begin += chunk_rows) {
                const std::size_t count = std::min(chunk_rows, layout.rows - begin);
                source.read_norms(begin, std::span<float>(norms.data(), count));
                out.write(norms.data(), count * sizeof(float));
                position += count * sizeof(float);
            }
        }
        pad_to(header.offsets_offset);
        {
            std::uint64_t running = 0;
            out.write_value(running);
            for (std::size_t begin = 0; begin < layout.rows; begin += chunk_rows) {
                const std::size_t count = std::min(chunk_rows, layout.rows - begin);
                source.read_degrees(begin, std::span<std::uint32_t>(degrees.data(), count));
                for (std::size_t i = 0; i < count; ++i) {
                    if (degrees[i] > layout.max_degree) throw std::runtime_error("streamed row exceeds max_degree");
                    running += degrees[i];
                    out.write_value(running);
                }
            }
            position += (rows + 1) * sizeof(std::uint64_t);
            if (running != edges) throw std::runtime_error("streamed adjacency changed between passes");
        }
        pad_to(header.neighbors_offset);
        std::uint64_t written_edges = 0;
        for (std::size_t row = 0; row < layout.rows; ++row) {
            const std::size_t degree = source.read_neighbors(row, neighbor_buffer);
            written_edges += degree;
            for (std::size_t i = 0; i < degree; ++i) {
                if (neighbor_buffer[i] >= rows || neighbor_buffer[i] == row) {
                    throw std::runtime_error("streamed graph contains an invalid adjacency entry");
                }
            }
            out.write(neighbor_buffer.data(), degree * sizeof(std::uint32_t));
            position += degree * sizeof(std::uint32_t);
        }
        if (written_edges != edges) throw std::runtime_error("streamed adjacency does not match its degrees");
        if (position != header.file_size) throw std::logic_error("streamed disk index size mismatch");
        StreamedFile result;
        result.bytes = out.bytes_written();
        result.crc32c = out.finish(true);
        io::publish_file(temporary, path, replace_existing);
        return result;
    } catch (...) {
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

DiskVamanaIndex DiskVamanaIndex::open(const std::filesystem::path& path, std::size_t io_threads) {
    if (std::endian::native != std::endian::little) {
        throw std::runtime_error("VectorForge disk format currently requires a little-endian host");
    }
    if (path.empty()) throw std::invalid_argument("disk index path cannot be empty");
#if defined(__unix__) || defined(__APPLE__)
    if (io_threads == 0 || io_threads > 64) {
        throw std::invalid_argument("io_threads must be between 1 and 64");
    }
#else
    (void)io_threads;
#endif
    auto mapping = std::make_unique<Mapping>();

#if defined(__unix__) || defined(__APPLE__)
    mapping->fd = ::open(path.c_str(), O_RDONLY);
    if (mapping->fd < 0) throw std::runtime_error("cannot open disk index file: " + path.string());
    struct stat status {};
    if (::fstat(mapping->fd, &status) != 0) {
        throw std::system_error(errno, std::generic_category(), "cannot stat disk index file");
    }
    if (status.st_size < 0 || static_cast<std::uintmax_t>(status.st_size) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("disk index file is too large for this process");
    }
    mapping->length = static_cast<std::size_t>(status.st_size);
    if (mapping->length < sizeof(DiskHeader)) {
        throw std::runtime_error("disk index file is truncated (missing header)");
    }
    mapping->mapped = ::mmap(nullptr, mapping->length, PROT_READ, MAP_SHARED, mapping->fd, 0);
    const int map_errno = errno;
    if (mapping->mapped == MAP_FAILED) {
        throw std::runtime_error("failed to mmap disk index file (errno " + std::to_string(map_errno) + ")");
    }
    mapping->base = static_cast<const std::byte*>(mapping->mapped);
#if defined(MADV_RANDOM)
    (void)::madvise(mapping->mapped, mapping->length, MADV_RANDOM);
#endif
#else
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open disk index file: " + path.string());
    const auto end = input.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("disk index file is too large for this process");
    }
    mapping->length = static_cast<std::size_t>(end);
    if (mapping->length < sizeof(DiskHeader)) throw std::runtime_error("disk index file is truncated (missing header)");
    mapping->owned.resize(mapping->length);
    input.seekg(0);
    input.read(reinterpret_cast<char*>(mapping->owned.data()), static_cast<std::streamsize>(mapping->length));
    if (!input) throw std::runtime_error("failed to read disk index file");
    mapping->base = mapping->owned.data();
#endif

    std::memcpy(&mapping->header, mapping->base, sizeof(DiskHeader));
    const DiskHeader& header = mapping->header;
    if (!std::equal(kMagic.begin(), kMagic.end(), header.magic)) {
        throw std::runtime_error("invalid disk index magic");
    }
    if (header.version != kFormatVersion) throw std::runtime_error("unsupported disk index format version");
    if (header.metric > static_cast<std::uint32_t>(Metric::cosine)) {
        throw std::runtime_error("disk index contains an unsupported metric");
    }
    const std::uint64_t stored_checksum = header.checksum;
    if (checksum_header(header) != stored_checksum) throw std::runtime_error("disk index header checksum mismatch");
    if (header.dimension == 0 || header.rows == 0 || header.rows > std::numeric_limits<std::uint32_t>::max() ||
        header.entrypoint >= header.rows || header.max_degree < 4 ||
        header.max_degree > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("disk index metadata is outside supported limits");
    }
    if (header.rows > std::numeric_limits<std::uint64_t>::max() / header.max_degree ||
        header.edges > header.rows * header.max_degree) {
        throw std::runtime_error("disk index edge count is invalid");
    }

    std::uint64_t cursor = kHeaderBytes;
    const auto expected_ids = align_up(cursor);
    cursor = checked_add(expected_ids, checked_mul(header.rows, sizeof(std::uint64_t), "ID bytes"), "after IDs");
    const auto expected_vectors = align_up(cursor);
    const auto vector_count = checked_mul(header.rows, header.dimension, "vector element count");
    cursor = checked_add(expected_vectors, checked_mul(vector_count, sizeof(float), "vector bytes"), "after vectors");
    const auto expected_norms = align_up(cursor);
    cursor = checked_add(expected_norms, checked_mul(header.rows, sizeof(float), "norm bytes"), "after norms");
    const auto expected_offsets = align_up(cursor);
    cursor = checked_add(expected_offsets, checked_mul(header.rows + 1, sizeof(std::uint64_t), "offset bytes"), "after offsets");
    const auto expected_neighbors = align_up(cursor);
    cursor = checked_add(expected_neighbors, checked_mul(header.edges, sizeof(std::uint32_t), "neighbor bytes"), "after neighbors");

    std::uint64_t expected_pq_codes = 0;
    std::uint64_t expected_pq_codebooks = 0;
    if (header.pq_subquantizers == 0) {
        if (header.pq_centroids != 0 || header.pq_codes_offset != 0 || header.pq_codebooks_offset != 0) {
            throw std::runtime_error("disk index has inconsistent disabled PQ metadata");
        }
    } else {
        if (header.pq_centroids < 2 || header.pq_centroids > 256 ||
            header.dimension % header.pq_subquantizers != 0) {
            throw std::runtime_error("disk index contains invalid PQ dimensions");
        }
        expected_pq_codes = align_up(cursor);
        cursor = checked_add(expected_pq_codes,
            checked_mul(header.rows, header.pq_subquantizers, "PQ code bytes"), "after PQ codes");
        expected_pq_codebooks = align_up(cursor);
        const std::uint64_t codebook_values = checked_mul(
            checked_mul(header.pq_subquantizers, header.pq_centroids, "PQ codebook count"),
            header.dimension / header.pq_subquantizers, "PQ codebook values");
        cursor = checked_add(expected_pq_codebooks,
            checked_mul(codebook_values, sizeof(float), "PQ codebook bytes"), "after PQ codebooks");
    }

    if (header.ids_offset != expected_ids || header.vectors_offset != expected_vectors ||
        header.norms_offset != expected_norms || header.offsets_offset != expected_offsets ||
        header.neighbors_offset != expected_neighbors ||
        header.pq_codes_offset != expected_pq_codes ||
        header.pq_codebooks_offset != expected_pq_codebooks ||
        header.file_size != cursor || header.file_size != mapping->length) {
        throw std::runtime_error("disk index section offsets or file size are invalid");
    }
    if (header.dimension > std::numeric_limits<std::size_t>::max() ||
        header.rows > std::numeric_limits<std::size_t>::max() ||
        header.edges > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("disk index metadata exceeds addressable size");
    }

    // Opening a very large mapped index must not scan O(V + E) payload pages.
    // Structural offsets are validated here; payload integrity is available
    // explicitly through validate_full(), and traversed rows are checked on use.
    if (header.pq_subquantizers != 0) {
        const std::size_t dimension = static_cast<std::size_t>(header.dimension);
        mapping->pq = std::make_unique<ProductQuantizer>(
            dimension, static_cast<std::size_t>(header.pq_subquantizers),
            static_cast<std::size_t>(header.pq_centroids));
        const std::uint64_t codebook_values =
            static_cast<std::uint64_t>(header.pq_subquantizers) * header.pq_centroids *
            (header.dimension / header.pq_subquantizers);
        mapping->pq->load_codebooks(std::span<const float>(
            mapping->pq_codebooks(), static_cast<std::size_t>(codebook_values)));
        // PQ code IDs are checked lazily when touched by search. A full scan of
        // all codes at open would fault every code page into the page cache.
    }
#if defined(__unix__) || defined(__APPLE__)
    mapping->io_pool = std::make_unique<IoThreadPool>(io_threads);
#endif
    return DiskVamanaIndex(std::move(mapping));
}

void DiskVamanaIndex::validate_full() const {
    if (!mapping_) throw std::logic_error("disk index is not open");
    const auto& header = mapping_->header;
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const std::size_t dimension = static_cast<std::size_t>(header.dimension);
    const std::size_t edges = static_cast<std::size_t>(header.edges);
    const auto* vectors = mapping_->vectors();
    const auto* norms = mapping_->norms();
    const auto* offsets = mapping_->offsets();
    const auto* neighbors = mapping_->neighbors();

    if (offsets[0] != 0 || offsets[rows] != edges) {
        throw std::runtime_error("disk index adjacency offsets are invalid");
    }
    for (std::size_t row = 0; row < rows; ++row) {
        const std::uint64_t begin = offsets[row];
        const std::uint64_t end = offsets[row + 1U];
        if (end < begin || end > header.edges || end - begin > header.max_degree) {
            throw std::runtime_error("disk index adjacency offsets are not monotonic or exceed degree");
        }
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const std::uint32_t neighbor = neighbors[static_cast<std::size_t>(edge)];
            if (neighbor >= rows || neighbor == row) {
                throw std::runtime_error("disk index contains an invalid adjacency entry");
            }
        }
        if (!std::isfinite(norms[row]) || norms[row] < 0.0F) {
            throw std::runtime_error("disk index contains an invalid vector norm");
        }
    }
    for (std::size_t i = 0; i < rows * dimension; ++i) {
        if (!std::isfinite(vectors[i])) {
            throw std::runtime_error("disk index contains a non-finite vector value");
        }
    }
    if (mapping_->pq) {
        const std::size_t m_count = static_cast<std::size_t>(header.pq_subquantizers);
        const std::size_t centroid_count = static_cast<std::size_t>(header.pq_centroids);
        const auto* codes = mapping_->pq_codes();
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t m = 0; m < m_count; ++m) {
                if (codes[row * m_count + m] >= centroid_count) {
                    throw std::runtime_error("disk index contains an invalid PQ code");
                }
            }
        }
    }
}

std::vector<SearchResult> DiskVamanaIndex::search(std::span<const float> query,
                                                   std::size_t top_k,
                                                   std::size_t search_list) const {
    if (!mapping_) throw std::logic_error("disk index is not open");
    const auto& header = mapping_->header;
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const std::size_t dimension = static_cast<std::size_t>(header.dimension);
    if (query.size() != dimension) throw std::invalid_argument("query dimension does not match disk index dimension");
    for (const float value : query) {
        if (!std::isfinite(value)) throw std::invalid_argument("query cannot contain NaN or infinity");
    }
    if (search_list == 0) throw std::invalid_argument("search_list must be greater than zero");
    if (top_k == 0) return {};

    const auto* ids = mapping_->ids();
    const auto* vectors = mapping_->vectors();
    const auto* norms = mapping_->norms();
    const auto* offsets = mapping_->offsets();
    const auto* neighbors = mapping_->neighbors();
    const Metric metric = static_cast<Metric>(header.metric);

    std::vector<float> normalized_query(query.begin(), query.end());
    float query_norm = 1.0F;
    if (metric == Metric::cosine) {
        double norm_squared = 0.0;
        for (const float value : normalized_query) {
            const double v = static_cast<double>(value);
            norm_squared += v * v;
        }
        if (norm_squared <= 1e-30) {
            query_norm = 0.0F;
        } else {
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            for (float& value : normalized_query) value = static_cast<float>(static_cast<double>(value) * inverse_norm);
        }
    }

    const auto distance_to_row = [&](std::size_t row) -> float {
        const float* candidate = vectors + row * dimension;
        if (metric == Metric::l2) {
            double sum = 0.0;
            for (std::size_t d = 0; d < dimension; ++d) {
                const double delta = static_cast<double>(normalized_query[d]) - static_cast<double>(candidate[d]);
                sum += delta * delta;
            }
            return static_cast<float>(sum);
        }
        if (query_norm == 0.0F && norms[row] == 0.0F) return 0.0F;
        if (query_norm == 0.0F || norms[row] == 0.0F) return 1.0F;
        double dot = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            dot += static_cast<double>(normalized_query[d]) * static_cast<double>(candidate[d]);
        }
        return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
    };

    const std::size_t beam = std::min(std::max(search_list, top_k), rows);
    std::priority_queue<Candidate, std::vector<Candidate>, FrontierMin> frontier(FrontierMin{ids});
    std::priority_queue<Candidate, std::vector<Candidate>, BestMax> best(BestMax{ids});
    VisitedRows visited(rows);

    const auto entry = static_cast<std::size_t>(header.entrypoint);
    const Candidate first{static_cast<std::uint32_t>(entry), distance_to_row(entry)};
    frontier.push(first);
    best.push(first);
    (void)visited.insert(static_cast<std::uint32_t>(entry));

    while (!frontier.empty()) {
        const Candidate current = frontier.top();
        frontier.pop();
        if (beam < rows && best.size() >= beam && current.distance > best.top().distance) break;

        const std::size_t row = current.row;
        const std::uint64_t begin = offsets[row];
        const std::uint64_t end = offsets[row + 1];
        if (end < begin || end > header.edges || end - begin > header.max_degree) {
            throw std::runtime_error("disk index contains an invalid adjacency range");
        }
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const std::uint32_t neighbor = neighbors[static_cast<std::size_t>(edge)];
            if (neighbor >= rows) throw std::runtime_error("disk index contains an out-of-range neighbor");
            const std::size_t neighbor_row = neighbor;
            if (!visited.insert(static_cast<std::uint32_t>(neighbor_row))) continue;
            const Candidate candidate{neighbor, distance_to_row(neighbor_row)};
            const bool worth_expanding = best.size() < beam ||
                candidate.distance < best.top().distance ||
                (candidate.distance == best.top().distance && ids[candidate.row] < ids[best.top().row]);
            if (!worth_expanding) continue;
            frontier.push(candidate);
            best.push(candidate);
            if (best.size() > beam) best.pop();
        }
    }

    std::vector<Candidate> ordered;
    ordered.reserve(best.size());
    while (!best.empty()) {
        ordered.push_back(best.top());
        best.pop();
    }
    std::sort(ordered.begin(), ordered.end(), [ids](const Candidate& a, const Candidate& b) {
        return candidate_better(a, b, ids);
    });

    const std::size_t result_count = std::min(top_k, ordered.size());
    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        results.push_back(SearchResult{ids[ordered[i].row], ordered[i].distance});
    }
    return results;
}

std::vector<DiskVamanaIndex::RowHit> DiskVamanaIndex::search_rows(
    std::span<const float> query, std::size_t top_k, std::size_t search_list,
    const std::function<bool(std::uint32_t)>& accept) const {
    if (!mapping_) throw std::logic_error("disk index is not open");
    const auto& header = mapping_->header;
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const std::size_t dimension = static_cast<std::size_t>(header.dimension);
    if (query.size() != dimension) throw std::invalid_argument("query dimension does not match disk index dimension");
    if (search_list == 0) throw std::invalid_argument("search_list must be greater than zero");
    if (top_k == 0) return {};
    const auto* ids = mapping_->ids();
    const auto* vectors = mapping_->vectors();
    const auto* norms = mapping_->norms();
    const auto* offsets = mapping_->offsets();
    const auto* neighbors = mapping_->neighbors();
    const Metric metric = static_cast<Metric>(header.metric);

    std::vector<float> normalized(query.begin(), query.end());
    float query_norm = 1.0F;
    if (metric == Metric::cosine) {
        double norm_squared = 0.0;
        for (const float value : normalized) norm_squared += static_cast<double>(value) * static_cast<double>(value);
        if (norm_squared <= 1e-30) {
            query_norm = 0.0F;
        } else {
            const double inverse = 1.0 / std::sqrt(norm_squared);
            for (float& value : normalized) value = static_cast<float>(static_cast<double>(value) * inverse);
        }
    }
    const auto distance_to_row = [&](std::size_t row) -> float {
        const float* candidate = vectors + row * dimension;
        if (metric == Metric::l2) {
            double sum = 0.0;
            for (std::size_t d = 0; d < dimension; ++d) {
                const double delta = static_cast<double>(normalized[d]) - static_cast<double>(candidate[d]);
                sum += delta * delta;
            }
            return static_cast<float>(sum);
        }
        if (query_norm == 0.0F && norms[row] == 0.0F) return 0.0F;
        if (query_norm == 0.0F || norms[row] == 0.0F) return 1.0F;
        double dot = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) dot += static_cast<double>(normalized[d]) * static_cast<double>(candidate[d]);
        return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
    };

    // Beam traversal over all rows (accepted or not); `results` keeps the
    // best accepted rows seen.
    const std::size_t beam = std::min(std::max(search_list, top_k), rows);
    std::priority_queue<Candidate, std::vector<Candidate>, FrontierMin> frontier(FrontierMin{ids});
    std::priority_queue<Candidate, std::vector<Candidate>, BestMax> best(BestMax{ids});
    std::priority_queue<Candidate, std::vector<Candidate>, BestMax> results(BestMax{ids});
    VisitedRows visited(rows);
    const auto consider = [&](const Candidate& candidate) {
        if (!accept(candidate.row)) return;
        results.push(candidate);
        if (results.size() > top_k) results.pop();
    };
    const auto entry = static_cast<std::size_t>(header.entrypoint);
    const Candidate first{static_cast<std::uint32_t>(entry), distance_to_row(entry)};
    frontier.push(first);
    best.push(first);
    consider(first);
    (void)visited.insert(static_cast<std::uint32_t>(entry));
    while (!frontier.empty()) {
        const Candidate current = frontier.top();
        frontier.pop();
        if (beam < rows && best.size() >= beam && current.distance > best.top().distance) break;
        const std::uint64_t begin = offsets[current.row];
        const std::uint64_t end = offsets[static_cast<std::size_t>(current.row) + 1];
        if (end < begin || end > header.edges || end - begin > header.max_degree) {
            throw std::runtime_error("disk index contains an invalid adjacency range");
        }
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const std::uint32_t neighbor = neighbors[static_cast<std::size_t>(edge)];
            if (neighbor >= rows) throw std::runtime_error("disk index contains an out-of-range neighbor");
            if (!visited.insert(neighbor)) continue;
            const Candidate candidate{neighbor, distance_to_row(neighbor)};
            const bool worth_expanding = best.size() < beam || candidate.distance < best.top().distance ||
                (candidate.distance == best.top().distance && ids[candidate.row] < ids[best.top().row]);
            if (!worth_expanding) continue;
            frontier.push(candidate);
            best.push(candidate);
            consider(candidate);
            if (best.size() > beam) best.pop();
        }
    }
    std::vector<RowHit> hits;
    hits.reserve(results.size());
    while (!results.empty()) {
        const Candidate c = results.top();
        results.pop();
        hits.push_back(RowHit{c.row, ids[c.row], c.distance});
    }
    std::reverse(hits.begin(), hits.end());
    return hits;
}

void DiskVamanaIndex::read_rows(std::size_t begin, std::size_t count, std::span<std::uint64_t> ids,
                                std::span<float> vectors) const {
    if (!mapping_) throw std::logic_error("disk index is not open");
    const std::size_t rows = static_cast<std::size_t>(mapping_->header.rows);
    const std::size_t dimension = static_cast<std::size_t>(mapping_->header.dimension);
    if (begin > rows || count > rows - begin) throw std::out_of_range("disk index row range is out of range");
    if (!ids.empty()) {
        if (ids.size() != count) throw std::invalid_argument("ids span must have count entries");
        std::memcpy(ids.data(), mapping_->ids() + begin, count * sizeof(std::uint64_t));
    }
    if (!vectors.empty()) {
        if (vectors.size() != count * dimension) throw std::invalid_argument("vectors span must have count * dimension entries");
        std::memcpy(vectors.data(), mapping_->vectors() + begin * dimension, count * dimension * sizeof(float));
    }
}

bool DiskVamanaIndex::has_pq() const noexcept {
    return mapping_ && mapping_->pq != nullptr;
}

std::size_t DiskVamanaIndex::pq_code_size() const noexcept {
    return mapping_ ? static_cast<std::size_t>(mapping_->header.pq_subquantizers) : 0;
}

std::vector<SearchResult> DiskVamanaIndex::search_pq(std::span<const float> query,
                                                       std::size_t top_k,
                                                       std::size_t search_list,
                                                       std::size_t rerank_candidates,
                                                       RerankBackend rerank_backend) const {
    if (!mapping_) throw std::logic_error("disk index is not open");
    if (!mapping_->pq) throw std::logic_error("disk index does not contain PQ codes");

    const auto& header = mapping_->header;
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const std::size_t dimension = static_cast<std::size_t>(header.dimension);
    const std::size_t subquantizers = static_cast<std::size_t>(header.pq_subquantizers);
    const std::size_t centroids = static_cast<std::size_t>(header.pq_centroids);
    if (query.size() != dimension) throw std::invalid_argument("query dimension does not match disk index dimension");
    for (const float value : query) {
        if (!std::isfinite(value)) throw std::invalid_argument("query cannot contain NaN or infinity");
    }
    if (search_list == 0) throw std::invalid_argument("search_list must be greater than zero");
    if (top_k == 0) return {};
    if (rerank_candidates == 0) throw std::invalid_argument("rerank_candidates must be greater than zero");

    const auto* ids = mapping_->ids();
    const auto* vectors = mapping_->vectors();
    const auto* norms = mapping_->norms();
    const auto* offsets = mapping_->offsets();
    const auto* neighbors = mapping_->neighbors();
    const auto* codes = mapping_->pq_codes();
    const Metric metric = static_cast<Metric>(header.metric);

    std::vector<float> normalized_query(query.begin(), query.end());
    float query_norm = 1.0F;
    if (metric == Metric::cosine) {
        double norm_squared = 0.0;
        for (const float value : normalized_query) {
            const double v = static_cast<double>(value);
            norm_squared += v * v;
        }
        if (norm_squared <= 1e-30) {
            query_norm = 0.0F;
        } else {
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            for (float& value : normalized_query) {
                value = static_cast<float>(static_cast<double>(value) * inverse_norm);
            }
        }
    }

    const std::vector<float> distance_table = mapping_->pq->build_l2_distance_table(normalized_query);
    const auto approximate_distance = [&](std::size_t row) -> float {
        if (metric == Metric::cosine) {
            if (query_norm == 0.0F && norms[row] == 0.0F) return 0.0F;
            if (query_norm == 0.0F || norms[row] == 0.0F) return 1.0F;
        }
        double sum = 0.0;
        const std::uint8_t* code = codes + row * subquantizers;
        for (std::size_t m = 0; m < subquantizers; ++m) {
            if (code[m] >= centroids) {
                throw std::runtime_error("disk index contains an invalid PQ code");
            }
            sum += distance_table[m * centroids + code[m]];
        }
        const double value = metric == Metric::cosine ? sum * 0.5 : sum;
        return static_cast<float>(value);
    };
    const auto exact_distance_from = [&](std::size_t row, const float* candidate) -> float {
        if (metric == Metric::l2) {
            double sum = 0.0;
            for (std::size_t d = 0; d < dimension; ++d) {
                const double delta = static_cast<double>(normalized_query[d]) - static_cast<double>(candidate[d]);
                sum += delta * delta;
            }
            return static_cast<float>(sum);
        }
        if (query_norm == 0.0F && norms[row] == 0.0F) return 0.0F;
        if (query_norm == 0.0F || norms[row] == 0.0F) return 1.0F;
        double dot = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            dot += static_cast<double>(normalized_query[d]) * static_cast<double>(candidate[d]);
        }
        return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
    };

    const std::size_t beam = std::min(std::max({search_list, top_k, rerank_candidates}), rows);
    std::priority_queue<Candidate, std::vector<Candidate>, FrontierMin> frontier(FrontierMin{ids});
    std::priority_queue<Candidate, std::vector<Candidate>, BestMax> best(BestMax{ids});
    VisitedRows visited(rows);

    const auto entry = static_cast<std::size_t>(header.entrypoint);
    const Candidate first{static_cast<std::uint32_t>(entry), approximate_distance(entry)};
    frontier.push(first);
    best.push(first);
    (void)visited.insert(static_cast<std::uint32_t>(entry));

    while (!frontier.empty()) {
        const Candidate current = frontier.top();
        frontier.pop();
        if (beam < rows && best.size() >= beam && current.distance > best.top().distance) break;

        const std::size_t row = current.row;
        const std::uint64_t begin = offsets[row];
        const std::uint64_t end = offsets[row + 1];
        if (end < begin || end > header.edges || end - begin > header.max_degree) {
            throw std::runtime_error("disk index contains an invalid adjacency range");
        }
        for (std::uint64_t edge = begin; edge < end; ++edge) {
            const std::uint32_t neighbor = neighbors[static_cast<std::size_t>(edge)];
            if (neighbor >= rows) throw std::runtime_error("disk index contains an out-of-range neighbor");
            const std::size_t neighbor_row = neighbor;
            if (!visited.insert(static_cast<std::uint32_t>(neighbor_row))) continue;
            const Candidate candidate{neighbor, approximate_distance(neighbor_row)};
            const bool worth_expanding = best.size() < beam ||
                candidate.distance < best.top().distance ||
                (candidate.distance == best.top().distance && ids[candidate.row] < ids[best.top().row]);
            if (!worth_expanding) continue;
            frontier.push(candidate);
            best.push(candidate);
            if (best.size() > beam) best.pop();
        }
    }

    std::vector<Candidate> approximate_order;
    approximate_order.reserve(best.size());
    while (!best.empty()) {
        approximate_order.push_back(best.top());
        best.pop();
    }
    std::sort(approximate_order.begin(), approximate_order.end(), [ids](const Candidate& a, const Candidate& b) {
        return candidate_better(a, b, ids);
    });

    const std::size_t rerank_count = std::min(
        std::max(top_k, rerank_candidates), approximate_order.size());
    std::vector<Candidate> reranked;
    reranked.reserve(rerank_count);
    if (rerank_backend == RerankBackend::mmap) {
        for (std::size_t i = 0; i < rerank_count; ++i) {
            const std::size_t row = approximate_order[i].row;
            reranked.push_back(Candidate{static_cast<std::uint32_t>(row),
                                         exact_distance_from(row, vectors + row * dimension)});
        }
    } else if (rerank_backend == RerankBackend::io_uring) {
#if defined(__linux__)
        if (mapping_->fd < 0) throw std::runtime_error("io_uring reranking requires an open Linux file descriptor");
        const std::uint64_t bytes_per_vector = checked_mul(
            static_cast<std::uint64_t>(dimension), sizeof(float), "rerank vector byte count");
        if (bytes_per_vector > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("one rerank vector exceeds the io_uring read length limit");
        }
        if (rerank_count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("io_uring rerank staging buffer size overflow");
        }

        // Sort by row so requests progress through the vector section in
        // ascending file-offset order, reducing seek/page churn on cold storage.
        std::vector<std::size_t> rows_to_read;
        rows_to_read.reserve(rerank_count);
        for (std::size_t i = 0; i < rerank_count; ++i) {
            rows_to_read.push_back(static_cast<std::size_t>(approximate_order[i].row));
        }
        std::sort(rows_to_read.begin(), rows_to_read.end());

        std::vector<float> staging(rerank_count * dimension);
        std::vector<VectorReadRequest> requests;
        requests.reserve(rerank_count);
        for (std::size_t i = 0; i < rerank_count; ++i) {
            const std::uint64_t row_elements = checked_mul(
                static_cast<std::uint64_t>(rows_to_read[i]), static_cast<std::uint64_t>(dimension),
                "rerank vector element offset");
            const std::uint64_t vector_byte_offset = checked_mul(row_elements, sizeof(float),
                                                                 "rerank vector byte offset");
            const std::uint64_t file_offset = checked_add(header.vectors_offset, vector_byte_offset,
                                                            "rerank file offset");
            requests.push_back(VectorReadRequest{
                file_offset, staging.data() + i * dimension,
                static_cast<std::uint32_t>(bytes_per_vector)});
        }
        thread_local_io_uring_reader().read_batch(mapping_->fd, requests);
        for (std::size_t i = 0; i < rerank_count; ++i) {
            const std::size_t row = rows_to_read[i];
            reranked.push_back(Candidate{static_cast<std::uint32_t>(row),
                                         exact_distance_from(row, staging.data() + i * dimension)});
        }
#else
        throw std::runtime_error("io_uring reranking is supported only on Linux");
#endif
    } else {
        throw std::invalid_argument("unknown rerank backend");
    }
    std::sort(reranked.begin(), reranked.end(), [ids](const Candidate& a, const Candidate& b) {
        return candidate_better(a, b, ids);
    });

    const std::size_t result_count = std::min(top_k, reranked.size());
    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        results.push_back(SearchResult{ids[reranked[i].row], reranked[i].distance});
    }
    return results;
}

std::vector<SearchResult> DiskVamanaIndex::search_async(std::span<const float> query,
                                                          std::size_t top_k,
                                                          std::size_t search_list,
                                                          std::size_t io_batch) const {
    if (!mapping_) throw std::logic_error("disk index is not open");
#if !defined(__unix__) && !defined(__APPLE__)
    (void)io_batch;
    return search(query, top_k, search_list);
#else
    if (!mapping_->io_pool || mapping_->fd < 0) return search(query, top_k, search_list);
    const auto& header = mapping_->header;
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const std::size_t dimension = static_cast<std::size_t>(header.dimension);
    if (query.size() != dimension) throw std::invalid_argument("query dimension does not match disk index dimension");
    for (const float value : query) {
        if (!std::isfinite(value)) throw std::invalid_argument("query cannot contain NaN or infinity");
    }
    if (search_list == 0) throw std::invalid_argument("search_list must be greater than zero");
    if (io_batch == 0 || io_batch > 64) throw std::invalid_argument("io_batch must be between 1 and 64");
    if (top_k == 0) return {};

    const auto* ids = mapping_->ids();
    const auto* norms = mapping_->norms();
    const auto* offsets = mapping_->offsets();
    const Metric metric = static_cast<Metric>(header.metric);
    const int fd = mapping_->fd;
    IoThreadPool& pool = *mapping_->io_pool;

    std::vector<float> normalized_query(query.begin(), query.end());
    float query_norm = 1.0F;
    if (metric == Metric::cosine) {
        double norm_squared = 0.0;
        for (const float value : normalized_query) {
            const double v = static_cast<double>(value);
            norm_squared += v * v;
        }
        if (norm_squared <= 1e-30) {
            query_norm = 0.0F;
        } else {
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            for (float& value : normalized_query) {
                value = static_cast<float>(static_cast<double>(value) * inverse_norm);
            }
        }
    }

    const auto read_vector = [fd, &header, dimension](std::uint32_t row) {
        std::vector<float> vector(dimension);
        const std::uint64_t row_elements = checked_mul(static_cast<std::uint64_t>(row),
                                                        static_cast<std::uint64_t>(dimension),
                                                        "async vector row offset");
        const std::uint64_t byte_offset = checked_add(header.vectors_offset,
            checked_mul(row_elements, sizeof(float), "async vector byte offset"),
            "async vector file offset");
        const std::uint64_t byte_count = checked_mul(static_cast<std::uint64_t>(dimension),
                                                     sizeof(float), "async vector byte count");
        if (byte_count > std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("async vector read exceeds addressable size");
        }
        pread_exact(fd, vector.data(), static_cast<std::size_t>(byte_count), byte_offset);
        return vector;
    };

    const auto read_neighbors = [fd, offsets, &header](std::uint32_t row) {
        const std::uint64_t begin = offsets[row];
        const std::uint64_t end = offsets[static_cast<std::size_t>(row) + 1U];
        if (end < begin || end > header.edges || end - begin > header.max_degree) {
            throw std::runtime_error("disk index contains an invalid adjacency range");
        }
        const std::size_t count = static_cast<std::size_t>(end - begin);
        std::vector<std::uint32_t> result(count);
        if (count != 0) {
            const std::uint64_t byte_offset = checked_add(header.neighbors_offset,
                checked_mul(begin, sizeof(std::uint32_t), "async adjacency byte offset"),
                "async adjacency file offset");
            const std::uint64_t byte_count = checked_mul(static_cast<std::uint64_t>(count),
                                                         sizeof(std::uint32_t), "async adjacency byte count");
            if (byte_count > std::numeric_limits<std::size_t>::max()) {
                throw std::overflow_error("async adjacency read exceeds addressable size");
            }
            pread_exact(fd, result.data(), static_cast<std::size_t>(byte_count), byte_offset);
        }
        for (const std::uint32_t neighbor : result) {
            if (neighbor >= header.rows) throw std::runtime_error("disk index contains an out-of-range neighbor");
        }
        return result;
    };

    const auto distance_to_vector = [&](std::uint32_t row, const std::vector<float>& candidate) {
        if (metric == Metric::l2) {
            double sum = 0.0;
            for (std::size_t d = 0; d < dimension; ++d) {
                const double delta = static_cast<double>(normalized_query[d]) - static_cast<double>(candidate[d]);
                sum += delta * delta;
            }
            return static_cast<float>(sum);
        }
        if (query_norm == 0.0F && norms[row] == 0.0F) return 0.0F;
        if (query_norm == 0.0F || norms[row] == 0.0F) return 1.0F;
        double dot = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            dot += static_cast<double>(normalized_query[d]) * static_cast<double>(candidate[d]);
        }
        return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
    };

    const std::size_t beam = std::min(std::max(search_list, top_k), rows);
    std::priority_queue<Candidate, std::vector<Candidate>, FrontierMin> frontier(FrontierMin{ids});
    std::priority_queue<Candidate, std::vector<Candidate>, BestMax> best(BestMax{ids});
    VisitedRows visited(rows);

    const auto entry = static_cast<std::uint32_t>(header.entrypoint);
    auto entry_future = pool.submit([read_vector, entry] { return read_vector(entry); });
    const std::vector<float> entry_vector = entry_future.get();
    const Candidate first{entry, distance_to_vector(entry, entry_vector)};
    frontier.push(first);
    best.push(first);
    (void)visited.insert(static_cast<std::uint32_t>(entry));

    bool reached_cutoff = false;
    while (!frontier.empty() && !reached_cutoff) {
        std::vector<Candidate> expansion_batch;
        expansion_batch.reserve(io_batch);
        while (!frontier.empty() && expansion_batch.size() < io_batch) {
            const Candidate current = frontier.top();
            frontier.pop();
            if (beam < rows && best.size() >= beam && current.distance > best.top().distance) {
                reached_cutoff = true;
                break;
            }
            expansion_batch.push_back(current);
        }
        if (expansion_batch.empty()) break;

        // Fetch the selected frontier nodes' adjacency lists concurrently.
        std::vector<std::future<std::vector<std::uint32_t>>> adjacency_futures;
        adjacency_futures.reserve(expansion_batch.size());
        for (const Candidate& current : expansion_batch) {
            adjacency_futures.emplace_back(pool.submit([read_neighbors, row = current.row] {
                return read_neighbors(row);
            }));
        }

        std::vector<std::uint32_t> unseen;
        for (auto& future : adjacency_futures) {
            auto neighbors_for_row = future.get();
            for (const std::uint32_t neighbor : neighbors_for_row) {
                const std::size_t row = neighbor;
                if (!visited.insert(static_cast<std::uint32_t>(row))) continue;
                unseen.push_back(neighbor);
            }
        }
        if (unseen.empty()) continue;

        // Read candidate vectors concurrently in bounded chunks. Each chunk is
        // joined before the next is submitted, limiting outstanding memory.
        constexpr std::size_t kReadChunk = 256;
        for (std::size_t begin = 0; begin < unseen.size(); begin += kReadChunk) {
            const std::size_t end = std::min(unseen.size(), begin + kReadChunk);
            std::vector<std::future<std::vector<float>>> vector_futures;
            vector_futures.reserve(end - begin);
            for (std::size_t i = begin; i < end; ++i) {
                const std::uint32_t row = unseen[i];
                vector_futures.emplace_back(pool.submit([read_vector, row] {
                    return read_vector(row);
                }));
            }
            for (std::size_t i = begin; i < end; ++i) {
                const std::vector<float> candidate_vector = vector_futures[i - begin].get();
                const std::uint32_t row = unseen[i];
                const Candidate candidate{row, distance_to_vector(row, candidate_vector)};
                const bool worth_expanding = best.size() < beam ||
                    candidate.distance < best.top().distance ||
                    (candidate.distance == best.top().distance && ids[candidate.row] < ids[best.top().row]);
                if (!worth_expanding) continue;
                frontier.push(candidate);
                best.push(candidate);
                if (best.size() > beam) best.pop();
            }
        }
    }

    std::vector<Candidate> ordered;
    ordered.reserve(best.size());
    while (!best.empty()) {
        ordered.push_back(best.top());
        best.pop();
    }
    std::sort(ordered.begin(), ordered.end(), [ids](const Candidate& a, const Candidate& b) {
        return candidate_better(a, b, ids);
    });

    const std::size_t result_count = std::min(top_k, ordered.size());
    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        results.push_back(SearchResult{ids[ordered[i].row], ordered[i].distance});
    }
    return results;
#endif
}

bool DiskVamanaIndex::async_io_enabled() const noexcept {
#if defined(__unix__) || defined(__APPLE__)
    return mapping_ && mapping_->fd >= 0 && static_cast<bool>(mapping_->io_pool);
#else
    return false;
#endif
}

bool DiskVamanaIndex::is_open() const noexcept { return static_cast<bool>(mapping_); }
std::size_t DiskVamanaIndex::size() const noexcept {
    return mapping_ ? static_cast<std::size_t>(mapping_->header.rows) : 0;
}
std::size_t DiskVamanaIndex::dimension() const noexcept {
    return mapping_ ? static_cast<std::size_t>(mapping_->header.dimension) : 0;
}
std::size_t DiskVamanaIndex::max_degree() const noexcept {
    return mapping_ ? static_cast<std::size_t>(mapping_->header.max_degree) : 0;
}
std::size_t DiskVamanaIndex::edge_count() const noexcept {
    return mapping_ ? static_cast<std::size_t>(mapping_->header.edges) : 0;
}
std::size_t DiskVamanaIndex::mapped_bytes() const noexcept { return mapping_ ? mapping_->length : 0; }
Metric DiskVamanaIndex::metric() const noexcept {
    return mapping_ ? static_cast<Metric>(mapping_->header.metric) : Metric::cosine;
}

} // namespace vectorforge
