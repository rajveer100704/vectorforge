#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace vectorforge {

class MemoryBudgetExceeded : public std::length_error {
public:
    using std::length_error::length_error;
};

// Explicit accounting for large allocations. Components reserve bytes before
// allocating; a reservation that would exceed the limit throws
// MemoryBudgetExceeded *before* any memory is allocated. The budget tracks
// reserved bytes, not the process RSS: small allocations, thread stacks,
// code and allocator overhead are outside it and are reported separately as
// "documented overhead" by the tools that enforce a budget.
class MemoryBudget {
public:
    // limit_bytes == 0 means unlimited (accounting only).
    explicit MemoryBudget(std::uint64_t limit_bytes = 0) noexcept : limit_(limit_bytes) {}
    MemoryBudget(const MemoryBudget&) = delete;
    MemoryBudget& operator=(const MemoryBudget&) = delete;

    class Reservation {
    public:
        Reservation() noexcept = default;
        ~Reservation() { release(); }
        Reservation(Reservation&& other) noexcept : budget_(other.budget_), bytes_(other.bytes_) {
            other.budget_ = nullptr;
            other.bytes_ = 0;
        }
        Reservation& operator=(Reservation&& other) noexcept {
            if (this != &other) {
                release();
                budget_ = other.budget_;
                bytes_ = other.bytes_;
                other.budget_ = nullptr;
                other.bytes_ = 0;
            }
            return *this;
        }
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;

        [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
        void release() noexcept {
            if (budget_ != nullptr) budget_->release(bytes_);
            budget_ = nullptr;
            bytes_ = 0;
        }

    private:
        friend class MemoryBudget;
        Reservation(MemoryBudget* budget, std::uint64_t bytes) noexcept : budget_(budget), bytes_(bytes) {}
        MemoryBudget* budget_ = nullptr;
        std::uint64_t bytes_ = 0;
    };

    // Throws MemoryBudgetExceeded (naming `purpose`) if the reservation does not fit.
    [[nodiscard]] Reservation reserve(std::uint64_t bytes, const std::string& purpose) {
        std::lock_guard lock(mutex_);
        if (limit_ != 0 && (bytes > limit_ || reserved_ > limit_ - bytes)) {
            throw MemoryBudgetExceeded("memory budget exceeded reserving " + std::to_string(bytes) +
                                       " bytes for " + purpose + " (reserved " + std::to_string(reserved_) +
                                       " of " + std::to_string(limit_) + ")");
        }
        reserved_ += bytes;
        if (reserved_ > peak_) peak_ = reserved_;
        return Reservation(this, bytes);
    }

    [[nodiscard]] bool would_fit(std::uint64_t bytes) const {
        std::lock_guard lock(mutex_);
        return limit_ == 0 || (bytes <= limit_ && reserved_ <= limit_ - bytes);
    }
    [[nodiscard]] std::uint64_t available() const {
        std::lock_guard lock(mutex_);
        return limit_ == 0 ? UINT64_MAX : limit_ - reserved_;
    }
    [[nodiscard]] std::uint64_t limit() const noexcept { return limit_; }
    [[nodiscard]] std::uint64_t reserved() const {
        std::lock_guard lock(mutex_);
        return reserved_;
    }
    [[nodiscard]] std::uint64_t peak() const {
        std::lock_guard lock(mutex_);
        return peak_;
    }

private:
    void release(std::uint64_t bytes) noexcept {
        std::lock_guard lock(mutex_);
        reserved_ -= bytes;
    }

    mutable std::mutex mutex_;
    std::uint64_t limit_;
    std::uint64_t reserved_ = 0;
    std::uint64_t peak_ = 0;
};

// Process memory measurements from /proc/self/status (Linux). Zero if unavailable.
struct ProcessMemory {
    std::uint64_t rss_bytes = 0;
    std::uint64_t peak_rss_bytes = 0; // VmHWM
    std::uint64_t anon_rss_bytes = 0; // RssAnon
};
[[nodiscard]] ProcessMemory read_process_memory();
// Reset VmHWM to the current RSS (Linux >= 4.0 via /proc/self/clear_refs). Returns false if unsupported.
bool reset_peak_rss();

} // namespace vectorforge
