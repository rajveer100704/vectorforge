#pragma once

// Internal helper: dynamically scheduled parallel loop over an index range.
// Work assignment is nondeterministic, so callers must write results to
// per-index slots (or otherwise make the outcome independent of scheduling).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace vectorforge::detail {

[[nodiscard]] inline std::size_t resolve_thread_count(std::size_t requested) noexcept {
    if (requested != 0) return requested;
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1 : static_cast<std::size_t>(hardware);
}

// Calls body(index, worker) for every index in [begin, end). `worker` is in
// [0, threads) and identifies per-thread scratch state. The first exception
// thrown by any invocation stops further scheduling and is rethrown here after
// all workers have joined.
template <typename Body>
void parallel_for(std::size_t begin, std::size_t end, std::size_t threads,
                  std::size_t grain, Body&& body) {
    if (begin >= end) return;
    grain = std::max<std::size_t>(grain, 1);
    const std::size_t count = end - begin;
    const std::size_t chunks = (count + grain - 1) / grain;
    const std::size_t workers = std::min(std::max<std::size_t>(threads, 1), chunks);
    if (workers <= 1) {
        for (std::size_t i = begin; i < end; ++i) body(i, std::size_t{0});
        return;
    }

    std::atomic<std::size_t> next{begin};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;

    const auto run = [&](std::size_t worker) {
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const std::size_t start = next.fetch_add(grain, std::memory_order_relaxed);
                if (start >= end) return;
                const std::size_t stop = std::min(end, start + grain);
                for (std::size_t i = start; i < stop; ++i) body(i, worker);
            }
        } catch (...) {
            std::lock_guard lock(error_mutex);
            if (!error) error = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    try {
        for (std::size_t w = 1; w < workers; ++w) pool.emplace_back(run, w);
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        for (auto& thread : pool) thread.join();
        throw;
    }
    run(0);
    for (auto& thread : pool) thread.join();
    if (error) std::rethrow_exception(error);
}

} // namespace vectorforge::detail
