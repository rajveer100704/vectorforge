#pragma once

#include <cstddef>
#include <string_view>

namespace vectorforge::kernels {

// Single-precision distance kernels used by graph construction and other
// throughput-critical paths. On x86-64 an AVX2+FMA implementation is selected
// once at runtime when the CPU supports it; otherwise a portable scalar
// implementation is used. Results are FP32 sums and may differ from the
// double-precision reference functions in distance.hpp by normal rounding error.
//
// Setting the environment variable VECTORFORGE_DISABLE_SIMD=1 before the first
// call forces the scalar implementation (used by tests and for reproducing
// results across machines with different instruction sets).

[[nodiscard]] float l2_squared(const float* a, const float* b, std::size_t dimension) noexcept;
[[nodiscard]] float dot(const float* a, const float* b, std::size_t dimension) noexcept;

// Name of the selected implementation: "avx2-fma" or "scalar".
[[nodiscard]] std::string_view active_kernel() noexcept;

} // namespace vectorforge::kernels
