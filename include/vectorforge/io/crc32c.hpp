#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace vectorforge::io {

// CRC-32C (Castagnoli). Uses SSE4.2 instructions when available at runtime,
// otherwise a portable slicing table. `crc` is the running value returned by a
// previous call (start with 0); the result is the standard finalized CRC, so
// crc32c(crc32c(0, a), b) == crc32c(0, a + b).
[[nodiscard]] std::uint32_t crc32c(std::uint32_t crc, const void* data, std::size_t size) noexcept;

[[nodiscard]] inline std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    return crc32c(0, bytes.data(), bytes.size());
}

} // namespace vectorforge::io
