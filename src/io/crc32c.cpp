#include "vectorforge/io/crc32c.hpp"

#include <array>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define VECTORFORGE_HAVE_SSE42_CRC 1
#endif

namespace vectorforge::io {
namespace {

constexpr std::uint32_t kPolynomial = 0x82F63B78U; // Reflected Castagnoli.

constexpr std::array<std::uint32_t, 256> make_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t value = i;
        for (int bit = 0; bit < 8; ++bit) value = (value & 1U) ? (value >> 1U) ^ kPolynomial : value >> 1U;
        table[i] = value;
    }
    return table;
}

constexpr auto kTable = make_table();

std::uint32_t crc_portable(std::uint32_t state, const unsigned char* data, std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) state = kTable[(state ^ data[i]) & 0xFFU] ^ (state >> 8U);
    return state;
}

#if defined(VECTORFORGE_HAVE_SSE42_CRC)
__attribute__((target("sse4.2")))
std::uint32_t crc_hardware(std::uint32_t state, const unsigned char* data, std::size_t size) noexcept {
    std::uint64_t wide = state;
    while (size >= 8) {
        std::uint64_t word = 0;
        std::memcpy(&word, data, 8);
        wide = _mm_crc32_u64(wide, word);
        data += 8;
        size -= 8;
    }
    auto narrow = static_cast<std::uint32_t>(wide);
    while (size > 0) {
        narrow = _mm_crc32_u8(narrow, *data);
        ++data;
        --size;
    }
    return narrow;
}

bool hardware_available() noexcept {
    __builtin_cpu_init();
    return __builtin_cpu_supports("sse4.2");
}
#endif

} // namespace

std::uint32_t crc32c(std::uint32_t crc, const void* data, std::size_t size) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint32_t state = ~crc;
#if defined(VECTORFORGE_HAVE_SSE42_CRC)
    static const bool hardware = hardware_available();
    state = hardware ? crc_hardware(state, bytes, size) : crc_portable(state, bytes, size);
#else
    state = crc_portable(state, bytes, size);
#endif
    return ~state;
}

} // namespace vectorforge::io
