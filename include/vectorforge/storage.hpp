#pragma once

#include "vectorforge/flat_index.hpp"

#include <filesystem>

namespace vectorforge::storage {

void save_index(const FlatIndex& index, const std::filesystem::path& path);
[[nodiscard]] FlatIndex load_index(const std::filesystem::path& path);

} // namespace vectorforge::storage
