#pragma once

// Template implementation of analyze_graph(); included by vamana_builder.hpp.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace vectorforge {

template <typename NeighborFn>
GraphConnectivity analyze_graph(std::size_t rows, std::size_t entrypoint, NeighborFn&& neighbors) {
    GraphConnectivity result;
    result.rows = rows;
    if (rows == 0) return result;

    std::vector<std::uint8_t> reached(rows, 0);
    std::vector<std::uint8_t> has_in_edge(rows, 0);
    std::vector<std::uint32_t> seen_stamp(rows, std::numeric_limits<std::uint32_t>::max());
    result.min_out_degree = std::numeric_limits<std::size_t>::max();

    for (std::size_t row = 0; row < rows; ++row) {
        std::size_t degree = 0;
        for (const auto neighbor_value : neighbors(row)) {
            ++degree;
            const auto neighbor = static_cast<std::size_t>(neighbor_value);
            if (neighbor >= rows) { ++result.invalid_edges; continue; }
            if (neighbor == row) { ++result.self_loops; continue; }
            if (seen_stamp[neighbor] == static_cast<std::uint32_t>(row)) { ++result.duplicate_edges; continue; }
            seen_stamp[neighbor] = static_cast<std::uint32_t>(row);
            has_in_edge[neighbor] = 1;
        }
        result.edges += degree;
        result.min_out_degree = std::min(result.min_out_degree, degree);
        result.max_out_degree = std::max(result.max_out_degree, degree);
    }
    result.average_out_degree = static_cast<double>(result.edges) / static_cast<double>(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        if (row != entrypoint && has_in_edge[row] == 0) ++result.zero_in_degree;
    }

    if (entrypoint < rows) {
        std::vector<std::size_t> queue;
        queue.reserve(1024);
        queue.push_back(entrypoint);
        reached[entrypoint] = 1;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            for (const auto neighbor_value : neighbors(queue[head])) {
                const auto neighbor = static_cast<std::size_t>(neighbor_value);
                if (neighbor >= rows || reached[neighbor] != 0) continue;
                reached[neighbor] = 1;
                queue.push_back(neighbor);
            }
        }
        result.reachable = queue.size();
    }
    return result;
}

} // namespace vectorforge
