// Out-of-core Vamana construction from segments (resumable).
//
//   vectorforge_build_graph --segments DIR_OR_LIST --out INDEX --work-dir DIR --budget-mb 1024
//       [--R 32] [--L 64] [--alpha 1.2] [--passes 2] [--threads 0] [--seed 42]
//       [--overlap 2] [--sample-rows 100000] [--kmeans-iterations 10] [--fill 0.75]
//       [--keep-work 0] [--json FILE] [--label TEXT]
//
// Rerunning the same command after an interruption resumes from the last
// checkpoint. Peak RSS (VmHWM) is reported next to the budget.

#include "vectorforge/memory_budget.hpp"
#include "vectorforge/out_of_core_builder.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <sys/utsname.h>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i + 1 < argc; i += 2) args[std::string(argv[i]).substr(2)] = argv[i + 1];
        const auto get = [&](const std::string& key, const std::string& fallback) {
            const auto it = args.find(key);
            return it == args.end() ? fallback : it->second;
        };
        if (!args.count("segments") || !args.count("out") || !args.count("work-dir") || !args.count("budget-mb")) {
            std::cerr << "usage: vectorforge_build_graph --segments DIR|a,b,c --out INDEX --work-dir DIR --budget-mb MB [options]\n";
            return 2;
        }
        std::vector<fs::path> segments;
        const fs::path segment_arg = get("segments", "");
        if (fs::is_directory(segment_arg)) {
            for (const auto& entry : fs::directory_iterator(segment_arg)) {
                if (entry.path().extension() == ".vfseg") segments.push_back(entry.path());
            }
            std::sort(segments.begin(), segments.end());
        } else {
            std::stringstream list(segment_arg.string());
            std::string item;
            while (std::getline(list, item, ',')) segments.emplace_back(item);
        }

        vectorforge::OutOfCoreBuildParams params;
        params.memory_budget_bytes = std::stoull(get("budget-mb", "0")) << 20U;
        params.graph.max_degree = std::stoull(get("R", "32"));
        params.graph.build_list = std::stoull(get("L", "64"));
        params.graph.alpha = std::stof(get("alpha", "1.2"));
        params.graph.passes = std::stoull(get("passes", "2"));
        params.graph.threads = std::stoull(get("threads", "0"));
        params.graph.seed = static_cast<std::uint32_t>(std::stoul(get("seed", "42")));
        params.overlap = std::stoull(get("overlap", "2"));
        params.sample_rows = std::stoull(get("sample-rows", "100000"));
        params.kmeans_iterations = std::stoull(get("kmeans-iterations", "10"));
        params.partition_fill = std::stod(get("fill", "0.75"));
        params.keep_work_files = get("keep-work", "0") == "1";
        const std::string merge = get("merge", "interleave");
        params.merge_strategy = merge == "nearest" ? vectorforge::MergeStrategy::nearest
                              : merge == "exact" ? vectorforge::MergeStrategy::exact_prune
                                                 : vectorforge::MergeStrategy::interleave;

        const auto before = vectorforge::read_process_memory();
        const auto report = vectorforge::build_out_of_core_graph(segments, get("out", ""), get("work-dir", ""), params);
        const auto after = vectorforge::read_process_memory();
        const double budget_mib = static_cast<double>(params.memory_budget_bytes) / 1048576.0;
        const double peak_mib = static_cast<double>(after.peak_rss_bytes) / 1048576.0;

        std::cout << "rows=" << report.rows << " dim=" << report.dimension << " partitions=" << report.partitions
                  << " overlap=" << report.overlap << " max_shard_rows=" << report.max_shard_rows
                  << " multi_partition_rows=" << report.multi_partition_rows
                  << " spilled_rows=" << report.spilled_rows << '\n'
                  << "shard_rows=";
        for (std::size_t i = 0; i < report.shard_rows.size(); ++i) std::cout << (i ? "," : "") << report.shard_rows[i];
        std::cout << "\nentry=" << report.entrypoint << " truncated_rows=" << report.truncated_rows
                  << " repaired=" << report.repaired_nodes << " reachable=" << report.connectivity.reachable << '/'
                  << report.connectivity.rows << " zero_in_degree=" << report.connectivity.zero_in_degree
                  << " avg_degree=" << report.connectivity.average_out_degree
                  << " min_degree=" << report.connectivity.min_out_degree << " max_degree=" << report.connectivity.max_out_degree << '\n'
                  << "resumed=" << report.resumed << " skipped=" << report.skipped_checkpoints.size()
                  << " total_s=" << report.total_seconds << '\n'
                  << "budget_mib=" << budget_mib
                  << " peak_reserved_mib=" << static_cast<double>(report.peak_reserved_bytes) / 1048576.0
                  << " peak_rss_mib=" << peak_mib
                  << " rss_at_start_mib=" << static_cast<double>(before.rss_bytes) / 1048576.0
                  << " output_bytes=" << report.output_bytes
                  << " work_bytes_written=" << report.work_bytes_written << '\n';
        // Wall vs CPU per step: cpu/wall near the thread count => CPU-bound,
        // around or below 1 with long wall time => I/O-bound.
        std::map<std::string, std::pair<double, double>> steps;
        std::map<std::string, double> sys;
        std::vector<std::string> order;
        for (std::size_t i = 0; i < report.step_seconds.size(); ++i) {
            std::string name = report.step_seconds[i].first;
            if (name.rfind("shard:", 0) == 0) name = "shards";
            if (!steps.count(name)) order.push_back(name);
            steps[name].first += report.step_seconds[i].second;
            steps[name].second += report.step_cpu_seconds[i].second;
            sys[name] += report.step_sys_seconds[i].second;
        }
        std::ostringstream steps_json;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto& [wall, cpu] = steps[order[i]];
            std::cout << "step " << order[i] << " wall_s=" << wall << " cpu_s=" << cpu << " sys_s=" << sys[order[i]]
                      << " cpu_per_wall=" << (wall > 0 ? cpu / wall : 0.0) << '\n';
            steps_json << (i ? "," : "") << "\"" << order[i] << "\":{\"wall_s\":" << wall << ",\"cpu_s\":" << cpu
                       << ",\"sys_s\":" << sys[order[i]] << "}";
        }
        if (const std::string json_path = get("json", ""); !json_path.empty()) {
            utsname host{};
            (void)::uname(&host);
            if (const auto parent = fs::path(json_path).parent_path(); !parent.empty()) fs::create_directories(parent);
            std::ofstream json(json_path, std::ios::app);
            json << "{\"label\":\"" << get("label", "") << "\",\"merge\":\"" << merge << "\",\"rows\":" << report.rows << ",\"dim\":" << report.dimension
                 << ",\"R\":" << params.graph.max_degree << ",\"L\":" << params.graph.build_list
                 << ",\"alpha\":" << params.graph.alpha << ",\"passes\":" << params.graph.passes
                 << ",\"budget_mib\":" << budget_mib << ",\"partitions\":" << report.partitions
                 << ",\"overlap\":" << report.overlap << ",\"max_shard_rows\":" << report.max_shard_rows
                 << ",\"multi_partition_rows\":" << report.multi_partition_rows
                 << ",\"spilled_rows\":" << report.spilled_rows
                 << ",\"truncated_rows\":" << report.truncated_rows << ",\"repaired\":" << report.repaired_nodes
                 << ",\"reachable\":" << report.connectivity.reachable << ",\"zero_in_degree\":" << report.connectivity.zero_in_degree
                 << ",\"avg_degree\":" << report.connectivity.average_out_degree
                 << ",\"peak_reserved_mib\":" << static_cast<double>(report.peak_reserved_bytes) / 1048576.0
                 << ",\"peak_rss_mib\":" << peak_mib << ",\"total_seconds\":" << report.total_seconds
                 << ",\"resumed\":" << (report.resumed ? "true" : "false")
                 << ",\"output_bytes\":" << report.output_bytes << ",\"work_bytes_written\":" << report.work_bytes_written
                 << ",\"steps\":{" << steps_json.str() << "}"
                 << ",\"host\":\"" << host.release << "\"}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "build_graph failed: " << error.what() << '\n';
        return 1;
    }
}
