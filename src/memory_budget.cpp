#include "vectorforge/memory_budget.hpp"

#include <cstring>
#include <fstream>
#include <string>

namespace vectorforge {

ProcessMemory read_process_memory() {
    ProcessMemory memory;
    std::ifstream status("/proc/self/status");
    std::string line;
    const auto parse = [&line](const char* field, std::uint64_t& out) {
        const std::size_t length = std::strlen(field);
        if (line.compare(0, length, field) == 0 && line.size() > length) {
            out = std::stoull(line.substr(length + 1)) * 1024ULL;
        }
    };
    while (std::getline(status, line)) {
        parse("VmRSS:", memory.rss_bytes);
        parse("VmHWM:", memory.peak_rss_bytes);
        parse("RssAnon:", memory.anon_rss_bytes);
    }
    return memory;
}

bool reset_peak_rss() {
    std::ofstream clear("/proc/self/clear_refs");
    if (!clear) return false;
    clear << "5";
    clear.flush();
    return static_cast<bool>(clear);
}

} // namespace vectorforge
