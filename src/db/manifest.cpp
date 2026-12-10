#include "manifest.hpp"

#include "vectorforge/io/crc32c.hpp"
#include "vectorforge/io/file.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace vectorforge::db {
namespace {

constexpr const char* kMagic = "VFMANIFEST 1";

std::string as_text(const std::vector<std::byte>& bytes) {
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void write_text(const std::filesystem::path& path, const std::string& text, bool replace) {
    auto temporary = path;
    temporary += ".tmp";
    {
        io::File file = io::File::create_truncate(temporary);
        file.pwrite_exact(text.data(), text.size(), 0);
        file.sync();
    }
    io::publish_file(temporary, path, replace);
}

std::string file_record(const FileRecord& record) {
    return std::to_string(record.size) + " " + std::to_string(record.crc);
}

} // namespace

std::filesystem::path manifest_path(const std::filesystem::path& directory, std::uint64_t generation) {
    char name[64];
    std::snprintf(name, sizeof(name), "MANIFEST-%06llu", static_cast<unsigned long long>(generation));
    return directory / name;
}

std::string encode_manifest(const Manifest& m) {
    std::ostringstream out;
    out << kMagic << '\n'
        << "generation " << m.generation << '\n'
        << "uuid " << m.uuid << '\n'
        << "dimension " << m.dimension << '\n'
        << "metric " << static_cast<std::uint32_t>(m.metric) << '\n'
        << "next_file_number " << m.next_file_number << '\n'
        << "flushed_lsn " << m.flushed_lsn << '\n'
        << "wal_min_sequence " << m.wal_min_sequence << '\n'
        << "flushes " << m.flushes << '\n'
        << "compactions " << m.compactions << '\n';
    for (const auto& s : m.segments) {
        out << "segment " << s.id << ' ' << s.rows << ' ' << s.min_lsn << ' ' << s.max_lsn << ' '
            << file_record(s.vectors) << ' ' << file_record(s.ids) << ' ' << (s.has_graph ? 1 : 0) << ' '
            << file_record(s.graph) << ' ' << s.delete_generation << ' ' << file_record(s.deletes) << ' '
            << s.deleted_rows << '\n';
    }
    std::string body = out.str();
    body += "crc " + std::to_string(io::crc32c(0, body.data(), body.size())) + "\n";
    return body;
}

std::optional<Manifest> decode_manifest(const std::string& text) {
    const auto crc_position = text.rfind("crc ");
    if (crc_position == std::string::npos) return std::nullopt;
    const std::string body = text.substr(0, crc_position);
    try {
        if (static_cast<std::uint32_t>(std::stoul(text.substr(crc_position + 4))) !=
            io::crc32c(0, body.data(), body.size())) {
            return std::nullopt;
        }
    } catch (...) {
        return std::nullopt;
    }
    std::istringstream in(body);
    std::string line;
    if (!std::getline(in, line) || line != kMagic) return std::nullopt;
    Manifest m;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "generation") fields >> m.generation;
        else if (key == "uuid") fields >> m.uuid;
        else if (key == "dimension") fields >> m.dimension;
        else if (key == "metric") { std::uint32_t metric = 0; fields >> metric; m.metric = static_cast<Metric>(metric); }
        else if (key == "next_file_number") fields >> m.next_file_number;
        else if (key == "flushed_lsn") fields >> m.flushed_lsn;
        else if (key == "wal_min_sequence") fields >> m.wal_min_sequence;
        else if (key == "flushes") fields >> m.flushes;
        else if (key == "compactions") fields >> m.compactions;
        else if (key == "segment") {
            SegmentMeta s;
            int graph = 0;
            fields >> s.id >> s.rows >> s.min_lsn >> s.max_lsn >> s.vectors.size >> s.vectors.crc >> s.ids.size >>
                s.ids.crc >> graph >> s.graph.size >> s.graph.crc >> s.delete_generation >> s.deletes.size >>
                s.deletes.crc >> s.deleted_rows;
            if (!fields) return std::nullopt;
            s.has_graph = graph != 0;
            m.segments.push_back(s);
        }
    }
    if (m.dimension == 0 || m.uuid.empty()) return std::nullopt;
    return m;
}

void commit_manifest(const std::filesystem::path& directory, const Manifest& manifest) {
    const auto path = manifest_path(directory, manifest.generation);
    io::fault_point("manifest:before_write");
    write_text(path, encode_manifest(manifest), false);
    io::fault_point("manifest:after_manifest");
    const std::string name = path.filename().string();
    const std::string current = name + " " + std::to_string(io::crc32c(0, name.data(), name.size())) + "\n";
    write_text(directory / "CURRENT", current, true);
    io::fault_point("manifest:after_current");
}

std::optional<LoadedManifest> load_manifest(const std::filesystem::path& directory) {
    // Preferred path: CURRENT -> named manifest.
    if (std::filesystem::exists(directory / "CURRENT")) {
        try {
            const std::string text = as_text(io::read_file(directory / "CURRENT"));
            std::istringstream in(text);
            std::string name;
            std::uint32_t crc = 0;
            if (in >> name >> crc && io::crc32c(0, name.data(), name.size()) == crc) {
                if (auto manifest = decode_manifest(as_text(io::read_file(directory / name)))) {
                    return LoadedManifest{std::move(*manifest), false};
                }
            }
        } catch (const std::exception&) {
            // Fall through to the scan below.
        }
    }
    // Fallback: highest generation whose checksum verifies.
    std::optional<Manifest> best;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("MANIFEST-", 0) != 0 || name.find(".tmp") != std::string::npos) continue;
        try {
            auto manifest = decode_manifest(as_text(io::read_file(entry.path())));
            if (manifest && (!best || manifest->generation > best->generation)) best = std::move(manifest);
        } catch (const std::exception&) {
        }
    }
    if (!best) {
        if (std::filesystem::exists(directory / "CURRENT")) {
            throw std::runtime_error("no valid manifest found although CURRENT exists: " + directory.string());
        }
        return std::nullopt;
    }
    return LoadedManifest{std::move(*best), true};
}

} // namespace vectorforge::db
