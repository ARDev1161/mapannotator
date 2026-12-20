#include "snapshot.hpp"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace tracking {
namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid or incompatible zone snapshot");
}

void checkText(const std::string& s) {
    for (unsigned char c : s) require(c >= 32);
}
} // namespace

void Snapshot::load() {
    require(!mapId.empty() && !path.empty());
    checkText(mapId);
    if (!std::filesystem::exists(path)) return;
    const YAML::Node root = YAML::LoadFile(path);
    require(root["version"].as<int>() == 1 && root["map_id"].as<std::string>() == mapId);
    Tracker loaded;
    loaded.next = root["next_id"].as<int>();
    require(loaded.next > 0 && root["zones"].IsSequence());
    for (const auto& z : root["zones"]) {
        int id = z["id"].as<int>();
        require(id > 0 && id < loaded.next && !loaded.tracks.count(id));
        auto& t = loaded.tracks[id];
        t.state = z["state"].as<std::string>();
        require(t.state == "active" || t.state == "merged" || t.state == "missing");
        t.mergedInto = z["merged_into"].as<int>();
        t.type = z["type"].as<std::string>();
        t.manualType = z["manual_type"].as<std::string>("");
        t.name = z["name"].as<std::string>("");
        checkText(t.name);
        checkText(t.manualType);
        t.pending = z["pending"].as<std::string>();
        t.votes = z["votes"].as<int>();
        require(t.votes >= 0 && t.votes < 3);
        require(z["cells"].IsSequence() && z["peaks"].IsSequence() && z["peaks"].size() <= 24);
        for (const auto& c : z["cells"]) {
            require(c.IsSequence() && c.size() == 2);
            t.shape.cells.emplace(c[0].as<int>(), c[1].as<int>());
        }
        require(!t.shape.cells.empty());
        for (const auto& p : z["peaks"]) {
            require(p.IsSequence() && p.size() == 3);
            Peak peak{p[0].as<double>(), p[1].as<double>(), p[2].as<double>()};
            require(std::isfinite(peak.x) && std::isfinite(peak.y) &&
                    std::isfinite(peak.radius) && peak.radius > 0);
            t.shape.peaks.push_back(peak);
        }
    }
    tracker = std::move(loaded);
}

void Snapshot::save() const {
    require(!mapId.empty() && !path.empty());
    checkText(mapId);
    const auto tmp = path + ".tmp";
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(tmp);
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << R"({"version":1,"map_id":)" << std::quoted(mapId)
        << R"(,"next_id":)" << tracker.next << R"(,"zones":[)";
    bool first = true;
    for (const auto& [id,t] : tracker.tracks) {
        checkText(t.name);
        checkText(t.manualType);
        checkText(t.type);
        checkText(t.pending);
        if (!first) out << ',';
        first = false;
        out << "\n" << R"({"id":)" << id << R"(,"state":)" << std::quoted(t.state)
            << R"(,"merged_into":)" << t.mergedInto << R"(,"type":)" << std::quoted(t.type)
            << R"(,"manual_type":)" << std::quoted(t.manualType) << R"(,"name":)" << std::quoted(t.name)
            << R"(,"pending":)" << std::quoted(t.pending) << R"(,"votes":)" << t.votes
            << R"(,"cells":[)";
        bool comma = false;
        for (auto [x,y] : t.shape.cells) {
            if (comma) out << ',';
            comma = true;
            out << '[' << x << ',' << y << ']';
        }
        out << R"(],"peaks":[)";
        comma = false;
        for (auto p : t.shape.peaks) {
            if (comma) out << ',';
            comma = true;
            out << '[' << p.x << ',' << p.y << ',' << p.radius << ']';
        }
        out << "]}";
    }
    out << "]}\n";
    out.close();
    std::filesystem::rename(tmp, path);
}
} // namespace tracking
