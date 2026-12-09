// Reads the .sls scanner feed written by python/sagline/stream.py.
// Points are kept as separate arrays (x[], y[], z[] ...) so the GPU can read
// them with coalesced loads.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sagline {

struct StreamHeader {
    uint64_t n_points = 0;
    double origin[3] = {0, 0, 0};
    int32_t epsg = 0;
    uint32_t flags = 0;
    float route_dir[2] = {1, 0};
    float route_origin[2] = {0, 0};
    float speed_mps = 27.78f;
    float duration_s = 0;
    std::string tile_id;

    bool has_returns() const { return flags & 1u; }
    bool order_simulated() const { return flags & 2u; }
};

struct PointCloud {
    std::vector<float> x, y, z, t;
    std::vector<uint16_t> intensity;
    std::vector<uint8_t> ret, nret;
    size_t size() const { return x.size(); }
};

// Load a whole stream into memory (the replay then feeds it chunk by chunk).
void read_stream(const std::string& path, StreamHeader& header, PointCloud& cloud);

}  // namespace sagline
