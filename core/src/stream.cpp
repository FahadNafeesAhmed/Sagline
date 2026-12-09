#include "sagline/stream.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace sagline {

namespace {
#pragma pack(push, 1)
struct RawHeader {
    char magic[4];
    uint32_t version;
    uint64_t n_points;
    double origin[3];
    int32_t epsg;
    uint32_t flags;
    float route_dir[2];
    float route_origin[2];
    float speed_mps;
    float duration_s;
    char tile_id[32];
};
struct RawRecord {
    float x, y, z, t;
    uint16_t intensity;
    uint8_t ret, nret;
};
#pragma pack(pop)
static_assert(sizeof(RawRecord) == 20, "record layout must match stream.py");
constexpr size_t kHeaderSize = 128;
}  // namespace

void read_stream(const std::string& path, StreamHeader& h, PointCloud& c) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open stream " + path);
    char buf[kHeaderSize];
    in.read(buf, kHeaderSize);
    if (!in) throw std::runtime_error(path + ": header too short");
    RawHeader raw;
    std::memcpy(&raw, buf, sizeof(raw));
    if (std::memcmp(raw.magic, "SLS1", 4) != 0 || raw.version != 1)
        throw std::runtime_error(path + ": not a Sagline stream v1 file");

    h.n_points = raw.n_points;
    for (int i = 0; i < 3; ++i) h.origin[i] = raw.origin[i];
    h.epsg = raw.epsg;
    h.flags = raw.flags;
    h.route_dir[0] = raw.route_dir[0];
    h.route_dir[1] = raw.route_dir[1];
    h.route_origin[0] = raw.route_origin[0];
    h.route_origin[1] = raw.route_origin[1];
    h.speed_mps = raw.speed_mps;
    h.duration_s = raw.duration_s;
    h.tile_id.assign(raw.tile_id, strnlen(raw.tile_id, sizeof(raw.tile_id)));

    std::vector<RawRecord> recs(h.n_points);
    in.read(reinterpret_cast<char*>(recs.data()), std::streamsize(recs.size() * sizeof(RawRecord)));
    if (static_cast<uint64_t>(in.gcount()) != recs.size() * sizeof(RawRecord))
        throw std::runtime_error(path + ": truncated point records");

    const size_t n = recs.size();
    c.x.resize(n); c.y.resize(n); c.z.resize(n); c.t.resize(n);
    c.intensity.resize(n); c.ret.resize(n); c.nret.resize(n);
    for (size_t i = 0; i < n; ++i) {
        c.x[i] = recs[i].x; c.y[i] = recs[i].y; c.z[i] = recs[i].z; c.t[i] = recs[i].t;
        c.intensity[i] = recs[i].intensity; c.ret[i] = recs[i].ret; c.nret[i] = recs[i].nret;
    }
}

}  // namespace sagline
