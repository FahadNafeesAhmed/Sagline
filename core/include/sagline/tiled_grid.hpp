// Ground surface built up block by block during the flight.
#pragma once

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "sagline/spatial.hpp"

namespace sagline {

// Ground surface built up block by block, stored in 64 x 64 cell chunks so
// it grows with the flight without knowing the area in advance.
class TiledGrid {
public:
    explicit TiledGrid(double cell) : cell_(cell) {}
    void set(double x, double y, float v) {
        const int64_t ix = int64_t(std::floor(x / cell_)), iy = int64_t(std::floor(y / cell_));
        auto& c = chunks_[GridIndex2D::key(ix >> 6, iy >> 6)];
        if (c.empty()) c.assign(64 * 64, NAN);
        c[size_t(iy & 63) * 64 + size_t(ix & 63)] = v;
    }
    float get(int64_t ix, int64_t iy) const {
        auto it = chunks_.find(GridIndex2D::key(ix >> 6, iy >> 6));
        return it == chunks_.end() ? NAN : it->second[size_t(iy & 63) * 64 + size_t(ix & 63)];
    }
    float sample(double x, double y) const {
        const double fx = x / cell_ - 0.5, fy = y / cell_ - 0.5;
        const int64_t ix = int64_t(std::floor(fx)), iy = int64_t(std::floor(fy));
        const double tx = fx - ix, ty = fy - iy;
        double s = 0, w = 0;
        for (int dy = 0; dy <= 1; ++dy)
            for (int dx = 0; dx <= 1; ++dx) {
                const float v = get(ix + dx, iy + dy);
                const double wt = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty);
                if (!std::isnan(v) && wt > 0) { s += wt * v; w += wt; }
            }
        if (w > 0) return float(s / w);
        for (int r = 1; r <= 5; ++r)  // nearest known cell
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    const float v = get(ix + dx, iy + dy);
                    if (!std::isnan(v)) return v;
                }
        return NAN;
    }

private:
    double cell_;
    std::unordered_map<uint64_t, std::vector<float>> chunks_;
};

}  // namespace sagline
