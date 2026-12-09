// Poles: candidates from support-class points, then the check that a
// candidate really is a pole holding wire.
#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include "sagline/spatial.hpp"
#include "sagline/wires.hpp"

namespace sagline {

// ------------------------------------------------------------------ supports

std::vector<Support> find_supports(const float* x, const float* y, const float* z, const float* hag, size_t n,
                                   const WireParams& p) {
    std::unordered_map<uint64_t, int> cell_id;
    std::vector<std::vector<int>> cell_pts;
    std::vector<std::pair<int64_t, int64_t>> cell_xy;
    for (size_t i = 0; i < n; ++i) {
        const int64_t ix = int64_t(std::floor(x[i] / p.support_cell)), iy = int64_t(std::floor(y[i] / p.support_cell));
        auto [it, fresh] = cell_id.emplace(GridIndex2D::key(ix, iy), int(cell_pts.size()));
        if (fresh) { cell_pts.emplace_back(); cell_xy.emplace_back(ix, iy); }
        cell_pts[it->second].push_back(int(i));
    }
    UnionFind uf(int(cell_pts.size()));
    for (size_t c = 0; c < cell_pts.size(); ++c)
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                auto it = cell_id.find(GridIndex2D::key(cell_xy[c].first + dx, cell_xy[c].second + dy));
                if (it != cell_id.end()) uf.unite(int(c), it->second);
            }
    std::map<int, std::vector<int>> comps;
    for (size_t c = 0; c < cell_pts.size(); ++c) {
        auto& v = comps[uf.find(int(c))];
        v.insert(v.end(), cell_pts[c].begin(), cell_pts[c].end());
    }
    std::vector<Support> out;
    for (auto& [root, pts] : comps) {
        if (int(pts.size()) < p.support_min_points) continue;
        float top_hag = -1e30f, top_z = -1e30f, base_z = 0;
        for (int i : pts)
            if (hag[i] > top_hag) { top_hag = hag[i]; top_z = z[i]; base_z = z[i] - hag[i]; }
        if (top_hag < p.support_min_height) continue;
        // pole axis from the lower half (the shaft), not the crossarm on top
        std::vector<double> sx, sy;
        for (int i : pts)
            if (hag[i] < 0.6f * top_hag) { sx.push_back(x[i]); sy.push_back(y[i]); }
        if (sx.size() < 3)
            for (int i : pts) { sx.push_back(x[i]); sy.push_back(y[i]); }
        std::nth_element(sx.begin(), sx.begin() + sx.size() / 2, sx.end());
        std::nth_element(sy.begin(), sy.begin() + sy.size() / 2, sy.end());
        Support s;
        s.x = sx[sx.size() / 2];
        s.y = sy[sy.size() / 2];
        s.z_top = top_z;
        s.z_base = base_z;
        s.n_points = int(pts.size());
        // shaft: how tightly the lower part hugs the axis; column: how much of it stands on the axis
        std::vector<double> shaft;
        for (int i : pts) {
            const double d = std::hypot(x[i] - s.x, y[i] - s.y);
            if (d <= 1.0 && hag[i] > 1.0f && hag[i] < 0.6f * top_hag) shaft.push_back(d);
            if (d <= 1.0 && hag[i] >= 2.0f) ++s.column_points;
        }
        if (shaft.size() >= 3) {
            const size_t k = std::min(shaft.size() - 1, size_t(0.8 * double(shaft.size())));
            std::nth_element(shaft.begin(), shaft.begin() + k, shaft.end());
            s.shaft_radius = shaft[k];
        }
        out.push_back(s);
    }
    return out;
}

// ------------------------------------------------------------------- spans

bool verify_support(Support& s, const SupportContext& ctx, const WireParams& p) {
    const double h = s.z_top - s.z_base;
    s.wire_points = ctx.wire_count ? ctx.wire_count(s.x, s.y, p.attach_radius, s.z_base + 0.5 * h, s.z_top + 3.0) : 0;
    const int veg = ctx.veg_count ? ctx.veg_count(s.x, s.y, 1.0, s.z_base + 2.0, s.z_top + 3.0) : 0;
    s.veg_share = veg + s.column_points > 0 ? double(veg) / double(veg + s.column_points) : 0.0;
    s.reject.clear();
    if (s.wire_points < p.support_min_wire_points) s.reject = "no wire at the top";
    else if (s.shaft_radius > p.support_max_shaft_radius && s.veg_share >= p.support_max_veg_share)
        s.reject = "no thin shaft and mostly vegetation";
    return s.reject.empty();
}

}  // namespace sagline
