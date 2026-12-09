#include "sagline/trees.hpp"

#include <algorithm>
#include <cmath>
#include <queue>

#include "sagline/config.hpp"

namespace sagline {

TreeParams TreeParams::from(const Config& cfg) {
    TreeParams p;
    p.cell = cfg.num("tree.chm_cell_m");
    p.min_height = cfg.num("tree.min_height_m");
    p.crown_floor = cfg.num("tree.crown_floor_m", p.crown_floor);
    p.max_crown_radius = cfg.num("tree.max_crown_radius_m", p.max_crown_radius);
    p.thin_max_points = int(cfg.num("tree.thin_max_points", p.thin_max_points));
    p.thin_radius = cfg.num("tree.thin_radius_m", p.thin_radius);
    return p;
}

// Popescu & Wynne (2004) fit crown width to height for mixed stands; this is
// a gentler linear version that keeps neighbouring tops apart in dense stands.
double top_window(double h) { return std::max(1.0, std::min(3.5, 0.6 + 0.07 * h)); }

namespace {

// Measure each segment's spread; drop the small thin ones (poles) and renumber.
std::vector<TreeSeg> drop_thin(std::vector<TreeSeg> trees, const float* x, const float* y, size_t n,
                               const TreeParams& p, std::vector<int>& point_tree) {
    std::vector<std::vector<int>> members(trees.size());
    for (size_t i = 0; i < n; ++i)
        if (point_tree[i] >= 0 && trees[point_tree[i]].n_points < p.thin_max_points) members[point_tree[i]].push_back(int(i));
    std::vector<int> renum(trees.size(), -1);
    std::vector<TreeSeg> kept;
    std::vector<double> a, b, r;
    for (size_t l = 0; l < trees.size(); ++l) {
        const std::vector<int>& m = members[l];
        if (!m.empty()) {
            a.clear(); b.clear(); r.clear();
            for (int i : m) { a.push_back(x[i]); b.push_back(y[i]); }
            const size_t h = a.size() / 2;
            std::nth_element(a.begin(), a.begin() + h, a.end());
            std::nth_element(b.begin(), b.begin() + h, b.end());
            const double mx = a[h], my = b[h];
            for (int i : m) r.push_back(std::hypot(x[i] - mx, y[i] - my));
            const size_t q = std::min(r.size() - 1, size_t(0.8 * double(r.size())));
            std::nth_element(r.begin(), r.begin() + q, r.end());
            trees[l].spread = r[q];
            if (trees[l].spread < p.thin_radius) continue;
        } else {
            trees[l].spread = -1;  // large: not measured
        }
        renum[l] = int(kept.size());
        kept.push_back(trees[l]);
    }
    for (int& t : point_tree)
        if (t >= 0) t = renum[t];
    return kept;
}

}  // namespace

std::vector<TreeSeg> segment_trees(const float* x, const float* y, const float* z, const float* hag, size_t n,
                                   const TreeParams& p, std::vector<int>& point_tree) {
    point_tree.assign(n, -1);
    std::vector<TreeSeg> trees;
    if (n == 0) return trees;
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    for (size_t i = 0; i < n; ++i) {
        x0 = std::min(x0, x[i]); x1 = std::max(x1, x[i]);
        y0 = std::min(y0, y[i]); y1 = std::max(y1, y[i]);
    }
    const double c = p.cell;
    const int nx = int((x1 - x0) / c) + 1, ny = int((y1 - y0) / c) + 1;
    auto cell_of = [&](size_t i) { return size_t(int((y[i] - y0) / c)) * nx + size_t(int((x[i] - x0) / c)); };

    // canopy height map: highest point per cell, then a light 3x3 smoothing
    std::vector<float> chm(size_t(nx) * ny, 0.f), sm(chm.size(), 0.f);
    for (size_t i = 0; i < n; ++i) {
        float& v = chm[cell_of(i)];
        v = std::max(v, hag[i]);
    }
    static const float k[3] = {1.f, 2.f, 1.f};
    for (int iy = 0; iy < ny; ++iy)
        for (int ix = 0; ix < nx; ++ix) {
            float s = 0.f, w = 0.f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int jx = ix + dx, jy = iy + dy;
                    if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                    const float kw = k[dx + 1] * k[dy + 1];
                    s += kw * chm[size_t(jy) * nx + jx];
                    w += kw;
                }
            sm[size_t(iy) * nx + ix] = s / w;
        }

    // tops: highest cell within a height-dependent circle (ties: lower index wins)
    std::vector<int> label(sm.size(), -1);
    std::vector<int> top_cell;
    for (int iy = 0; iy < ny; ++iy)
        for (int ix = 0; ix < nx; ++ix) {
            const size_t ci = size_t(iy) * nx + ix;
            const float h = sm[ci];
            if (h < p.min_height) continue;
            const int r = int(std::ceil(top_window(h) / c));
            bool top = true;
            for (int dy = -r; dy <= r && top; ++dy)
                for (int dx = -r; dx <= r && top; ++dx) {
                    if ((!dx && !dy) || dx * dx + dy * dy > r * r) continue;
                    const int jx = ix + dx, jy = iy + dy;
                    if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                    const size_t cj = size_t(jy) * nx + jx;
                    top = sm[cj] < h || (sm[cj] == h && cj > ci);
                }
            if (top) {
                label[ci] = int(top_cell.size());
                top_cell.push_back(int(ci));
            }
        }

    // crowns: flood down from every top, highest cells first. A cell is
    // labelled when it leaves the queue, so by then every higher neighbour
    // already has its label; it joins the neighbour whose surface continues
    // into it most smoothly (smallest step per metre). Where a tall crown's
    // edge drops onto a shorter tree's slope, this keeps the slope with the
    // shorter tree instead of giving it to whichever flood arrived first.
    // The flood runs on the raw height map: smoothing helps find tops but
    // would smear a tall crown's edge onto the cells of the tree beside it.
    const std::vector<float>& fl = chm;
    using Item = std::pair<float, int>;
    std::priority_queue<Item> pq;
    const double max_r2 = (p.max_crown_radius / c) * (p.max_crown_radius / c);
    auto push_neighbours = [&](int ci) {
        const int ix = ci % nx, iy = ci / nx;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int jx = ix + dx, jy = iy + dy;
                if ((!dx && !dy) || jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                const size_t cj = size_t(jy) * nx + jx;
                if (label[cj] < 0 && chm[cj] >= p.crown_floor) pq.push({fl[cj], int(cj)});
            }
    };
    for (int t : top_cell) push_neighbours(t);
    while (!pq.empty()) {
        const int ci = pq.top().second;
        pq.pop();
        if (label[ci] >= 0) continue;
        const int ix = ci % nx, iy = ci / nx;
        const double h = fl[ci];
        int best = -1;
        double best_step = 1e30;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int jx = ix + dx, jy = iy + dy;
                if ((!dx && !dy) || jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                const int l = label[size_t(jy) * nx + jx];
                if (l < 0) continue;
                const double rise = double(fl[size_t(jy) * nx + jx]) - h;
                if (rise < -0.25) continue;  // a crown never climbs more than 0.25 m
                const int t = top_cell[l], tx = t % nx, ty = t / nx;
                if (double(ix - tx) * (ix - tx) + double(iy - ty) * (iy - ty) > max_r2) continue;
                const double step = std::fabs(rise) / ((dx && dy) ? M_SQRT2 : 1.0);
                if (step < best_step) { best_step = step; best = l; }
            }
        if (best < 0) continue;  // a later, lower neighbour may still claim it
        label[ci] = best;
        push_neighbours(ci);
    }

    trees.resize(top_cell.size());
    std::vector<int> cells(top_cell.size(), 0);
    std::vector<double> best(top_cell.size(), -1e30);
    for (int iy = 0; iy < ny; ++iy)
        for (int ix = 0; ix < nx; ++ix) {
            const int l = label[size_t(iy) * nx + ix];
            if (l < 0) continue;
            ++cells[l];
            trees[l].crown_x += x0 + (ix + 0.5) * c;
            trees[l].crown_y += y0 + (iy + 0.5) * c;
            trees[l].touches_edge |= ix == 0 || iy == 0 || ix == nx - 1 || iy == ny - 1;
        }
    for (size_t i = 0; i < n; ++i) {
        const int l = label[cell_of(i)];
        if (l < 0) continue;
        point_tree[i] = l;
        TreeSeg& t = trees[l];
        ++t.n_points;
        if (hag[i] > best[l]) {
            best[l] = hag[i];
            t.top_x = x[i]; t.top_y = y[i]; t.top_z = z[i]; t.height = hag[i];
        }
    }
    for (size_t l = 0; l < trees.size(); ++l) {
        trees[l].crown_x /= std::max(cells[l], 1);
        trees[l].crown_y /= std::max(cells[l], 1);
        trees[l].crown_radius = std::sqrt(cells[l] * c * c / M_PI);
    }
    return drop_thin(std::move(trees), x, y, n, p, point_tree);
}

}  // namespace sagline
