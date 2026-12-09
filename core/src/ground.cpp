#include "sagline/ground.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>

#include "sagline/config.hpp"

namespace sagline {

GroundParams GroundParams::from(const Config& cfg) {
    GroundParams p;
    p.cell = float(cfg.num("ground.cell_m"));
    p.max_window_m = float(cfg.num("ground.max_window_m"));
    p.slope = float(cfg.num("ground.slope"));
    p.elev_threshold = float(cfg.num("ground.elev_threshold_m"));
    p.elev_scaler = float(cfg.num("ground.elev_scaler"));
    if (!(p.cell > 0.f) || !(p.max_window_m >= p.cell)) throw std::runtime_error("ground.cell_m / ground.max_window_m out of range");
    return p;
}

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Sliding-window minimum or maximum over one line of values (monotonic deque,
// O(n) whatever the window size).
template <bool kMin>
void slide_line(const float* in, float* out, int n, int stride, int r) {
    std::deque<int> dq;
    auto better = [](float a, float b) { return kMin ? a <= b : a >= b; };
    int right = 0;
    for (int i = 0; i < n; ++i) {
        const int hi = std::min(n - 1, i + r);
        for (; right <= hi; ++right) {
            while (!dq.empty() && better(in[right * stride], in[dq.back() * stride])) dq.pop_back();
            dq.push_back(right);
        }
        while (dq.front() < i - r) dq.pop_front();
        out[i * stride] = in[dq.front() * stride];
    }
}

// Square-window erosion (kMin) or dilation, separable: rows then columns.
template <bool kMin>
Grid2D filter(const Grid2D& g, int r) {
    Grid2D tmp = g, out = g;
#pragma omp parallel for schedule(static)
    for (int iy = 0; iy < g.ny; ++iy)
        slide_line<kMin>(&g.v[size_t(iy) * g.nx], &tmp.v[size_t(iy) * g.nx], g.nx, 1, r);
#pragma omp parallel for schedule(static)
    for (int ix = 0; ix < g.nx; ++ix)
        slide_line<kMin>(&tmp.v[ix], &out.v[ix], g.ny, g.nx, r);
    return out;
}
}  // namespace

float Grid2D::sample(double x, double y) const {
    double fx = (x - x0) / cell - 0.5, fy = (y - y0) / cell - 0.5;
    fx = std::min(std::max(fx, 0.0), double(nx - 1));
    fy = std::min(std::max(fy, 0.0), double(ny - 1));
    const int ix = std::min(int(fx), nx - 2 < 0 ? 0 : nx - 2);
    const int iy = std::min(int(fy), ny - 2 < 0 ? 0 : ny - 2);
    const int ix1 = std::min(ix + 1, nx - 1), iy1 = std::min(iy + 1, ny - 1);
    const float tx = float(fx - ix), ty = float(fy - iy);
    const float a = at(ix, iy) * (1 - tx) + at(ix1, iy) * tx;
    const float b = at(ix, iy1) * (1 - tx) + at(ix1, iy1) * tx;
    return a * (1 - ty) + b * ty;
}

void inpaint(Grid2D& g, int max_passes) {
    std::vector<int> todo;
    for (int i = 0; i < g.nx * g.ny; ++i)
        if (std::isnan(g.v[i])) todo.push_back(i);
    if (todo.size() == g.v.size()) {  // nothing to fill from
        std::fill(g.v.begin(), g.v.end(), 0.f);
        return;
    }
    std::vector<float> next;
    for (int pass = 0; pass < max_passes && !todo.empty(); ++pass) {
        next.assign(todo.size(), kNaN);
        for (size_t k = 0; k < todo.size(); ++k) {
            const int ix = todo[k] % g.nx, iy = todo[k] / g.nx;
            float sum = 0.f;
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int jx = ix + dx, jy = iy + dy;
                    if ((dx || dy) && jx >= 0 && jy >= 0 && jx < g.nx && jy < g.ny) {
                        const float v = g.at(jx, jy);
                        if (!std::isnan(v)) { sum += v; ++cnt; }
                    }
                }
            if (cnt) next[k] = sum / cnt;
        }
        std::vector<int> still;
        for (size_t k = 0; k < todo.size(); ++k) {
            if (std::isnan(next[k])) still.push_back(todo[k]);
            else g.v[todo[k]] = next[k];
        }
        todo.swap(still);
    }
}

GroundResult smrf_ground(const float* x, const float* y, const float* z, size_t n, const GroundParams& p) {
    GroundResult res;
    float xmin = 1e30f, ymin = 1e30f, xmax = -1e30f, ymax = -1e30f;
#pragma omp parallel for reduction(min : xmin, ymin) reduction(max : xmax, ymax)
    for (long long i = 0; i < (long long)n; ++i) {
        xmin = std::min(xmin, x[i]); xmax = std::max(xmax, x[i]);
        ymin = std::min(ymin, y[i]); ymax = std::max(ymax, y[i]);
    }
    Grid2D zmin;
    zmin.cell = p.cell;
    zmin.x0 = std::floor(xmin / p.cell) * p.cell - p.cell;
    zmin.y0 = std::floor(ymin / p.cell) * p.cell - p.cell;
    zmin.nx = int((xmax - zmin.x0) / p.cell) + 2;
    zmin.ny = int((ymax - zmin.y0) / p.cell) + 2;
    zmin.v.assign(size_t(zmin.nx) * zmin.ny, std::numeric_limits<float>::infinity());

    // 1. lowest point per cell (each thread fills its own copy, then merge)
    const int nthreads = omp_get_max_threads();
    std::vector<std::vector<float>> local(nthreads, zmin.v);
#pragma omp parallel
    {
        auto& mine = local[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long long i = 0; i < (long long)n; ++i) {
            const int ix = int((x[i] - zmin.x0) / p.cell), iy = int((y[i] - zmin.y0) / p.cell);
            float& c = mine[size_t(iy) * zmin.nx + ix];
            c = std::min(c, z[i]);
        }
    }
    for (auto& mine : local)
        for (size_t k = 0; k < zmin.v.size(); ++k) zmin.v[k] = std::min(zmin.v[k], mine[k]);
    for (auto& v : zmin.v)
        if (std::isinf(v)) { v = kNaN; ++res.empty_cells; }

    // 2. drop isolated low outliers (more than 2 m under all their neighbours)
    Grid2D clean = zmin;
    for (int iy = 1; iy + 1 < zmin.ny; ++iy)
        for (int ix = 1; ix + 1 < zmin.nx; ++ix) {
            const float c = zmin.at(ix, iy);
            if (std::isnan(c)) continue;
            float lowest = 1e30f;
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if ((dx || dy) && !std::isnan(zmin.at(ix + dx, iy + dy))) {
                        lowest = std::min(lowest, zmin.at(ix + dx, iy + dy));
                        ++cnt;
                    }
            if (cnt >= 3 && c < lowest - 2.f) clean.at(ix, iy) = kNaN;
        }

    // 3. progressive opening (SMRF)
    Grid2D last = clean;
    inpaint(last);
    std::vector<uint8_t> object(last.v.size(), 0);
    const int max_r = std::max(1, int(std::lround(p.max_window_m / p.cell)));
    for (int r = 1; r <= max_r; ++r) {
        const Grid2D opened = filter<false>(filter<true>(last, r), r);
        const float thr = p.slope * r * p.cell;
        for (size_t k = 0; k < last.v.size(); ++k)
            if (last.v[k] - opened.v[k] > thr) object[k] = 1;
        last = opened;
    }

    // 4. ground surface = lowest points of non-object cells, holes filled
    res.dem = clean;
    for (size_t k = 0; k < object.size(); ++k)
        if (object[k]) { res.dem.v[k] = kNaN; ++res.object_cells; }
    inpaint(res.dem);

    // 5. per-cell distance threshold grows with the local ground slope
    res.threshold = res.dem;
    for (int iy = 0; iy < res.dem.ny; ++iy)
        for (int ix = 0; ix < res.dem.nx; ++ix) {
            const int xa = std::max(ix - 1, 0), xb = std::min(ix + 1, res.dem.nx - 1);
            const int ya = std::max(iy - 1, 0), yb = std::min(iy + 1, res.dem.ny - 1);
            const float gx = (res.dem.at(xb, iy) - res.dem.at(xa, iy)) / (float(xb - xa) * p.cell + 1e-6f);
            const float gy = (res.dem.at(ix, yb) - res.dem.at(ix, ya)) / (float(yb - ya) * p.cell + 1e-6f);
            res.threshold.at(ix, iy) = p.elev_threshold + p.elev_scaler * std::sqrt(gx * gx + gy * gy);
        }
    return res;
}

}  // namespace sagline
