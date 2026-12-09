#include "sagline/orphans.hpp"

#include <algorithm>
#include <cmath>

namespace sagline {

int OrphanWire::find(int a) {
    while (parent_[a] != a) {
        parent_[a] = parent_[parent_[a]];
        a = parent_[a];
    }
    return a;
}

void OrphanWire::unite(int a, int b) {
    a = find(a);
    b = find(b);
    if (a == b) return;
    if (th_[a].waiting.size() < th_[b].waiting.size()) std::swap(a, b);
    parent_[b] = a;
    Thread &A = th_[a], &B = th_[b];
    A.x0 = std::min(A.x0, B.x0); A.y0 = std::min(A.y0, B.y0);
    A.x1 = std::max(A.x1, B.x1); A.y1 = std::max(A.y1, B.y1);
    A.waiting.insert(A.waiting.end(), B.waiting.begin(), B.waiting.end());
    std::vector<int>().swap(B.waiting);
    dirty_.push_back(a);
}

double OrphanWire::thread_length(size_t i) {
    const Thread& t = th_[find(int(i))];
    return std::hypot(t.x1 - t.x0, t.y1 - t.y0);
}

bool OrphanWire::offer(double x, double y, double z, int clutter, const float* ax, const float* ay,
                       const GridIndex2D& all) {
    double n = 0, mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
    std::vector<int> nb;
    all.around(x, y, p_.radius, [&](int k) {
        if (std::hypot(ax[k] - x, ay[k] - y) <= p_.radius) nb.push_back(k);
    });
    if (int(nb.size()) < p_.min_neighbours) return false;
    for (int k : nb) { mx += ax[k]; my += ay[k]; n += 1; }
    mx /= n; my /= n;
    for (int k : nb) {
        const double dx = ax[k] - mx, dy = ay[k] - my;
        sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
    }
    sxx /= n; sxy /= n; syy /= n;
    const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
    const double l1 = 0.5 * tr + std::sqrt(std::max(0.0, 0.25 * tr * tr - det));
    if (tr <= 0 || l1 / tr < p_.min_linearity || std::sqrt(l1) < p_.min_spread) return false;

    const int me = int(x_.size());
    x_.push_back(float(x));
    y_.push_back(float(y));
    z_.push_back(float(z));
    parent_.push_back(me);
    th_.push_back(Thread{float(x), float(y), float(x), float(y), {}});
    if (clutter <= p_.max_clutter) th_.back().waiting.push_back(me);
    dirty_.push_back(me);
    const double l2 = p_.link * p_.link;
    std::vector<int> close;
    all_.around(x, y, p_.link, [&](int k) {
        const double dx = x_[k] - x, dy = y_[k] - y, dz = z_[k] - z;
        if (dx * dx + dy * dy + dz * dz <= l2) close.push_back(k);
    });
    for (int k : close) unite(me, k);
    all_.insert(me, x, y);
    return true;
}

std::vector<int> OrphanWire::activate() {
    std::vector<int> fresh;
    for (int d : dirty_) {
        Thread& t = th_[find(d)];
        if (t.waiting.empty() || std::hypot(t.x1 - t.x0, t.y1 - t.y0) < p_.min_thread) continue;
        for (int k : t.waiting) {
            index_.insert(k, x_[k], y_[k]);
            fresh.push_back(k);
        }
        used_ += t.waiting.size();
        std::vector<int>().swap(t.waiting);
    }
    dirty_.clear();
    return fresh;
}

double OrphanWire::distance(const float* x, const float* y, const float* z, const std::vector<int>& pts, double cx,
                            double cy, double plan_reach, double reach, int* nearest, double ignore_below) const {
    std::vector<int> cand;
    index_.around(cx, cy, plan_reach, [&](int k) {
        if (std::hypot(x_[k] - cx, y_[k] - cy) <= plan_reach) cand.push_back(k);
    });
    double best = std::numeric_limits<double>::infinity();
    if (cand.empty()) return best;
    double r2 = reach * reach;
    const double i2 = ignore_below * ignore_below;
    for (size_t m = 0; m < pts.size(); ++m) {
        const int i = pts[m];
        double mine = std::numeric_limits<double>::infinity();
        for (int k : cand) {
            const double dx = x[i] - x_[k], dy = y[i] - y_[k], dz = z[i] - z_[k];
            mine = std::min(mine, dx * dx + dy * dy + dz * dz);
        }
        if (mine < i2) continue;  // the point lies on the wire: it is wire
        if (mine < r2) {
            r2 = mine;
            best = std::sqrt(mine);
            if (nearest) *nearest = int(m);
        }
    }
    return best;
}

}  // namespace sagline
