// A plain 2-D grid index: point ids bucketed by (x, y) cell. Enough for the
// neighbour queries of the wire, pole and tree stages.
#pragma once

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sagline {

class GridIndex2D {
public:
    explicit GridIndex2D(double cell = 1.0) : cell_(cell) {}

    static uint64_t key(int64_t ix, int64_t iy) { return (uint64_t(ix + (1 << 30)) << 32) | uint64_t(iy + (1 << 30)); }
    int64_t cx(double x) const { return int64_t(std::floor(x / cell_)); }
    int64_t cy(double y) const { return int64_t(std::floor(y / cell_)); }
    double cell() const { return cell_; }

    void insert(int id, double x, double y) { cells_[key(cx(x), cy(y))].push_back(id); }
    void clear() { cells_.clear(); }

    // Calls f(id) for every id in cells overlapping the square of half-width r around (x, y).
    template <class F>
    void around(double x, double y, double r, F&& f) const {
        const int64_t x0 = cx(x - r), x1 = cx(x + r), y0 = cy(y - r), y1 = cy(y + r);
        for (int64_t ix = x0; ix <= x1; ++ix)
            for (int64_t iy = y0; iy <= y1; ++iy) {
                auto it = cells_.find(key(ix, iy));
                if (it == cells_.end()) continue;
                for (int id : it->second) f(id);
            }
    }

    // Ids in cells overlapping an axis-aligned box.
    template <class F>
    void in_box(double xmin, double ymin, double xmax, double ymax, F&& f) const {
        for (int64_t ix = cx(xmin); ix <= cx(xmax); ++ix)
            for (int64_t iy = cy(ymin); iy <= cy(ymax); ++iy) {
                auto it = cells_.find(key(ix, iy));
                if (it == cells_.end()) continue;
                for (int id : it->second) f(id);
            }
    }

private:
    double cell_;
    std::unordered_map<uint64_t, std::vector<int>> cells_;
};

// Union-find with path halving.
class UnionFind {
public:
    explicit UnionFind(int n) : p_(n) { for (int i = 0; i < n; ++i) p_[i] = i; }
    int find(int a) {
        while (p_[a] != a) { p_[a] = p_[p_[a]]; a = p_[a]; }
        return a;
    }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a != b) p_[a < b ? b : a] = a < b ? a : b;
    }
private:
    std::vector<int> p_;
};

}  // namespace sagline
