// Individual trees from vegetation points: canopy height map, tree tops,
// and crowns grown down from each top (marker watershed).
#pragma once

#include <vector>

namespace sagline {

class Config;

struct TreeParams {
    double cell = 0.5;              // canopy height map cell (m)
    double min_height = 2.5;        // lower tops are shrubs, not trees
    double crown_floor = 1.0;       // crown cells must stand this high
    double max_crown_radius = 12.0; // no crown reaches further from its top
    // A segment this small and this thin is a pole (or a piece of one) the
    // classifier called vegetation, not a tree: fewer than thin_max_points
    // points, 80% of them within thin_radius of its axis.
    int thin_max_points = 150;
    double thin_radius = 0.7;
    static TreeParams from(const Config& cfg);
};

struct TreeSeg {
    double top_x = 0, top_y = 0, top_z = 0;  // highest point
    double height = 0;                       // its height above ground
    double crown_x = 0, crown_y = 0;         // crown centre (cell centroid)
    double crown_radius = 0;                 // radius of a circle with the crown's area
    int n_points = 0;
    double spread = 0;                       // 80th percentile plan distance of its points from their median (m)
    bool touches_edge = false;               // crown reaches the edge of the window: may be cut
};

// Returns the trees; point_tree[i] is the tree of point i or -1.
std::vector<TreeSeg> segment_trees(const float* x, const float* y, const float* z, const float* hag, size_t n,
                                   const TreeParams& p, std::vector<int>& point_tree);

// Search radius for a tree top of height h (m): taller trees have wider crowns.
double top_window(double h);

}  // namespace sagline
