// Bare-earth surface from a point cloud: the Simple Morphological Filter
// (SMRF, Pingel, Clarke & McBride 2013, ISPRS J. 77:21-30).
//
// Idea: take the lowest point in each 1 m cell. Repeatedly "open" that
// surface (erode then dilate) with bigger and bigger windows. Anything that
// sticks up more than slope * window above the opened surface (a car, a
// house, a tree) is not ground. Fill the holes they leave, and you have the
// ground. Every point then gets a height above ground (HAG).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sagline {

class Config;

struct Grid2D {
    double x0 = 0, y0 = 0;  // lower-left corner of cell (0,0), local frame
    float cell = 1.f;
    int nx = 0, ny = 0;
    std::vector<float> v;   // row-major, v[iy * nx + ix]

    float& at(int ix, int iy) { return v[size_t(iy) * nx + ix]; }
    float at(int ix, int iy) const { return v[size_t(iy) * nx + ix]; }
    // Bilinear sample at cell centres; clamps outside the grid.
    float sample(double x, double y) const;
};

struct GroundParams {
    float cell = 1.f;
    float max_window_m = 18.f;
    float slope = 0.15f;
    float elev_threshold = 0.45f;
    float elev_scaler = 1.2f;
    static GroundParams from(const Config& cfg);  // ground.* keys
};

struct GroundResult {
    Grid2D dem;        // ground surface height
    Grid2D threshold;  // per cell: points this close to the surface are ground
    int object_cells = 0, empty_cells = 0;
};

GroundResult smrf_ground(const float* x, const float* y, const float* z, size_t n, const GroundParams& p);

// Fill NaN cells from their neighbours (repeated averaging until done).
void inpaint(Grid2D& g, int max_passes = 100000);

}  // namespace sagline
