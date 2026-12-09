// From classified points to spans: poles, the wires between them, and one
// fitted catenary per conductor.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "sagline/catenary_fit.hpp"

namespace sagline {

class Config;

struct WireParams {
    double link_gap = 2.5;           // wire points closer than this belong to one piece
    int min_points = 12;             // smallest conductor worth fitting
    double merge_offset = 0.6;       // curves closer than this everywhere are one conductor
    double corridor_half = 3.5;      // wires this far either side of the pole-to-pole line belong to the span
    double support_cell = 1.0;
    double support_min_height = 6.0; // a pole must reach this height above ground
    int support_min_points = 15;
    double attach_radius = 3.0;      // wires passing this close to a pole end at it
    int support_min_wire_points = 15;      // a pole must hold this many wire points near its top
    double support_max_shaft_radius = 0.8; // a shaft wider than this (m) is not a pole shaft
    double support_max_veg_share = 0.5;    // shaftless column this vegetated is a tree
    double span_min_length = 8.0;
    double span_max_length = 450.0;
    double span_min_coverage = 0.5;  // share of the span length that must show wire points
    double bin = 0.1;                // conductor separation histogram bin (m)
    double assign_radius = 0.6;      // a point joins a conductor this close to it
    static WireParams from(const Config& cfg);
};

struct Support {
    int id = -1;
    double x = 0, y = 0;          // pole axis, local frame
    double z_base = 0, z_top = 0;
    double s = 0;                 // along-track position (set by the pipeline)
    int n_points = 0;
    double shaft_radius = 1e9;    // 80th percentile distance of shaft points from the axis; 1e9 = no shaft seen
    int column_points = 0;        // support points within 1 m of the axis, 2 m or more above ground
    int wire_points = 0;          // wire points near the top (set by verify_support)
    double veg_share = 0;         // vegetation share of the column (set by verify_support)
    std::string reject;           // why verify_support turned it down; empty when accepted
};

// Pole candidates from support-class points: connected 1 m cells, tall enough.
std::vector<Support> find_supports(const float* x, const float* y, const float* z, const float* hag, size_t n,
                                   const WireParams& p);

// What the pole check needs from the rest of the cloud: how many points of
// a class lie in a vertical cylinder of radius r around (x, y), zlo..zhi.
struct SupportContext {
    std::function<int(double x, double y, double r, double zlo, double zhi)> wire_count, veg_count;
};

// A candidate is a support only if it holds wire: enough wire points near
// its top. A column with no thin shaft that is mostly vegetation is a tree
// trunk the classifier took for a pole. Fills wire_points, veg_share, reject.
bool verify_support(Support& s, const SupportContext& ctx, const WireParams& p);

struct ConductorFit {
    int id = -1;                   // unique over the flight (set by the pipeline)
    CatenaryFit fit;
    std::vector<int> members;      // indices into the wire point arrays
};

// A span's own frame: u along A -> B, v to the left, z up.
struct SpanFrame {
    double ax = 0, ay = 0, ex = 1, ey = 0;  // start point and unit direction
    double S = 0;
    void to_uv(double x, double y, double& u, double& v) const {
        const double dx = x - ax, dy = y - ay;
        u = dx * ex + dy * ey;
        v = -dx * ey + dy * ex;
    }
    void to_xy(double u, double v, double& x, double& y) const {
        x = ax + u * ex - v * ey;
        y = ay + u * ey + v * ex;
    }
};

struct Span {
    int id = -1;
    int support_a = -1, support_b = -1;  // -1 when that end is not at a found pole
    SpanFrame frame;
    bool partial = false;                // an end is missing (data edge or pole not found)
    double coverage = 0;                 // share of the span length with wire points
    std::vector<int> members;            // wire points inside the span corridor
    std::vector<ConductorFit> conductors;
    int unassigned = 0;                  // wire points no conductor claimed
};

// Spans between pairs of poles that wire points connect. `taken` marks wire
// points already used by earlier spans (in) and is updated (out).
std::vector<Span> spans_between_supports(const float* x, const float* y, const float* z, size_t n,
                                         const std::vector<Support>& supports, const std::vector<int>& candidate_pairs,
                                         const WireParams& p, std::vector<char>& taken);

// Wire pieces no pole-to-pole span explains (pole missed, or cut by the data
// edge): one partial span per connected piece. In flight, s_along gives each
// point's distance along the route: a piece is only handled once all of it
// lies before s_cutoff, so it can no longer grow. A handled piece is never
// looked at again, whether or not it becomes a span.
std::vector<Span> spans_from_leftovers(const float* x, const float* y, const float* z, size_t n,
                                       const std::vector<Support>& supports, const WireParams& p, std::vector<char>& taken,
                                       const float* s_along = nullptr, double s_cutoff = 1e300);

// Split a span's points into conductors and fit each one.
void separate_and_fit(const float* x, const float* y, const float* z, Span& span, const WireParams& p);

}  // namespace sagline
