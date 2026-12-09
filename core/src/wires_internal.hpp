// Helpers shared by wires.cpp and leftovers.cpp; not part of the public API.
#pragma once

#include <vector>

#include "sagline/wires.hpp"

namespace sagline::detail {

// Share of [from, to] with points, in bins of `bin` metres.
double coverage_of(const std::vector<double>& u, double from, double to, double bin = 2.0);

// Frame whose u axis runs from (ax, ay) to (bx, by).
SpanFrame frame_between(double ax, double ay, double bx, double by);

// Along-line positions of the high points between spans (where a missed
// pole would stand), at least min_len apart and from either end.
std::vector<double> peak_cuts(const std::vector<double>& u, const std::vector<double>& z, double min_len);

}  // namespace sagline::detail
