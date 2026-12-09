// Wire that no pole pair claimed: split into straight runs, end runs at
// missed angle poles, cut at high points, and hand out partial spans.
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>

#include "sagline/spatial.hpp"
#include "sagline/wires.hpp"
#include "wires_internal.hpp"

namespace sagline {

using detail::coverage_of;
using detail::frame_between;
using detail::peak_cuts;

namespace {

// Straight runs of wire inside one connected piece. A piece joined through a
// missed pole bends or branches, so one axis for the whole piece is
// meaningless; each straight run becomes its own span candidate. RANSAC in
// plan view with a fixed seed, so a run comes out the same every time.
struct StraightRun {
    std::vector<int> pts;
    double ax = 0, ay = 0, ex = 1, ey = 0;
    double lo = NAN, hi = NAN;  // ends fixed at a missed angle pole (along the line), NAN when open
};

std::vector<StraightRun> straight_runs(const float* x, const float* y, std::vector<int> pts, const WireParams& p) {
    std::vector<StraightRun> runs;
    std::vector<std::array<double, 4>> lines;  // point on the line, unit direction
    const std::vector<int> all = pts;
    std::mt19937 rng(12345);
    const double tol = std::min(p.corridor_half, 2.0);
    const size_t need = size_t(3 * p.min_points);
    auto perp = [&](int k, double ax, double ay, double ex, double ey) {
        return std::fabs(-(x[k] - ax) * ey + (y[k] - ay) * ex);
    };
    for (int line = 0; line < 32 && pts.size() >= need; ++line) {
        std::uniform_int_distribution<size_t> pick(0, pts.size() - 1);
        std::vector<int> sample;  // score lines on at most 2000 points
        for (size_t k = 0; k < pts.size(); k += std::max<size_t>(1, pts.size() / 2000)) sample.push_back(pts[k]);
        size_t best_n = 0;
        double bx = 0, by = 0, bex = 1, bey = 0;
        for (int it = 0; it < 96; ++it) {
            const int i = pts[pick(rng)], j = pts[pick(rng)];
            const double dx = x[j] - x[i], dy = y[j] - y[i], len = std::hypot(dx, dy);
            if (len < 3.0) continue;
            size_t n = 0;
            for (int k : sample) n += perp(k, x[i], y[i], dx / len, dy / len) <= tol;
            if (n > best_n) { best_n = n; bx = x[i]; by = y[i]; bex = dx / len; bey = dy / len; }
        }
        // refine: principal axis of the inliers
        double mx = 0, my = 0;
        std::vector<int> in;
        for (int k : pts)
            if (perp(k, bx, by, bex, bey) <= tol) { in.push_back(k); mx += x[k]; my += y[k]; }
        if (in.size() < need) break;
        mx /= in.size(); my /= in.size();
        double sxx = 0, sxy = 0, syy = 0;
        for (int k : in) {
            const double dx = x[k] - mx, dy = y[k] - my;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        const double ang = 0.5 * std::atan2(2 * sxy, sxx - syy), ex = std::cos(ang), ey = std::sin(ang);
        lines.push_back({mx, my, ex, ey});
        std::vector<int> rest;
        for (int k : pts)
            if (perp(k, mx, my, ex, ey) > tol) rest.push_back(k);
        pts.swap(rest);  // everything on this line is used up
    }
    // Each point goes to the nearest line, not the first one found: near a
    // corner the first line's band also covers the start of the other leg.
    std::vector<std::vector<std::pair<double, int>>> on(lines.size());
    for (int pass = 0; pass < 2; ++pass) {
        for (auto& o : on) o.clear();
        for (int k : all) {
            int best = -1;
            double bd = tol;
            for (size_t l = 0; l < lines.size(); ++l) {
                const double d = perp(k, lines[l][0], lines[l][1], lines[l][2], lines[l][3]);
                if (d <= bd) { bd = d; best = int(l); }
            }
            if (best >= 0)
                on[best].push_back({(x[k] - lines[best][0]) * lines[best][2] + (y[k] - lines[best][1]) * lines[best][3], k});
        }
        if (pass == 1) break;
        for (size_t l = 0; l < lines.size(); ++l) {  // refit each line on its own points only
            if (on[l].size() < need) continue;
            double mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
            for (const auto& q : on[l]) { mx += x[q.second]; my += y[q.second]; }
            mx /= on[l].size(); my /= on[l].size();
            for (const auto& q : on[l]) {
                const double dx = x[q.second] - mx, dy = y[q.second] - my;
                sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
            }
            const double ang = 0.5 * std::atan2(2 * sxy, sxx - syy);
            lines[l] = {mx, my, std::cos(ang), std::sin(ang)};
        }
    }
    for (size_t l = 0; l < lines.size(); ++l) {
        std::sort(on[l].begin(), on[l].end());
        size_t r0 = 0;
        for (size_t r = 1; r <= on[l].size(); ++r) {
            if (r < on[l].size() && on[l][r].first - on[l][r - 1].first <= 3 * p.link_gap) continue;
            if (r - r0 >= need && on[l][r - 1].first - on[l][r0].first >= p.span_min_length) {
                StraightRun run;
                run.ax = lines[l][0]; run.ay = lines[l][1]; run.ex = lines[l][2]; run.ey = lines[l][3];
                for (size_t q = r0; q < r; ++q) run.pts.push_back(on[l][q].second);
                runs.push_back(std::move(run));
            }
            r0 = r;
        }
    }
    // A missed angle pole stands where two runs' lines cross near an end of
    // each: end both runs there and drop the few points past the crossing,
    // which belong to the other leg (its conductors are offset sideways).
    const double reach = 3.0, min_turn = std::sin(15.0 * M_PI / 180.0);
    std::vector<std::array<double, 2>> ext(runs.size());
    auto along = [&](const StraightRun& r, int k) { return (x[k] - r.ax) * r.ex + (y[k] - r.ay) * r.ey; };
    for (size_t a = 0; a < runs.size(); ++a) {
        ext[a] = {1e300, -1e300};
        for (int k : runs[a].pts) { const double u = along(runs[a], k); ext[a][0] = std::min(ext[a][0], u); ext[a][1] = std::max(ext[a][1], u); }
    }
    std::vector<StraightRun> fixed = runs;
    for (size_t a = 0; a < runs.size(); ++a)
        for (size_t b = 0; b < runs.size(); ++b) {
            const StraightRun &A = runs[a], &B = runs[b];
            const double cr = A.ex * B.ey - A.ey * B.ex;
            if (a == b || std::fabs(cr) < min_turn) continue;
            const double dx = B.ax - A.ax, dy = B.ay - A.ay;
            const double ta = (dx * B.ey - dy * B.ex) / cr, tb = (dx * A.ey - dy * A.ex) / cr;
            const bool a_lo = std::fabs(ta - ext[a][0]) <= reach, a_hi = std::fabs(ta - ext[a][1]) <= reach;
            const bool b_end = std::fabs(tb - ext[b][0]) <= reach || std::fabs(tb - ext[b][1]) <= reach;
            if (!b_end || a_lo == a_hi) continue;
            (a_lo ? fixed[a].lo : fixed[a].hi) = ta;
        }
    for (StraightRun& r : fixed) {
        std::vector<int> keep;
        for (int k : r.pts) {
            const double u = along(r, k);
            if ((std::isnan(r.lo) || u >= r.lo) && (std::isnan(r.hi) || u <= r.hi)) keep.push_back(k);
        }
        r.pts.swap(keep);
    }
    return fixed;
}

}  // namespace

std::vector<Span> spans_from_leftovers(const float* x, const float* y, const float* z, size_t n,
                                       const std::vector<Support>& supports, const WireParams& p, std::vector<char>& taken,
                                       const float* s_along, double s_cutoff) {
    std::vector<int> ids;
    for (size_t i = 0; i < n; ++i)
        if (!taken[i]) ids.push_back(int(i));
    GridIndex2D idx(p.link_gap);
    for (size_t k = 0; k < ids.size(); ++k) idx.insert(int(k), x[ids[k]], y[ids[k]]);
    UnionFind uf(int(ids.size()));
    const double g2 = p.link_gap * p.link_gap;
    for (size_t k = 0; k < ids.size(); ++k) {
        const int i = ids[k];
        idx.around(x[i], y[i], p.link_gap, [&](int m) {
            if (m <= int(k)) return;
            const int j = ids[m];
            const double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
            if (dx * dx + dy * dy + dz * dz <= g2) uf.unite(int(k), m);
        });
    }
    std::map<int, std::vector<int>> comps;
    for (size_t k = 0; k < ids.size(); ++k) comps[uf.find(int(k))].push_back(ids[k]);
    auto behind = [&](const std::vector<int>& pts) {
        if (!s_along) return true;
        for (int i : pts)
            if (s_along[i] >= s_cutoff) return false;
        return true;
    };

    std::vector<Span> out;
    for (auto& [root, comp] : comps) {
        const bool complete = behind(comp);
        if (complete)  // whatever is not used now never will be
            for (int i : comp) taken[i] = 1;
        if (int(comp.size()) < 3 * p.min_points) continue;
        for (const StraightRun& run : straight_runs(x, y, comp, p)) {
            if (!complete && !behind(run.pts)) continue;  // still growing at the front
            for (int i : run.pts) taken[i] = 1;
            const std::vector<int>& pts = run.pts;
            SpanFrame f;
            f.ax = run.ax; f.ay = run.ay; f.ex = run.ex; f.ey = run.ey;
            std::vector<double> us(pts.size()), zs(pts.size());
            for (size_t m = 0; m < pts.size(); ++m) {
                double v;
                f.to_uv(x[pts[m]], y[pts[m]], us[m], v);
                zs[m] = z[pts[m]];
            }
            if (pts.empty()) continue;
            const double umin = std::isnan(run.lo) ? *std::min_element(us.begin(), us.end()) : run.lo;
            const double umax = std::isnan(run.hi) ? *std::max_element(us.begin(), us.end()) : run.hi;
            std::vector<double> cuts = peak_cuts(us, zs, std::max(p.span_min_length, 20.0));
            cuts.insert(cuts.begin(), umin - 1e-6);
            cuts.push_back(umax + 1e-6);
            for (size_t c = 0; c + 1 < cuts.size(); ++c) {
                Span s;
                double ax, ay, bx, by;
                f.to_xy(std::max(cuts[c], umin), 0, ax, ay);
                f.to_xy(std::min(cuts[c + 1], umax), 0, bx, by);
                // snap an end to a found pole when one is close
                for (size_t k = 0; k < supports.size(); ++k) {
                    if (std::hypot(supports[k].x - ax, supports[k].y - ay) <= p.attach_radius + 1.5) { ax = supports[k].x; ay = supports[k].y; s.support_a = int(k); }
                    if (std::hypot(supports[k].x - bx, supports[k].y - by) <= p.attach_radius + 1.5) { bx = supports[k].x; by = supports[k].y; s.support_b = int(k); }
                }
                s.frame = frame_between(ax, ay, bx, by);
                if (s.frame.S < p.span_min_length) continue;
                std::vector<double> su;
                for (size_t m = 0; m < pts.size(); ++m)
                    if (us[m] >= cuts[c] && us[m] < cuts[c + 1]) {
                        s.members.push_back(pts[m]);
                        double u, v;
                        s.frame.to_uv(x[pts[m]], y[pts[m]], u, v);
                        su.push_back(u);
                    }
                if (int(s.members.size()) < 3 * p.min_points) continue;
                s.coverage = coverage_of(su, 0.0, s.frame.S);
                s.partial = s.support_a < 0 || s.support_b < 0;
                out.push_back(std::move(s));
            }
        }
    }
    return out;
}

// ------------------------------------------------------ conductor separation

}  // namespace sagline
