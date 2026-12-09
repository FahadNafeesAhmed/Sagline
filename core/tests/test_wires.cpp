// Poles, spans and conductor separation on a synthetic distribution line.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "check.hpp"
#include "sagline/physics.hpp"
#include "sagline/wires.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

struct Cond { double v, z_attach, a; };
const Cond kConds[] = {{-0.9, 11.0, 400}, {0.0, 11.0, 420}, {0.9, 11.0, 380}, {0.0, 9.4, 300}};
const double kPoles[3][2] = {{10.0, 20.0}, {68.0, 35.0}, {135.0, 42.0}};

struct Cloud { std::vector<float> x, y, z, hag; };

void add_span(Cloud& c, std::mt19937& rng, double ax, double ay, double bx, double by, double u_end_override = -1) {
    std::normal_distribution<double> nz(0.0, 0.02);
    const double S = std::hypot(bx - ax, by - ay), ex = (bx - ax) / S, ey = (by - ay) / S;
    const double u_end = u_end_override > 0 ? u_end_override : S - 0.3;
    for (const Cond& k : kConds)
        for (double u = 0.3; u < u_end; u += 0.15) {
            const double z = k.z_attach + catenary_z(k.a, {S, 0.0}, u) + nz(rng);
            c.x.push_back(float(ax + u * ex - k.v * ey + nz(rng)));
            c.y.push_back(float(ay + u * ey + k.v * ex + nz(rng)));
            c.z.push_back(float(z));
            c.hag.push_back(float(z));
        }
}

}  // namespace

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ang(0.0, 2 * M_PI);
    Cloud poles, wires;
    for (const auto& p : kPoles) {
        for (double h = 0.2; h < 12.0; h += 0.1) {  // shaft
            const double t = ang(rng);
            poles.x.push_back(float(p[0] + 0.15 * std::cos(t)));
            poles.y.push_back(float(p[1] + 0.15 * std::sin(t)));
            poles.z.push_back(float(h));
            poles.hag.push_back(float(h));
        }
        for (double s = -1.2; s <= 1.2; s += 0.05) {  // crossarm, across the line
            poles.x.push_back(float(p[0] + 0.1 * s));
            poles.y.push_back(float(p[1] - s));
            poles.z.push_back(11.2f);
            poles.hag.push_back(11.2f);
        }
    }
    add_span(wires, rng, kPoles[0][0], kPoles[0][1], kPoles[1][0], kPoles[1][1]);
    add_span(wires, rng, kPoles[1][0], kPoles[1][1], kPoles[2][0], kPoles[2][1]);
    // the line continues past the last pole and leaves the data after 35 m
    const double dx = kPoles[2][0] - kPoles[1][0], dy = kPoles[2][1] - kPoles[1][1];
    add_span(wires, rng, kPoles[2][0], kPoles[2][1], kPoles[2][0] + dx, kPoles[2][1] + dy, 35.0);

    WireParams p;
    std::printf("poles\n");
    std::vector<Support> sup = find_supports(poles.x.data(), poles.y.data(), poles.z.data(), poles.hag.data(), poles.x.size(), p);
    std::sort(sup.begin(), sup.end(), [](const Support& a, const Support& b) { return a.x < b.x; });
    near("poles found", double(sup.size()), 3.0, 0.0);
    for (size_t k = 0; k < sup.size() && k < 3; ++k)
        near("pole position error (m)", std::hypot(sup[k].x - kPoles[k][0], sup[k].y - kPoles[k][1]), 0.0, 0.0, 0.2);

    std::printf("spans between poles\n");
    std::vector<char> taken(wires.x.size(), 0);
    const std::vector<int> pairs = {0, 1, 1, 2, 0, 2};
    std::vector<Span> spans = spans_between_supports(wires.x.data(), wires.y.data(), wires.z.data(), wires.x.size(), sup, pairs, p, taken);
    near("pole-to-pole spans (0-2 must be refused: pole 1 is in the way)", double(spans.size()), 2.0, 0.0);
    for (Span& s : spans) {
        separate_and_fit(wires.x.data(), wires.y.data(), wires.z.data(), s, p);
        std::printf("  span %d-%d: %.1f m, coverage %.2f, %zu points, %zu conductors, %d unassigned\n", s.support_a, s.support_b,
                    s.frame.S, s.coverage, s.members.size(), s.conductors.size(), s.unassigned);
        near("conductors separated", double(s.conductors.size()), 4.0, 0.0);
        for (const ConductorFit& cf : s.conductors) {
            // match to the true conductor by sideways offset and height at mid-span
            const double vm = cf.fit.v_at(s.frame.S / 2), zm = cf.fit.z_at(s.frame.S / 2);
            const Cond* best = nullptr;
            double bd = 1e9;
            for (const Cond& k : kConds) {
                const double d = std::hypot(vm - k.v, zm - (k.z_attach - max_sag(k.a, {s.frame.S, 0.0})));
                if (d < bd) { bd = d; best = &k; }
            }
            double sag_fit = 0;
            for (double u = 0; u <= s.frame.S; u += 0.1) sag_fit = std::max(sag_fit, cf.fit.drop_at(u));
            const double sag_true = max_sag(best->a, {s.frame.S, 0.0});
            std::printf("    v %+.2f m: sag %.3f m (true %.3f), rmse %.3f m, %zu points\n", vm, sag_fit, sag_true, cf.fit.rmse_z, cf.members.size());
            near("  sag error (m)", sag_fit - sag_true, 0.0, 0.0, 0.03);
        }
    }

    std::printf("leftover wire past the last pole\n");
    std::vector<Span> rest = spans_from_leftovers(wires.x.data(), wires.y.data(), wires.z.data(), wires.x.size(), sup, p, taken);
    near("partial spans", double(rest.size()), 1.0, 0.0);
    if (!rest.empty()) {
        truth("marked partial", rest[0].partial);
        truth("anchored at pole 2", rest[0].support_a == 2 || rest[0].support_b == 2);
        near("length seen (m)", rest[0].frame.S, 35.0, 0.0, 1.5);
    }
    size_t left = 0;
    for (char t : taken) left += !t;
    near("wire points left unexplained", double(left), 0.0, 0.0, 0.0);

    std::printf("pole check\n");
    SupportContext ctx;
    ctx.wire_count = [&](double x, double y, double r, double zlo, double zhi) {
        int c = 0;
        for (size_t i = 0; i < wires.x.size(); ++i)
            c += std::hypot(wires.x[i] - x, wires.y[i] - y) <= r && wires.z[i] >= zlo && wires.z[i] <= zhi;
        return c;
    };
    ctx.veg_count = [](double, double, double, double, double) { return 0; };
    for (Support& s : sup) {
        near("shaft radius of a 0.15 m pole (m)", s.shaft_radius, 0.15, 0.0, 0.05);  // axis estimate is a few cm off
        truth("pole holding wire accepted", verify_support(s, ctx, p));
    }
    // a pole-shaped column far from any wire: a street light, or a trunk
    Support lone = sup[0];
    lone.x += 30.0;
    lone.y -= 30.0;
    truth("pole with no wire refused", !verify_support(lone, ctx, p) && lone.reject == "no wire at the top");
    // a shaftless column under the wire, mostly vegetation: a tree trunk
    Support trunk = sup[1];
    trunk.shaft_radius = 1e9;
    trunk.column_points = 20;
    SupportContext leafy = ctx;
    leafy.veg_count = [](double, double, double, double, double) { return 200; };
    truth("shaftless vegetated column refused", !verify_support(trunk, leafy, p));
    trunk.shaft_radius = 0.2;  // the same column with a thin shaft is a pole among trees
    truth("thin shaft among trees accepted", verify_support(trunk, leafy, p));

    std::printf("bent leftover wire, no poles: split into straight runs\n");
    Cloud bent;
    const double cx = 300, cy = 300;
    add_span(bent, rng, cx - 60.0, cy, cx, cy);                                      // west leg
    add_span(bent, rng, cx, cy, cx + 60.0 * std::cos(1.2), cy + 60.0 * std::sin(1.2));  // 69 degree turn
    std::vector<char> bt(bent.x.size(), 0);
    std::vector<Span> runs = spans_from_leftovers(bent.x.data(), bent.y.data(), bent.z.data(), bent.x.size(), {}, p, bt);
    near("straight runs", double(runs.size()), 2.0, 0.0);
    std::sort(runs.begin(), runs.end(), [](const Span& a, const Span& b) { return std::fabs(a.frame.ey) < std::fabs(b.frame.ey); });
    if (runs.size() == 2) {
        // each leg ends at the corner where the missed angle pole stands: 0 to 59.7 m of wire
        double ex, ey;
        runs[0].frame.to_xy(runs[0].frame.ex > 0 ? runs[0].frame.S : 0.0, 0, ex, ey);
        near("west leg ends at the corner (m)", std::hypot(ex - cx, ey - cy), 0.0, 0.0, 0.3);
        near("west leg length (m)", runs[0].frame.S, 59.7, 0.0, 0.5);
        near("west leg heading error (deg)", std::asin(std::fabs(runs[0].frame.ey)) * 180 / M_PI, 0.0, 0.0, 1.0);
        near("turned leg length (m)", runs[1].frame.S, 59.7, 0.0, 0.5);
        near("turned leg heading (deg)", std::acos(std::fabs(runs[1].frame.ex)) * 180 / M_PI, 1.2 * 180 / M_PI, 0.0, 1.0);
        truth("both partial", runs[0].partial && runs[1].partial);
    }
    return sagline_test::finish("test_wires");
}
