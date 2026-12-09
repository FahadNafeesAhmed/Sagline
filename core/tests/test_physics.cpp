// Physics checks against published numbers and independent formulas.
#include <cmath>
#include <cstdio>

#include "check.hpp"
#include "sagline/physics.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

// IEEE 738-2012 worked example: Drake 795 kcmil 26/7 ACSR at 100 C,
// 40 C air, 0.61 m/s wind across the line, sea level, 30 N, June 10,
// 11:00 solar time, line running east-west, clear sky. The standard
// reports qc = 81.93 W/m, qr = 39.1 W/m, qs = 22.44 W/m, R = 9.390e-5
// ohm/m and a rating of 1025 A.
void ieee738_example() {
    std::printf("IEEE 738-2012 example (Drake, 100 C)\n");
    Conductor drake = conductor_by_name("Drake");
    drake.diameter_m = 0.02814;
    drake.r_low = 7.283e-5;  drake.t_low = 25.0;
    drake.r_high = 8.688e-5; drake.t_high = 75.0;
    drake.emissivity = 0.8;  drake.absorptivity = 0.8;

    Weather w;
    w.ambient_c = 40; w.wind_mps = 0.61; w.wind_angle_deg = 90; w.elevation_m = 0;
    w.latitude_deg = 30; w.day_of_year = 161; w.solar_hour = 11; w.line_azimuth_deg = 90;
    const HeatTerms q = heat_terms(drake, w, 100.0);
    near("forced convection qc (W/m)", q.qc, 81.93, 0.01);
    near("radiated heat loss qr (W/m)", q.qr, 39.1, 0.005);
    near("solar heat gain qs (W/m)", q.qs, 22.44, 0.01);
    near("resistance at 100 C (ohm/m)", q.r, 9.390e-5, 0.001);
    near("solar altitude (deg), 74.9 by hand", q.solar_altitude_deg, 74.9, 0.005);
    const double amps = ampacity(drake, w, 100.0);
    near("rating at 100 C (A)", amps, 1025.0, 0.005);
    near("temperature at 1025 A (C)", conductor_temperature(drake, w, 1025.0), 100.0, 0.0, 0.5);
}

void library_values() {
    std::printf("Conductor library (Drake against its published data)\n");
    const Conductor& d = conductor_by_name("Drake");
    near("Drake total area (mm2), published 468.6", d.area_m2 * 1e6, 468.6, 0.01);
    near("Drake weight (N/m), 1.628 kg/m", d.weight_npm, 1.628 * 9.80665, 0.005);
    near("Drake composite modulus (GPa), typical 74-77", d.modulus_pa / 1e9, 75.5, 0.03);
    near("Drake expansion (1e-6/C), typical 18.9", d.alpha_per_c * 1e6, 18.9, 0.03);
    const Conductor& p = conductor_by_name("Penguin");
    near("Penguin total area (mm2), published 125.1", p.area_m2 * 1e6, 125.1, 0.01);
}

void catenary_geometry() {
    std::printf("Catenary geometry\n");
    const SpanShape level{300.0, 0.0};
    const double a = 1500.0;
    near("level span sag = a(cosh(S/2a)-1)", max_sag(a, level), a * (std::cosh(150.0 / a) - 1.0), 1e-9);
    near("level arc length = 2a sinh(S/2a)", arc_length(a, level), 2 * a * std::sinh(150.0 / a), 1e-12);
    const SpanShape tilted{250.0, 18.0};
    near("inclined span passes through right support", catenary_z(1200.0, tilted, 250.0), 18.0, 1e-9);
    near("inclined span passes through left support", catenary_z(1200.0, tilted, 0.0), 0.0, 0.0, 1e-9);
    // average tension must sit between H and the tension at the higher end
    const double H = 1200.0 * 15.97;
    const double tav = average_tension(H, 1200.0, tilted);
    truth("average tension between H and end tension", tav > H && tav < H * std::cosh((250.0 - catenary_vertex_u(1200.0, tilted)) / 1200.0));
    near("ruling span of 100, 200, 300 m", ruling_span({100, 200, 300}), std::sqrt(60000.0), 1e-12);
}

// Classic parabolic state-change equation for a level span (textbook form):
//   H2^2 (H2 - K) = w^2 S^2 EA / 24,   K = H1 - w^2 S^2 EA / (24 H1^2) - alpha (T2-T1) EA
double parabolic_state_change(const Conductor& c, double S, double H1, double T1, double T2) {
    const double ea = c.modulus_pa * c.area_m2, w = c.weight_npm;
    const double K = H1 - w * w * S * S * ea / (24.0 * H1 * H1) - c.alpha_per_c * (T2 - T1) * ea;
    const double M = w * w * S * S * ea / 24.0;
    double H = H1;
    for (int i = 0; i < 100; ++i) H -= (H * H * (H - K) - M) / (3 * H * H - 2 * K * H);
    return H;
}

void change_of_state() {
    std::printf("Change of state (Drake, 300 m level span, 20%% RTS at 15 C)\n");
    const Conductor& c = conductor_by_name("Drake");
    const SpanShape s{300.0, 0.0};
    const double H1 = 0.20 * c.rts_n;
    const double L0 = unstressed_length(c, s, H1, c.weight_npm, 15.0);
    near("round trip: same state gives same tension", solve_tension(c, s, L0, c.weight_npm, 15.0), H1, 1e-7);
    const double H100 = solve_tension(c, s, L0, c.weight_npm, 100.0);
    near("100 C tension vs parabolic textbook equation", H100, parabolic_state_change(c, 300.0, H1, 15.0, 100.0), 0.02);
    const double sag15 = max_sag(H1 / c.weight_npm, s), sag100 = max_sag(H100 / c.weight_npm, s);
    std::printf("      sag 15 C = %.2f m, sag 100 C = %.2f m (+%.2f m)\n", sag15, sag100, sag100 - sag15);
    truth("hot wire sags more", sag100 > sag15 + 0.5);

    // With a near-rigid conductor, length grows only by thermal expansion.
    Conductor rigid = c;
    rigid.modulus_pa *= 1e6;
    const double L0r = unstressed_length(rigid, s, H1, c.weight_npm, 15.0);
    const double Hr = solve_tension(rigid, s, L0r, c.weight_npm, 100.0);
    const double grow = 1.0 + c.alpha_per_c * 85.0;
    near("rigid conductor: length ratio = 1 + alpha dT",
         arc_length(Hr / c.weight_npm, s) / arc_length(H1 / c.weight_npm, s), grow, 1e-6);

    // Wind: 287 Pa on Drake swings the wire out by atan(wind/weight).
    const double fw = wind_load_npm(c, 287.0);
    near("blowout swing angle (deg)", std::atan(fw / c.weight_npm) * 180.0 / 3.14159265358979, 26.83, 0.01);
}

}  // namespace

int main() {
    ieee738_example();
    library_values();
    catenary_geometry();
    change_of_state();
    return sagline_test::finish("test_physics");
}
