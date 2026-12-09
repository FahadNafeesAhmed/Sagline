// Catenary fitting on synthetic conductors with known shape, noise and outliers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "check.hpp"
#include "sagline/catenary_fit.hpp"
#include "sagline/physics.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

struct Pts { std::vector<double> u, v, z; };

// Conductor from support A (u=0, z=10) to B (u=S, z=10+h) with catenary constant a.
Pts make(double S, double h, double a, double u_from, double u_to, double tan_swing, double noise, double outliers, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nz(0.0, noise);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const SpanShape s{S, h};
    Pts p;
    for (double u = u_from; u <= u_to; u += 0.1) {
        const double zc = 10.0 + catenary_z(a, s, u);
        const double drop = catenary_drop(a, s, u);
        double z = zc + nz(rng), v = 0.3 + 0.002 * u + tan_swing * drop + nz(rng);
        if (uni(rng) < outliers) { z += (uni(rng) - 0.5) * 2.0; v += (uni(rng) - 0.5) * 2.0; }
        p.u.push_back(u); p.v.push_back(v); p.z.push_back(z);
    }
    return p;
}

}  // namespace

int main() {
    {
        std::printf("full span 120 m, 3 m rise, a = 900 m, 2 cm noise, 5%% outliers of up to 1 m\n");
        const Pts p = make(120, 3, 900, 0, 120, 0.0, 0.02, 0.05, 1);
        const CatenaryFit f = fit_catenary(p.u.data(), p.v.data(), p.z.data(), int(p.u.size()), 120);
        truth("fit converged", f.ok);
        near("catenary constant a (m)", f.a, 900, 0.01);
        near("vertex position u0 (m)", f.u0, catenary_vertex_u(900, {120, 3}), 0.0, 0.5);
        const double sag_true = max_sag(900, {120, 3});
        double sag_fit = 0;
        for (double u = 0; u <= 120; u += 0.05) sag_fit = std::max(sag_fit, f.drop_at(u));
        near("maximum sag (m)", sag_fit, sag_true, 0.0, 0.02);
        near("median absolute residual ~ 0.67 x noise (m)", f.mad_z, 0.6745 * 0.02, 0.0, 0.004);
        near("swing on a still day (tan)", f.tan_swing, 0.0, 0.0, 0.02);
        truth("mid-span height error estimate is a few mm", f.z_mid_se > 0 && f.z_mid_se < 0.01);
        std::printf("    sag %.3f m (true %.3f), %d iterations, rmse_z %.3f m with outliers, mad %.4f m\n", sag_fit, sag_true,
                    f.iterations, f.rmse_z, f.mad_z);
    }
    {
        std::printf("only the middle half of the span seen (trees hide both ends)\n");
        const Pts p = make(150, -4, 1200, 40, 110, 0.0, 0.03, 0.0, 2);
        const CatenaryFit f = fit_catenary(p.u.data(), p.v.data(), p.z.data(), int(p.u.size()), 150);
        near("catenary constant a (m)", f.a, 1200, 0.05);
        near("height at support B, extrapolated 40 m (m)", f.z_at(150), 10.0 - 4.0, 0.0, 0.15);
        near("coverage", f.coverage(), 70.0 / 150.0, 0.0, 0.01);
    }
    {
        std::printf("conductor blown 20 degrees sideways\n");
        const double t = std::tan(20.0 * M_PI / 180.0);
        const Pts p = make(200, 0, 700, 0, 200, t, 0.02, 0.0, 3);
        const CatenaryFit f = fit_catenary(p.u.data(), p.v.data(), p.z.data(), int(p.u.size()), 200);
        near("tan(swing)", f.tan_swing, t, 0.0, 0.01);
        near("plan offset at support A (m)", f.v0, 0.3, 0.0, 0.01);
        near("sideways residual RMS ~ noise (m)", f.rmse_v, 0.02, 0.15);
    }
    {
        std::printf("tight, steep conductor (a = 20 km, 8 m rise over 90 m)\n");
        const Pts p = make(90, 8, 20000, 0, 90, 0.0, 0.02, 0.0, 4);
        const CatenaryFit f = fit_catenary(p.u.data(), p.v.data(), p.z.data(), int(p.u.size()), 90);
        truth("fit converged", f.ok);
        near("vertical RMS ~ noise (m)", f.rmse_z, 0.02, 0.15);
        near("height at mid-span (m)", f.z_at(45), 10.0 + catenary_z(20000, {90, 8}, 45), 0.0, 0.01);
    }
    {
        std::printf("too few points\n");
        const double u[3] = {0, 1, 2}, v[3] = {0, 0, 0}, z[3] = {1, 1, 1};
        truth("refuses to fit 3 points", !fit_catenary(u, v, z, 3, 10).ok);
    }
    return sagline_test::finish("test_fit");
}
