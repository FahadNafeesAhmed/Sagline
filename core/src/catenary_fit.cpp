#include "sagline/catenary_fit.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sagline {

namespace {

constexpr double kMaxT = 40.0;  // cosh overflow guard

double huber_w(double r, double k) {
    const double ar = std::fabs(r);
    return ar <= k ? 1.0 : k / ar;
}
double huber_rho(double r, double k) {
    const double ar = std::fabs(r);
    return ar <= k ? 0.5 * r * r : k * (ar - 0.5 * k);
}

// Solve the n x n system A x = b (n <= 3) by Gaussian elimination with pivoting.
bool solve(int n, double A[3][3], double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[i][j] = A[i][j];
        M[i][n] = b[i];
    }
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c + 1; r < n; ++r)
            if (std::fabs(M[r][c]) > std::fabs(M[p][c])) p = r;
        if (std::fabs(M[p][c]) < 1e-300) return false;
        for (int j = 0; j <= n; ++j) std::swap(M[c][j], M[p][j]);
        for (int r = c + 1; r < n; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int j = c; j <= n; ++j) M[r][j] -= f * M[c][j];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = M[r][n];
        for (int j = r + 1; j < n; ++j) s -= M[r][j] * x[j];
        x[r] = s / M[r][r];
    }
    return true;
}

bool invert3(double A[3][3], double inv[3][3]) {
    for (int c = 0; c < 3; ++c) {
        double e[3] = {0, 0, 0}, x[3];
        e[c] = 1;
        double Ac[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Ac[i][j] = A[i][j];
        if (!solve(3, Ac, e, x)) return false;
        for (int r = 0; r < 3; ++r) inv[r][c] = x[r];
    }
    return true;
}

// z(u) and its derivatives with respect to (log a, u0, z0).
void model(double la, double u0, double z0, double u, double& z, double g[3]) {
    const double a = std::exp(la);
    const double t = std::max(-kMaxT, std::min(kMaxT, (u - u0) / a));
    const double ch = std::cosh(t), sh = std::sinh(t);
    z = z0 + a * (ch - 1.0);
    g[0] = a * (ch - 1.0 - t * sh);  // d/d(log a)
    g[1] = -sh;                      // d/du0
    g[2] = 1.0;                      // d/dz0
}

}  // namespace

double CatenaryFit::z_at(double u) const {
    if (!(a > 0)) return z0;
    const double t = std::max(-kMaxT, std::min(kMaxT, (u - u0) / a));
    return z0 + a * (std::cosh(t) - 1.0);
}

double CatenaryFit::drop_at(double u) const {
    if (!(S > 0)) return 0.0;
    const double za = z_at(0.0), zb = z_at(S);
    return za + (zb - za) * u / S - z_at(u);
}

void fit_parabola(const double* u, const double* z, int n, double huber_m, double c[3]) {
    c[0] = c[1] = c[2] = 0;
    if (n < 3) {
        for (int i = 0; i < n; ++i) c[0] += z[i] / n;
        return;
    }
    // centre u for conditioning
    double um = 0;
    for (int i = 0; i < n; ++i) um += u[i] / n;
    double d[3] = {0, 0, 0};
    std::vector<double> w(n, 1.0);
    for (int it = 0; it < 8; ++it) {
        double A[3][3] = {{0}}, b[3] = {0, 0, 0};
        for (int i = 0; i < n; ++i) {
            const double x = u[i] - um, f[3] = {1.0, x, x * x};
            for (int r = 0; r < 3; ++r) {
                b[r] += w[i] * f[r] * z[i];
                for (int s = 0; s < 3; ++s) A[r][s] += w[i] * f[r] * f[s];
            }
        }
        if (!solve(3, A, b, d)) return;
        for (int i = 0; i < n; ++i) {
            const double x = u[i] - um;
            w[i] = huber_w(z[i] - (d[0] + d[1] * x + d[2] * x * x), huber_m);
        }
    }
    // back to un-centred coefficients
    c[2] = d[2];
    c[1] = d[1] - 2.0 * d[2] * um;
    c[0] = d[0] - d[1] * um + d[2] * um * um;
}

CatenaryFit fit_catenary(const double* u, const double* v, const double* z, int n, double S, const FitOptions& opt) {
    CatenaryFit f;
    f.n = n;
    f.S = S;
    if (n < 6) return f;
    f.u_min = *std::min_element(u, u + n);
    f.u_max = *std::max_element(u, u + n);
    const double k = opt.huber_m;

    // Start from a robust parabola: match its height and slope at the middle of
    // the data, with curvature 1/a = 2 c2. A flat or upturned parabola (no
    // visible sag) becomes a taut curve; a is capped so the vertex stays
    // within 20 data lengths, where the fit can still move it.
    double c[3];
    fit_parabola(u, z, n, k, c);
    const double span_data = std::max(f.u_max - f.u_min, 1.0);
    const double mid = 0.5 * (f.u_min + f.u_max);
    const double slope_mid = c[1] + 2.0 * c[2] * mid;
    double a0 = c[2] > 1e-7 ? std::min(1.0 / (2.0 * c[2]), 1e6) : 1e6;
    if (std::fabs(slope_mid) * a0 > 20.0 * span_data) a0 = 20.0 * span_data / std::fabs(slope_mid);
    double la = std::log(a0);
    double u0 = mid - a0 * std::asinh(slope_mid);
    double z0 = (c[0] + c[1] * mid + c[2] * mid * mid) - a0 * (std::sqrt(1.0 + slope_mid * slope_mid) - 1.0);

    auto cost = [&](double la_, double u0_, double z0_) {
        double s = 0, zz, g[3];
        for (int i = 0; i < n; ++i) {
            model(la_, u0_, z0_, u[i], zz, g);
            s += huber_rho(z[i] - zz, k);
        }
        return s;
    };

    double lambda = 1e-3, cur = cost(la, u0, z0);
    std::vector<double> w(n, 1.0);
    int it = 0;
    for (; it < opt.max_iter; ++it) {
        double A[3][3] = {{0}}, b[3] = {0, 0, 0}, zz, g[3];
        for (int i = 0; i < n; ++i) {
            model(la, u0, z0, u[i], zz, g);
            const double r = z[i] - zz;
            w[i] = huber_w(r, k);
            for (int p = 0; p < 3; ++p) {
                b[p] += w[i] * g[p] * r;
                for (int q = 0; q < 3; ++q) A[p][q] += w[i] * g[p] * g[q];
            }
        }
        bool moved = false;
        for (int tries = 0; tries < 10; ++tries) {
            double D[3][3], x[3];
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q) D[p][q] = A[p][q] + (p == q ? lambda * (A[p][p] + 1e-12) : 0.0);
            double bb[3] = {b[0], b[1], b[2]};
            if (!solve(3, D, bb, x)) { lambda *= 10; continue; }
            x[0] = std::max(-1.0, std::min(1.0, x[0]));  // a changes by at most e^1 per step
            const double nla = std::min(la + x[0], std::log(1e7)), nu0 = u0 + x[1], nz0 = z0 + x[2];
            const double nc = cost(nla, nu0, nz0);
            if (nc < cur) {
                const double step = std::fabs(x[0]) + (std::fabs(x[1]) + std::fabs(x[2])) / span_data;
                la = nla; u0 = nu0; z0 = nz0;
                lambda = std::max(lambda * 0.3, 1e-9);
                moved = step > 1e-10;
                cur = nc;
                break;
            }
            lambda *= 10;
        }
        if (!moved) break;
    }
    f.iterations = it;
    f.a = std::exp(la);
    f.u0 = u0;
    f.z0 = z0;

    // residuals, robust scale, and the parameter covariance for the mid-span error
    std::vector<double> rz(n);
    double ss = 0, A[3][3] = {{0}}, zz, g[3];
    for (int i = 0; i < n; ++i) {
        model(la, u0, z0, u[i], zz, g);
        rz[i] = z[i] - zz;
        ss += rz[i] * rz[i];
        f.n_inliers += std::fabs(rz[i]) <= opt.inlier_m;
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q) A[p][q] += g[p] * g[q];
    }
    f.rmse_z = std::sqrt(ss / n);
    std::vector<double> ab(n);
    for (int i = 0; i < n; ++i) ab[i] = std::fabs(rz[i]);
    std::nth_element(ab.begin(), ab.begin() + n / 2, ab.end());
    f.mad_z = ab[n / 2];
    double inv[3][3];
    if (invert3(A, inv)) {
        const double sigma2 = ss / std::max(n - 3, 1);
        model(la, u0, z0, 0.5 * S, zz, g);
        double var = 0;
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q) var += g[p] * inv[p][q] * g[q];
        f.z_mid_se = std::sqrt(std::max(var * sigma2, 0.0));
    }

    // sideways: v = v0 + v1 u + t * drop(u), linear least squares with Huber weights
    double x[3] = {0, 0, 0};
    std::vector<double> wv(n, 1.0);
    double Av[3][3] = {{0}};
    bool have_swing = true;
    for (int itv = 0; itv < 6; ++itv) {
        double Bm[3][3] = {{0}}, b[3] = {0, 0, 0};
        for (int i = 0; i < n; ++i) {
            const double h[3] = {1.0, u[i], f.drop_at(u[i])};
            for (int p = 0; p < 3; ++p) {
                b[p] += wv[i] * h[p] * v[i];
                for (int q = 0; q < 3; ++q) Bm[p][q] += wv[i] * h[p] * h[q];
            }
        }
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q) Av[p][q] = Bm[p][q];
        if (!solve(3, Bm, b, x)) {  // sag too flat to tell swing apart from the line: fit the line only
            have_swing = false;
            double B2[3][3] = {{Av[0][0], Av[0][1], 0}, {Av[1][0], Av[1][1], 0}, {0, 0, 1}}, b2[3] = {b[0], b[1], 0};
            if (!solve(3, B2, b2, x)) break;
            x[2] = 0;
        }
        for (int i = 0; i < n; ++i) wv[i] = huber_w(v[i] - (x[0] + x[1] * u[i] + x[2] * f.drop_at(u[i])), k);
    }
    f.v0 = x[0];
    f.v1 = x[1];
    f.tan_swing = x[2];
    double sv = 0;
    for (int i = 0; i < n; ++i) {
        const double r = v[i] - f.v_at(u[i]);
        sv += r * r;
    }
    f.rmse_v = std::sqrt(sv / n);
    if (have_swing && invert3(Av, inv)) f.swing_se = std::sqrt(std::max(inv[2][2] * sv / std::max(n - 3, 1), 0.0));
    f.rmse_3d = std::sqrt(f.rmse_z * f.rmse_z + f.rmse_v * f.rmse_v);
    f.ok = std::isfinite(f.a) && std::isfinite(f.u0) && std::isfinite(f.z0) && f.rmse_z < 1.0;
    return f;
}

}  // namespace sagline
