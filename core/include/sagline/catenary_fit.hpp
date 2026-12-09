// Fit one conductor's points with a catenary, in the span's own frame:
//   u = distance along the span from support A (m), horizontal
//   v = sideways offset from the support-to-support line (m)
//   z = height (m)
// Vertical:  z(u) = z0 + a (cosh((u - u0) / a) - 1)      a = H / w
// Sideways:  v(u) = v0 + v1 u + tan(swing) * drop(u)
// where drop(u) is how far the fitted curve hangs below the straight chord
// between the supports. A conductor blown sideways by wind swings its whole
// sag out of the vertical plane, so its sideways offset follows its drop.
#pragma once

namespace sagline {

struct CatenaryFit {
    bool ok = false;
    double a = 0, u0 = 0, z0 = 0;          // vertical curve
    double v0 = 0, v1 = 0, tan_swing = 0;  // plan line and swing
    double S = 0;                          // span length used for the chord
    double u_min = 0, u_max = 0;           // where the points actually are
    int n = 0, n_inliers = 0, iterations = 0;
    double rmse_z = 0;      // vertical residual RMS over all points (m)
    double rmse_v = 0;      // sideways residual RMS (m)
    double rmse_3d = 0;     // sqrt(rmse_z^2 + rmse_v^2)
    double mad_z = 0;       // median absolute vertical residual (robust)
    double z_mid_se = 0;    // standard error of the curve height at mid-span (m)
    double swing_se = 0;    // standard error of tan(swing)

    double z_at(double u) const;
    double drop_at(double u) const;  // below the chord from z_at(0) to z_at(S)
    double v_at(double u) const { return v0 + v1 * u + tan_swing * drop_at(u); }
    double coverage() const { return S > 0 ? (u_max - u_min) / S : 0.0; }
};

struct FitOptions {
    double huber_m = 0.10;   // residuals beyond this count linearly (robust to stray points)
    double inlier_m = 0.30;  // for the inlier count
    int max_iter = 60;
};

// u, v, z: n points of one conductor. S: support-to-support length (use the
// data extent when the span is cut by the data edge).
CatenaryFit fit_catenary(const double* u, const double* v, const double* z, int n, double S, const FitOptions& opt = {});

// Robust parabola z = c0 + c1 u + c2 u^2 (Huber IRLS). Used to start the
// catenary fit and to flatten a span before separating its conductors.
void fit_parabola(const double* u, const double* z, int n, double huber_m, double c[3]);

}  // namespace sagline
