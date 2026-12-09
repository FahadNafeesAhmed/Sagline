#include "sagline/physics.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace sagline {

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kIn = 0.0254;                    // m per inch
constexpr double kLbPerKftToKgPerM = 0.45359237 / 304.8;
constexpr double kG = 9.80665;
constexpr double kLbf = 4.4482216;                // N per lbf
constexpr double kOhmPerKft = 1.0 / 304.8;        // ohm/m per ohm/kft
// Aluminium 1350-H19 and steel core: typical final moduli and expansion.
constexpr double kEAl = 55e9, kESt = 200e9;
constexpr double kAlphaAl = 23.0e-6, kAlphaSt = 11.5e-6;

double deg(double r) { return r * 180.0 / kPi; }
double rad(double d) { return d * kPi / 180.0; }

std::map<std::string, Conductor> build_library() {
    std::map<std::string, Conductor> lib;
    auto add = [&](Conductor c) { lib[c.name] = c; };
    //           name        nAl dAl     nSt dSt     OD     lb/kft  RBS lb  Rdc20   Rac75
    add(make_acsr("Raven",     6, 0.1327, 1, 0.1327, 0.398,  145,   4380, 0.1590, 0.217));
    add(make_acsr("Penguin",   6, 0.1878, 1, 0.1878, 0.563,  291,   8350, 0.0795, 0.119));
    add(make_acsr("Partridge",26, 0.1013, 7, 0.0788, 0.642,  367,  11130, 0.0637, 0.078));
    add(make_acsr("Linnet",   26, 0.1137, 7, 0.0884, 0.720,  463,  14100, 0.0505, 0.062));
    add(make_acsr("Hawk",     26, 0.1354, 7, 0.1053, 0.858,  656,  19500, 0.0356, 0.044));
    add(make_acsr("Drake",    26, 0.1749, 7, 0.1360, 1.108, 1094,  31500, 0.0214, 0.026));
    add(make_acsr("Cardinal", 54, 0.1329, 7, 0.1329, 1.196, 1228,  33800, 0.0179, 0.023));
    return lib;
}

const std::map<std::string, Conductor>& library() {
    static const std::map<std::string, Conductor> lib = build_library();
    return lib;
}
}  // namespace

Conductor make_acsr(const std::string& name, int n_al, double d_al_in, int n_st, double d_st_in,
                    double od_in, double weight_lb_per_kft, double rbs_lb,
                    double rdc20_ohm_per_kft, double rac75_ohm_per_kft) {
    Conductor c;
    c.name = name;
    const double a_al = n_al * kPi * std::pow(d_al_in * kIn, 2) / 4.0;
    const double a_st = n_st * kPi * std::pow(d_st_in * kIn, 2) / 4.0;
    c.area_m2 = a_al + a_st;
    c.diameter_m = od_in * kIn;
    c.weight_npm = weight_lb_per_kft * kLbPerKftToKgPerM * kG;
    c.rts_n = rbs_lb * kLbf;
    const double ea = kEAl * a_al + kESt * a_st;
    c.modulus_pa = ea / c.area_m2;
    c.alpha_per_c = (kAlphaAl * kEAl * a_al + kAlphaSt * kESt * a_st) / ea;
    c.r_low = rdc20_ohm_per_kft * kOhmPerKft;
    c.t_low = 20.0;
    c.r_high = rac75_ohm_per_kft * kOhmPerKft;
    c.t_high = 75.0;
    return c;
}

const Conductor& conductor_by_name(const std::string& name) {
    auto it = library().find(name);
    if (it == library().end()) throw std::runtime_error("unknown conductor: " + name);
    return it->second;
}

std::vector<std::string> conductor_names() {
    std::vector<std::string> out;
    for (const auto& kv : library()) out.push_back(kv.first);
    return out;
}

// ------------------------------------------------------------------ IEEE 738
HeatTerms heat_terms(const Conductor& c, const Weather& w, double ts) {
    HeatTerms q;
    const double ta = w.ambient_c;
    const double D = c.diameter_m;
    const double tfilm = 0.5 * (ts + ta);
    // air properties at the film temperature (IEEE 738-2012 eq. 13a-15a)
    const double mu = 1.458e-6 * std::pow(tfilm + 273.0, 1.5) / (tfilm + 383.4);
    const double he = w.elevation_m;
    const double rho = (1.293 - 1.525e-4 * he + 6.379e-9 * he * he) / (1.0 + 0.00367 * tfilm);
    const double kf = 2.424e-2 + 7.477e-5 * tfilm - 4.407e-9 * tfilm * tfilm;
    const double dT = std::max(ts - ta, 0.0);

    const double phi = rad(w.wind_angle_deg);
    const double kangle = 1.194 - std::cos(phi) + 0.194 * std::cos(2 * phi) + 0.368 * std::sin(2 * phi);
    const double nre = D * rho * w.wind_mps / mu;
    q.qc1 = kangle * (1.01 + 1.35 * std::pow(nre, 0.52)) * kf * dT;   // eq. 3a
    q.qc2 = kangle * 0.754 * std::pow(nre, 0.6) * kf * dT;           // eq. 3b
    q.qcn = 3.645 * std::sqrt(rho) * std::pow(D, 0.75) * std::pow(dT, 1.25);  // eq. 5a
    q.qc = std::max(q.qc1, std::max(q.qc2, q.qcn));

    const double tsk = (ts + 273.0) / 100.0, tak = (ta + 273.0) / 100.0;
    q.qr = 17.8 * D * c.emissivity * (std::pow(tsk, 4) - std::pow(tak, 4));  // eq. 7a

    if (w.sun) {
        const double lat = rad(w.latitude_deg);
        const double decl = rad(23.46 * std::sin(rad((284.0 + w.day_of_year) / 365.0 * 360.0)));
        const double omega = rad((w.solar_hour - 12.0) * 15.0);
        const double hc = std::asin(std::cos(lat) * std::cos(decl) * std::cos(omega) + std::sin(lat) * std::sin(decl));
        const double chi = std::sin(omega) / (std::sin(lat) * std::cos(omega) - std::cos(lat) * std::tan(decl));
        double cdeg;
        if (omega < 0) cdeg = chi >= 0 ? 0.0 : 180.0;
        else cdeg = chi >= 0 ? 180.0 : 360.0;
        const double zc = cdeg + deg(std::atan(chi));
        q.solar_altitude_deg = deg(hc);
        q.solar_azimuth_deg = zc;
        if (hc > 0) {
            const double H = deg(hc);
            double A, B, C, Dd, E, F, G;
            if (w.clear_atmosphere) {
                A = -42.2391; B = 63.8044; C = -1.9220; Dd = 3.46921e-2; E = -3.61118e-4; F = 1.94318e-6; G = -4.07608e-9;
            } else {
                A = 53.1821; B = 14.2110; C = 6.6138e-1; Dd = -3.1658e-2; E = 5.4654e-4; F = -4.3446e-6; G = 1.3236e-8;
            }
            const double qsun = A + B * H + C * H * H + Dd * std::pow(H, 3) + E * std::pow(H, 4) + F * std::pow(H, 5) + G * std::pow(H, 6);
            const double ksolar = 1.0 + 1.148e-4 * he - 1.108e-8 * he * he;
            const double theta = std::acos(std::cos(hc) * std::cos(rad(zc - w.line_azimuth_deg)));
            q.qs = std::max(0.0, c.absorptivity * qsun * ksolar * std::sin(theta) * D);
        }
    }
    q.r = c.resistance(ts);
    return q;
}

double ampacity(const Conductor& c, const Weather& w, double tc) {
    const HeatTerms q = heat_terms(c, w, tc);
    const double net = q.qc + q.qr - q.qs;
    return net > 0 ? std::sqrt(net / q.r) : 0.0;
}

double conductor_temperature(const Conductor& c, const Weather& w, double current_a) {
    // heat balance f(T) = cooling - heating is increasing in T: bisect.
    auto f = [&](double t) {
        const HeatTerms q = heat_terms(c, w, t);
        return q.qc + q.qr - q.qs - current_a * current_a * q.r;
    };
    double lo = w.ambient_c - 5.0, hi = 400.0;
    if (f(lo) > 0) return lo;  // cannot even reach ambient (heavy wind, no load)
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        (f(mid) > 0 ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

// ------------------------------------------------------------------ catenary
double catenary_vertex_u(double a, const SpanShape& s) {
    return 0.5 * s.S - a * std::asinh(s.h / (2.0 * a * std::sinh(s.S / (2.0 * a))));
}

double catenary_z(double a, const SpanShape& s, double u) {
    const double u0 = catenary_vertex_u(a, s);
    return a * (std::cosh((u - u0) / a) - std::cosh(u0 / a));
}

double catenary_drop(double a, const SpanShape& s, double u) {
    return s.h * u / s.S - catenary_z(a, s, u);
}

double arc_length(double a, const SpanShape& s) {
    const double horiz = 2.0 * a * std::sinh(s.S / (2.0 * a));
    return std::sqrt(s.h * s.h + horiz * horiz);
}

double average_tension(double H, double a, const SpanShape& s) {
    // T = H cosh(t), ds = cosh(t) du, so the integral of T ds is H a [t/2 + sinh(2t)/4].
    const double u0 = catenary_vertex_u(a, s);
    const double t1 = -u0 / a, t2 = (s.S - u0) / a;
    auto prim = [](double t) { return 0.5 * t + 0.25 * std::sinh(2.0 * t); };
    return H * a * (prim(t2) - prim(t1)) / arc_length(a, s);
}

double max_sag(double a, const SpanShape& s) {
    const double u0 = catenary_vertex_u(a, s);
    double ustar = u0 + a * std::asinh(s.h / s.S);  // slope equals chord slope here
    ustar = std::min(std::max(ustar, 0.0), s.S);
    return catenary_drop(a, s, ustar);
}

// ------------------------------------------------------------------ change of state
double unstressed_length(const Conductor& c, const SpanShape& s, double H, double load, double temp_c) {
    const double a = H / load;
    const double L = arc_length(a, s);
    const double tav = average_tension(H, a, s);
    return L / ((1.0 + c.alpha_per_c * (temp_c - kRefTempC)) * (1.0 + tav / (c.modulus_pa * c.area_m2)));
}

double solve_tension(const Conductor& c, const SpanShape& s, double L0, double load, double temp_c) {
    const double ea = c.modulus_pa * c.area_m2;
    const double thermal = 1.0 + c.alpha_per_c * (temp_c - kRefTempC);
    auto f = [&](double H) {
        const double a = H / load;
        return arc_length(a, s) - L0 * thermal * (1.0 + average_tension(H, a, s) / ea);
    };
    // f falls as H rises (less sag, more stretch). Bisect on log(H).
    double lo = std::log(load * s.S / 200.0);   // a = S/200: hanging almost to the ground
    double hi = std::log(5.0 * c.rts_n);
    if (f(std::exp(lo)) < 0) return std::exp(lo);
    if (f(std::exp(hi)) > 0) return std::exp(hi);
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (f(std::exp(mid)) > 0 ? lo : hi) = mid;
    }
    return std::exp(0.5 * (lo + hi));
}

double ruling_span(const std::vector<double>& spans) {
    double s1 = 0, s3 = 0;
    for (double s : spans) { s1 += s; s3 += s * s * s; }
    return s1 > 0 ? std::sqrt(s3 / s1) : 0.0;
}

}  // namespace sagline
