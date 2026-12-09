#include "sagline/risk.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "sagline/config.hpp"

namespace sagline {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

Weather weather_from(const Config& cfg, const std::string& prefix) {
    Weather w;
    w.ambient_c = cfg.num(prefix + ".ambient_c");
    w.wind_mps = cfg.num(prefix + ".wind_mps");
    w.wind_angle_deg = cfg.num("weather.wind_angle_deg", 90.0);
    w.elevation_m = cfg.num("site.elevation_m");
    w.latitude_deg = cfg.num("site.latitude_deg");
    w.day_of_year = int(cfg.num("survey.day_of_year"));
    w.solar_hour = cfg.num("survey.solar_hour");
    return w;
}
}  // namespace

RiskParams RiskParams::from(const Config& cfg) {
    RiskParams r;
    r.conductors = cfg.list("line.conductors");
    for (const auto& c : r.conductors) conductor_by_name(c);  // throws on a typo
    r.voltage_kv = cfg.num("line.voltage_kv");
    r.mot_c = cfg.num("line.mot_c");
    r.utility_clearance = cfg.num("line.utility_clearance_m");
    r.p1_clearance = cfg.num("risk.p1_clearance_m");
    r.survey = weather_from(cfg, "survey");
    r.hot = weather_from(cfg, "hotday");
    r.survey_load = cfg.num("survey.load_fraction");
    r.hot_load = cfg.num("hotday.load_fraction");
    r.blow_pa = cfg.num("blowout.pressure_pa");
    r.blow_temp_c = cfg.num("blowout.temp_c");
    r.growth_m_per_yr = cfg.num("risk.growth_m_per_yr");
    r.horizon_yr = cfg.num("risk.horizon_yr");
    r.fall_lean_deg = cfg.num("risk.fall_lean_deg");
    r.corridor = cfg.num("tree.corridor_m");
    r.min_rts_share = cfg.num("risk.min_rts_share");
    r.max_rts_share = cfg.num("risk.max_rts_share");
    if (r.p1_clearance > r.utility_clearance) throw std::runtime_error("risk.p1_clearance_m must not exceed line.utility_clearance_m");
    return r;
}

const char* state_name(State s) {
    switch (s) {
        case State::Survey: return "survey";
        case State::Hot: return "hot_day";
        case State::Blowout: return "blowout";
    }
    return "?";
}

ConductorPhysics conductor_physics(const ConductorFit& cf, const Span& span, double ruling, double azimuth_deg,
                                   const RiskParams& rp) {
    ConductorPhysics ph;
    const double S = span.frame.S;
    if (span.partial || !cf.fit.ok || S <= 0) return ph;
    ph.available = true;
    ph.zA = cf.fit.z_at(0.0);
    ph.zB = cf.fit.z_at(S);
    ph.ruling_span = ruling > 0 ? ruling : S;
    const SpanShape actual{S, ph.zB - ph.zA}, rs{ph.ruling_span, 0.0};
    double survey_sag = 0;
    for (double u = 0; u <= S; u += S / 200.0) survey_sag = std::max(survey_sag, cf.fit.drop_at(u));
    Weather ws = rp.survey, wh = rp.hot;
    ws.line_azimuth_deg = wh.line_azimuth_deg = azimuth_deg;
    double deepest = -1;
    for (const auto& name : rp.conductors) {
        const Conductor& c = conductor_by_name(name);
        CandidateState k;
        k.type = name;
        const double w = c.weight_npm;
        k.H_survey = cf.fit.a * w;
        k.rts_share = k.H_survey / c.rts_n;
        k.plausible = k.rts_share >= rp.min_rts_share && k.rts_share <= rp.max_rts_share;
        k.rating_a = ampacity(c, wh, rp.mot_c);
        k.survey_temp_c = conductor_temperature(c, ws, rp.survey_load * k.rating_a);
        k.hot_temp_c = conductor_temperature(c, wh, rp.hot_load * k.rating_a);
        // one unstressed length per section (ruling span), then new tensions
        const double L0 = unstressed_length(c, rs, k.H_survey, w, k.survey_temp_c);
        k.H_hot = solve_tension(c, rs, L0, w, k.hot_temp_c);
        const double wind = wind_load_npm(c, rp.blow_pa), wb = std::hypot(w, wind);
        k.H_blow = solve_tension(c, rs, L0, wb, rp.blow_temp_c);
        k.a_hot = k.H_hot / w;
        k.a_blow = k.H_blow / wb;
        k.swing_deg = std::atan2(wind, w) * 180.0 / M_PI;
        k.sag_survey = survey_sag;
        k.sag_hot = max_sag(k.a_hot, actual);
        k.sag_blow = max_sag(k.a_blow, actual);
        if (k.plausible && k.sag_hot > deepest) {
            deepest = k.sag_hot;
            ph.worst_hot = int(ph.cands.size());
        }
        ph.cands.push_back(k);
    }
    // no type fits the measured tension: keep all of them, the report says so
    if (ph.worst_hot < 0)
        for (size_t i = 0; i < ph.cands.size(); ++i)
            if (ph.worst_hot < 0 || ph.cands[i].sag_hot > ph.cands[ph.worst_hot].sag_hot) ph.worst_hot = int(i);
    return ph;
}

namespace {

// Minimise distance over u with a coarse scan and then a golden-section refine.
template <class F>
double min_over_u(F&& dist2, double lo, double hi) {
    if (hi < lo) std::swap(lo, hi);
    const int steps = std::max(4, int((hi - lo) / 0.5));
    double best = kInf, bu = lo;
    for (int i = 0; i <= steps; ++i) {
        const double u = lo + (hi - lo) * i / steps;
        const double d = dist2(u);
        if (d < best) { best = d; bu = u; }
    }
    double a = std::max(lo, bu - (hi - lo) / steps), b = std::min(hi, bu + (hi - lo) / steps);
    const double g = 0.6180339887498949;
    double c = b - g * (b - a), d = a + g * (b - a), fc = dist2(c), fd = dist2(d);
    for (int it = 0; it < 30; ++it) {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = dist2(c); }
        else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = dist2(d); }
    }
    return std::sqrt(std::min(best, std::min(fc, fd)));
}

}  // namespace

double clearance(const ConductorFit& cf, const ConductorPhysics& ph, const SpanFrame& fr, State st, double u, double v,
                 double z, std::string* controlling) {
    const double S = fr.S;
    const double lo = std::max(0.0, std::min(S, u - 4.0)), hi = std::max(0.0, std::min(S, u + 4.0));
    const CatenaryFit& f = cf.fit;
    if (st == State::Survey) {
        auto d2 = [&](double t) {
            const double du = t - u, dv = f.v_at(t) - v, dz = f.z_at(t) - z;
            return du * du + dv * dv + dz * dz;
        };
        return min_over_u(d2, lo, hi);
    }
    if (!ph.available) return kInf;
    const SpanShape shape{S, ph.zB - ph.zA};
    double best = kInf;
    for (const CandidateState& k : ph.cands) {
        if (!k.plausible && ph.cands[ph.worst_hot].plausible) continue;
        const double a = st == State::Hot ? k.a_hot : k.a_blow;
        const double th = st == State::Hot ? 0.0 : k.swing_deg * M_PI / 180.0;
        const double side = (v >= f.v0 + f.v1 * u) ? 1.0 : -1.0;  // wind blows the wire toward the point
        auto d2 = [&](double t) {
            const double chord = ph.zA + (ph.zB - ph.zA) * t / S;
            const double drop = catenary_drop(a, shape, t);
            const double cv = f.v0 + f.v1 * t + side * drop * std::sin(th);
            const double cz = chord - drop * std::cos(th);
            const double du = t - u, dv = cv - v, dz = cz - z;
            return du * du + dv * dv + dz * dz;
        };
        const double d = min_over_u(d2, lo, hi);
        if (d < best) {
            best = d;
            if (controlling) *controlling = k.type;
        }
    }
    return best;
}

}  // namespace sagline
