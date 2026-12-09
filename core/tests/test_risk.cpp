// Hot-day and blowout states of a fitted conductor, clearances, priorities.
#include <cmath>
#include <cstdio>
#include <limits>

#include "check.hpp"
#include "sagline/pipeline.hpp"
#include "sagline/risk.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

RiskParams params() {
    RiskParams rp;
    rp.conductors = {"Penguin"};
    rp.survey.ambient_c = 15; rp.survey.wind_mps = 2.0;
    rp.hot.ambient_c = 35; rp.hot.wind_mps = 0.61;
    rp.survey.latitude_deg = rp.hot.latitude_deg = 49.1;
    rp.survey.day_of_year = rp.hot.day_of_year = 166;
    rp.survey.solar_hour = rp.hot.solar_hour = 11;
    rp.survey_load = 0.3; rp.hot_load = 1.0;
    return rp;
}

// A level span of length S whose conductor hangs with catenary constant a,
// attachments at height 10 m.
ConductorFit level_fit(double S, double a) {
    ConductorFit cf;
    cf.fit.ok = true;
    cf.fit.a = a;
    cf.fit.u0 = S / 2;
    cf.fit.z0 = 10.0 - a * (std::cosh(S / 2 / a) - 1);
    cf.fit.S = S;
    cf.fit.u_min = 0;
    cf.fit.u_max = S;
    return cf;
}

}  // namespace

int main() {
    const double S = 80;
    const Conductor& pen = conductor_by_name("Penguin");
    const double a = 0.15 * pen.rts_n / pen.weight_npm;  // strung at 15 % of breaking strength
    const ConductorFit cf = level_fit(S, a);
    Span span;
    span.frame.S = S;
    RiskParams rp = params();

    std::printf("-- change of state\n");
    ConductorPhysics ph = conductor_physics(cf, span, S, 90.0, rp);
    truth("physics available on a whole span", ph.available && ph.cands.size() == 1 && ph.worst_hot == 0);
    const CandidateState& k = ph.cands[0];
    near("survey tension share of RTS", k.rts_share, 0.15, 1e-9);
    truth("plausible inside the 3-35 % band", k.plausible);
    near("survey sag matches the fit (m)", k.sag_survey, S * S / (8 * a), 0.0, 0.002);
    std::printf("     survey %.1f C -> hot %.1f C at %.0f A; sag %.3f -> %.3f m, blowout %.3f m at %.1f deg\n",
                k.survey_temp_c, k.hot_temp_c, k.rating_a, k.sag_survey, k.sag_hot, k.sag_blow, k.swing_deg);
    near("hot-day conductor reaches MOT (C)", k.hot_temp_c, 75.0, 0.0, 0.5);
    truth("hot-day sag deeper than survey sag", k.sag_hot > k.sag_survey + 0.05);
    near("blowout swing = atan(wind / weight) (deg)", k.swing_deg,
         std::atan2(wind_load_npm(pen, rp.blow_pa), pen.weight_npm) * 180 / M_PI, 1e-9);

    // back at the survey temperature, the change of state must give back the survey tension
    const SpanShape sh{S, 0.0};
    const double L0 = unstressed_length(pen, sh, k.H_survey, pen.weight_npm, k.survey_temp_c);
    near("tension round trip at survey temperature (N)", solve_tension(pen, sh, L0, pen.weight_npm, k.survey_temp_c),
         k.H_survey, 1e-4);

    std::printf("-- clearances\n");
    const SpanFrame fr = span.frame;
    const double zc = 10.0 - k.sag_survey;  // conductor height at mid-span
    near("survey: point 2 m below mid-span", clearance(cf, ph, fr, State::Survey, S / 2, 0, zc - 2), 2.0, 0.0, 0.01);
    near("survey: point 2 m beside mid-span", clearance(cf, ph, fr, State::Survey, S / 2, 2, zc), 2.0, 0.0, 0.01);
    const double extra = k.sag_hot - k.sag_survey;
    std::string ty;
    near("hot day: below mid-span loses the extra sag", clearance(cf, ph, fr, State::Hot, S / 2, 0, zc - 3, &ty),
         3.0 - extra, 0.0, 0.02);
    truth("hot day reports the controlling type", ty == "Penguin");
    const double th = k.swing_deg * M_PI / 180;
    const double bv = k.sag_blow * std::sin(th), bz = 10.0 - k.sag_blow * std::cos(th);
    near("blowout: point 3 m beside mid-span", clearance(cf, ph, fr, State::Blowout, S / 2, 3, zc),
         std::hypot(3 - bv, zc - bz), 0.0, 0.02);
    near("blowout swings toward either side", clearance(cf, ph, fr, State::Blowout, S / 2, -3, zc),
         std::hypot(3 - bv, zc - bz), 0.0, 0.02);
    truth("blowout closer than survey for a side point",
          clearance(cf, ph, fr, State::Blowout, S / 2, 3, zc) < clearance(cf, ph, fr, State::Survey, S / 2, 3, zc));

    Span partial = span;
    partial.partial = true;
    ConductorPhysics pp = conductor_physics(cf, partial, S, 90.0, rp);
    truth("partial span: no physics", !pp.available);
    truth("partial span: hot clearance unknown (inf)", std::isinf(clearance(cf, pp, fr, State::Hot, S / 2, 0, zc - 2)));
    truth("partial span: survey clearance still measured",
          std::fabs(clearance(cf, pp, fr, State::Survey, S / 2, 0, zc - 2) - 2.0) < 0.01);

    ConductorFit slack = level_fit(S, 60.0);  // hangs far too low for any listed type
    ConductorPhysics pl = conductor_physics(slack, span, S, 90.0, rp);
    truth("implausible tension flagged, worst case still chosen", !pl.cands[0].plausible && pl.worst_hot == 0);

    std::printf("-- priorities\n");
    rp.utility_clearance = 3.0;
    rp.p1_clearance = 1.0;
    rp.growth_m_per_yr = 0.6;
    rp.horizon_yr = 3;
    const double inf = std::numeric_limits<double>::infinity();
    auto rate = [&](double s, double h, double b, double fall_margin) {
        TreeRecord t;
        t.clear_survey = s; t.clear_hot = h; t.clear_blow = b; t.fall_margin = fall_margin;
        rate_tree(t, rp);
        return t;
    };
    TreeRecord t1 = rate(2.0, 0.8, 1.5, -5), t2 = rate(4.0, 3.5, 2.5, -5), t3 = rate(5.0, 4.5, 4.4, -5),
               t4 = rate(9.0, 8.5, 8.0, 2.0), t5 = rate(9.0, 8.5, 8.0, -1.0), t6 = rate(4, inf, inf, -1);
    truth("hot-day 0.8 m -> P1 grow-in", t1.priority == 1 && t1.risk_type == "grow-in");
    truth("blowout 2.5 m -> P2 blow-in", t2.priority == 2 && t2.risk_type == "blow-in");
    truth("4.4 m minus 1.8 m growth -> P3 grow-in", t3.priority == 3 && t3.risk_type == "grow-in");
    truth("clear but tall enough to fall on it -> P3 fall-in", t4.priority == 3 && t4.risk_type == "fall-in");
    truth("clear and short -> P4 watch", t5.priority == 4);
    truth("survey-only tree rated on the survey state", t6.priority == 3);
    return sagline_test::finish("test_risk");
}
