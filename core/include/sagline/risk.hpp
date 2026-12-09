// What each fitted conductor does on a hot day and in a strong wind, and how
// close each tree comes to it in each case.
//
// The conductor type is not known from the air. Every type in line.conductors
// whose survey tension is plausible is run, and the worst case is kept.
#pragma once

#include <string>
#include <vector>

#include "sagline/physics.hpp"
#include "sagline/wires.hpp"

namespace sagline {

class Config;

struct RiskParams {
    std::vector<std::string> conductors;
    double voltage_kv = 25, mot_c = 75;
    double utility_clearance = 3.0;  // work-planning clearance (m)
    double p1_clearance = 1.0;       // closer than this in the worst case: act now (m)
    Weather survey, hot;
    double survey_load = 0.3, hot_load = 1.0;
    double blow_pa = 287, blow_temp_c = 15.6;
    double growth_m_per_yr = 0.6, horizon_yr = 3;
    double fall_lean_deg = 0;
    double corridor = 40;
    double min_rts_share = 0.03, max_rts_share = 0.35;  // plausible survey tension band
    // A "tree" point this close to a conductor, or inside a found pole's
    // column, is taken as wire or pole the classifier called vegetation and
    // left out of the clearance. Anything this close is P1 anyway.
    double on_wire = 0.3, pole_column = 0.75;
    static RiskParams from(const Config& cfg);
};

// One candidate conductor type for one fitted conductor.
struct CandidateState {
    std::string type;
    bool plausible = false;
    double rts_share = 0;                    // survey tension / rated breaking strength
    double rating_a = 0;                     // current that heats it to MOT on the hot day
    double survey_temp_c = 0, hot_temp_c = 0;
    double H_survey = 0, H_hot = 0, H_blow = 0;
    double a_hot = 0, a_blow = 0;            // catenary constants
    double sag_survey = 0, sag_hot = 0, sag_blow = 0;
    double swing_deg = 0;                    // blowout angle from vertical
};

// One conductor state sampled every du metres along the span, for fast
// distance queries. Sample i sits at u = u0 + i * du.
struct Polyline {
    double u0 = 0, du = 0.25;
    double slope = 0;  // largest |d(v, z)/du| between samples
    std::vector<float> v, z;
    size_t size() const { return v.size(); }
    // Shortest distance from (u, v, z) to the polyline; +inf when it exceeds
    // `window`. Only samples that can hold the closest point are visited: at
    // the closest point the offset is square to the curve, so it lies within
    // window * slope of u along the span.
    double distance(double u, double v, double z, double window) const;
};

struct ConductorPhysics {
    bool available = false;  // false for partial spans: both attachments must be seen
    double zA = 0, zB = 0;   // attachment heights from the survey fit
    double ruling_span = 0;
    std::vector<CandidateState> cands;
    int worst_hot = -1;      // plausible candidate with the deepest hot-day sag
    std::vector<int> used;   // candidates that count: the plausible ones, or all if none is
    // Tabulated states. hot[k] and blow_pos/neg[k] follow cands[k]; blowout
    // is tabulated for both wind directions. Each state is the surveyed curve
    // moved by that state's change in sag and swing.
    Polyline survey;
    std::vector<Polyline> hot, blow_pos, blow_neg;
    // How far each state can move the conductor from its survey position:
    // per survey sample, the largest move of any used candidate within
    // +-window of that sample. Survey distance minus this is a lower bound on
    // the distance in that state.
    std::vector<float> move_hot, move_blow;
    double move_max = 0;
    double window = 6.3;     // distances beyond this are not needed exactly (m)
    size_t sample(double u) const;  // nearest survey sample index
};

ConductorPhysics conductor_physics(const ConductorFit& cf, const Span& span, double ruling_span,
                                   double line_azimuth_deg, const RiskParams& rp);

enum class State { Survey = 0, Hot = 1, Blowout = 2 };
const char* state_name(State s);

// Shortest 3-D distance from a point (span frame u, v, z) to a conductor in a
// state; for Hot and Blowout, the minimum over plausible candidate types.
// Blowout swings the conductor toward the point (worst wind direction).
// Returns +inf when the state is not available. Exact (searches the curve
// itself, within `search` metres along the span); used for checks.
double clearance(const ConductorFit& cf, const ConductorPhysics& ph, const SpanFrame& fr, State st, double u, double v,
                 double z, std::string* controlling_type = nullptr, double search = 4.0);

// The same from the tabulated polylines: fast, within 1 mm of clearance()
// up to `window`, +inf beyond it. Blowout takes the worse wind direction.
double state_distance(const ConductorPhysics& ph, State st, double u, double v, double z, double window,
                      std::string* controlling_type = nullptr);

}  // namespace sagline
