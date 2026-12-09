// Conductor physics: how hot a wire gets (IEEE 738-2012 heat balance) and how
// far it sags at that temperature or in wind (catenary + change of state).
//
// Units: SI everywhere (m, N, Pa, deg C, A, ohm).
#pragma once

#include <string>
#include <vector>

namespace sagline {

struct Conductor {
    std::string name;
    double diameter_m = 0;     // outside diameter
    double area_m2 = 0;        // aluminium + steel cross-section
    double weight_npm = 0;     // weight per metre (N/m)
    double rts_n = 0;          // rated breaking strength (N)
    double modulus_pa = 0;     // composite final modulus (aluminium + steel)
    double alpha_per_c = 0;    // composite thermal expansion (1/degC)
    double r_low = 0, t_low = 20;    // resistance (ohm/m) at a low temperature
    double r_high = 0, t_high = 75;  // resistance (ohm/m) at a high temperature
    double emissivity = 0.8, absorptivity = 0.8;  // weathered conductor

    double resistance(double tc) const {
        return r_low + (r_high - r_low) / (t_high - t_low) * (tc - t_low);
    }
};

// ACSR from manufacturer table values (Priority Wire & Cable ACSR sheet, which
// follows ASTM B232). Areas come from strand diameters; modulus and expansion
// are the standard aluminium/steel composite estimates.
Conductor make_acsr(const std::string& name, int n_al, double d_al_in, int n_st, double d_st_in,
                    double od_in, double weight_lb_per_kft, double rbs_lb,
                    double rdc20_ohm_per_kft, double rac75_ohm_per_kft);

const Conductor& conductor_by_name(const std::string& name);  // throws if unknown
std::vector<std::string> conductor_names();

// ---------------------------------------------------------------- IEEE 738
struct Weather {
    double ambient_c = 40;
    double wind_mps = 0.61;
    double wind_angle_deg = 90;     // angle between wind and conductor axis
    double elevation_m = 0;
    double latitude_deg = 30;
    int day_of_year = 161;
    double solar_hour = 11;         // local solar time
    double line_azimuth_deg = 90;   // conductor direction, degrees from north
    bool clear_atmosphere = true;
    bool sun = true;
};

struct HeatTerms {
    double qc1 = 0, qc2 = 0, qcn = 0, qc = 0;  // convective cooling (W/m)
    double qr = 0;                             // radiative cooling (W/m)
    double qs = 0;                             // solar heating (W/m)
    double r = 0;                              // resistance at conductor temp (ohm/m)
    double solar_altitude_deg = 0, solar_azimuth_deg = 0;
};

HeatTerms heat_terms(const Conductor& c, const Weather& w, double conductor_c);
double ampacity(const Conductor& c, const Weather& w, double conductor_c);
double conductor_temperature(const Conductor& c, const Weather& w, double current_a);

// ---------------------------------------------------------------- catenary
// One span, attachments at (u=0, z=0) and (u=S, z=h). Catenary constant
// a = H / w (horizontal tension over load per metre).
struct SpanShape {
    double S = 0;  // horizontal span length (m)
    double h = 0;  // right attachment height minus left (m)
};

double catenary_vertex_u(double a, const SpanShape& s);
double catenary_z(double a, const SpanShape& s, double u);   // height above the left attachment
double catenary_drop(double a, const SpanShape& s, double u);  // distance below the straight chord
double arc_length(double a, const SpanShape& s);
double average_tension(double H, double a, const SpanShape& s);
double max_sag(double a, const SpanShape& s);

// ---------------------------------------------------------------- change of state
constexpr double kRefTempC = 20.0;

// Length the conductor would have with no tension at 20 C.
double unstressed_length(const Conductor& c, const SpanShape& s, double H, double load_npm, double temp_c);
// Horizontal tension in the span at a new temperature and load.
double solve_tension(const Conductor& c, const SpanShape& s, double L0, double load_npm, double temp_c);
// Equivalent span for a run of suspension spans: sqrt(sum S^3 / sum S).
double ruling_span(const std::vector<double>& spans);

// Wind on a bare conductor: force per metre for a wind pressure (Pa).
inline double wind_load_npm(const Conductor& c, double pressure_pa) { return pressure_pa * c.diameter_m; }

}  // namespace sagline
