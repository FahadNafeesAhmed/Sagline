// Everything the onboard program writes: live alert lines, and at the end of
// the flight spans.json, trees.json, timing.json and labels.bin.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include "sagline/config.hpp"
#include "sagline/geo.hpp"
#include "sagline/json.hpp"
#include "sagline/pipeline.hpp"

namespace sagline {

namespace {

std::string position(const StreamHeader& h, double x, double y, double z) {
    const double e = h.origin[0] + x, n = h.origin[1] + y;
    JsonObject j;
    j.num("x", x, 2).num("y", y, 2).num("z", z, 2).num("easting", e, 2).num("northing", n, 2);
    try {
        const LatLon ll = utm_to_latlon(utm_zone_for_epsg(h.epsg), e, n);
        j.num("lat", ll.lat_deg, 7).num("lon", ll.lon_deg, 7);
    } catch (const std::exception&) {
    }
    return j.done();
}

double fin(double v) { return std::isfinite(v) ? v : NAN; }  // JsonObject writes NaN as null

std::string tree_json(const TreeRecord& t, const StreamHeader& h) {
    JsonObject c;
    c.num("survey", fin(t.clear_survey), 3).num("hot_day", fin(t.clear_hot), 3).num("blowout", fin(t.clear_blow), 3)
        .num("worst", fin(t.worst()), 3);
    JsonObject j;
    j.integer("tree_id", t.id).integer("priority", t.priority).str("risk", t.risk_type)
        .raw("top", position(h, t.top_x, t.top_y, t.top_z)).num("height_m", t.height, 2).num("crown_radius_m", t.crown_radius, 2)
        .integer("points", t.n_points).raw("clearance_m", c.done()).str("hot_day_conductor", t.hot_type)
        .str("blowout_conductor", t.blow_type).num("fall_distance_m", fin(t.fall_distance), 2)
        .num("fall_margin_m", fin(t.fall_margin), 2).integer("span_id", t.span_id).integer("conductor_id", t.conductor_id)
        .raw("closest_point", position(h, t.near_x, t.near_y, t.near_z)).boolean("survey_state_only", t.partial_span).boolean("near_unmodelled_wire", t.unmodelled_wire)
        .num("voxels_taken_as_wire_or_pole", t.wire_like_points, 0)
        .boolean("worst_case_incomplete", t.worst_case_incomplete())
        .num("t_scan_s", t.t_scan_last, 3).num("t_report_s", t.t_report, 3).num("latency_s", t.t_report - t.t_scan_last, 3);
    return j.done();
}

std::string conductor_json(const ConductorFit& cf, const ConductorPhysics& ph, double S) {
    const CatenaryFit& f = cf.fit;
    double sag = 0;
    for (double u = 0; u <= S; u += S / 400.0) sag = std::max(sag, f.drop_at(u));
    JsonObject fit;
    fit.num("a", f.a, 3).num("u0", f.u0, 3).num("z0", f.z0, 4).num("v0", f.v0, 4).num("v1", f.v1, 6)
        .num("tan_swing", f.tan_swing, 4).num("swing_se", f.swing_se, 4).num("rmse_z_m", f.rmse_z, 4)
        .num("rmse_v_m", f.rmse_v, 4).num("mad_z_m", f.mad_z, 4).num("z_mid_se_m", f.z_mid_se, 4)
        .num("coverage", f.coverage(), 3).num("u_min", f.u_min, 2).num("u_max", f.u_max, 2).integer("inliers", f.n_inliers);
    std::vector<std::string> cands;
    for (const CandidateState& k : ph.cands) {
        JsonObject c;
        c.str("type", k.type).boolean("plausible", k.plausible).num("survey_tension_rts", k.rts_share, 4)
            .num("rating_a", k.rating_a, 0).num("survey_temp_c", k.survey_temp_c, 1).num("hot_temp_c", k.hot_temp_c, 1)
            .num("H_survey_n", k.H_survey, 0).num("H_hot_n", k.H_hot, 0).num("H_blowout_n", k.H_blow, 0).num("a_hot_m", k.a_hot, 2).num("a_blowout_m", k.a_blow, 2)
            .num("sag_survey_m", k.sag_survey, 3).num("sag_hot_m", k.sag_hot, 3).num("sag_blowout_m", k.sag_blow, 3)
            .num("swing_deg", k.swing_deg, 1);
        cands.push_back(c.done());
    }
    std::string arr = "[";
    for (size_t i = 0; i < cands.size(); ++i) arr += (i ? "," : "") + cands[i];
    arr += "]";
    JsonObject j;
    j.integer("id", cf.id).integer("points", long(cf.members.size())).num("sag_survey_m", sag, 3).raw("fit", fit.done())
        .boolean("physics", ph.available).num("attach_z_a", ph.zA, 3).num("attach_z_b", ph.zB, 3)
        .integer("worst_hot_candidate", ph.worst_hot).raw("candidates", arr);
    return j.done();
}

std::string span_json(const SpanRecord& r, const StreamHeader& h, const std::vector<Support>* sups) {
    const Span& s = r.span;
    const SpanFrame& f = s.frame;
    double bx, by;
    f.to_xy(f.S, 0, bx, by);
    JsonObject fr;
    fr.num("ax", f.ax, 3).num("ay", f.ay, 3).num("ex", f.ex, 6).num("ey", f.ey, 6).num("S", f.S, 3);
    std::string conds = "[";
    for (size_t c = 0; c < s.conductors.size(); ++c)
        conds += (c ? "," : "") + conductor_json(s.conductors[c], r.physics[c], f.S);
    conds += "]";
    JsonObject j;
    j.integer("span_id", s.id).integer("support_a", s.support_a).integer("support_b", s.support_b).boolean("partial", s.partial)
        .num("length_m", f.S, 2).num("azimuth_deg", r.azimuth_deg, 1).num("coverage", s.coverage, 3)
        .num("ruling_span_m", r.ruling_span, 1).integer("ruling_spans_used", r.ruling_spans_used)
        .integer("wire_points", long(s.members.size())).integer("unassigned_points", s.unassigned)
        .raw("frame", fr.done()).raw("end_a", position(h, f.ax, f.ay, 0)).raw("end_b", position(h, bx, by, 0))
        .num("t_scan_s", r.t_scan_last, 3).num("t_report_s", r.t_report, 3);
    if (sups) j.raw("conductors", conds);
    else j.integer("conductors", long(s.conductors.size()));
    return j.done();
}

}  // namespace

std::string alert_json(const TreeRecord& t, const StreamHeader& h) { return "{\"type\":\"tree\"," + tree_json(t, h).substr(1); }

std::string span_json_line(const SpanRecord& s, const StreamHeader& h) {
    return "{\"type\":\"span\"," + span_json(s, h, nullptr).substr(1);
}

void write_outputs(const std::string& dir, const Config& cfg, const StreamHeader& h, const PipelineResult& r,
                   const PipelineOptions& opt) {
    auto open = [&](const std::string& name) {
        std::ofstream o(dir + "/" + name, name.size() > 4 && name.substr(name.size() - 4) == ".bin" ? std::ios::binary : std::ios::out);
        if (!o) throw std::runtime_error("cannot write " + dir + "/" + name);
        return o;
    };
    {
        std::ofstream o = open("spans.json");
        o << "{\"tile\":" << JsonObject::quote(h.tile_id) << ",\"epsg\":" << h.epsg << ",\"origin\":[" << h.origin[0] << ','
          << h.origin[1] << "],\"supports\":[";
        auto support = [&](const Support& s) {
            JsonObject j;
            j.integer("id", s.id).raw("at", position(h, s.x, s.y, s.z_base)).num("height_m", s.z_top - s.z_base, 2)
                .integer("points", s.n_points).num("shaft_radius_m", s.shaft_radius < 1e8 ? s.shaft_radius : NAN, 3)
                .integer("wire_points_at_top", s.wire_points).num("vegetation_share", s.veg_share, 3);
            if (!s.reject.empty()) j.str("rejected", s.reject);
            return j.done();
        };
        for (size_t k = 0; k < r.supports.size(); ++k) o << (k ? ",\n" : "\n") << support(r.supports[k]);
        o << "],\"rejected_supports\":[";
        for (size_t k = 0; k < r.rejected_supports.size(); ++k) o << (k ? ",\n" : "\n") << support(r.rejected_supports[k]);
        o << "],\"spans\":[";
        for (size_t k = 0; k < r.spans.size(); ++k) o << (k ? ",\n" : "\n") << span_json(r.spans[k], h, &r.supports);
        o << "]}\n";
    }
    {
        std::ofstream o = open("trees.json");
        o << "{\"tile\":" << JsonObject::quote(h.tile_id) << ",\"trees\":[";
        for (size_t k = 0; k < r.trees.size(); ++k) o << (k ? ",\n" : "\n") << tree_json(r.trees[k], h);
        o << "]}\n";
    }
    {
        // labels.bin: "SLAB" u32 version u64 n, u8 cls[n], i32 tree[n], i32 conductor[n], f32 hag[n]
        std::ofstream o = open("labels.bin");
        const uint32_t version = 1;
        const uint64_t n = r.cls.size();
        o.write("SLAB", 4);
        o.write(reinterpret_cast<const char*>(&version), 4);
        o.write(reinterpret_cast<const char*>(&n), 8);
        o.write(reinterpret_cast<const char*>(r.cls.data()), std::streamsize(n));
        o.write(reinterpret_cast<const char*>(r.tree_of.data()), std::streamsize(4 * n));
        o.write(reinterpret_cast<const char*>(r.conductor_of.data()), std::streamsize(4 * n));
        o.write(reinterpret_cast<const char*>(r.hag.data()), std::streamsize(4 * n));
    }
    {
        double wall = 0, worst_lag = 0, sum_lag = 0;
        size_t pts = 0, core = 0;
        std::string blocks = "[";
        for (size_t k = 0; k < r.blocks.size(); ++k) {
            const BlockTiming& b = r.blocks[k];
            wall += b.wall_s;
            pts += b.points;
            core += b.core_points;
            const double lag = b.t_finish - b.t_ready;
            worst_lag = std::max(worst_lag, lag);
            sum_lag += lag;
            JsonObject j;
            j.integer("block", b.index).num("s0", b.s0, 1).integer("points", long(b.points)).integer("core_points", long(b.core_points))
                .num("ground_s", b.ground_s, 4).num("classify_s", b.classify_s, 4).num("downstream_s", b.downstream_s, 4)
                .num("wall_s", b.wall_s, 4).num("gpu_upload_s", b.stages.upload, 4).num("gpu_compute_s",
                    b.stages.hag + b.stages.voxelize + b.stages.stats + b.stages.coarse + b.stages.features + b.stages.mlp, 4)
                .num("gpu_download_s", b.stages.download, 4).num("t_ready", b.t_ready, 3).num("t_finish", b.t_finish, 3)
                .num("lag_s", lag, 3).integer("spans", b.spans_done).integer("alerts", b.alerts);
            blocks += (k ? ",\n" : "\n") + j.done();
        }
        blocks += "]";
        std::vector<double> lat;
        for (const TreeRecord& t : r.trees)
            if (t.priority <= 2 && t.t_report > 0) lat.push_back(t.t_report - t.t_scan_last);
        for (const SpanRecord& s : r.spans) lat.push_back(s.t_report - s.t_scan_last);
        std::sort(lat.begin(), lat.end());
        const double flight_s = r.blocks.empty() ? 0 : r.blocks.back().t_ready;
        const double block_period = cfg.num("block.length_m") / h.speed_mps / opt.rate_scale;
        JsonObject j;
        j.str("tile", h.tile_id).str("device", r.device).num("rate_scale", opt.rate_scale, 3).integer("points", long(r.cls.size()))
            .num("flight_s", flight_s, 2).num("scanner_rate_pts_s", r.cls.size() / std::max(flight_s, 1e-9), 0)
            .num("processing_s", wall, 3).num("throughput_pts_s", core / std::max(wall, 1e-9), 0)
            .num("points_processed_with_margins", double(pts), 0).num("block_period_s", block_period, 3)
            .num("mean_block_wall_s", r.blocks.empty() ? 0 : wall / r.blocks.size(), 4)
            .num("max_lag_s", worst_lag, 3).num("mean_lag_s", r.blocks.empty() ? 0 : sum_lag / r.blocks.size(), 3)
            .boolean("keeps_up", worst_lag < 2 * block_period).num("gpu_warmup_s", r.warmup_s, 3)
            .num("report_latency_median_s", lat.empty() ? NAN : lat[lat.size() / 2], 3)
            .num("report_latency_max_s", lat.empty() ? NAN : lat.back(), 3).integer("alerts", long(r.alerts))
            .raw("blocks", blocks);
        std::ofstream o = open("timing.json");
        o << j.done() << "\n";
    }
}

}  // namespace sagline
