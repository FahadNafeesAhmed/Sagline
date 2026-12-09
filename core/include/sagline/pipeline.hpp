// The onboard loop: replay the scanner feed in time order, process 40 m
// blocks of corridor as soon as the aircraft has scanned past them, and
// report each span and each risky tree as soon as its evidence is complete.
#pragma once

#include <limits>
#include <string>
#include <vector>

#include "sagline/classify.hpp"
#include "sagline/risk.hpp"
#include "sagline/stream.hpp"
#include "sagline/wires.hpp"

namespace sagline {

constexpr double kNoValue = std::numeric_limits<double>::infinity();

struct TreeRecord {
    int id = -1;
    double top_x = 0, top_y = 0, top_z = 0, base_z = 0, height = 0, crown_radius = 0;
    int n_points = 0;
    int span_id = -1, conductor_id = -1;   // the span and conductor it comes closest to
    double clear_survey = kNoValue, clear_hot = kNoValue, clear_blow = kNoValue;
    std::string hot_type, blow_type;       // conductor type that gives the worst case
    double fall_distance = kNoValue;       // from the trunk base to the nearest conductor
    int wire_like_points = 0;              // tree voxels left out as wire or pole (see RiskParams::on_wire)
    double fall_margin = -kNoValue;        // tree height minus that distance (> 0: can reach)
    double near_x = 0, near_y = 0, near_z = 0;  // the tree point that comes closest
    int priority = 4;
    std::string risk_type = "watch";
    bool partial_span = false;             // only the survey state could be checked
    bool unmodelled_wire = false;          // near wire no conductor fit holds (survey state, to the points)
    bool survey_partial = false;           // the smallest survey clearance is to wire with no hot/blowout state
    bool worst_case_incomplete() const;    // ... and that clearance is the worst one: hot-day sag unknown
    double t_scan_last = 0, t_report = 0;  // seconds on the flight clock
    double worst() const;
};

struct SpanRecord {
    Span span;
    std::vector<ConductorPhysics> physics;  // one per conductor
    double azimuth_deg = 0;
    double ruling_span = 0;
    int ruling_spans_used = 0;
    double t_scan_last = 0, t_report = 0;
};

struct BlockTiming {
    int index = 0;
    double s0 = 0;
    size_t points = 0, core_points = 0;
    double ground_s = 0, classify_s = 0, downstream_s = 0, wall_s = 0;
    StageTimes stages;
    double t_ready = 0, t_start = 0, t_finish = 0;  // flight clock (s)
    int spans_done = 0, alerts = 0;
};

struct PipelineOptions {
    std::string device = "gpu";
    double rate_scale = 1.0;   // > 1 replays the feed faster (a denser or faster scanner)
    std::string alerts_path;   // live JSON lines, written as they happen
};

struct PipelineResult {
    std::vector<Support> supports;
    std::vector<Support> rejected_supports;  // candidates that failed the pole check
    std::vector<SpanRecord> spans;
    std::vector<TreeRecord> trees;
    std::vector<BlockTiming> blocks;
    std::vector<uint8_t> cls;            // per point, stream order
    std::vector<float> hag;
    std::vector<int> tree_of, conductor_of;
    std::string device;
    double warmup_s = 0;
    size_t alerts = 0;
};

PipelineResult run_pipeline(const Config& cfg, const MlpModel& model, const StreamHeader& head, const PointCloud& pc,
                            const PipelineOptions& opt);

// spans.json, trees.json, timing.json and labels.bin in dir.
void write_outputs(const std::string& dir, const Config& cfg, const StreamHeader& head, const PipelineResult& r,
                   const PipelineOptions& opt);

// Priority and risk type from the clearances (P1 act now ... P4 watch).
void rate_tree(TreeRecord& t, const RiskParams& rp);

// Update a tree's smallest clearances (survey, hot day, blowout) and its
// fall-in reach against every conductor of one span. pts: the tree's points.
void assess_tree(TreeRecord& tr, const SpanRecord& rec, const std::vector<int>& pts, const PointCloud& pc,
                 const RiskParams& rp);

}  // namespace sagline
