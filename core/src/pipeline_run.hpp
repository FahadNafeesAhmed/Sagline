// The onboard run: one object per flight, fed the stream chunk by chunk.
// Internal to the core: pipeline.cpp holds the flight loop, blocks, spans
// and alerts; pipeline_trees.cpp the tree side.
#pragma once

#include "sagline/pipeline.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include "sagline/config.hpp"
#include "sagline/ground.hpp"
#include "sagline/orphans.hpp"
#include "sagline/spatial.hpp"
#include "sagline/tiled_grid.hpp"
#include "sagline/trees.hpp"

namespace sagline {

std::string alert_json(const TreeRecord& t, const StreamHeader& h);  // outputs.cpp
std::string span_json_line(const SpanRecord& s, const StreamHeader& h);

namespace detail {

using Clock = std::chrono::steady_clock;
inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

class Run {
public:
    Run(const Config& cfg, const MlpModel& model, const StreamHeader& head, const PointCloud& pc, const PipelineOptions& opt)
        : cfg_(cfg), head_(head), pc_(pc), opt_(opt), gp_(GroundParams::from(cfg)), wp_(WireParams::from(cfg)),
          tp_(TreeParams::from(cfg)), rp_(RiskParams::from(cfg)), dem_(cfg.num("ground.cell_m")), tree_index_(5.0), wire_index_(2.0), veg_index_(2.0), clutter_index_(2.0),
          orphans_(OrphanParams{cfg.num("orphan.radius_m", 4.0), int(cfg.num("orphan.min_neighbours", 4)),
                                cfg.num("orphan.min_linearity", 0.9), cfg.num("orphan.min_spread_m", 0.6),
                                cfg.num("orphan.link_m", 2.5), cfg.num("orphan.min_thread_m", 8.0),
                                int(cfg.num("orphan.max_clutter", 0))}),
          clutter_r_(cfg.num("orphan.clutter_radius_m", 1.0)), orphan_gap_(cfg.num("orphan.max_conductor_gap_m", 15.0)) {
        L_ = cfg.num("block.length_m");
        M_ = cfg.num("block.margin_m");
        leftover_wait_ = cfg.num("span.leftover_wait_m");
        lead_ = cfg.num("flight.altitude_agl_m") * std::tan(cfg.num("scanner.nfb_tilt_deg") * M_PI / 180.0);
        if (M_ < lead_) throw std::runtime_error("block.margin_m must exceed the forward/backward scan lead");
        clf_ = BlockClassifier::create(opt.device, cfg, model);
        orphan_reach_ = rp_.utility_clearance + rp_.growth_m_per_yr * rp_.horizon_yr + 1.5;
        sctx_.wire_count = [this](double x, double y, double r, double zlo, double zhi) {
            int c = 0;
            wire_index_.around(x, y, r, [&](int k) {
                if (std::hypot(wx_[k] - x, wy_[k] - y) <= r && wz_[k] >= zlo && wz_[k] <= zhi) ++c;
            });
            return c;
        };
        sctx_.veg_count = [this](double x, double y, double r, double zlo, double zhi) {
            int c = 0;
            veg_index_.around(x, y, r, [&](int q) {
                const int g = veg_[q];
                if (std::hypot(pc_.x[g] - x, pc_.y[g] - y) <= r && pc_.z[g] >= zlo && pc_.z[g] <= zhi) ++c;
            });
            return c;
        };
        const size_t n = pc.size();
        R_.device = clf_->device_name();
        R_.cls.assign(n, kUnset);
        R_.hag.assign(n, NAN);
        R_.tree_of.assign(n, -1);
        R_.conductor_of.assign(n, -1);
        s_.resize(n);
        for (size_t i = 0; i < n; ++i)
            s_[i] = (pc.x[i] - head.route_origin[0]) * head.route_dir[0] + (pc.y[i] - head.route_origin[1]) * head.route_dir[1];
        if (!opt.alerts_path.empty()) {
            alerts_.open(opt.alerts_path);
            if (!alerts_) throw std::runtime_error("cannot write " + opt.alerts_path);
        }
    }

    PipelineResult run();

private:
    void warm_up();

    void process_block(double t_ready);

    void downstream(double F, BlockTiming& bt);

    void finish_leftovers(double t_now);

    void finish_span(Span sp);

    // ------------------------------------------------------------ trees
    // Trees are segmented once, one block-long strip at a time, when the
    // strip lies far enough behind the frontier that no crown can still grow.
    // A tree belongs to the strip that holds its top. Each tree is then
    // checked against every span near it, whichever of the two comes first.
    struct RegTree {
        TreeSeg seg;
        double base_z = 0, t_scan_last = 0;
        std::vector<int> gids;
        int record = -1;  // index in R_.trees once a span is near it
    };

    void segment_strip(size_t k);
    double along(double x, double y) const;
    bool near_span(const RegTree& r, const SpanRecord& rec) const;
    void trees_near_span(int si);
    TreeRecord& record_for(int r);
    void link(int r, int si);
    void collect_orphans();
    void check_orphans(int r);
    int clutter_near(double x, double y, double z) const;  // pole, roof and other points within clutter_r_
    bool conductor_near(double x, double y, double z) const;  // a fitted conductor point within orphan_gap_ (0: not needed)









    int flush_alerts(double t_report);

    const Config& cfg_;
    const StreamHeader& head_;
    const PointCloud& pc_;
    const PipelineOptions& opt_;
    GroundParams gp_;
    WireParams wp_;
    TreeParams tp_;
    RiskParams rp_;
    std::unique_ptr<BlockClassifier> clf_;
    PipelineResult R_;
    std::vector<float> s_;
    std::vector<int> buffer_;
    double L_ = 40, M_ = 25, lead_ = 21, s_block_ = 0, free_at_ = 0;
    bool started_ = false;
    TiledGrid dem_;
    std::vector<int> wid_, sup_, veg_;
    std::vector<float> wx_, wy_, wz_, ws_;
    double leftover_wait_ = 60;
    std::vector<char> wtaken_;
    GridIndex2D tree_index_, wire_index_, veg_index_, clutter_index_;  // clutter: poles, buildings, other (gids)
    OrphanWire orphans_;
    double clutter_r_ = 1.0, orphan_gap_ = 15.0;
    std::vector<int> orphan_wait_;  // final unfitted wire points with no fitted conductor near yet
    std::vector<char> wfinal_;  // wire point already looked at for orphan wire
    double orphan_reach_ = 6.3;
    SupportContext sctx_;
    std::vector<RegTree> reg_;
    std::vector<double> block_s0_;
    std::vector<size_t> veg_block_begin_;
    size_t strips_done_ = 0;
    std::set<std::pair<int, int>> tried_;
    int next_conductor_ = 0;
    std::vector<int> pending_spans_, pending_trees_;
    std::map<int, int> alerted_;
    std::ofstream alerts_;
};

}  // namespace detail
}  // namespace sagline
