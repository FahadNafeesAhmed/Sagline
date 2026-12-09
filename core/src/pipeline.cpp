// The flight loop: chunks of the feed, blocks of 40 m, poles and spans
// behind the frontier, alerts on the flight clock.
#include "pipeline_run.hpp"

namespace sagline {

namespace detail {

PipelineResult Run::run() {
    const size_t n = pc_.size();
    const double chunk = 0.05;  // seconds of feed per read from the scanner
    size_t next = 0;
    double t_last = 0;
    while (next < n) {
        const double t_end = pc_.t[next] + chunk;
        double ssum = 0, smin = 1e30;
        size_t cnt = 0;
        while (next < n && pc_.t[next] < t_end) {
            buffer_.push_back(int(next));
            ssum += s_[next];
            smin = std::min(smin, double(s_[next]));
            ++cnt;
            ++next;
        }
        t_last = pc_.t[next - 1] / opt_.rate_scale;
        if (!started_) {
            started_ = true;
            s_block_ = std::floor(smin / L_) * L_;
            warm_up();
        }
        // mean along-track position of a chunk ~ the aircraft (NFB lines are symmetric)
        const double s_air = ssum / double(cnt);
        while (s_air - lead_ >= s_block_ + L_ + M_ + 1.0) process_block(t_last);
    }
    double smax = -1e30;
    for (int i : buffer_) smax = std::max(smax, double(s_[i]));
    while (!buffer_.empty() && s_block_ <= smax) process_block(t_last);
    finish_leftovers(t_last);
    for (int& t : R_.tree_of)
        if (t >= 0) t = reg_[t].record;
    return std::move(R_);
}

void Run::warm_up() {
    // the GPU allocates its buffers on first use; done once before take-off
    const auto t0 = Clock::now();
    std::vector<float> x(pc_.x.begin(), pc_.x.begin() + std::min<size_t>(pc_.size(), 200000));
    std::vector<float> y(pc_.y.begin(), pc_.y.begin() + x.size()), z(pc_.z.begin(), pc_.z.begin() + x.size());
    const GroundResult g = smrf_ground(x.data(), y.data(), z.data(), x.size(), gp_);
    BlockInput in;
    in.x = x.data(); in.y = y.data(); in.z = z.data(); in.n = x.size(); in.ground = &g;
    BlockResult r;
    clf_->run(in, r, false);
    R_.warmup_s = secs(t0, Clock::now());
}

void Run::process_block(double t_ready) {
    BlockTiming bt;
    bt.index = int(R_.blocks.size());
    bt.s0 = s_block_;
    bt.t_ready = t_ready;
    const auto w0 = Clock::now();
    block_s0_.push_back(s_block_);
    veg_block_begin_.push_back(veg_.size());
    std::vector<int> ids;
    for (int i : buffer_)
        if (s_[i] >= s_block_ - M_ && s_[i] < s_block_ + L_ + M_) ids.push_back(i);
    bt.points = ids.size();
    auto w1 = w0, w2 = w0;
    if (!ids.empty()) {
        std::vector<float> x(ids.size()), y(ids.size()), z(ids.size());
        std::vector<uint16_t> it(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
            x[j] = pc_.x[ids[j]]; y[j] = pc_.y[ids[j]]; z[j] = pc_.z[ids[j]]; it[j] = pc_.intensity[ids[j]];
        }
        const GroundResult g = smrf_ground(x.data(), y.data(), z.data(), x.size(), gp_);
        w1 = Clock::now();
        BlockInput in;
        in.x = x.data(); in.y = y.data(); in.z = z.data(); in.intensity = it.data(); in.n = x.size(); in.ground = &g;
        BlockResult res;
        clf_->run(in, res, false);
        bt.stages = res.times;
        w2 = Clock::now();
        for (size_t j = 0; j < ids.size(); ++j) {
            const int gid = ids[j];
            if (s_[gid] < s_block_ || s_[gid] >= s_block_ + L_) continue;
            ++bt.core_points;
            R_.cls[gid] = res.cls[j];
            R_.hag[gid] = res.hag[j];
            if (res.cls[j] == kWire) {
                wid_.push_back(gid); wx_.push_back(x[j]); wy_.push_back(y[j]); wz_.push_back(z[j]);
                ws_.push_back(s_[gid]); wtaken_.push_back(0);
                wire_index_.insert(int(wx_.size()) - 1, x[j], y[j]);
                wfinal_.push_back(0);
            }
            else if (res.cls[j] == kSupport) sup_.push_back(gid);
            if ((res.cls[j] == kSupport || res.cls[j] == kBuilding || res.cls[j] == kOther) && res.hag[j] > 1.0f)
                clutter_index_.insert(gid, x[j], y[j]);
            else if (res.cls[j] == kVegetation) { veg_index_.insert(int(veg_.size()), x[j], y[j]); veg_.push_back(gid); }
        }
        const Grid2D& d = g.dem;
        for (int iy = 0; iy < d.ny; ++iy)
            for (int ix = 0; ix < d.nx; ++ix) {
                const double cx = d.x0 + (ix + 0.5) * d.cell, cy = d.y0 + (iy + 0.5) * d.cell;
                const double sc = (cx - head_.route_origin[0]) * head_.route_dir[0] + (cy - head_.route_origin[1]) * head_.route_dir[1];
                if (sc >= s_block_ && sc < s_block_ + L_) dem_.set(cx, cy, d.at(ix, iy));
            }
    }
    downstream(s_block_ + L_, bt);
    while (strips_done_ + 1 < block_s0_.size()) segment_strip(strips_done_++);
    const auto w3 = Clock::now();
    bt.ground_s = secs(w0, w1);
    bt.classify_s = secs(w1, w2);
    bt.downstream_s = secs(w2, w3);
    bt.wall_s = secs(w0, w3);
    bt.t_start = std::max(free_at_, t_ready);
    bt.t_finish = bt.t_start + bt.wall_s;
    free_at_ = bt.t_finish;
    bt.alerts = flush_alerts(bt.t_finish);
    R_.blocks.push_back(bt);
    s_block_ += L_;
    buffer_.erase(std::remove_if(buffer_.begin(), buffer_.end(), [&](int i) { return s_[i] < s_block_ - M_; }), buffer_.end());
}

// Poles and spans that are now fully behind the processed frontier F.
void Run::downstream(double F, BlockTiming& bt) {
    std::vector<float> x, y, z, h;
    for (int gid : sup_)
        if (s_[gid] >= F - 80.0 && s_[gid] < F) {
            x.push_back(pc_.x[gid]); y.push_back(pc_.y[gid]); z.push_back(pc_.z[gid]); h.push_back(R_.hag[gid]);
        }
    std::vector<int> fresh;
    for (Support sp : find_supports(x.data(), y.data(), z.data(), h.data(), x.size(), wp_)) {
        sp.s = (sp.x - head_.route_origin[0]) * head_.route_dir[0] + (sp.y - head_.route_origin[1]) * head_.route_dir[1];
        if (sp.s >= F - wp_.attach_radius - 2.0) continue;  // may still be growing
        if (!verify_support(sp, sctx_, wp_)) {  // kept for the record, never used
            int r = -1;
            for (size_t k = 0; k < R_.rejected_supports.size(); ++k)
                if (std::hypot(R_.rejected_supports[k].x - sp.x, R_.rejected_supports[k].y - sp.y) < 2.0) r = int(k);
            if (r < 0) R_.rejected_supports.push_back(sp);
            else if (sp.n_points > R_.rejected_supports[r].n_points) R_.rejected_supports[r] = sp;
            continue;
        }
        int match = -1;
        for (size_t k = 0; k < R_.supports.size(); ++k)
            if (std::hypot(R_.supports[k].x - sp.x, R_.supports[k].y - sp.y) < 2.0) match = int(k);
        if (match >= 0) {
            if (sp.n_points > R_.supports[match].n_points) { sp.id = match; R_.supports[match] = sp; }
            continue;
        }
        sp.id = int(R_.supports.size());
        R_.supports.push_back(sp);
        fresh.push_back(sp.id);
    }
    std::vector<int> pairs;
    for (int j : fresh)
        for (const Support& o : R_.supports) {
            if (o.id == j) continue;
            const double d = std::hypot(o.x - R_.supports[j].x, o.y - R_.supports[j].y);
            if (d < wp_.span_min_length || d > wp_.span_max_length) continue;
            const int a = R_.supports[j].s < o.s ? j : o.id, b = a == j ? o.id : j;
            if (!tried_.insert({std::min(a, b), std::max(a, b)}).second) continue;
            pairs.push_back(a);
            pairs.push_back(b);
        }
    if (!pairs.empty())
        for (Span& sp : spans_between_supports(wx_.data(), wy_.data(), wz_.data(), wx_.size(), R_.supports, pairs, wp_, wtaken_)) {
            finish_span(std::move(sp));
            ++bt.spans_done;
        }
    // wire pieces no pole pair took, once they lie far enough behind to be complete
    for (Span& sp : spans_from_leftovers(wx_.data(), wy_.data(), wz_.data(), wx_.size(), R_.supports, wp_, wtaken_,
                                         ws_.data(), F - leftover_wait_)) {
        finish_span(std::move(sp));
        ++bt.spans_done;
    }
    collect_orphans();
}

void Run::finish_leftovers(double t_now) {
    BlockTiming bt;
    bt.index = int(R_.blocks.size());
    bt.s0 = s_block_;
    bt.t_ready = t_now;
    const auto w0 = Clock::now();
    while (strips_done_ < block_s0_.size()) segment_strip(strips_done_++);
    for (Span& sp : spans_from_leftovers(wx_.data(), wy_.data(), wz_.data(), wx_.size(), R_.supports, wp_, wtaken_)) {
        finish_span(std::move(sp));
        ++bt.spans_done;
    }
    collect_orphans();
    bt.wall_s = bt.downstream_s = secs(w0, Clock::now());
    bt.t_start = std::max(free_at_, t_now);
    bt.t_finish = bt.t_start + bt.wall_s;
    bt.alerts = flush_alerts(bt.t_finish);
    R_.blocks.push_back(bt);
}

void Run::finish_span(Span sp) {
    separate_and_fit(wx_.data(), wy_.data(), wz_.data(), sp, wp_);
    SpanRecord rec;
    sp.id = int(R_.spans.size());
    for (ConductorFit& cf : sp.conductors) {
        cf.id = next_conductor_++;
        for (int m : cf.members) R_.conductor_of[wid_[m]] = cf.id;
    }
    for (int m : sp.members) rec.t_scan_last = std::max(rec.t_scan_last, double(pc_.t[wid_[m]]) / opt_.rate_scale);
    rec.azimuth_deg = std::fmod(std::atan2(sp.frame.ex, sp.frame.ey) * 180.0 / M_PI + 360.0, 360.0);
    // ruling span over the connected run of whole spans seen so far
    std::vector<double> lengths = {sp.frame.S};
    if (!sp.partial) {
        std::set<int> seen_sup = {sp.support_a, sp.support_b}, seen_span;
        bool grew = true;
        while (grew) {
            grew = false;
            for (const SpanRecord& o : R_.spans) {
                if (o.span.partial || seen_span.count(o.span.id)) continue;
                if (seen_sup.count(o.span.support_a) || seen_sup.count(o.span.support_b)) {
                    seen_span.insert(o.span.id);
                    seen_sup.insert(o.span.support_a);
                    seen_sup.insert(o.span.support_b);
                    lengths.push_back(o.span.frame.S);
                    grew = true;
                }
            }
        }
    }
    rec.ruling_span = ruling_span(lengths);
    rec.ruling_spans_used = int(lengths.size());
    for (const ConductorFit& cf : sp.conductors)
        rec.physics.push_back(conductor_physics(cf, sp, rec.ruling_span, rec.azimuth_deg, rp_));
    rec.span = std::move(sp);
    R_.spans.push_back(std::move(rec));
    pending_spans_.push_back(int(R_.spans.size()) - 1);
    trees_near_span(int(R_.spans.size()) - 1);
}

int Run::flush_alerts(double t_report) {
    int n = 0;
    for (int si : pending_spans_) {
        R_.spans[si].t_report = t_report;
        if (alerts_) alerts_ << span_json_line(R_.spans[si], head_) << '\n';
    }
    pending_spans_.clear();
    for (int id : pending_trees_) {
        TreeRecord& t = R_.trees[id];
        if (alerted_.count(id) && alerted_[id] <= t.priority) continue;
        alerted_[id] = t.priority;
        t.t_report = t_report;
        if (alerts_) alerts_ << alert_json(t, head_) << '\n';
        ++n;
        ++R_.alerts;
    }
    pending_trees_.clear();
    if (alerts_) alerts_.flush();
    return n;
}

}  // namespace detail

using detail::Run;

PipelineResult run_pipeline(const Config& cfg, const MlpModel& model, const StreamHeader& head, const PointCloud& pc,
                            const PipelineOptions& opt) {
    if (pc.size() == 0) throw std::runtime_error("empty stream");
    if (!(opt.rate_scale > 0)) throw std::runtime_error("rate_scale must be positive");
    Run run(cfg, model, head, pc, opt);
    return run.run();
}

}  // namespace sagline
