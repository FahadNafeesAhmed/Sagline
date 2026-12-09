// The tree side of the onboard run: segment each strip once, link trees to
// spans near them, and check them against wire no conductor fit holds.
#include "pipeline_run.hpp"

namespace sagline::detail {

void Run::segment_strip(size_t k) {
    const double lo = block_s0_[k], hi = lo + L_, ctx = tp_.max_crown_radius + 3.0;
    const size_t b0 = k > 0 ? k - 1 : 0, b1 = std::min(block_s0_.size(), k + 2);
    const size_t q1 = b1 < veg_block_begin_.size() ? veg_block_begin_[b1] : veg_.size();
    std::vector<int> gids;
    for (size_t q = veg_block_begin_[b0]; q < q1; ++q) {
        const int g = veg_[q];
        if (s_[g] >= lo - ctx && s_[g] < hi + ctx && R_.tree_of[g] < 0) gids.push_back(g);
    }
    if (gids.empty()) return;
    std::vector<float> x(gids.size()), y(gids.size()), z(gids.size()), h(gids.size());
    for (size_t j = 0; j < gids.size(); ++j) {
        x[j] = pc_.x[gids[j]]; y[j] = pc_.y[gids[j]]; z[j] = pc_.z[gids[j]]; h[j] = R_.hag[gids[j]];
    }
    std::vector<int> pt;
    const std::vector<TreeSeg> segs = segment_trees(x.data(), y.data(), z.data(), h.data(), x.size(), tp_, pt);
    std::vector<int> reg_of(segs.size(), -1);
    for (size_t t = 0; t < segs.size(); ++t) {
        const double st = along(segs[t].top_x, segs[t].top_y);
        if (st < lo || st >= hi) continue;  // a neighbouring strip owns it
        RegTree r;
        r.seg = segs[t];
        const float base = dem_.sample(segs[t].top_x, segs[t].top_y);
        r.base_z = std::isnan(base) ? segs[t].top_z - segs[t].height : base;
        reg_of[t] = int(reg_.size());
        tree_index_.insert(reg_of[t], segs[t].top_x, segs[t].top_y);
        reg_.push_back(std::move(r));
    }
    for (size_t j = 0; j < pt.size(); ++j) {
        if (pt[j] < 0 || reg_of[pt[j]] < 0) continue;
        RegTree& r = reg_[reg_of[pt[j]]];
        r.gids.push_back(gids[j]);
        r.t_scan_last = std::max(r.t_scan_last, double(pc_.t[gids[j]]) / opt_.rate_scale);
        R_.tree_of[gids[j]] = reg_of[pt[j]];
    }
    for (int r : reg_of)
        if (r >= 0) {
            for (size_t si = 0; si < R_.spans.size(); ++si)
                if (near_span(reg_[r], R_.spans[si])) link(r, int(si));
            check_orphans(r);
        }
}

double Run::along(double x, double y) const {
    return (x - head_.route_origin[0]) * head_.route_dir[0] + (y - head_.route_origin[1]) * head_.route_dir[1];
}

bool Run::near_span(const RegTree& r, const SpanRecord& rec) const {
    if (rec.span.conductors.empty()) return false;
    double u, v;
    rec.span.frame.to_uv(r.seg.top_x, r.seg.top_y, u, v);
    return u >= -2.0 && u <= rec.span.frame.S + 2.0 && std::fabs(v) <= rp_.corridor;
}

void Run::trees_near_span(int si) {
    const SpanRecord& rec = R_.spans[si];
    const SpanFrame& f = rec.span.frame;
    double cx[4], cy[4];
    const double S = f.S, c = rp_.corridor;
    f.to_xy(-2, -c, cx[0], cy[0]); f.to_xy(-2, c, cx[1], cy[1]);
    f.to_xy(S + 2, -c, cx[2], cy[2]); f.to_xy(S + 2, c, cx[3], cy[3]);
    std::vector<int> hits;
    tree_index_.in_box(*std::min_element(cx, cx + 4), *std::min_element(cy, cy + 4), *std::max_element(cx, cx + 4),
                       *std::max_element(cy, cy + 4), [&](int r) { if (near_span(reg_[r], rec)) hits.push_back(r); });
    for (int r : hits) link(r, si);
}

TreeRecord& Run::record_for(int r) {
    RegTree& rt = reg_[r];
    if (rt.record < 0) {
        rt.record = int(R_.trees.size());
        TreeRecord t;
        t.id = rt.record;
        t.top_x = rt.seg.top_x; t.top_y = rt.seg.top_y; t.top_z = rt.seg.top_z;
        t.base_z = rt.base_z;
        t.height = rt.seg.top_z - rt.base_z;
        t.crown_radius = rt.seg.crown_radius;
        t.n_points = int(rt.gids.size());
        R_.trees.push_back(t);
    }
    return R_.trees[rt.record];
}

void Run::link(int r, int si) {
    const RegTree& rt = reg_[r];
    TreeRecord& tr = record_for(r);
    assess_tree(tr, R_.spans[si], rt.gids, pc_, rp_);
    tr.t_scan_last = std::max(tr.t_scan_last, std::max(rt.t_scan_last, R_.spans[si].t_scan_last));
    rate_tree(tr, rp_);
    if (tr.priority <= 2) pending_trees_.push_back(tr.id);
}

// Wire points that are final (taken by a span or a finished leftover
// piece) yet on no conductor become orphan wire if they form a thread.
int Run::clutter_near(double x, double y, double z) const {
    int c = 0;
    const double r2 = clutter_r_ * clutter_r_;
    auto close = [&](int g) {
        const double dx = pc_.x[g] - x, dy = pc_.y[g] - y, dz = pc_.z[g] - z;
        return dx * dx + dy * dy + dz * dz <= r2;
    };
    clutter_index_.around(x, y, clutter_r_, [&](int g) { if (close(g)) ++c; });
    return c;
}

bool Run::conductor_near(double x, double y, double z) const {
    bool hit = false;
    const double r2 = orphan_gap_ * orphan_gap_;
    wire_index_.around(x, y, orphan_gap_, [&](int k) {
        if (hit || R_.conductor_of[wid_[k]] < 0) return;
        const double dx = wx_[k] - x, dy = wy_[k] - y, dz = wz_[k] - z;
        hit = dx * dx + dy * dy + dz * dz <= r2;
    });
    return hit;
}

void Run::collect_orphans() {
    for (size_t i = 0; i < wtaken_.size(); ++i) {
        if (!wtaken_[i] || wfinal_[i]) continue;
        wfinal_[i] = 1;
        if (R_.conductor_of[wid_[i]] < 0) orphan_wait_.push_back(int(i));
    }
    // Leaves inside a tree do not count as clutter: wire through a crown is
    // exactly the case to catch. Wire far from every fitted conductor is
    // more often a roof edge or a pole arm than a line.
    size_t keep = 0;
    for (int i : orphan_wait_) {
        if (orphan_gap_ > 0 && !conductor_near(wx_[i], wy_[i], wz_[i])) { orphan_wait_[keep++] = i; continue; }
        orphans_.offer(wx_[i], wy_[i], wz_[i], clutter_near(wx_[i], wy_[i], wz_[i]), wx_.data(), wy_.data(), wire_index_);
    }
    orphan_wait_.resize(keep);
    const std::vector<int> fresh = orphans_.activate();
    if (fresh.empty()) return;
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    for (int k : fresh) {
        x0 = std::min(x0, double(orphans_.x(k))); x1 = std::max(x1, double(orphans_.x(k)));
        y0 = std::min(y0, double(orphans_.y(k))); y1 = std::max(y1, double(orphans_.y(k)));
    }
    const double pad = tp_.max_crown_radius + orphan_reach_ + 1.0;
    std::set<int> hit;
    tree_index_.in_box(x0 - pad, y0 - pad, x1 + pad, y1 + pad, [&](int r) { hit.insert(r); });
    for (int r : hit) check_orphans(r);
}

// Survey-state clearance from a tree to orphan wire near it.
void Run::check_orphans(int r) {
    const RegTree& rt = reg_[r];
    int k = -1;
    const double d = orphans_.distance(pc_.x.data(), pc_.y.data(), pc_.z.data(), rt.gids, rt.seg.top_x, rt.seg.top_y,
                                       rt.seg.crown_radius + orphan_reach_ + 1.0, orphan_reach_, &k, rp_.on_wire);
    if (!std::isfinite(d)) return;
    TreeRecord& tr = record_for(r);
    tr.unmodelled_wire = true;
    if (d < tr.clear_survey) {
        tr.clear_survey = d;
        tr.survey_partial = true;
        tr.span_id = -1;
        tr.conductor_id = -1;
        const int g = rt.gids[k];
        tr.near_x = pc_.x[g]; tr.near_y = pc_.y[g]; tr.near_z = pc_.z[g];
    }
    tr.t_scan_last = std::max(tr.t_scan_last, rt.t_scan_last);
    rate_tree(tr, rp_);
    if (tr.priority <= 2) pending_trees_.push_back(tr.id);
}

}  // namespace sagline::detail
