// Clearance of one tree to one span, and the priority that follows.
#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "sagline/pipeline.hpp"
#include "sagline/spatial.hpp"

namespace sagline {

double TreeRecord::worst() const { return std::min(clear_survey, std::min(clear_hot, clear_blow)); }

bool TreeRecord::worst_case_incomplete() const { return survey_partial && clear_survey <= std::min(clear_hot, clear_blow); }

void rate_tree(TreeRecord& t, const RiskParams& rp) {
    const double w = t.worst();
    const char* kind = t.clear_blow < std::min(t.clear_survey, t.clear_hot) ? "blow-in" : "grow-in";
    if (w < rp.p1_clearance) { t.priority = 1; t.risk_type = kind; }
    else if (w < rp.utility_clearance) { t.priority = 2; t.risk_type = kind; }
    else if (w - rp.growth_m_per_yr * rp.horizon_yr < rp.utility_clearance) { t.priority = 3; t.risk_type = "grow-in"; }
    else if (t.fall_margin > 0) { t.priority = 3; t.risk_type = "fall-in"; }
    else { t.priority = 4; t.risk_type = "watch"; }
}

// Clearances from one tree to every conductor of one span. Only each
// tree's smallest clearance per state is needed, so the hot-day and
// blowout states are searched branch-and-bound: a point's distance in a
// state is at least its survey distance minus how far that state moves
// the conductor, and points are visited in order of that bound until it
// passes the best distance found.
void assess_tree(TreeRecord& tr, const SpanRecord& rec, const std::vector<int>& pts, const PointCloud& pc,
                 const RiskParams& rp) {
    const std::vector<float>&x = pc.x, &y = pc.y, &z = pc.z;
    const SpanFrame& f = rec.span.frame;
    tr.partial_span = tr.partial_span || rec.span.partial;
    struct Q { float u, v, z; int k; double ds, lb; };
    std::vector<Q> q;  // one point per 0.3 m voxel is enough
    {
        std::unordered_set<uint64_t> seen;
        for (int k : pts) {
            double u, v;
            f.to_uv(x[k], y[k], u, v);
            if ((rec.span.support_a >= 0 && std::hypot(u, v) < rp.pole_column) ||
                (rec.span.support_b >= 0 && std::hypot(u - f.S, v) < rp.pole_column))
                continue;  // inside a pole's column: pole, not tree
            const uint64_t key = GridIndex2D::key(int64_t(std::floor(u / 0.3)), int64_t(std::floor(v / 0.3))) * 4099u +
                                 uint64_t(int64_t(std::floor(z[k] / 0.3)) + 100000);
            if (seen.insert(key).second) q.push_back({float(u), float(v), z[k], k, 0, 0});
        }
    }
    double ub, vb;
    f.to_uv(tr.top_x, tr.top_y, ub, vb);
    for (size_t c = 0; c < rec.span.conductors.size(); ++c) {
        const ConductorFit& cf = rec.span.conductors[c];
        const ConductorPhysics& ph = rec.physics[c];
        const double W = ph.window, Ws = W + ph.move_max;
        std::vector<Q> near;
        for (const Q& p : q) {
            const double ds = state_distance(ph, State::Survey, p.u, p.v, p.z, Ws);
            if (!std::isfinite(ds)) continue;
            if (ds < rp.on_wire) {  // on the conductor itself: wire the classifier missed
                ++tr.wire_like_points;
                continue;
            }
            if (ds < tr.clear_survey) {
                tr.clear_survey = ds; tr.span_id = rec.span.id; tr.conductor_id = cf.id;
                tr.survey_partial = !ph.available;
                tr.near_x = x[p.k]; tr.near_y = y[p.k]; tr.near_z = z[p.k];
            }
            near.push_back(p);
            near.back().ds = ds;
        }
        if (ph.available && !near.empty()) {
            for (State st : {State::Hot, State::Blowout}) {
                const std::vector<float>& move = st == State::Hot ? ph.move_hot : ph.move_blow;
                double& best = st == State::Hot ? tr.clear_hot : tr.clear_blow;
                std::string& type = st == State::Hot ? tr.hot_type : tr.blow_type;
                for (Q& p : near) p.lb = p.ds - move[ph.sample(p.u)];
                std::sort(near.begin(), near.end(), [](const Q& a, const Q& b) { return a.lb < b.lb; });
                for (const Q& p : near) {
                    if (p.lb >= std::min(best, W)) break;
                    std::string ty;
                    const double d = state_distance(ph, st, p.u, p.v, p.z, W, &ty);
                    if (d < best) {
                        best = d;
                        type = ty;
                        if (d <= tr.worst()) {
                            tr.span_id = rec.span.id; tr.conductor_id = cf.id;
                            tr.near_x = x[p.k]; tr.near_y = y[p.k]; tr.near_z = z[p.k];
                        }
                    }
                }
            }
        }
        // fall-in: could the trunk, falling straight from its base, reach the conductor?
        const double reach = tr.height + 1.0;
        const double fd = std::min(state_distance(ph, State::Survey, ub, vb, tr.base_z, reach),
                                   state_distance(ph, State::Hot, ub, vb, tr.base_z, reach));
        if (fd < tr.fall_distance) {
            tr.fall_distance = fd;
            tr.fall_margin = tr.height - fd;
        }
    }
}

}  // namespace sagline
