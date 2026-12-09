#include "sagline/wires.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include "sagline/config.hpp"
#include "sagline/spatial.hpp"

namespace sagline {

WireParams WireParams::from(const Config& cfg) {
    WireParams p;
    p.link_gap = cfg.num("wire.link_gap_m");
    p.min_points = int(cfg.num("wire.min_points"));
    p.merge_offset = cfg.num("wire.merge_offset_m");
    p.corridor_half = cfg.num("wire.corridor_half_m", p.corridor_half);
    p.support_cell = cfg.num("support.cell_m");
    p.support_min_height = cfg.num("support.min_height_m");
    p.support_min_points = int(cfg.num("support.min_points", p.support_min_points));
    p.attach_radius = cfg.num("support.attach_radius_m");
    p.span_min_length = cfg.num("span.min_length_m");
    p.span_max_length = cfg.num("span.max_length_m", p.span_max_length);
    p.span_min_coverage = cfg.num("span.min_coverage", p.span_min_coverage);
    return p;
}

// ------------------------------------------------------------------ supports

std::vector<Support> find_supports(const float* x, const float* y, const float* z, const float* hag, size_t n,
                                   const WireParams& p) {
    std::unordered_map<uint64_t, int> cell_id;
    std::vector<std::vector<int>> cell_pts;
    std::vector<std::pair<int64_t, int64_t>> cell_xy;
    for (size_t i = 0; i < n; ++i) {
        const int64_t ix = int64_t(std::floor(x[i] / p.support_cell)), iy = int64_t(std::floor(y[i] / p.support_cell));
        auto [it, fresh] = cell_id.emplace(GridIndex2D::key(ix, iy), int(cell_pts.size()));
        if (fresh) { cell_pts.emplace_back(); cell_xy.emplace_back(ix, iy); }
        cell_pts[it->second].push_back(int(i));
    }
    UnionFind uf(int(cell_pts.size()));
    for (size_t c = 0; c < cell_pts.size(); ++c)
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                auto it = cell_id.find(GridIndex2D::key(cell_xy[c].first + dx, cell_xy[c].second + dy));
                if (it != cell_id.end()) uf.unite(int(c), it->second);
            }
    std::map<int, std::vector<int>> comps;
    for (size_t c = 0; c < cell_pts.size(); ++c) {
        auto& v = comps[uf.find(int(c))];
        v.insert(v.end(), cell_pts[c].begin(), cell_pts[c].end());
    }
    std::vector<Support> out;
    for (auto& [root, pts] : comps) {
        if (int(pts.size()) < p.support_min_points) continue;
        float top_hag = -1e30f, top_z = -1e30f, base_z = 0;
        for (int i : pts)
            if (hag[i] > top_hag) { top_hag = hag[i]; top_z = z[i]; base_z = z[i] - hag[i]; }
        if (top_hag < p.support_min_height) continue;
        // pole axis from the lower half (the shaft), not the crossarm on top
        std::vector<double> sx, sy;
        for (int i : pts)
            if (hag[i] < 0.6f * top_hag) { sx.push_back(x[i]); sy.push_back(y[i]); }
        if (sx.size() < 3)
            for (int i : pts) { sx.push_back(x[i]); sy.push_back(y[i]); }
        std::nth_element(sx.begin(), sx.begin() + sx.size() / 2, sx.end());
        std::nth_element(sy.begin(), sy.begin() + sy.size() / 2, sy.end());
        Support s;
        s.x = sx[sx.size() / 2];
        s.y = sy[sy.size() / 2];
        s.z_top = top_z;
        s.z_base = base_z;
        s.n_points = int(pts.size());
        out.push_back(s);
    }
    return out;
}

// ------------------------------------------------------------------- spans

namespace {

double coverage_of(const std::vector<double>& u, double from, double to, double bin = 2.0) {
    if (to <= from) return 0.0;
    const int nb = std::max(1, int(std::ceil((to - from) / bin)));
    std::vector<char> hit(nb, 0);
    for (double t : u)
        if (t >= from && t < to) hit[std::min(nb - 1, int((t - from) / bin))] = 1;
    int c = 0;
    for (char h : hit) c += h;
    return double(c) / nb;
}

SpanFrame frame_between(double ax, double ay, double bx, double by) {
    SpanFrame f;
    f.ax = ax; f.ay = ay;
    f.S = std::hypot(bx - ax, by - ay);
    f.ex = f.S > 0 ? (bx - ax) / f.S : 1.0;
    f.ey = f.S > 0 ? (by - ay) / f.S : 0.0;
    return f;
}

}  // namespace

std::vector<Span> spans_between_supports(const float* x, const float* y, const float* z, size_t n,
                                         const std::vector<Support>& supports, const std::vector<int>& pairs,
                                         const WireParams& p, std::vector<char>& taken) {
    (void)z;
    GridIndex2D idx(4.0);
    for (size_t i = 0; i < n; ++i)
        if (!taken[i]) idx.insert(int(i), x[i], y[i]);
    const double r = p.corridor_half, reach = 1.0;  // wires attach at the pole; beyond it is the next span

    auto corridor = [&](const SpanFrame& f, const std::vector<char>& used, std::vector<int>& members, std::vector<double>* us,
                        std::vector<double>* absv) {
        const double xa = f.ax, ya = f.ay, xb = f.ax + f.S * f.ex, yb = f.ay + f.S * f.ey;
        idx.in_box(std::min(xa, xb) - r, std::min(ya, yb) - r, std::max(xa, xb) + r, std::max(ya, yb) + r, [&](int i) {
            if (used[i]) return;
            double u, v;
            f.to_uv(x[i], y[i], u, v);
            if (std::fabs(v) <= r && u >= -reach && u <= f.S + reach) {
                members.push_back(i);
                if (us) us->push_back(u);
                if (absv) absv->push_back(std::fabs(v));
            }
        });
    };

    // Shortest pairs first: each wire point goes to the shortest span that
    // explains it, so a "span" that skips a pole finds its points gone.
    std::vector<int> order;
    for (size_t k = 0; k + 1 < pairs.size(); k += 2) order.push_back(int(k));
    auto len = [&](int k) {
        const Support &A = supports[pairs[k]], &B = supports[pairs[k + 1]];
        return std::hypot(B.x - A.x, B.y - A.y);
    };
    std::sort(order.begin(), order.end(), [&](int a, int b) { return len(a) < len(b); });
    std::vector<char> used = taken;
    std::vector<Span> out;
    for (int k : order) {
        const Support& A = supports[pairs[k]];
        const Support& B = supports[pairs[k + 1]];
        const SpanFrame f = frame_between(A.x, A.y, B.x, B.y);
        if (f.S < p.span_min_length || f.S > p.span_max_length) continue;
        bool blocked = false;  // another pole sits on the line between them
        for (size_t s = 0; s < supports.size() && !blocked; ++s) {
            if (int(s) == pairs[k] || int(s) == pairs[k + 1]) continue;
            double u, v;
            f.to_uv(supports[s].x, supports[s].y, u, v);
            blocked = u > p.attach_radius && u < f.S - p.attach_radius && std::fabs(v) <= p.attach_radius;
        }
        if (blocked) continue;
        Span s;
        s.frame = f;
        s.support_a = pairs[k];
        s.support_b = pairs[k + 1];
        std::vector<double> us;
        corridor(f, used, s.members, &us, nullptr);
        s.coverage = coverage_of(us, p.attach_radius, f.S - p.attach_radius);
        if (s.coverage < p.span_min_coverage || int(s.members.size()) < p.min_points) continue;
        for (int i : s.members) used[i] = 1;
        out.push_back(std::move(s));
    }
    // Spans meeting at a pole at an angle share points near it: each such
    // point goes to the span whose centre line is nearer.
    std::unordered_map<int, std::pair<double, int>> owner;
    for (size_t c = 0; c < out.size(); ++c) {
        std::vector<int> mem;
        std::vector<double> absv;
        corridor(out[c].frame, taken, mem, nullptr, &absv);
        for (size_t m = 0; m < mem.size(); ++m) {
            auto it = owner.find(mem[m]);
            if (it == owner.end() || absv[m] < it->second.first) owner[mem[m]] = {absv[m], int(c)};
        }
    }
    for (auto& s : out) s.members.clear();
    for (const auto& [i, o] : owner) {
        if (used[i] && !taken[i]) out[o.second].members.push_back(i);
    }
    for (auto& s : out) {
        std::sort(s.members.begin(), s.members.end());
        for (int i : s.members) taken[i] = 1;
    }
    return out;
}

namespace {

// Where a run of conductors crosses an unseen pole, the wires peak. Split there.
std::vector<double> peak_cuts(const std::vector<double>& u, const std::vector<double>& z, double min_len) {
    if (u.empty()) return {};
    const double u0 = *std::min_element(u.begin(), u.end()), u1 = *std::max_element(u.begin(), u.end());
    const double bin = 2.0;
    const int nb = int((u1 - u0) / bin) + 1;
    std::vector<double> top(nb, -1e30);
    for (size_t i = 0; i < u.size(); ++i) {
        const int b = int((u[i] - u0) / bin);
        top[b] = std::max(top[b], z[i]);
    }
    for (int b = 1; b < nb; ++b)  // fill gaps by carrying the last value
        if (top[b] < -1e29) top[b] = top[b - 1];
    std::vector<double> cuts;
    const int w = std::max(2, int(min_len / bin / 2));
    double last = u0;
    for (int b = 1; b + 1 < nb; ++b) {
        bool peak = true;
        double low_l = top[b], low_r = top[b];
        for (int k = std::max(0, b - w); k <= std::min(nb - 1, b + w); ++k) {
            if (top[k] > top[b] || (top[k] == top[b] && k < b)) { peak = false; break; }
            (k < b ? low_l : low_r) = std::min(k < b ? low_l : low_r, top[k]);
        }
        const double uc = u0 + (b + 0.5) * bin;
        if (peak && top[b] - low_l > 0.3 && top[b] - low_r > 0.3 && uc - last >= min_len && u1 - uc >= min_len) {
            cuts.push_back(uc);
            last = uc;
        }
    }
    return cuts;
}

}  // namespace

std::vector<Span> spans_from_leftovers(const float* x, const float* y, const float* z, size_t n,
                                       const std::vector<Support>& supports, const WireParams& p, std::vector<char>& taken) {
    std::vector<int> ids;
    for (size_t i = 0; i < n; ++i)
        if (!taken[i]) ids.push_back(int(i));
    GridIndex2D idx(p.link_gap);
    for (size_t k = 0; k < ids.size(); ++k) idx.insert(int(k), x[ids[k]], y[ids[k]]);
    UnionFind uf(int(ids.size()));
    const double g2 = p.link_gap * p.link_gap;
    for (size_t k = 0; k < ids.size(); ++k) {
        const int i = ids[k];
        idx.around(x[i], y[i], p.link_gap, [&](int m) {
            if (m <= int(k)) return;
            const int j = ids[m];
            const double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
            if (dx * dx + dy * dy + dz * dz <= g2) uf.unite(int(k), m);
        });
    }
    std::map<int, std::vector<int>> comps;
    for (size_t k = 0; k < ids.size(); ++k) comps[uf.find(int(k))].push_back(ids[k]);

    std::vector<Span> out;
    for (auto& [root, pts] : comps) {
        if (int(pts.size()) < 3 * p.min_points) continue;
        double mx = 0, my = 0;
        for (int i : pts) { mx += x[i]; my += y[i]; }
        mx /= pts.size(); my /= pts.size();
        double sxx = 0, sxy = 0, syy = 0;
        for (int i : pts) {
            const double dx = x[i] - mx, dy = y[i] - my;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        const double ang = 0.5 * std::atan2(2 * sxy, sxx - syy);
        SpanFrame f;
        f.ax = mx; f.ay = my; f.ex = std::cos(ang); f.ey = std::sin(ang);
        std::vector<double> us(pts.size()), zs(pts.size());
        for (size_t m = 0; m < pts.size(); ++m) {
            double v;
            f.to_uv(x[pts[m]], y[pts[m]], us[m], v);
            zs[m] = z[pts[m]];
        }
        const double umin = *std::min_element(us.begin(), us.end()), umax = *std::max_element(us.begin(), us.end());
        if (umax - umin < p.span_min_length) continue;
        std::vector<double> cuts = peak_cuts(us, zs, std::max(p.span_min_length, 20.0));
        cuts.insert(cuts.begin(), umin - 1e-6);
        cuts.push_back(umax + 1e-6);
        for (size_t c = 0; c + 1 < cuts.size(); ++c) {
            Span s;
            double ax, ay, bx, by;
            f.to_xy(std::max(cuts[c], umin), 0, ax, ay);
            f.to_xy(std::min(cuts[c + 1], umax), 0, bx, by);
            // snap an end to a found pole when one is close
            for (size_t k = 0; k < supports.size(); ++k) {
                if (std::hypot(supports[k].x - ax, supports[k].y - ay) <= p.attach_radius + 1.5) { ax = supports[k].x; ay = supports[k].y; s.support_a = int(k); }
                if (std::hypot(supports[k].x - bx, supports[k].y - by) <= p.attach_radius + 1.5) { bx = supports[k].x; by = supports[k].y; s.support_b = int(k); }
            }
            s.frame = frame_between(ax, ay, bx, by);
            if (s.frame.S < p.span_min_length) continue;
            std::vector<double> su;
            for (size_t m = 0; m < pts.size(); ++m)
                if (us[m] >= cuts[c] && us[m] < cuts[c + 1]) {
                    s.members.push_back(pts[m]);
                    double u, v;
                    s.frame.to_uv(x[pts[m]], y[pts[m]], u, v);
                    su.push_back(u);
                }
            if (int(s.members.size()) < 3 * p.min_points) continue;
            s.coverage = coverage_of(su, 0.0, s.frame.S);
            s.partial = s.support_a < 0 || s.support_b < 0;
            for (int i : s.members) taken[i] = 1;
            out.push_back(std::move(s));
        }
    }
    return out;
}

// ------------------------------------------------------ conductor separation

void separate_and_fit(const float* x, const float* y, const float* z, Span& span, const WireParams& p) {
    span.conductors.clear();
    const int n = int(span.members.size());
    if (n < p.min_points) { span.unassigned = n; return; }
    std::vector<double> u(n), v(n), zz(n), r(n);
    for (int m = 0; m < n; ++m) {
        const int i = span.members[m];
        span.frame.to_uv(x[i], y[i], u[m], v[m]);
        zz[m] = z[i];
    }
    // flatten the common sag, then look for clusters in (sideways, height-above-common-curve)
    double c[3];
    fit_parabola(u.data(), zz.data(), n, 0.2, c);
    for (int m = 0; m < n; ++m) r[m] = zz[m] - (c[0] + c[1] * u[m] + c[2] * u[m] * u[m]);
    const double b = p.bin, vr = p.corridor_half + 0.5, rr = 6.0;
    const int nv = int(2 * vr / b) + 1, nr = int(2 * rr / b) + 1;
    std::vector<float> h(size_t(nv) * nr, 0.f), t(h.size());
    auto cell = [&](double vv, double rv, int& iv, int& ir) {
        iv = int((vv + vr) / b); ir = int((rv + rr) / b);
        return iv >= 0 && iv < nv && ir >= 0 && ir < nr;
    };
    for (int m = 0; m < n; ++m) {
        int iv, ir;
        if (cell(v[m], r[m], iv, ir)) h[size_t(iv) * nr + ir] += 1.f;
    }
    for (int pass = 0; pass < 2; ++pass) {  // 3x3 box blur twice ~ Gaussian
        for (int iv = 0; iv < nv; ++iv)
            for (int ir = 0; ir < nr; ++ir) {
                float s = 0.f;
                for (int dv = -1; dv <= 1; ++dv)
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int a = iv + dv, bb = ir + dr;
                        if (a >= 0 && a < nv && bb >= 0 && bb < nr) s += h[size_t(a) * nr + bb];
                    }
                t[size_t(iv) * nr + ir] = s / 9.f;
            }
        h.swap(t);
    }
    const float hmax = *std::max_element(h.begin(), h.end());
    struct Peak { double v, r; float val; };
    std::vector<Peak> peaks;
    for (int iv = 0; iv < nv; ++iv)
        for (int ir = 0; ir < nr; ++ir) {
            const float val = h[size_t(iv) * nr + ir];
            if (val < std::max(0.1f * hmax, float(p.min_points) / 9.f)) continue;
            bool top = true;
            for (int dv = -2; dv <= 2 && top; ++dv)
                for (int dr = -2; dr <= 2 && top; ++dr) {
                    const int a = iv + dv, bb = ir + dr;
                    if ((dv || dr) && a >= 0 && a < nv && bb >= 0 && bb < nr) {
                        const float o = h[size_t(a) * nr + bb];
                        top = o < val || (o == val && (a * nr + bb) > (iv * nr + ir));
                    }
                }
            if (top) peaks.push_back({-vr + (iv + 0.5) * b, -rr + (ir + 0.5) * b, val});
        }
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& bb) { return a.val > bb.val; });
    std::vector<Peak> kept;
    for (const Peak& pk : peaks) {
        bool near = false;
        for (const Peak& k : kept) near |= std::hypot(pk.v - k.v, pk.r - k.r) < 0.3;
        if (!near) kept.push_back(pk);
    }
    // first assignment: nearest peak
    std::vector<int> lab(n, -1);
    for (int m = 0; m < n; ++m) {
        double best = p.assign_radius;
        for (size_t k = 0; k < kept.size(); ++k) {
            const double d = std::hypot(v[m] - kept[k].v, r[m] - kept[k].r);
            if (d < best) { best = d; lab[m] = int(k); }
        }
    }
    const double S = span.frame.S;
    std::vector<CatenaryFit> fits;
    auto refit = [&](int ngroups) {
        fits.assign(ngroups, CatenaryFit{});
        for (int g = 0; g < ngroups; ++g) {
            std::vector<double> gu, gv, gz;
            for (int m = 0; m < n; ++m)
                if (lab[m] == g) { gu.push_back(u[m]); gv.push_back(v[m]); gz.push_back(zz[m]); }
            if (int(gu.size()) >= p.min_points) fits[g] = fit_catenary(gu.data(), gv.data(), gz.data(), int(gu.size()), S);
        }
    };
    int ng = int(kept.size());
    refit(ng);
    for (int round = 0; round < 3; ++round) {
        // merge conductors that are the same curve
        std::vector<int> map(ng);
        for (int g = 0; g < ng; ++g) map[g] = g;
        for (int g = 0; g < ng; ++g)
            for (int k = 0; k < g; ++k) {
                if (!fits[g].ok || !fits[k].ok || map[k] != k) continue;
                double worst = 0;
                for (double q : {0.25, 0.5, 0.75}) {
                    const double uu = q * S;
                    worst = std::max(worst, std::hypot(fits[g].v_at(uu) - fits[k].v_at(uu), fits[g].z_at(uu) - fits[k].z_at(uu)));
                }
                if (worst < p.merge_offset) { map[g] = k; break; }
            }
        // reassign every point to the nearest fitted curve
        for (int m = 0; m < n; ++m) {
            double best = p.assign_radius * 0.8;
            lab[m] = -1;
            for (int g = 0; g < ng; ++g) {
                if (!fits[g].ok || map[g] != g) continue;
                const double d = std::hypot(v[m] - fits[g].v_at(u[m]), zz[m] - fits[g].z_at(u[m]));
                if (d < best) { best = d; lab[m] = g; }
            }
        }
        refit(ng);
    }
    span.unassigned = 0;
    for (int g = 0; g < ng; ++g) {
        if (!fits[g].ok || fits[g].coverage() < 0.15) continue;
        ConductorFit cf;
        cf.fit = fits[g];
        for (int m = 0; m < n; ++m)
            if (lab[m] == g) cf.members.push_back(span.members[m]);
        if (int(cf.members.size()) >= p.min_points) span.conductors.push_back(std::move(cf));
    }
    size_t assigned = 0;
    for (const auto& cf : span.conductors) assigned += cf.members.size();
    span.unassigned = n - int(assigned);
    // order conductors left to right, then low to high, for stable reports
    std::sort(span.conductors.begin(), span.conductors.end(), [&](const ConductorFit& a, const ConductorFit& bb) {
        const double va = a.fit.v_at(S / 2), vb = bb.fit.v_at(S / 2);
        if (std::fabs(va - vb) > 0.3) return va < vb;
        return a.fit.z_at(S / 2) < bb.fit.z_at(S / 2);
    });
}

}  // namespace sagline
