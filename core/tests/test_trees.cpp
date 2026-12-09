// Tree tops and crowns on synthetic cone-shaped trees, two of them touching.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "check.hpp"
#include "sagline/trees.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {
struct TrueTree { double x, y, h, r; };
// A and B overlap by 0.5 m at the crown edge; C stands alone; D is a shrub.
const TrueTree kTrees[] = {{10, 10, 18, 4.5}, {17, 10, 12, 3.0}, {14, 20, 7, 1.8}, {24, 20, 1.8, 1.0}};
}  // namespace

int main() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::normal_distribution<double> nz(0.0, 0.05);
    std::vector<float> x, y, z, h;
    std::vector<int> truth_id;
    for (int k = 0; k < 4; ++k) {
        const TrueTree& t = kTrees[k];
        const int n = int(900 * t.r * t.r);
        for (int i = 0; i < n; ++i) {
            const double r = t.r * std::sqrt(uni(rng)), a = 2 * M_PI * uni(rng);
            const double depth = uni(rng) < 0.8 ? 0.0 : uni(rng) * 0.4 * t.h;  // most returns from the outer surface
            const double zz = std::max(0.3, t.h - 0.6 * t.h * r / t.r - depth + nz(rng));
            x.push_back(float(t.x + r * std::cos(a)));
            y.push_back(float(t.y + r * std::sin(a)));
            z.push_back(float(zz + 100.0));  // ground at 100 m
            h.push_back(float(zz));
            truth_id.push_back(k);
        }
    }
    TreeParams p;
    std::vector<int> pt;
    const std::vector<TreeSeg> trees = segment_trees(x.data(), y.data(), z.data(), h.data(), x.size(), p, pt);
    std::printf("trees found: %zu\n", trees.size());
    truth("three trees, the shrub left out", trees.size() == 3);

    // match each true tree to the found tree nearest its top
    int match[3] = {-1, -1, -1};
    for (int k = 0; k < 3; ++k) {
        double best = 1e9;
        for (size_t j = 0; j < trees.size(); ++j) {
            const double d = std::hypot(trees[j].top_x - kTrees[k].x, trees[j].top_y - kTrees[k].y);
            if (d < best) { best = d; match[k] = int(j); }
        }
        char what[96];
        std::snprintf(what, sizeof what, "tree %c top position error (m)", 'A' + k);
        near(what, best, 0.0, 0.0, 0.6);
        std::snprintf(what, sizeof what, "tree %c height (m)", 'A' + k);
        near(what, trees[match[k]].height, kTrees[k].h, 0.0, 0.3);
        std::snprintf(what, sizeof what, "tree %c crown radius (m)", 'A' + k);
        near(what, trees[match[k]].crown_radius, kTrees[k].r, 0.0, 0.25 * kTrees[k].r + 0.5);
    }
    truth("each true tree matched to a different segment", match[0] != match[1] && match[1] != match[2] && match[0] != match[2]);

    // point assignment: share of each tree's points given to its own segment
    for (int k = 0; k < 3; ++k) {
        int own = 0, total = 0;
        for (size_t i = 0; i < pt.size(); ++i)
            if (truth_id[i] == k) { ++total; own += pt[i] == match[k]; }
        char what[96];
        std::snprintf(what, sizeof what, "tree %c points assigned to it (share)", 'A' + k);
        near(what, double(own) / total, 1.0, 0.0, 0.05);  // B loses ~3 % under A's canopy: no top-down method sees those
    }
    int shrub_assigned = 0;
    for (size_t i = 0; i < pt.size(); ++i) shrub_assigned += truth_id[i] == 3 && pt[i] >= 0;
    truth("no shrub point assigned to a tree", shrub_assigned == 0);
    truth("top window grows with height", top_window(5) < top_window(25) && top_window(0) >= 1.0 && top_window(60) <= 3.5);

    // a pole the classifier called vegetation: 60 points up a 12 m shaft with
    // a 1.2 m arm at the top; next to it, a small but real tree
    std::printf("pole-shaped segment\n");
    std::vector<float> px, py, pz, ph;
    std::normal_distribution<double> jit(0.0, 0.08);
    for (int i = 0; i < 60; ++i) {
        const double zz = i < 50 ? 2.0 + 10.0 * i / 50.0 : 11.8;
        const double ax = i < 50 ? 0.0 : -0.6 + 1.2 * (i - 50) / 9.0;
        px.push_back(float(50 + ax + jit(rng))); py.push_back(float(50 + jit(rng)));
        pz.push_back(float(100 + zz)); ph.push_back(float(zz));
    }
    for (int i = 0; i < 140; ++i) {  // a 5 m tree with a 1.3 m crown: few points, but wide
        const double r = 1.3 * std::sqrt(uni(rng)), a = 2 * M_PI * uni(rng);
        const double zz = 5.0 - 1.5 * r / 1.3 + nz(rng);
        px.push_back(float(60 + r * std::cos(a))); py.push_back(float(50 + r * std::sin(a)));
        pz.push_back(float(100 + zz)); ph.push_back(float(zz));
    }
    std::vector<int> ppt;
    const std::vector<TreeSeg> pole = segment_trees(px.data(), py.data(), pz.data(), ph.data(), px.size(), p, ppt);
    truth("the pole is dropped, the small tree kept", pole.size() == 1 && std::fabs(pole[0].top_x - 60) < 1.0);
    int pole_assigned = 0;
    for (int i = 0; i < 60; ++i) pole_assigned += ppt[i] >= 0;
    near("pole points left without a tree", pole_assigned, 0.0, 0.0, 0.0);
    truth("the small tree's spread was measured", pole.size() == 1 && pole[0].spread > 0.7);
    return sagline_test::finish("test_trees");
}
