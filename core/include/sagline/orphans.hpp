// Wire that no fitted conductor holds: service drops to houses, short
// pieces, lines too sparse to fit a curve. Trees are checked against the
// points themselves (survey state only), so a tree next to such wire is
// still reported.
//
// A point is used only when the wire around it is a straight thread in plan,
// and (counted by the caller) no pole, roof or other object point lies within
// the clutter radius. The caller also requires a fitted conductor nearby.
// Threads can be required to reach min_thread before use; on the DALES
// validation tiles that cost most true detections (wire through a crown is
// seen only in short pieces), so the DALES config sets it to 0.
#pragma once

#include <limits>
#include <vector>

#include "sagline/spatial.hpp"

namespace sagline {

struct OrphanParams {
    double radius = 4.0;         // neighbourhood used to judge the thread (m)
    int min_neighbours = 4;      // wire points in it, the point itself included
    double min_linearity = 0.9;  // plan PCA: largest eigenvalue share
    double min_spread = 0.6;     // plan PCA: sqrt(largest eigenvalue), m
    double link = 2.5;           // points closer than this (3-D) join one thread
    double min_thread = 8.0;     // plan extent a thread needs before it is used (m)
    int max_clutter = 0;         // other points allowed within the clutter radius
};

class OrphanWire {
public:
    explicit OrphanWire(OrphanParams p = {}) : p_(p), all_(2.0), index_(2.0) {}

    // Offer one wire point no conductor holds. all_x/y and all_index hold
    // every wire point found so far (fitted or not). clutter: how many other
    // above-ground points lie within the clutter radius. Returns false when
    // the point is not part of a straight thread.
    bool offer(double x, double y, double z, int clutter, const float* all_x, const float* all_y,
               const GridIndex2D& all_index);

    // After a batch of offers: points that just became usable (their thread
    // reached min_thread, and they are free of clutter).
    std::vector<int> activate();

    // Smallest 3-D distance from the given points to a usable orphan point,
    // looking no further than `reach`; +inf when none is that close.
    // nearest: index into the given points of the closest one. Pairs closer
    // than ignore_below are skipped (a tree point that close is wire).
    double distance(const float* x, const float* y, const float* z, const std::vector<int>& pts, double cx, double cy,
                    double plan_reach, double reach, int* nearest = nullptr, double ignore_below = 0.0) const;

    size_t size() const { return x_.size(); }
    size_t usable() const { return used_; }
    float x(size_t i) const { return x_[i]; }
    float y(size_t i) const { return y_[i]; }
    double thread_length(size_t i);  // plan extent of the thread holding point i

private:
    int find(int a);
    void unite(int a, int b);

    struct Thread {
        float x0, y0, x1, y1;
        std::vector<int> waiting;  // clean points not yet usable
    };

    OrphanParams p_;
    GridIndex2D all_;    // every point that passed the thread test
    GridIndex2D index_;  // usable points only
    std::vector<float> x_, y_, z_;
    std::vector<int> parent_;
    std::vector<Thread> th_;  // valid at roots
    std::vector<int> dirty_;
    size_t used_ = 0;
};

}  // namespace sagline
