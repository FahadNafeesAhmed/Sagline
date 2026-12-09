// Orphan wire: a long sparse wire is used, a clump of stray points is not,
// nor a short piece, nor points buried among other points; tree distances
// are measured to the usable points.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "check.hpp"
#include "sagline/orphans.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

struct Cloud {
    std::vector<float> x, y, z;
    GridIndex2D index{2.0};
    void add(double a, double b, double c) {
        index.insert(int(x.size()), a, b);
        x.push_back(float(a)); y.push_back(float(b)); z.push_back(float(c));
    }
};

}  // namespace

int main() {
    Cloud all;
    for (int i = 0; i <= 20; ++i) all.add(1.5 * i, 0.0, 10.0);           // 0-20: a service drop seen every 1.5 m
    std::mt19937 rng(3);
    std::normal_distribution<double> g(0.0, 0.4);
    for (int i = 0; i < 20; ++i) all.add(100 + g(rng), 100 + g(rng), 10 + g(rng));  // 21-40: leaves taken for wire
    for (int i = 0; i <= 4; ++i) all.add(200 + 1.5 * i, 50.0, 8.0);      // 41-45: a 6 m piece
    for (int i = 0; i <= 12; ++i) all.add(300.0, 1.5 * i, 9.0);          // 46-58: wire along a roof edge

    std::printf("growing thread\n");
    OrphanWire ow;
    int kept = 0;
    for (int i = 0; i <= 5; ++i) kept += ow.offer(all.x[i], all.y[i], all.z[i], 0, all.x.data(), all.y.data(), all.index);
    near("first points pass the thread test (the end has too few neighbours)", kept, 5.0, 0.0, 0.0);
    truth("a 6 m start is not used yet", ow.activate().empty());
    for (int i = 6; i <= 20; ++i) kept += ow.offer(all.x[i], all.y[i], all.z[i], 0, all.x.data(), all.y.data(), all.index);
    near("wire points kept", kept, 19.0, 0.0, 0.0);
    near("all of them usable once the thread is long", double(ow.activate().size()), 19.0, 0.0, 0.0);
    near("thread length (m)", ow.thread_length(0), 27.0, 0.0, 1e-4);

    std::printf("false wire\n");
    int clump = 0, piece = 0, roof = 0;
    for (int i = 21; i <= 40; ++i) clump += ow.offer(all.x[i], all.y[i], all.z[i], 0, all.x.data(), all.y.data(), all.index);
    for (int i = 41; i <= 45; ++i) piece += ow.offer(all.x[i], all.y[i], all.z[i], 0, all.x.data(), all.y.data(), all.index);
    for (int i = 46; i <= 58; ++i) roof += ow.offer(all.x[i], all.y[i], all.z[i], 3, all.x.data(), all.y.data(), all.index);
    near("clump points kept", clump, 0.0, 0.0, 0.0);
    truth("short piece passes the thread test", piece == 3);
    truth("roof-edge points pass the thread test", roof == 11);
    near("none of them usable", double(ow.activate().size()), 0.0, 0.0, 0.0);
    near("usable points in all", double(ow.usable()), 19.0, 0.0, 0.0);

    std::printf("distance from a tree\n");
    const std::vector<float> tx = {15.0f, 15.0f, 40.0f, 300.5f}, ty = {2.0f, 5.0f, 0.0f, 6.0f},
                             tz = {10.0f, 9.0f, 10.0f, 9.0f};
    const std::vector<int> pts = {0, 1, 2};
    int k = -1;
    const double d = ow.distance(tx.data(), ty.data(), tz.data(), pts, 15.0, 3.0, 12.0, 6.3, &k);
    near("closest distance (m)", d, 2.0, 0.0, 1e-6);
    truth("closest tree point found", k == 0);
    truth("nothing within 1.5 m", std::isinf(ow.distance(tx.data(), ty.data(), tz.data(), pts, 15.0, 3.0, 12.0, 1.5)));
    truth("nothing near a far-away tree", std::isinf(ow.distance(tx.data(), ty.data(), tz.data(), pts, 200.0, 200.0, 12.0, 6.3)));
    const std::vector<float> ox = {15.1f, 15.0f}, oy = {0.1f, 2.0f}, oz = {10.0f, 10.0f};
    near("a tree point lying on the wire is left out", ow.distance(ox.data(), oy.data(), oz.data(), {0, 1}, 15.0, 1.0,
                                                                   12.0, 6.3, nullptr, 0.3), 2.0, 0.0, 1e-6);
    truth("a tree beside the roof edge is not near wire",
          std::isinf(ow.distance(tx.data(), ty.data(), tz.data(), {3}, 300.5, 6.0, 12.0, 6.3)));
    return sagline_test::finish("test_orphans");
}
