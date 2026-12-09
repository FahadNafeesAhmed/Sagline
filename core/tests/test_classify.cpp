// Ground filter and voxel classifier on a synthetic scene with known answers:
// sloped rolling ground, a flat-roofed building, a tree, and one straight wire.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

#include "check.hpp"
#include "sagline/classify.hpp"
#include "sagline/config.hpp"
#include "sagline/ground.hpp"

using namespace sagline;
using sagline_test::near;
using sagline_test::truth;

namespace {

enum Part : uint8_t { kTerrain, kRoof, kTree, kLine };

float terrain(float x, float y) { return 0.05f * x + 2.f * std::sin(y / 20.f); }

struct Scene {
    std::vector<float> x, y, z;
    std::vector<uint16_t> inten;
    std::vector<uint8_t> part;
    void add(float px, float py, float pz, Part p) {
        x.push_back(px); y.push_back(py); z.push_back(pz);
        inten.push_back(uint16_t(100 + 10 * p));
        part.push_back(p);
    }
};

Scene make_scene() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> jit(-0.09f, 0.09f);
    std::normal_distribution<float> noise(0.f, 0.02f);
    Scene s;
    // ground every 0.2 m over 100 x 100 m, except under the building
    for (float gx = 0.f; gx < 100.f; gx += 0.2f)
        for (float gy = 0.f; gy < 100.f; gy += 0.2f) {
            const float px = gx + jit(rng), py = gy + jit(rng);
            if (px > 20.f && px < 40.f && py > 20.f && py < 40.f) continue;
            s.add(px, py, terrain(px, py) + noise(rng), kTerrain);
        }
    // building: 20 x 20 m flat roof 8 m above the ground at its centre
    const float roof = terrain(30.f, 30.f) + 8.f;
    for (float gx = 20.f; gx < 40.f; gx += 0.2f)
        for (float gy = 20.f; gy < 40.f; gy += 0.2f) s.add(gx + jit(rng), gy + jit(rng), roof + noise(rng), kRoof);
    // tree: 3 m crown at 8 m, trunk below
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const float tg = terrain(70.f, 30.f);
    for (int i = 0; i < 6000; ++i) {
        float a, b, c;
        do { a = u(rng); b = u(rng); c = u(rng); } while (a * a + b * b + c * c > 1.f);
        s.add(70.f + 3.f * a, 30.f + 3.f * b, tg + 8.f + 3.f * c, kTree);
    }
    for (int i = 0; i < 300; ++i) s.add(70.f + 0.1f * u(rng), 30.f + 0.1f * u(rng), tg + 0.6f + 4.4f * (u(rng) + 1.f) / 2.f, kTree);
    // wire: level, 18 m above the datum along y = 70 (about 11-20 m above ground)
    for (float px = 0.f; px < 100.f; px += 0.1f) s.add(px, 70.f + noise(rng), 18.f + noise(rng), kLine);
    return s;
}

void test_ground(const Scene& s, GroundResult& g) {
    std::printf("SMRF ground filter\n");
    GroundParams p;
    g = smrf_ground(s.x.data(), s.y.data(), s.z.data(), s.x.size(), p);
    double se = 0.0;
    int cnt = 0;
    for (float gx = 2.f; gx < 98.f; gx += 1.f)
        for (float gy = 2.f; gy < 98.f; gy += 1.f) {
            const double e = g.dem.sample(gx, gy) - terrain(gx, gy);
            se += e * e;
            ++cnt;
        }
    near("ground surface RMS error (m)", std::sqrt(se / cnt), 0.0, 0.0, 0.12);
    near("ground under the building centre (m error)", g.dem.sample(30.f, 30.f) - terrain(30.f, 30.f), 0.0, 0.0, 0.35);
    near("ground under the tree (m error)", g.dem.sample(70.f, 30.f) - terrain(70.f, 30.f), 0.0, 0.0, 0.25);
    // footprints: building 20 x 20 m = 400 cells, tree crown about 28 cells
    std::printf("    object cells %d, empty cells %d\n", g.object_cells, g.empty_cells);
    truth("building and tree cells flagged as objects (>= 90% of 428)", g.object_cells >= 385);
}

double mean_feature(const BlockResult& r, const Scene& s, Part want, int f) {
    std::vector<int> owner(r.n_voxels, -1);
    for (size_t i = 0; i < s.x.size(); ++i)
        if (r.voxel[i] >= 0) owner[r.voxel[i]] = s.part[i];
    double sum = 0.0;
    int cnt = 0;
    for (int v = 0; v < r.n_voxels; ++v)
        if (owner[v] == want) { sum += r.features[size_t(v) * kNumFeatures + f]; ++cnt; }
    return cnt ? sum / cnt : -1.0;
}

void write_test_model(const std::string& path) {
    // one layer 31 -> 6: class 2 (wire) when linearity (feature 4) > 0.5
    std::ofstream o(path, std::ios::binary);
    const uint32_t head[4] = {1, uint32_t(kNumFeatures), 1, 0};
    o.write("SMLP", 4);
    o.write(reinterpret_cast<const char*>(head), 12);
    const uint32_t dims[2] = {uint32_t(kNumFeatures), 6};
    o.write(reinterpret_cast<const char*>(dims), 8);
    std::vector<float> mean(kNumFeatures, 0.f), scale(kNumFeatures, 1.f), w(kNumFeatures * 6 + 6, 0.f);
    w[2 * kNumFeatures + 4] = 10.f;
    w[kNumFeatures * 6 + 2] = -5.f;
    o.write(reinterpret_cast<const char*>(mean.data()), 4 * mean.size());
    o.write(reinterpret_cast<const char*>(scale.data()), 4 * scale.size());
    o.write(reinterpret_cast<const char*>(w.data()), 4 * w.size());
}

void check_result(const char* dev, const Scene& s, const BlockResult& r) {
    std::printf("classifier on %s: %d points, %d ground, %d voxels, %d coarse, %.1f ms\n", dev, r.n_points, r.n_ground,
                r.n_voxels, r.n_coarse, 1e3 * r.times.total());
    size_t terr = 0, terr_ground = 0, other_ground = 0, wire = 0;
    double hag_err = 0.0;
    for (size_t i = 0; i < s.x.size(); ++i) {
        if (s.part[i] == kTerrain) { ++terr; terr_ground += r.voxel[i] < 0; }
        else if (s.part[i] == kRoof || s.part[i] == kLine) other_ground += r.voxel[i] < 0;
        if (s.part[i] == kLine) { ++wire; hag_err += std::fabs(r.hag[i] - (s.z[i] - terrain(s.x[i], s.y[i]))); }
    }
    near("share of terrain points marked ground", double(terr_ground) / terr, 1.0, 0.0, 0.02);
    near("roof and wire points marked ground", double(other_ground), 0.0, 0.0, 0.0);
    near("wire height above ground, mean abs error (m)", hag_err / wire, 0.0, 0.0, 0.1);
    const double lin_wire = mean_feature(r, s, kLine, 4), lin_tree = mean_feature(r, s, kTree, 4);
    std::printf("    wire: linearity %.3f, vertical dir %.3f, gap below %.2f m | roof planarity(B) %.3f | tree scattering(B) %.3f\n",
                lin_wire, mean_feature(r, s, kLine, 8), mean_feature(r, s, kLine, 25), mean_feature(r, s, kRoof, 12),
                mean_feature(r, s, kTree, 13));
    truth("wire voxels are linear (A_lin > 0.9)", lin_wire > 0.9);
    truth("wire direction is horizontal (A_dirz < 0.1)", mean_feature(r, s, kLine, 8) < 0.1);
    truth("wire has open air below (gap > 8 m)", mean_feature(r, s, kLine, 25) > 8.0);
    truth("roof is planar (B_pla > 0.7)", mean_feature(r, s, kRoof, 12) > 0.7);
    truth("tree is more scattered than wire and roof (B_sca)",
          mean_feature(r, s, kTree, 13) > 3 * std::max(mean_feature(r, s, kLine, 13), mean_feature(r, s, kRoof, 13)));
    truth("tree is less linear than wire", lin_tree < lin_wire - 0.3);
    size_t wire_as_wire = 0;
    for (size_t i = 0; i < s.x.size(); ++i) wire_as_wire += s.part[i] == kLine && r.cls[i] == kWire;
    near("test network marks wire points as wire", double(wire_as_wire) / wire, 1.0, 0.0, 0.03);
}

}  // namespace

int main() {
    const Scene s = make_scene();
    GroundResult g;
    test_ground(s, g);

    const std::string model_path = "test_model.smlp";
    write_test_model(model_path);
    const MlpModel model = MlpModel::load(model_path);
    near("model layers", double(model.dims.size()), 2.0, 0.0);

    Config cfg;
    cfg.set("voxel.size_m", "0.5");
    cfg.set("voxel.min_hag_m", "0.25");
    BlockInput in;
    in.x = s.x.data(); in.y = s.y.data(); in.z = s.z.data();
    in.intensity = s.inten.data();
    in.n = s.x.size();
    in.ground = &g;

    BlockResult cpu;
    BlockClassifier::create("cpu", cfg, model)->run(in, cpu, true);
    check_result("CPU", s, cpu);

    std::unique_ptr<BlockClassifier> gpu_engine;
    try {
        gpu_engine = BlockClassifier::create("gpu", cfg, model);
    } catch (const std::exception& e) {
        std::printf("  [skip] no GPU: %s\n", e.what());
    }
    if (gpu_engine) {
        BlockResult gpu;
        gpu_engine->run(in, gpu, true);
        gpu_engine->run(in, gpu, true);  // second run: warm caches, timing that matters
        check_result(gpu_engine->device_name().c_str(), s, gpu);
        near("GPU and CPU voxel count", gpu.n_voxels, cpu.n_voxels, 0.0);
        bool same_vox = gpu.voxel == cpu.voxel;
        truth("GPU and CPU give every point the same voxel", same_vox);
        size_t off = 0;
        double worst = 0.0;
        for (size_t k = 0; k < cpu.features.size() && k < gpu.features.size(); ++k) {
            const double d = std::fabs(cpu.features[k] - gpu.features[k]);
            worst = std::max(worst, d);
            off += d > 1e-3 * (1.0 + std::fabs(cpu.features[k]));
        }
        std::printf("    largest feature difference %.3g; %zu of %zu values differ by more than 0.1%%\n", worst, off,
                    cpu.features.size());
        std::vector<int> per(kNumFeatures, 0);
        for (size_t k = 0; k < cpu.features.size(); ++k)
            per[k % kNumFeatures] += std::fabs(cpu.features[k] - gpu.features[k]) > 1e-3 * (1.0 + std::fabs(cpu.features[k]));
        std::printf("    differing values by feature:");
        for (int f = 0; f < kNumFeatures; ++f)
            if (per[f]) std::printf(" %s=%d", feature_names()[f].c_str(), per[f]);
        std::printf("\n");
        truth("GPU and CPU features agree (under 0.1% of values off)", off * 1000 < cpu.features.size());
        size_t cls_diff = 0;
        for (size_t i = 0; i < cpu.cls.size(); ++i) cls_diff += cpu.cls[i] != gpu.cls[i];
        truth("GPU and CPU classes agree on 99.9% of points", cls_diff * 1000 < cpu.cls.size());
    }
    std::remove(model_path.c_str());
    return sagline_test::finish("test_classify");
}
