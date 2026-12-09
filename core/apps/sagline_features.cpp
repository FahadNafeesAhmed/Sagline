// Runs the ground filter and the voxel classifier over a whole tile and
// writes every voxel's features. Used to build the training set and to time
// the classifier on a full tile. The onboard program runs the same code
// block by block as the aircraft flies.
//
// Output (.feat, little endian):
//   "SFEA" u32 version=1 u64 n_points u32 n_voxels u32 n_features u32 has_model u32 0
//   f32 features[n_voxels * n_features]
//   i32 voxel[n_points]        (-1 = ground)
//   f32 hag[n_points]
//   u8  cls[n_points]          (255 when no model)
//   u8  voxel_cls[n_voxels]
//   f32 voxel_conf[n_voxels]
//   f32 voxel_xyz[n_voxels * 3]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "sagline/classify.hpp"
#include "sagline/config.hpp"
#include "sagline/ground.hpp"
#include "sagline/json.hpp"
#include "sagline/stream.hpp"

using namespace sagline;

namespace {

const char* kUsage =
    "usage: sagline_features --stream TILE.sls --config C.cfg --out TILE.feat\n"
    "                        [--model M.smlp] [--device gpu|cpu] [--repeat N]\n";

template <class T>
void put(std::ofstream& o, const T* p, size_t n) {
    o.write(reinterpret_cast<const char*>(p), std::streamsize(n * sizeof(T)));
}

}  // namespace

int main(int argc, char** argv) {
    std::string stream, config, out, model_path, device = "gpu";
    int repeat = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return argv[++i];
        };
        try {
            if (a == "--stream") stream = next();
            else if (a == "--config") config = next();
            else if (a == "--out") out = next();
            else if (a == "--model") model_path = next();
            else if (a == "--device") device = next();
            else if (a == "--repeat") repeat = std::max(1, std::stoi(next()));
            else { std::fprintf(stderr, "unknown argument %s\n%s", a.c_str(), kUsage); return 2; }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n%s", e.what(), kUsage);
            return 2;
        }
    }
    if (stream.empty() || config.empty() || out.empty()) { std::fputs(kUsage, stderr); return 2; }

    try {
        const Config cfg = Config::load(config);
        StreamHeader head;
        PointCloud pc;
        read_stream(stream, head, pc);

        const auto t0 = std::chrono::steady_clock::now();
        const GroundResult ground = smrf_ground(pc.x.data(), pc.y.data(), pc.z.data(), pc.size(), GroundParams::from(cfg));
        const double ground_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        MlpModel model;
        if (!model_path.empty()) model = MlpModel::load(model_path);
        auto clf = BlockClassifier::create(device, cfg, model);

        BlockInput in;
        in.x = pc.x.data(); in.y = pc.y.data(); in.z = pc.z.data();
        in.intensity = pc.intensity.data();
        in.n = pc.size();
        in.ground = &ground;
        BlockResult r;
        double best = 1e30;
        std::vector<double> totals;
        for (int k = 0; k < repeat; ++k) {
            clf->run(in, r, true);
            totals.push_back(r.times.total());
            best = std::min(best, r.times.total());
        }

        std::ofstream o(out, std::ios::binary);
        if (!o) throw std::runtime_error("cannot write " + out);
        const uint32_t version = 1, nv = uint32_t(r.n_voxels), nf = uint32_t(kNumFeatures), has = model.empty() ? 0u : 1u, pad = 0;
        const uint64_t np = pc.size();
        o.write("SFEA", 4);
        put(o, &version, 1); put(o, &np, 1); put(o, &nv, 1); put(o, &nf, 1); put(o, &has, 1); put(o, &pad, 1);
        put(o, r.features.data(), r.features.size());
        put(o, r.voxel.data(), r.voxel.size());
        put(o, r.hag.data(), r.hag.size());
        put(o, r.cls.data(), r.cls.size());
        put(o, r.voxel_cls.data(), r.voxel_cls.size());
        put(o, r.voxel_conf.data(), r.voxel_conf.size());
        put(o, r.voxel_xyz.data(), r.voxel_xyz.size());
        if (!o) throw std::runtime_error("write failed: " + out);

        const StageTimes& t = r.times;
        JsonObject j;
        j.str("tile", head.tile_id).str("device", clf->device_name()).integer("points", long(np))
            .integer("ground_points", r.n_ground).integer("voxels", r.n_voxels).integer("coarse_voxels", r.n_coarse)
            .num("ground_filter_s", ground_s).num("classify_best_s", best).nums("classify_runs_s", totals)
            .num("upload_s", t.upload).num("hag_s", t.hag).num("voxelize_s", t.voxelize).num("stats_s", t.stats)
            .num("coarse_s", t.coarse).num("features_s", t.features).num("mlp_s", t.mlp).num("download_s", t.download)
            .num("points_per_s", double(np) / (best + ground_s), 0);
        std::printf("%s\n", j.done().c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sagline_features: %s\n", e.what());
        return 1;
    }
    return 0;
}
