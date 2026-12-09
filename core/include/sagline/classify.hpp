// The per-block point classifier: height above ground, 0.5 m voxels,
// multi-scale shape features, and a small neural network. One code path,
// two backends: CUDA (GPU) or OpenMP (CPU).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sagline/ground.hpp"

namespace sagline {

class Config;

enum Cls : uint8_t { kGround = 0, kVegetation = 1, kWire = 2, kSupport = 3, kBuilding = 4, kOther = 5, kUnset = 255 };
constexpr int kNumClasses = 6;
const char* class_name(int c);

// Feature layout (must match python/sagline/train.py FEATURE_NAMES).
constexpr int kNumFeatures = 31;
const std::vector<std::string>& feature_names();

struct MlpModel {
    int n_features = 0;
    std::vector<int> dims;        // n_features, hidden..., n_classes
    std::vector<float> weights;   // per layer: W (out x in, row-major) then b
    std::vector<float> mean, scale;
    bool empty() const { return dims.empty(); }
    static MlpModel load(const std::string& path);  // "SMLP" binary written by train.py
};

struct BlockInput {
    const float* x = nullptr;
    const float* y = nullptr;
    const float* z = nullptr;
    const uint16_t* intensity = nullptr;
    size_t n = 0;
    const GroundResult* ground = nullptr;
};

struct StageTimes {
    double upload = 0, hag = 0, voxelize = 0, stats = 0, coarse = 0, features = 0, mlp = 0, download = 0;
    double total() const { return upload + hag + voxelize + stats + coarse + features + mlp + download; }
};

struct BlockResult {
    std::vector<float> hag;          // per point
    std::vector<uint8_t> cls;        // per point
    std::vector<int32_t> voxel;      // per point, -1 for ground
    std::vector<float> features;     // n_voxels x kNumFeatures (only if requested)
    std::vector<uint8_t> voxel_cls;  // kUnset when no model is loaded
    std::vector<float> voxel_conf;   // softmax probability of voxel_cls
    std::vector<float> voxel_xyz;    // n_voxels x 3 centroid, same frame as the input
    std::vector<int> voxel_count;
    int n_points = 0, n_ground = 0, n_voxels = 0, n_coarse = 0;
    StageTimes times;
};

class BlockClassifier {
public:
    virtual ~BlockClassifier() = default;
    virtual void run(const BlockInput& in, BlockResult& out, bool want_features) = 0;
    virtual std::string device_name() const = 0;
    // device: "gpu" or "cpu"
    static std::unique_ptr<BlockClassifier> create(const std::string& device, const Config& cfg, const MlpModel& model);
};

}  // namespace sagline
