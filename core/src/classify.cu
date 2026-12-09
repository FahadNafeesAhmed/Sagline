// The block classifier, written once over Thrust and compiled for two
// backends: CUDA on the GPU and OpenMP on the CPU. Same functors, same
// numbers (up to float rounding order), so the CPU run is a check on the GPU.
#include <omp.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/system/omp/execution_policy.h>
#include <thrust/transform.h>

#include <chrono>
#include <map>
#include <new>
#include <stdexcept>

#include "sagline/classify.hpp"
#include "sagline/config.hpp"
#include "sagline/voxel_ops.hpp"

namespace sagline {
namespace {

static_assert(kFeat == kNumFeatures, "voxel_ops.hpp and classify.hpp disagree on the feature count");

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Thrust asks for scratch memory on every sort and reduce. cudaMalloc is slow
// (around a millisecond), so blocks of memory are kept and handed out again.
class DeviceCache {
public:
    using value_type = char;
    DeviceCache() = default;
    DeviceCache(const DeviceCache&) = delete;
    DeviceCache& operator=(const DeviceCache&) = delete;
    ~DeviceCache() {
        for (auto& f : free_) cudaFree(f.second);
        for (auto& u : used_) cudaFree(u.first);
    }
    char* allocate(std::ptrdiff_t n) {
        auto it = free_.lower_bound(n);
        if (it != free_.end() && it->first <= 2 * n + (1 << 20)) {
            char* p = it->second;
            used_[p] = it->first;
            free_.erase(it);
            return p;
        }
        char* p = nullptr;
        if (cudaMalloc(&p, size_t(n)) != cudaSuccess) {
            cudaGetLastError();
            for (auto& f : free_) cudaFree(f.second);
            free_.clear();
            if (cudaMalloc(&p, size_t(n)) != cudaSuccess) throw std::bad_alloc();
        }
        used_[p] = n;
        return p;
    }
    void deallocate(char* p, size_t) {
        auto it = used_.find(p);
        if (it == used_.end()) return;
        free_.emplace(it->second, p);
        used_.erase(it);
    }

private:
    std::multimap<std::ptrdiff_t, char*> free_;
    std::map<char*, std::ptrdiff_t> used_;
};

struct NoCache {};

struct GpuSys {
    template <class T>
    using vec = thrust::device_vector<T>;
    using Cache = DeviceCache;
    static auto policy(DeviceCache& c) { return thrust::cuda::par(c); }
    static void sync() { cuda_check(cudaDeviceSynchronize(), "kernel"); }
};

struct CpuSys {
    template <class T>
    using vec = thrust::host_vector<T>;
    using Cache = NoCache;
    static auto policy(NoCache&) { return thrust::omp::par; }
    static void sync() {}
};

template <class T, class V>
T* raw(V& v) { return thrust::raw_pointer_cast(v.data()); }

class Lap {
public:
    double operator()() {
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        return s;
    }
private:
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

template <class S>
class Engine final : public BlockClassifier {
    template <class T>
    using V = typename S::template vec<T>;

public:
    Engine(const Config& cfg, const MlpModel& model, std::string name) : name_(std::move(name)) {
        vs_ = float(cfg.num("voxel.size", 0.5));
        min_hag_ = float(cfg.num("voxel.min_hag", 0.25));
        if (!(vs_ > 0.f)) throw std::runtime_error("voxel.size must be positive");
        have_model_ = !model.empty();
        if (have_model_) {
            w_.assign(model.weights.begin(), model.weights.end());
            mean_.assign(model.mean.begin(), model.mean.end());
            scale_.assign(model.scale.begin(), model.scale.end());
            net_.nl = int(model.dims.size()) - 1;
            for (size_t i = 0; i < model.dims.size(); ++i) net_.dims[i] = model.dims[i];
            net_.w = raw<const float>(w_);
            net_.mean = raw<const float>(mean_);
            net_.scale = raw<const float>(scale_);
        }
    }

    std::string device_name() const override { return name_; }

    void run(const BlockInput& in, BlockResult& out, bool want_features) override {
        if (!in.ground) throw std::runtime_error("BlockInput.ground is required");
        auto pol = S::policy(cache_);
        StageTimes& T = out.times;
        T = StageTimes{};
        const int n = int(in.n);
        out.n_points = n;
        S::sync();
        Lap lap;

        // 1. upload points and the ground grids
        x_.assign(in.x, in.x + n);
        y_.assign(in.y, in.y + n);
        z_.assign(in.z, in.z + n);
        if (in.intensity) inten_.assign(in.intensity, in.intensity + n);
        const Grid2D& gd = in.ground->dem;
        const Grid2D& gt = in.ground->threshold;
        dem_.assign(gd.v.begin(), gd.v.end());
        thr_.assign(gt.v.begin(), gt.v.end());
        S::sync();
        T.upload = lap();

        // 2. height above ground, ground test, voxel keys
        hag_.resize(n);
        keys_.resize(n);
        idx_.resize(n);
        const float ox = float(gd.x0), oy = float(gd.y0);
        const float oz = n ? thrust::reduce(pol, z_.begin(), z_.end(), 1e30f, thrust::minimum<float>()) - 1.f : 0.f;
        origin_[0] = ox; origin_[1] = oy; origin_[2] = oz;
        GridView dem{float(gd.x0), float(gd.y0), gd.cell, gd.nx, gd.ny, raw<const float>(dem_)};
        GridView thr{float(gt.x0), float(gt.y0), gt.cell, gt.nx, gt.ny, raw<const float>(thr_)};
        thrust::for_each_n(pol, thrust::counting_iterator<int>(0), n,
                           HagOp{raw<const float>(x_), raw<const float>(y_), raw<const float>(z_), dem, thr, ox, oy, oz,
                                 1.f / vs_, min_hag_, raw<float>(hag_), raw<uint64_t>(keys_), raw<int>(idx_)});
        S::sync();
        T.hag = lap();

        // 3. sort points by voxel key (ground points sort to the end)
        thrust::sort_by_key(pol, keys_.begin(), keys_.end(), idx_.begin());
        const int ng = int(thrust::lower_bound(pol, keys_.begin(), keys_.end(), kGroundKey) - keys_.begin());
        out.n_ground = n - ng;
        S::sync();
        T.voxelize = lap();

        // 4. per-voxel statistics, and the voxel of every point
        vkeys_.resize(ng);
        acc_.resize(ng);
        const MakeAcc make{raw<const float>(x_), raw<const float>(y_), raw<const float>(z_), raw<const float>(hag_),
                           in.intensity ? raw<const uint16_t>(inten_) : nullptr, ox, oy, oz};
        int nv = 0;
        if (ng > 0) {
            auto ends = thrust::reduce_by_key(pol, keys_.begin(), keys_.begin() + ng,
                                              thrust::make_transform_iterator(idx_.begin(), make), vkeys_.begin(),
                                              acc_.begin(), thrust::equal_to<uint64_t>(), VoxAccMerge());
            nv = int(ends.first - vkeys_.begin());
        }
        vid_.resize(ng);
        thrust::lower_bound(pol, vkeys_.begin(), vkeys_.begin() + nv, keys_.begin(), keys_.begin() + ng, vid_.begin());
        vpt_.assign(n, -1);
        thrust::scatter(pol, vid_.begin(), vid_.begin() + ng, idx_.begin(), vpt_.begin());
        out.n_voxels = nv;
        S::sync();
        T.stats = lap();

        // 5. 2 m coarse voxels and their 6 m neighbourhood shape
        ckeys_.resize(nv);
        perm_.resize(nv);
        cku_.resize(nv);
        cmom_.resize(nv);
        int nc = 0;
        if (nv > 0) {
            thrust::transform(pol, thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(nv), ckeys_.begin(),
                              CoarseKey{raw<const uint64_t>(vkeys_)});
            thrust::sequence(pol, perm_.begin(), perm_.end());
            thrust::sort_by_key(pol, ckeys_.begin(), ckeys_.end(), perm_.begin());
            auto ce = thrust::reduce_by_key(pol, ckeys_.begin(), ckeys_.end(),
                                            thrust::make_transform_iterator(perm_.begin(), GetMoments{raw<const VoxAcc>(acc_)}),
                                            cku_.begin(), cmom_.begin(), thrust::equal_to<uint64_t>(), MomentsMerge());
            nc = int(ce.first - cku_.begin());
        }
        cfeat_.resize(size_t(nc) * kCoarseStride);
        thrust::for_each_n(pol, thrust::counting_iterator<int>(0), nc,
                           CoarseOp{raw<const uint64_t>(cku_), raw<const Moments>(cmom_), nc, raw<float>(cfeat_)});
        out.n_coarse = nc;
        S::sync();
        T.coarse = lap();

        // 6. the 31 features of every voxel
        feat_.resize(size_t(nv) * kFeat);
        thrust::for_each_n(pol, thrust::counting_iterator<int>(0), nv,
                           FeatureOp{raw<const uint64_t>(vkeys_), raw<const VoxAcc>(acc_), nv, raw<const uint64_t>(cku_),
                                     raw<const float>(cfeat_), nc, raw<float>(feat_)});
        S::sync();
        T.features = lap();

        // 7. neural network per voxel, then each point takes its voxel's class
        vcls_.resize(nv);
        conf_.resize(nv);
        cls_.resize(n);
        if (have_model_) {
            thrust::for_each_n(pol, thrust::counting_iterator<int>(0), nv,
                               MlpOp{net_, raw<const float>(feat_), raw<uint8_t>(vcls_), raw<float>(conf_)});
        } else {
            thrust::fill(pol, vcls_.begin(), vcls_.end(), uint8_t(kUnset));
            thrust::fill(pol, conf_.begin(), conf_.end(), 0.f);
        }
        thrust::for_each_n(pol, thrust::counting_iterator<int>(0), n,
                           PointLabelOp{raw<const int>(vpt_), raw<const uint8_t>(vcls_), raw<uint8_t>(cls_)});
        S::sync();
        T.mlp = lap();

        // 8. results back to the host
        out.hag.resize(n);
        out.cls.resize(n);
        out.voxel.resize(n);
        thrust::copy(hag_.begin(), hag_.end(), out.hag.begin());
        thrust::copy(cls_.begin(), cls_.end(), out.cls.begin());
        thrust::copy(vpt_.begin(), vpt_.end(), out.voxel.begin());
        out.voxel_cls.resize(nv);
        out.voxel_conf.resize(nv);
        thrust::copy(vcls_.begin(), vcls_.end(), out.voxel_cls.begin());
        thrust::copy(conf_.begin(), conf_.end(), out.voxel_conf.begin());
        host_acc_.resize(nv);
        thrust::copy(acc_.begin(), acc_.begin() + nv, host_acc_.begin());
        out.voxel_xyz.resize(size_t(nv) * 3);
        out.voxel_count.resize(nv);
        for (int v = 0; v < nv; ++v) {
            out.voxel_xyz[3 * v] = host_acc_[v].m.mx + ox;
            out.voxel_xyz[3 * v + 1] = host_acc_[v].m.my + oy;
            out.voxel_xyz[3 * v + 2] = host_acc_[v].m.mz + oz;
            out.voxel_count[v] = int(host_acc_[v].m.n);
        }
        if (want_features) {
            out.features.resize(size_t(nv) * kFeat);
            thrust::copy(feat_.begin(), feat_.end(), out.features.begin());
        } else {
            out.features.clear();
        }
        S::sync();
        T.download = lap();
    }

private:
    std::string name_;
    typename S::Cache cache_;
    float vs_ = 0.5f, min_hag_ = 0.25f;
    float origin_[3] = {0, 0, 0};
    bool have_model_ = false;
    MlpView net_;
    V<float> x_, y_, z_, hag_, dem_, thr_, feat_, cfeat_, conf_, w_, mean_, scale_;
    V<uint16_t> inten_;
    V<uint64_t> keys_, vkeys_, ckeys_, cku_;
    V<int> idx_, vid_, vpt_, perm_;
    V<VoxAcc> acc_;
    V<Moments> cmom_;
    V<uint8_t> vcls_, cls_;
    std::vector<VoxAcc> host_acc_;
};

}  // namespace

std::unique_ptr<BlockClassifier> BlockClassifier::create(const std::string& device, const Config& cfg, const MlpModel& model) {
    if (device == "gpu") {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw std::runtime_error("no CUDA device found");
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        cuda_check(cudaFree(nullptr), "CUDA context");  // create the context now, not inside the first block
        return std::make_unique<Engine<GpuSys>>(cfg, model, std::string("GPU ") + prop.name);
    }
    if (device == "cpu")
        return std::make_unique<Engine<CpuSys>>(cfg, model, "CPU (" + std::to_string(omp_get_max_threads()) + " threads)");
    throw std::runtime_error("device must be gpu or cpu, got " + device);
}

}  // namespace sagline
