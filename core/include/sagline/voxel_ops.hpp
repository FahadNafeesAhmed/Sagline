// Per-voxel work shared by the GPU and CPU backends: point statistics,
// neighbourhood gathering, the 31 features, and the small neural network.
// Every function here compiles for both the host and the device.
#pragma once

#include "sagline/hd_math.hpp"

namespace sagline {

constexpr int kFeat = 31;               // must equal kNumFeatures in classify.hpp
constexpr int kCoarseStride = 8;        // 7 shape numbers + mean z per coarse voxel
constexpr int kMaxWidth = 128;          // widest MLP layer the kernel supports
constexpr uint64_t kGroundKey = ~0ull;  // sorts after every real voxel key

SL_HD int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Read-only view of a Grid2D (ground surface or threshold), usable on the GPU.
struct GridView {
    float x0 = 0.f, y0 = 0.f, cell = 1.f;
    int nx = 0, ny = 0;
    const float* v = nullptr;

    SL_HD float at(int ix, int iy) const { return v[iy * nx + ix]; }
    // Bilinear between cell centres, clamped at the edges (same as Grid2D::sample).
    SL_HD float sample(float x, float y) const {
        float fx = (x - x0) / cell - 0.5f, fy = (y - y0) / cell - 0.5f;
        fx = fminf(fmaxf(fx, 0.f), float(nx - 1));
        fy = fminf(fmaxf(fy, 0.f), float(ny - 1));
        const int ix = clampi(int(fx), 0, nx > 1 ? nx - 2 : 0);
        const int iy = clampi(int(fy), 0, ny > 1 ? ny - 2 : 0);
        const int ix1 = clampi(ix + 1, 0, nx - 1), iy1 = clampi(iy + 1, 0, ny - 1);
        const float tx = fx - float(ix), ty = fy - float(iy);
        const float a = at(ix, iy) * (1.f - tx) + at(ix1, iy) * tx;
        const float b = at(ix, iy1) * (1.f - tx) + at(ix1, iy1) * tx;
        return a * (1.f - ty) + b * ty;
    }
    SL_HD float nearest(float x, float y) const {
        const int ix = clampi(int((x - x0) / cell), 0, nx - 1);
        const int iy = clampi(int((y - y0) / cell), 0, ny - 1);
        return at(ix, iy);
    }
};

// Everything we keep about the points inside one 0.5 m voxel.
struct VoxAcc {
    Moments m;
    float zmin = 1e30f, zmax = -1e30f;  // block frame
    float hmin = 1e30f;                 // lowest height above ground
    float hsum = 0.f, isum = 0.f;       // sums of height above ground and intensity
};

SL_HD VoxAcc merge(const VoxAcc& a, const VoxAcc& b) {
    VoxAcc r;
    r.m = merge(a.m, b.m);
    r.zmin = fminf(a.zmin, b.zmin);
    r.zmax = fmaxf(a.zmax, b.zmax);
    r.hmin = fminf(a.hmin, b.hmin);
    r.hsum = a.hsum + b.hsum;
    r.isum = a.isum + b.isum;
    return r;
}

struct VoxAccMerge {
    SL_HD VoxAcc operator()(const VoxAcc& a, const VoxAcc& b) const { return merge(a, b); }
};

SL_HD const Moments& moments_of(const VoxAcc& a) { return a.m; }
SL_HD const Moments& moments_of(const Moments& m) { return m; }

// Merge the statistics of every occupied voxel within +-r cells (a cube of
// side 2r+1). Keys are sorted with z lowest, so each of the (2r+1)^2 columns
// needs one binary search and then a short forward scan.
template <class T>
SL_HD Moments gather(const uint64_t* keys, const T* items, int n, uint64_t k, int r, int* occupied) {
    const int ix = int(key_x(k)), iy = int(key_y(k)), iz = int(key_z(k));
    Moments m;
    int occ = 0;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const int jx = ix + dx, jy = iy + dy;
            if (jx < 0 || jy < 0) continue;
            const uint64_t lo = pack_key(uint32_t(jx), uint32_t(jy), uint32_t(iz - r < 0 ? 0 : iz - r));
            const uint64_t hi = pack_key(uint32_t(jx), uint32_t(jy), uint32_t(iz + r));
            for (int i = lower_bound_key(keys, n, lo); i < n && keys[i] <= hi; ++i) {
                m = merge(m, moments_of(items[i]));
                ++occ;
            }
        }
    if (occupied) *occupied = occ;
    return m;
}

// ---- per-point and per-voxel operations ------------------------------------

// Height above ground, ground test, and the voxel key of every point.
struct HagOp {
    const float *x, *y, *z;
    GridView dem, thr;
    float ox, oy, oz, inv_vs, min_hag;
    float* hag;
    uint64_t* keys;
    int* idx;
    SL_HD void operator()(int i) const {
        const float h = z[i] - dem.sample(x[i], y[i]);
        hag[i] = h;
        idx[i] = i;
        const float t = fmaxf(thr.nearest(x[i], y[i]), min_hag);
        if (h <= t) {
            keys[i] = kGroundKey;
            return;
        }
        keys[i] = pack_key(uint32_t((x[i] - ox) * inv_vs), uint32_t((y[i] - oy) * inv_vs), uint32_t((z[i] - oz) * inv_vs));
    }
};

// One point turned into voxel statistics (summed later by reduce_by_key).
struct MakeAcc {
    const float *x, *y, *z, *hag;
    const uint16_t* inten;
    float ox, oy, oz;
    SL_HD VoxAcc operator()(int i) const {
        VoxAcc a;
        a.m.n = 1.f;
        a.m.mx = x[i] - ox;
        a.m.my = y[i] - oy;
        a.m.mz = z[i] - oz;
        a.zmin = a.zmax = a.m.mz;
        a.hmin = a.hsum = hag[i];
        a.isum = inten ? float(inten[i]) : 0.f;
        return a;
    }
};

// 2 m coarse key of a 0.5 m voxel.
struct CoarseKey {
    const uint64_t* keys;
    SL_HD uint64_t operator()(int v) const {
        const uint64_t k = keys[v];
        return pack_key(key_x(k) >> 2, key_y(k) >> 2, key_z(k) >> 2);
    }
};

struct GetMoments {
    const VoxAcc* acc;
    SL_HD Moments operator()(int i) const { return acc[i].m; }
};

// Shape of the 3x3x3 block of 2 m voxels around each coarse voxel (6 m).
struct CoarseOp {
    const uint64_t* keys;
    const Moments* mom;
    int n;
    float* out;
    SL_HD void operator()(int c) const {
        const Moments m = gather(keys, mom, n, keys[c], 1, nullptr);
        shape_features(m, out + size_t(c) * kCoarseStride);
        out[size_t(c) * kCoarseStride + 7] = m.mz;
    }
};

// The 31 features of one 0.5 m voxel. Order is fixed by feature_names().
struct FeatureOp {
    const uint64_t* keys;
    const VoxAcc* acc;
    int nv;
    const uint64_t* ckeys;
    const float* cfeat;
    int nc;
    float* out;
    SL_HD void operator()(int v) const {
        float* f = out + size_t(v) * kFeat;
        const VoxAcc& a = acc[v];
        const uint64_t k = keys[v];
        const float n = a.m.n;
        f[0] = a.hsum / n;          // height above ground
        f[1] = log1pf(n);           // points in the voxel
        f[2] = a.zmax - a.zmin;     // vertical extent
        f[3] = a.isum / n;          // mean intensity
        const Moments mA = gather(keys, acc, nv, k, 1, nullptr);  // 1.5 m cube
        shape_features(mA, f + 4);
        int occB = 0;
        const Moments mB = gather(keys, acc, nv, k, 2, &occB);   // 2.5 m cube
        shape_features(mB, f + 11);
        const uint64_t ck = pack_key(key_x(k) >> 2, key_y(k) >> 2, key_z(k) >> 2);
        const int c = find_key(ckeys, nc, ck);                   // 6 m cube
        float czm = a.m.mz;
        if (c >= 0) {
            for (int j = 0; j < 7; ++j) f[18 + j] = cfeat[size_t(c) * kCoarseStride + j];
            czm = cfeat[size_t(c) * kCoarseStride + 7];
        } else {
            for (int j = 0; j < 7; ++j) f[18 + j] = 0.f;
        }
        // vertical column of 0.5 m voxels this one sits in
        const uint64_t col = column_of(k);
        const int first = lower_bound_key(keys, nv, col << kKeyBits);
        const int end = lower_bound_key(keys, nv, (col + 1) << kKeyBits);
        f[25] = v > first ? fmaxf(a.zmin - acc[v - 1].zmax, 0.f) : fmaxf(a.hmin, 0.f);  // empty space below
        f[26] = acc[end - 1].zmax - a.m.mz;                                              // column above
        f[27] = log1pf(float(end - first));                                              // voxels in column
        f[28] = float(occB) / 125.f;
        f[29] = a.m.mz - mB.mz;
        f[30] = a.m.mz - czm;
    }
};

struct MlpView {
    int nl = 0;
    int dims[6] = {0, 0, 0, 0, 0, 0};
    const float* w = nullptr;
    const float* mean = nullptr;
    const float* scale = nullptr;  // 1 / standard deviation
};

// Dense layers with ReLU between them; writes the class and its softmax probability.
struct MlpOp {
    MlpView net;
    const float* feat;
    uint8_t* cls;
    float* conf;
    SL_HD void operator()(int v) const {
        float a[kMaxWidth], b[kMaxWidth];
        const float* f = feat + size_t(v) * kFeat;
        for (int i = 0; i < net.dims[0]; ++i) a[i] = (f[i] - net.mean[i]) * net.scale[i];
        float* in = a;
        float* out = b;
        const float* w = net.w;
        for (int l = 0; l < net.nl; ++l) {
            const int ni = net.dims[l], no = net.dims[l + 1];
            const float* bias = w + ni * no;
            for (int o = 0; o < no; ++o) {
                const float* row = w + o * ni;
                float s = bias[o];
                for (int i = 0; i < ni; ++i) s += row[i] * in[i];
                out[o] = (l + 1 < net.nl && s < 0.f) ? 0.f : s;
            }
            w += ni * no + no;
            float* t = in;
            in = out;
            out = t;
        }
        const int nout = net.dims[net.nl];
        int best = 0;
        for (int o = 1; o < nout; ++o)
            if (in[o] > in[best]) best = o;
        float z = 0.f;
        for (int o = 0; o < nout; ++o) z += expf(in[o] - in[best]);
        cls[v] = uint8_t(best);
        conf[v] = 1.f / z;
    }
};

struct PointLabelOp {
    const int* vpt;
    const uint8_t* vcls;
    uint8_t* cls;
    SL_HD void operator()(int i) const {
        const int v = vpt[i];
        cls[i] = v < 0 ? uint8_t(0) : vcls[v];  // 0 = ground
    }
};

}  // namespace sagline
