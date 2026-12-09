// Small math helpers that run on both the CPU and the GPU.
//
// Point statistics are kept as (count, mean, scatter matrix). Two sets of
// statistics merge with Chan's parallel formula, which stays accurate in
// float even far from the origin. Eigenvalues of the 3x3 covariance tell us
// whether nearby points form a line (wire), a plane (roof) or a cloud (tree).
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SL_HD __host__ __device__ __forceinline__
#else
#define SL_HD inline
#endif

namespace sagline {

struct Moments {
    float n = 0.f;                     // number of points
    float mx = 0.f, my = 0.f, mz = 0.f;  // mean position
    float sxx = 0.f, sxy = 0.f, sxz = 0.f, syy = 0.f, syz = 0.f, szz = 0.f;  // scatter sum
};

// Merge two point sets (Chan, Golub, LeVeque 1979).
SL_HD Moments merge(const Moments& a, const Moments& b) {
    if (a.n <= 0.f) return b;
    if (b.n <= 0.f) return a;
    Moments r;
    r.n = a.n + b.n;
    const float dx = b.mx - a.mx, dy = b.my - a.my, dz = b.mz - a.mz;
    const float fb = b.n / r.n;
    r.mx = a.mx + dx * fb;
    r.my = a.my + dy * fb;
    r.mz = a.mz + dz * fb;
    const float c = a.n * b.n / r.n;
    r.sxx = a.sxx + b.sxx + dx * dx * c;
    r.sxy = a.sxy + b.sxy + dx * dy * c;
    r.sxz = a.sxz + b.sxz + dx * dz * c;
    r.syy = a.syy + b.syy + dy * dy * c;
    r.syz = a.syz + b.syz + dy * dz * c;
    r.szz = a.szz + b.szz + dz * dz * c;
    return r;
}

struct MomentsMerge {
    SL_HD Moments operator()(const Moments& a, const Moments& b) const { return merge(a, b); }
};

// Eigen-decomposition of a symmetric 3x3 matrix (closed form, then
// eigenvectors from cross products of the rows of A - lambda I).
// l[0] >= l[1] >= l[2]; v1 = direction of largest spread; v3 = normal.
struct Eigen3 {
    float l[3];
    float v1[3];
    float v3[3];
};

SL_HD void eigvec_for(float a, float b, float c, float d, float e, float f, float lam, float out[3]) {
    // matrix [[a b c][b d e][c e f]] - lam*I
    const float r0[3] = {a - lam, b, c}, r1[3] = {b, d - lam, e}, r2[3] = {c, e, f - lam};
    float best[3] = {0.f, 0.f, 1.f};
    float bestn = 0.f;
    const float* rows[3] = {r0, r1, r2};
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j) {
            const float* p = rows[i];
            const float* q = rows[j];
            const float cx = p[1] * q[2] - p[2] * q[1];
            const float cy = p[2] * q[0] - p[0] * q[2];
            const float cz = p[0] * q[1] - p[1] * q[0];
            const float n = cx * cx + cy * cy + cz * cz;
            if (n > bestn) { bestn = n; best[0] = cx; best[1] = cy; best[2] = cz; }
        }
    const float inv = bestn > 0.f ? 1.f / sqrtf(bestn) : 1.f;
    out[0] = best[0] * inv; out[1] = best[1] * inv; out[2] = best[2] * inv;
}

SL_HD Eigen3 eig_sym3(const Moments& m) {
    Eigen3 r;
    const float inv = m.n > 0.f ? 1.f / m.n : 0.f;
    const float a = m.sxx * inv, b = m.sxy * inv, c = m.sxz * inv;
    const float d = m.syy * inv, e = m.syz * inv, f = m.szz * inv;
    const float p1 = b * b + c * c + e * e;
    const float q = (a + d + f) / 3.f;
    if (p1 <= 1e-14f) {  // already diagonal
        float t[3] = {a, d, f};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2 - i; ++j)
                if (t[j] < t[j + 1]) { float s = t[j]; t[j] = t[j + 1]; t[j + 1] = s; }
        r.l[0] = t[0]; r.l[1] = t[1]; r.l[2] = t[2];
    } else {
        const float p2 = (a - q) * (a - q) + (d - q) * (d - q) + (f - q) * (f - q) + 2.f * p1;
        const float p = sqrtf(p2 / 6.f);
        const float ip = 1.f / p;
        const float B00 = (a - q) * ip, B11 = (d - q) * ip, B22 = (f - q) * ip;
        const float B01 = b * ip, B02 = c * ip, B12 = e * ip;
        float det = B00 * (B11 * B22 - B12 * B12) - B01 * (B01 * B22 - B12 * B02) + B02 * (B01 * B12 - B11 * B02);
        float rr = fminf(1.f, fmaxf(-1.f, det * 0.5f));
        const float phi = acosf(rr) / 3.f;
        r.l[0] = q + 2.f * p * cosf(phi);
        r.l[2] = q + 2.f * p * cosf(phi + 2.0943951f);
        r.l[1] = 3.f * q - r.l[0] - r.l[2];
    }
    for (int i = 0; i < 3; ++i) r.l[i] = fmaxf(r.l[i], 0.f);
    eigvec_for(a, b, c, d, e, f, r.l[0], r.v1);
    eigvec_for(a, b, c, d, e, f, r.l[2], r.v3);
    return r;
}

// Seven shape numbers for one neighbourhood. They feed the classifier.
// No feature reads an eigenvector whose direction is undefined: the surface
// normal of a wire, or the main direction of a round tree crown, can point
// anywhere, and float rounding then flips it between runs. So the vertical
// share comes straight from the covariance, and the main direction is
// multiplied by linearity (it only counts when there is a main direction).
constexpr int kShapeFeatures = 7;
SL_HD void shape_features(const Moments& m, float* out) {
    if (m.n < 3.f) {
        for (int i = 0; i < kShapeFeatures; ++i) out[i] = 0.f;
        out[6] = log1pf(m.n);
        return;
    }
    const Eigen3 e = eig_sym3(m);
    const float l1 = fmaxf(e.l[0], 1e-9f);
    const float trace = fmaxf(m.sxx + m.syy + m.szz, 1e-12f);
    out[0] = (e.l[0] - e.l[1]) / l1;            // linearity  (wires, pole shafts)
    out[1] = (e.l[1] - e.l[2]) / l1;            // planarity  (roofs, ground)
    out[2] = e.l[2] / l1;                       // scattering (tree crowns)
    out[3] = m.szz / trace;                     // share of spread that is vertical (walls, poles)
    out[4] = fabsf(e.v1[2]) * out[0];           // vertical main direction (poles), weighted by linearity
    out[5] = sqrtf(e.l[0] + e.l[1] + e.l[2]);   // size of the spread (m)
    out[6] = log1pf(m.n);                       // how many points
}

// Voxel keys: 21 bits each for x, y, z cell index, z lowest. Sorting by key
// groups the voxels of one vertical column together, lowest first.
constexpr int kKeyBits = 21;
constexpr uint64_t kKeyMask = (1ull << kKeyBits) - 1ull;

SL_HD uint64_t pack_key(uint32_t ix, uint32_t iy, uint32_t iz) {
    return (uint64_t(ix & kKeyMask) << (2 * kKeyBits)) | (uint64_t(iy & kKeyMask) << kKeyBits) | uint64_t(iz & kKeyMask);
}
SL_HD uint32_t key_x(uint64_t k) { return uint32_t((k >> (2 * kKeyBits)) & kKeyMask); }
SL_HD uint32_t key_y(uint64_t k) { return uint32_t((k >> kKeyBits) & kKeyMask); }
SL_HD uint32_t key_z(uint64_t k) { return uint32_t(k & kKeyMask); }
SL_HD uint64_t column_of(uint64_t k) { return k >> kKeyBits; }

// Binary search in a sorted key array. Returns index or -1.
SL_HD int find_key(const uint64_t* keys, int n, uint64_t k) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (keys[mid] < k) lo = mid + 1; else hi = mid;
    }
    return (lo < n && keys[lo] == k) ? lo : -1;
}
// First index with keys[i] >= k.
SL_HD int lower_bound_key(const uint64_t* keys, int n, uint64_t k) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (keys[mid] < k) lo = mid + 1; else hi = mid;
    }
    return lo;
}

}  // namespace sagline
