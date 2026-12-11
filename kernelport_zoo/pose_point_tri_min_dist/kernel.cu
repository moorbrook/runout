// CUDA original: batched multi-pose point-to-triangle minimum squared distance (Ericson RTCD 5.1.5).
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float dot3f(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float pt_tri_dist_sq(float3 p, float3 a, float3 ab, float3 ac) {
    float3 b = make_float3(a.x + ab.x, a.y + ab.y, a.z + ab.z);
    float3 c = make_float3(a.x + ac.x, a.y + ac.y, a.z + ac.z);
    float3 ap = make_float3(p.x - a.x, p.y - a.y, p.z - a.z);
    float d1 = dot3f(ab, ap);
    float d2 = dot3f(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot3f(ap, ap);

    float3 bp = make_float3(p.x - b.x, p.y - b.y, p.z - b.z);
    float d3 = dot3f(ab, bp);
    float d4 = dot3f(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot3f(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float denom = d1 - d3;
        float v = (denom > 1.0e-20f) ? (d1 / denom) : 0.0f;
        float3 diff = make_float3(ap.x - v * ab.x, ap.y - v * ab.y, ap.z - v * ab.z);
        return dot3f(diff, diff);
    }

    float3 cp = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
    float d5 = dot3f(ab, cp);
    float d6 = dot3f(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot3f(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float denom = d2 - d6;
        float w = (denom > 1.0e-20f) ? (d2 / denom) : 0.0f;
        float3 diff = make_float3(ap.x - w * ac.x, ap.y - w * ac.y, ap.z - w * ac.z);
        return dot3f(diff, diff);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float denom = (d4 - d3) + (d5 - d6);
        float w = (denom > 1.0e-20f) ? ((d4 - d3) / denom) : 0.0f;
        float3 bc = make_float3(c.x - b.x, c.y - b.y, c.z - b.z);
        float3 diff = make_float3(bp.x - w * bc.x, bp.y - w * bc.y, bp.z - w * bc.z);
        return dot3f(diff, diff);
    }

    float denom = va + vb + vc;
    if (denom > 1.0e-20f) {
        float inv_d = 1.0f / denom;
        float v = vb * inv_d;
        float w = vc * inv_d;
        float3 diff = make_float3(
            ap.x - (v * ab.x + w * ac.x),
            ap.y - (v * ab.y + w * ac.y),
            ap.z - (v * ab.z + w * ac.z)
        );
        return dot3f(diff, diff);
    }
    return dot3f(ap, ap);
}

extern "C" __global__ void pose_point_tri_min_dist(
    const float* __restrict__ poses_r,
    const float* __restrict__ poses_t,
    const float* __restrict__ pts_a,
    const float* __restrict__ tri_v0,
    const float* __restrict__ tri_e1,
    const float* __restrict__ tri_e2,
    float* __restrict__ out_d2,
    int n_poses,
    int n_pts,
    int n_tris
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_poses * n_pts;
    if (idx >= total) return;

    int p_i = idx / n_pts;
    int m_i = idx % n_pts;

    const float* R = poses_r + p_i * 9;
    const float* T = poses_t + p_i * 3;
    float ax = pts_a[m_i * 3 + 0];
    float ay = pts_a[m_i * 3 + 1];
    float az = pts_a[m_i * 3 + 2];

    float3 p = make_float3(
        R[0] * ax + R[1] * ay + R[2] * az + T[0],
        R[3] * ax + R[4] * ay + R[5] * az + T[1],
        R[6] * ax + R[7] * ay + R[8] * az + T[2]
    );

    float best = 1.0e30f;
    for (int k = 0; k < n_tris; ++k) {
        float3 v0 = make_float3(tri_v0[k * 3 + 0], tri_v0[k * 3 + 1], tri_v0[k * 3 + 2]);
        float3 e1 = make_float3(tri_e1[k * 3 + 0], tri_e1[k * 3 + 1], tri_e1[k * 3 + 2]);
        float3 e2 = make_float3(tri_e2[k * 3 + 0], tri_e2[k * 3 + 1], tri_e2[k * 3 + 2]);
        float d2 = pt_tri_dist_sq(p, v0, e1, e2);
        if (d2 < best) best = d2;
    }
    out_d2[idx] = best;
}
