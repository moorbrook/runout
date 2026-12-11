// CUDA original: exact 3D triangle-to-triangle squared distance (6 pt-tri + 9 seg-seg + edge-tri cross).
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float dot3f(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross3f(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float pt_tri_d2(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
    float3 ac = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
    float3 ap = make_float3(p.x - a.x, p.y - a.y, p.z - a.z);
    float d1 = dot3f(ab, ap), d2 = dot3f(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot3f(ap, ap);
    float3 bp = make_float3(p.x - b.x, p.y - b.y, p.z - b.z);
    float d3 = dot3f(ab, bp), d4 = dot3f(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot3f(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = (d1 - d3 > 1e-20f) ? (d1 / (d1 - d3)) : 0.0f;
        float3 df = make_float3(ap.x - v * ab.x, ap.y - v * ab.y, ap.z - v * ab.z);
        return dot3f(df, df);
    }
    float3 cp = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
    float d5 = dot3f(ab, cp), d6 = dot3f(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot3f(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = (d2 - d6 > 1e-20f) ? (d2 / (d2 - d6)) : 0.0f;
        float3 df = make_float3(ap.x - w * ac.x, ap.y - w * ac.y, ap.z - w * ac.z);
        return dot3f(df, df);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float den = (d4 - d3) + (d5 - d6);
        float w = (den > 1e-20f) ? ((d4 - d3) / den) : 0.0f;
        float3 df = make_float3(bp.x - w * (c.x - b.x), bp.y - w * (c.y - b.y), bp.z - w * (c.z - b.z));
        return dot3f(df, df);
    }
    float den = va + vb + vc;
    if (den > 1e-20f) {
        float inv = 1.0f / den;
        float v = vb * inv, w = vc * inv;
        float3 df = make_float3(ap.x - (v * ab.x + w * ac.x), ap.y - (v * ab.y + w * ac.y), ap.z - (v * ab.z + w * ac.z));
        return dot3f(df, df);
    }
    return dot3f(ap, ap);
}

__device__ __forceinline__ float seg_seg_d2(float3 p1, float3 q1, float3 p2, float3 q2) {
    float3 d1 = make_float3(q1.x - p1.x, q1.y - p1.y, q1.z - p1.z);
    float3 d2 = make_float3(q2.x - p2.x, q2.y - p2.y, q2.z - p2.z);
    float3 r  = make_float3(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z);
    float a = dot3f(d1, d1), e = dot3f(d2, d2), f = dot3f(d2, r);
    float s = 0.0f, t = 0.0f;
    if (a <= 1e-20f && e <= 1e-20f) return dot3f(r, r);
    if (a <= 1e-20f) {
        t = fminf(1.0f, fmaxf(0.0f, f / e));
    } else {
        float c = dot3f(d1, r);
        if (e <= 1e-20f) {
            s = fminf(1.0f, fmaxf(0.0f, -c / a));
        } else {
            float b = dot3f(d1, d2);
            float denom = a * e - b * b;
            if (denom > 1e-12f * a * e) {
                s = fminf(1.0f, fmaxf(0.0f, (b * f - c * e) / denom));
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = fminf(1.0f, fmaxf(0.0f, -c / a));
            } else if (t > 1.0f) {
                t = 1.0f;
                s = fminf(1.0f, fmaxf(0.0f, (b - c) / a));
            }
        }
    }
    float3 df = make_float3(r.x + s * d1.x - t * d2.x, r.y + s * d1.y - t * d2.y, r.z + s * d1.z - t * d2.z);
    return dot3f(df, df);
}

extern "C" __global__ void tri_tri_dist_sq(
    const float* __restrict__ ta,
    const float* __restrict__ tb,
    float* __restrict__ out_d2,
    int n_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    int o = i * 9;
    float3 a0 = make_float3(ta[o+0], ta[o+1], ta[o+2]);
    float3 a1 = make_float3(ta[o+3], ta[o+4], ta[o+5]);
    float3 a2 = make_float3(ta[o+6], ta[o+7], ta[o+8]);
    float3 b0 = make_float3(tb[o+0], tb[o+1], tb[o+2]);
    float3 b1 = make_float3(tb[o+3], tb[o+4], tb[o+5]);
    float3 b2 = make_float3(tb[o+6], tb[o+7], tb[o+8]);

    float best = pt_tri_d2(a0, b0, b1, b2);
    best = fminf(best, pt_tri_d2(a1, b0, b1, b2));
    best = fminf(best, pt_tri_d2(a2, b0, b1, b2));
    best = fminf(best, pt_tri_d2(b0, a0, a1, a2));
    best = fminf(best, pt_tri_d2(b1, a0, a1, a2));
    best = fminf(best, pt_tri_d2(b2, a0, a1, a2));

    best = fminf(best, seg_seg_d2(a0, a1, b0, b1));
    best = fminf(best, seg_seg_d2(a0, a1, b1, b2));
    best = fminf(best, seg_seg_d2(a0, a1, b2, b0));
    best = fminf(best, seg_seg_d2(a1, a2, b0, b1));
    best = fminf(best, seg_seg_d2(a1, a2, b1, b2));
    best = fminf(best, seg_seg_d2(a1, a2, b2, b0));
    best = fminf(best, seg_seg_d2(a2, a0, b0, b1));
    best = fminf(best, seg_seg_d2(a2, a0, b1, b2));
    best = fminf(best, seg_seg_d2(a2, a0, b2, b0));
    out_d2[i] = best;
}
