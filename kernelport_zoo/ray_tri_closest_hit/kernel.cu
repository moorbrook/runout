// CUDA original: division-free Moller-Trumbore closest ray-triangle hit distance & intersection count.
#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void ray_tri_closest_hit(
    const float* __restrict__ ray_o,
    const float* __restrict__ ray_d,
    const float* __restrict__ tri_v0,
    const float* __restrict__ tri_e1,
    const float* __restrict__ tri_e2,
    float* __restrict__ out_t,
    int* __restrict__ out_hits,
    int n_rays,
    int n_tris,
    float max_t
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rays) return;

    float ox = ray_o[r * 3 + 0];
    float oy = ray_o[r * 3 + 1];
    float oz = ray_o[r * 3 + 2];
    float dx = ray_d[r * 3 + 0];
    float dy = ray_d[r * 3 + 1];
    float dz = ray_d[r * 3 + 2];

    float best_t = max_t;
    int hits = 0;

    for (int k = 0; k < n_tris; ++k) {
        float v0x = tri_v0[k * 3 + 0], v0y = tri_v0[k * 3 + 1], v0z = tri_v0[k * 3 + 2];
        float e1x = tri_e1[k * 3 + 0], e1y = tri_e1[k * 3 + 1], e1z = tri_e1[k * 3 + 2];
        float e2x = tri_e2[k * 3 + 0], e2y = tri_e2[k * 3 + 1], e2z = tri_e2[k * 3 + 2];

        float hx = dy * e2z - dz * e2y;
        float hy = dz * e2x - dx * e2z;
        float hz = dx * e2y - dy * e2x;
        float det = e1x * hx + e1y * hy + e1z * hz;
        float abs_det = fabsf(det);
        if (abs_det > 1.0e-12f) {
            float sgn = (det > 0.0f) ? 1.0f : -1.0f;
            float sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
            float u_num = (sx * hx + sy * hy + sz * hz) * sgn;
            if (u_num >= 0.0f && u_num <= abs_det) {
                float qx = sy * e1z - sz * e1y;
                float qy = sz * e1x - sx * e1z;
                float qz = sx * e1y - sy * e1x;
                float v_num = (dx * qx + dy * qy + dz * qz) * sgn;
                if (v_num >= 0.0f && (u_num + v_num) <= abs_det) {
                    float t = (e2x * qx + e2y * qy + e2z * qz) / det;
                    if (t > 1.0e-4f && t < max_t) {
                        hits += 1;
                        if (t < best_t) best_t = t;
                    }
                }
            }
        }
    }
    out_t[r] = best_t;
    out_hits[r] = hits;
}
