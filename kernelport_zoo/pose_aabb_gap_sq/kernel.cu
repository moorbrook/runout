// CUDA original: batched rotated-OBB-to-AABB squared separation gap across P poses x N BVH nodes.
#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void pose_aabb_gap_sq(
    const float* __restrict__ poses_r,
    const float* __restrict__ poses_t,
    const float* __restrict__ box_center,
    const float* __restrict__ box_half,
    const float* __restrict__ target_lo,
    const float* __restrict__ target_hi,
    float* __restrict__ out_gap_sq,
    int n_poses,
    int n_boxes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_poses * n_boxes;
    if (idx >= total) return;

    int p_i = idx / n_boxes;
    int b_i = idx % n_boxes;

    const float* R = poses_r + p_i * 9;
    const float* T = poses_t + p_i * 3;
    float cx = box_center[b_i * 3 + 0];
    float cy = box_center[b_i * 3 + 1];
    float cz = box_center[b_i * 3 + 2];
    float hx = fabsf(box_half[b_i * 3 + 0]);
    float hy = fabsf(box_half[b_i * 3 + 1]);
    float hz = fabsf(box_half[b_i * 3 + 2]);

    float rx = R[0] * cx + R[1] * cy + R[2] * cz + T[0];
    float ry = R[3] * cx + R[4] * cy + R[5] * cz + T[1];
    float rz = R[6] * cx + R[7] * cy + R[8] * cz + T[2];

    float ex = fabsf(R[0]) * hx + fabsf(R[1]) * hy + fabsf(R[2]) * hz;
    float ey = fabsf(R[3]) * hx + fabsf(R[4]) * hy + fabsf(R[5]) * hz;
    float ez = fabsf(R[6]) * hx + fabsf(R[7]) * hy + fabsf(R[8]) * hz;

    float alo_x = rx - ex, ahi_x = rx + ex;
    float alo_y = ry - ey, ahi_y = ry + ey;
    float alo_z = rz - ez, ahi_z = rz + ez;

    float tlo_x = fminf(target_lo[b_i * 3 + 0], target_hi[b_i * 3 + 0]);
    float thi_x = fmaxf(target_lo[b_i * 3 + 0], target_hi[b_i * 3 + 0]);
    float tlo_y = fminf(target_lo[b_i * 3 + 1], target_hi[b_i * 3 + 1]);
    float thi_y = fmaxf(target_lo[b_i * 3 + 1], target_hi[b_i * 3 + 1]);
    float tlo_z = fminf(target_lo[b_i * 3 + 2], target_hi[b_i * 3 + 2]);
    float thi_z = fmaxf(target_lo[b_i * 3 + 2], target_hi[b_i * 3 + 2]);

    float dx = fmaxf(0.0f, fmaxf(alo_x - thi_x, tlo_x - ahi_x));
    float dy = fmaxf(0.0f, fmaxf(alo_y - thi_y, tlo_y - ahi_y));
    float dz = fmaxf(0.0f, fmaxf(alo_z - thi_z, tlo_z - ahi_z));
    out_gap_sq[idx] = dx * dx + dy * dy + dz * dz;
}
