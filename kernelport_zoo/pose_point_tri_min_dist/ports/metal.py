"""Metal (MLX) port of pose_point_tri_min_dist with threadgroup shared-memory triangle tiling."""

HEADER = """
inline float pt_tri_dist_sq_metal(float3 p, float3 a, float3 ab, float3 ac) {
    float3 b = a + ab;
    float3 c = a + ac;
    float3 ap = p - a;
    float d1 = metal::dot(ab, ap);
    float d2 = metal::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return metal::dot(ap, ap);

    float3 bp = p - b;
    float d3 = metal::dot(ab, bp);
    float d4 = metal::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return metal::dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float denom = d1 - d3;
        float v = (denom > 1.0e-20f) ? (d1 / denom) : 0.0f;
        float3 diff = ap - v * ab;
        return metal::dot(diff, diff);
    }

    float3 cp = p - c;
    float d5 = metal::dot(ab, cp);
    float d6 = metal::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return metal::dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float denom = d2 - d6;
        float w = (denom > 1.0e-20f) ? (d2 / denom) : 0.0f;
        float3 diff = ap - w * ac;
        return metal::dot(diff, diff);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float denom = (d4 - d3) + (d5 - d6);
        float w = (denom > 1.0e-20f) ? ((d4 - d3) / denom) : 0.0f;
        float3 diff = bp - w * (c - b);
        return metal::dot(diff, diff);
    }

    float denom = va + vb + vc;
    if (denom > 1.0e-20f) {
        float inv_d = 1.0f / denom;
        float v = vb * inv_d;
        float w = vc * inv_d;
        float3 diff = ap - (v * ab + w * ac);
        return metal::dot(diff, diff);
    }
    return metal::dot(ap, ap);
}
"""

# Every thread stays alive across threadgroup_barrier (MSL rule: never early-return before barrier).
SOURCE = """
    threadgroup float3 sh_v0[128];
    threadgroup float3 sh_e1[128];
    threadgroup float3 sh_e2[128];

    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint P = uint(n_poses[0]);
    uint M = uint(n_pts[0]);
    uint K = uint(n_tris[0]);
    uint total = P * M;
    bool active = (gid < total);

    float3 p = float3(0.0f);
    if (active) {
        uint p_i = gid / M;
        uint m_i = gid % M;
        uint r_off = p_i * 9;
        uint t_off = p_i * 3;
        uint a_off = m_i * 3;
        float ax = pts_a[a_off + 0];
        float ay = pts_a[a_off + 1];
        float az = pts_a[a_off + 2];
        p = float3(
            poses_r[r_off + 0] * ax + poses_r[r_off + 1] * ay + poses_r[r_off + 2] * az + poses_t[t_off + 0],
            poses_r[r_off + 3] * ax + poses_r[r_off + 4] * ay + poses_r[r_off + 5] * az + poses_t[t_off + 1],
            poses_r[r_off + 6] * ax + poses_r[r_off + 7] * ay + poses_r[r_off + 8] * az + poses_t[t_off + 2]
        );
    }

    float best = 1.0e30f;
    for (uint base = 0; base < K; base += 128) {
        uint k = base + tid;
        if (k < K) {
            uint ko = k * 3;
            sh_v0[tid] = float3(tri_v0[ko + 0], tri_v0[ko + 1], tri_v0[ko + 2]);
            sh_e1[tid] = float3(tri_e1[ko + 0], tri_e1[ko + 1], tri_e1[ko + 2]);
            sh_e2[tid] = float3(tri_e2[ko + 0], tri_e2[ko + 1], tri_e2[ko + 2]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint tile_len = metal::min(128u, K - base);
            for (uint j = 0; j < tile_len; ++j) {
                float d2 = pt_tri_dist_sq_metal(p, sh_v0[j], sh_e1[j], sh_e2[j]);
                best = metal::min(best, d2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        out_d2[gid] = best;
    }
"""

THREADGROUP = (128, 1, 1)


def grid(n_poses, n_pts):
    total = int(n_poses) * int(n_pts)
    n_groups = (total + 127) // 128
    return (n_groups * 128, 1, 1)
