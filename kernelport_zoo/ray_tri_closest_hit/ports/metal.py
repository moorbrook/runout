"""Metal (MLX) port of division-free ray_tri_closest_hit with threadgroup shared-memory tiling."""

SOURCE = """
    threadgroup float3 sh_v0[128];
    threadgroup float3 sh_e1[128];
    threadgroup float3 sh_e2[128];

    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint R = uint(n_rays[0]);
    uint K = uint(n_tris[0]);
    float t_lim = max_t[0];
    bool active = (gid < R);

    float3 o = float3(0.0f);
    float3 d = float3(0.0f, 0.0f, 1.0f);
    if (active) {
        uint ro = gid * 3;
        o = float3(ray_o[ro + 0], ray_o[ro + 1], ray_o[ro + 2]);
        d = float3(ray_d[ro + 0], ray_d[ro + 1], ray_d[ro + 2]);
    }

    float best_t = t_lim;
    int hits = 0;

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
                float3 v0 = sh_v0[j];
                float3 e1 = sh_e1[j];
                float3 e2 = sh_e2[j];
                float3 h = metal::cross(d, e2);
                float det = metal::dot(e1, h);
                float abs_det = metal::abs(det);
                if (abs_det > 1.0e-12f) {
                    float sgn = (det > 0.0f) ? 1.0f : -1.0f;
                    float3 s = o - v0;
                    float u_num = metal::dot(s, h) * sgn;
                    if (u_num >= 0.0f && u_num <= abs_det) {
                        float3 q = metal::cross(s, e1);
                        float v_num = metal::dot(d, q) * sgn;
                        if (v_num >= 0.0f && (u_num + v_num) <= abs_det) {
                            float t = metal::dot(e2, q) / det;
                            if (t > 1.0e-4f && t < t_lim) {
                                hits += 1;
                                best_t = metal::min(best_t, t);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        out_t[gid] = best_t;
        out_hits[gid] = hits;
    }
"""

THREADGROUP = (128, 1, 1)


def grid(n_rays):
    n_groups = (int(n_rays) + 127) // 128
    return (n_groups * 128, 1, 1)
