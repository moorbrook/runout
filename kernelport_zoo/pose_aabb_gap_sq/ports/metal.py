"""Metal (MLX) port of pose_aabb_gap_sq: rotated OBB vs target AABB squared separation gap."""

SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint P = uint(n_poses[0]);
    uint B = uint(n_boxes[0]);
    if (idx < P * B) {
        uint p_i = idx / B;
        uint b_i = idx % B;
        uint ro = p_i * 9;
        uint to = p_i * 3;
        uint bo = b_i * 3;

        float r0 = poses_r[ro + 0], r1 = poses_r[ro + 1], r2 = poses_r[ro + 2];
        float r3 = poses_r[ro + 3], r4 = poses_r[ro + 4], r5 = poses_r[ro + 5];
        float r6 = poses_r[ro + 6], r7 = poses_r[ro + 7], r8 = poses_r[ro + 8];

        float cx = box_center[bo + 0], cy = box_center[bo + 1], cz = box_center[bo + 2];
        float hx = metal::abs(box_half[bo + 0]);
        float hy = metal::abs(box_half[bo + 1]);
        float hz = metal::abs(box_half[bo + 2]);

        float rx = r0 * cx + r1 * cy + r2 * cz + poses_t[to + 0];
        float ry = r3 * cx + r4 * cy + r5 * cz + poses_t[to + 1];
        float rz = r6 * cx + r7 * cy + r8 * cz + poses_t[to + 2];

        float ex = metal::abs(r0) * hx + metal::abs(r1) * hy + metal::abs(r2) * hz;
        float ey = metal::abs(r3) * hx + metal::abs(r4) * hy + metal::abs(r5) * hz;
        float ez = metal::abs(r6) * hx + metal::abs(r7) * hy + metal::abs(r8) * hz;

        float alo_x = rx - ex, ahi_x = rx + ex;
        float alo_y = ry - ey, ahi_y = ry + ey;
        float alo_z = rz - ez, ahi_z = rz + ez;

        float tlo_x = metal::min(target_lo[bo + 0], target_hi[bo + 0]);
        float thi_x = metal::max(target_lo[bo + 0], target_hi[bo + 0]);
        float tlo_y = metal::min(target_lo[bo + 1], target_hi[bo + 1]);
        float thi_y = metal::max(target_lo[bo + 1], target_hi[bo + 1]);
        float tlo_z = metal::min(target_lo[bo + 2], target_hi[bo + 2]);
        float thi_z = metal::max(target_lo[bo + 2], target_hi[bo + 2]);

        float dx = metal::max(0.0f, metal::max(alo_x - thi_x, tlo_x - ahi_x));
        float dy = metal::max(0.0f, metal::max(alo_y - thi_y, tlo_y - ahi_y));
        float dz = metal::max(0.0f, metal::max(alo_z - thi_z, tlo_z - ahi_z));
        out_gap_sq[idx] = dx * dx + dy * dy + dz * dz;
    }
"""

THREADGROUP = (256, 1, 1)


def grid(n_poses, n_boxes):
    return (int(n_poses) * int(n_boxes), 1, 1)
