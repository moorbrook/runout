"""Float64 PyTorch reference for batched rotated-OBB-to-AABB squared separation gap."""

import torch


def reference(poses_r, poses_t, box_center, box_half, target_lo, target_hi, n_poses, n_boxes):
    r_mat = poses_r.reshape(n_poses, 3, 3)
    abs_r = r_mat.abs()
    h = box_half.abs()

    c_rot = torch.einsum("pij,bj->pbi", r_mat, box_center) + poses_t.unsqueeze(1)
    h_rot = torch.einsum("pij,bj->pbi", abs_r, h)
    alo = c_rot - h_rot
    ahi = c_rot + h_rot

    tlo = torch.minimum(target_lo, target_hi).unsqueeze(0)
    thi = torch.maximum(target_lo, target_hi).unsqueeze(0)

    d = torch.clamp(torch.maximum(alo - thi, tlo - ahi), min=0.0)
    return (d * d).sum(dim=-1)
