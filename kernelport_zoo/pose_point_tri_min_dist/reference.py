"""Float64 PyTorch reference for batched multi-pose point-to-triangle squared distance."""

import torch


def _pt_tri_dist_sq_f64(p: torch.Tensor, a: torch.Tensor, ab: torch.Tensor, ac: torch.Tensor) -> torch.Tensor:
    """Exact Christer Ericson (RTCD 5.1.5) squared distance from p [..., 1, 3] to (a, ab, ac) [1, K, 3]."""
    b = a + ab
    c = a + ac
    ap = p - a
    d1 = (ab * ap).sum(dim=-1)
    d2 = (ac * ap).sum(dim=-1)

    bp = p - b
    d3 = (ab * bp).sum(dim=-1)
    d4 = (ac * bp).sum(dim=-1)

    cp = p - c
    d5 = (ab * cp).sum(dim=-1)
    d6 = (ac * cp).sum(dim=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Region 1: vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    dist_a = (ap * ap).sum(dim=-1)

    # Region 2: vertex B
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    dist_b = (bp * bp).sum(dim=-1)

    # Region 3: edge AB
    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    den_ab = d1 - d3
    v_ab = torch.where(den_ab > 1.0e-20, d1 / torch.clamp(den_ab, min=1.0e-30), torch.zeros_like(d1))
    diff_ab = ap - v_ab.unsqueeze(-1) * ab
    dist_ab = (diff_ab * diff_ab).sum(dim=-1)

    # Region 4: vertex C
    done3 = m_a | m_b | m_ab
    m_c = (~done3) & (d6 >= 0.0) & (d5 <= d6)
    dist_c = (cp * cp).sum(dim=-1)

    # Region 5: edge AC
    done4 = done3 | m_c
    m_ac = (~done4) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    den_ac = d2 - d6
    w_ac = torch.where(den_ac > 1.0e-20, d2 / torch.clamp(den_ac, min=1.0e-30), torch.zeros_like(d2))
    diff_ac = ap - w_ac.unsqueeze(-1) * ac
    dist_ac = (diff_ac * diff_ac).sum(dim=-1)

    # Region 6: edge BC
    done5 = done4 | m_ac
    m_bc = (~done5) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    den_bc = (d4 - d3) + (d5 - d6)
    w_bc = torch.where(den_bc > 1.0e-20, (d4 - d3) / torch.clamp(den_bc, min=1.0e-30), torch.zeros_like(d4))
    diff_bc = bp - w_bc.unsqueeze(-1) * (c - b)
    dist_bc = (diff_bc * diff_bc).sum(dim=-1)

    # Region 0: interior face
    done6 = done5 | m_bc
    denom = va + vb + vc
    valid_f = denom > 1.0e-20
    inv_d = torch.where(valid_f, 1.0 / torch.clamp(denom, min=1.0e-30), torch.zeros_like(denom))
    v_f = vb * inv_d
    w_f = vc * inv_d
    diff_f = ap - (v_f.unsqueeze(-1) * ab + w_f.unsqueeze(-1) * ac)
    dist_f = torch.where(valid_f, (diff_f * diff_f).sum(dim=-1), dist_a)

    out = torch.where(m_a, dist_a, dist_f)
    out = torch.where(m_b, dist_b, out)
    out = torch.where(m_ab, dist_ab, out)
    out = torch.where(m_c, dist_c, out)
    out = torch.where(m_ac, dist_ac, out)
    out = torch.where(m_bc, dist_bc, out)
    return out


def reference(poses_r, poses_t, pts_a, tri_v0, tri_e1, tri_e2, n_poses, n_pts, n_tris):
    r_mat = poses_r.reshape(n_poses, 3, 3)  # [P, 3, 3]
    # Transform pts_a [M, 3] under each pose -> [P, M, 3]
    p_world = torch.einsum("pij,mj->pmi", r_mat, pts_a) + poses_t.unsqueeze(1)
    q = p_world.reshape(n_poses * n_pts, 1, 3)
    d2 = _pt_tri_dist_sq_f64(q, tri_v0.unsqueeze(0), tri_e1.unsqueeze(0), tri_e2.unsqueeze(0))
    return d2.min(dim=-1).values.reshape(n_poses, n_pts)
