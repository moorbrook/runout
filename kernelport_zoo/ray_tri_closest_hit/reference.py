"""Float64 PyTorch reference for division-free Moller-Trumbore closest ray-triangle hit & count."""

import torch


def reference(ray_o, ray_d, tri_v0, tri_e1, tri_e2, n_rays, n_tris, max_t):
    best_t = torch.full((n_rays,), float(max_t), dtype=torch.float64)
    hits = torch.zeros((n_rays,), dtype=torch.int32)

    chunk = 128
    o = ray_o.unsqueeze(1)
    d = ray_d.unsqueeze(1)
    for k0 in range(0, n_tris, chunk):
        k1 = min(n_tris, k0 + chunk)
        v0 = tri_v0[k0:k1].unsqueeze(0)
        e1 = tri_e1[k0:k1].unsqueeze(0)
        e2 = tri_e2[k0:k1].unsqueeze(0)

        h = torch.cross(d.expand(-1, k1 - k0, -1), e2.expand(n_rays, -1, -1), dim=-1)
        det = (e1 * h).sum(dim=-1)
        abs_det = det.abs()
        ok_det = abs_det > 1.0e-12
        sgn = torch.where(det > 0.0, torch.ones_like(det), -torch.ones_like(det))
        s = o - v0
        u_num = (s * h).sum(dim=-1) * sgn
        q = torch.cross(s, e1.expand(n_rays, -1, -1), dim=-1)
        v_num = (d * q).sum(dim=-1) * sgn
        safe_det = torch.where(ok_det, det, torch.ones_like(det))
        t = (e2 * q).sum(dim=-1) / safe_det

        hit = (
            ok_det
            & (u_num >= 0.0)
            & (u_num <= abs_det)
            & (v_num >= 0.0)
            & ((u_num + v_num) <= abs_det)
            & (t > 1.0e-4)
            & (t < float(max_t))
        )
        hits = hits + hit.sum(dim=-1).to(torch.int32)
        t_cand = torch.where(hit, t, torch.full_like(t, float(max_t)))
        best_t = torch.minimum(best_t, t_cand.min(dim=-1).values)

    return {"out_t": best_t, "out_hits": hits}
