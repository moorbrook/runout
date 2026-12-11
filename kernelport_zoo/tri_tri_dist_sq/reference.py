"""Float64 PyTorch reference for separated 3D triangle-to-triangle squared distance."""

import torch


def _pt_tri_d2(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    da = (ap * ap).sum(-1)
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    db = (bp * bp).sum(-1)
    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = torch.where(d1 - d3 > 1e-20, d1 / torch.clamp(d1 - d3, min=1e-30), torch.zeros_like(d1))
    dab = ((ap - v_ab.unsqueeze(-1) * ab) ** 2).sum(-1)

    d3_m = m_a | m_b | m_ab
    m_c = (~d3_m) & (d6 >= 0.0) & (d5 <= d6)
    dc = (cp * cp).sum(-1)
    d4_m = d3_m | m_c
    m_ac = (~d4_m) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = torch.where(d2 - d6 > 1e-20, d2 / torch.clamp(d2 - d6, min=1e-30), torch.zeros_like(d2))
    dac = ((ap - w_ac.unsqueeze(-1) * ac) ** 2).sum(-1)

    d5_m = d4_m | m_ac
    m_bc = (~d5_m) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    den_bc = (d4 - d3) + (d5 - d6)
    w_bc = torch.where(den_bc > 1e-20, (d4 - d3) / torch.clamp(den_bc, min=1e-30), torch.zeros_like(d4))
    dbc = ((bp - w_bc.unsqueeze(-1) * (c - b)) ** 2).sum(-1)

    den = va + vb + vc
    ok_f = den > 1e-20
    inv = torch.where(ok_f, 1.0 / torch.clamp(den, min=1e-30), torch.zeros_like(den))
    df = torch.where(ok_f, ((ap - ((vb * inv).unsqueeze(-1) * ab + (vc * inv).unsqueeze(-1) * ac)) ** 2).sum(-1), da)

    out = torch.where(m_a, da, df)
    out = torch.where(m_b, db, out)
    out = torch.where(m_ab, dab, out)
    out = torch.where(m_c, dc, out)
    out = torch.where(m_ac, dac, out)
    out = torch.where(m_bc, dbc, out)
    return out


def _seg_seg_d2(p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)

    ag = a > 1e-20
    eg = e > 1e-20
    denom = a * e - b * b
    ok_d = ag & eg & (denom > 1e-12 * a * e)
    s = torch.where(ok_d, torch.clamp((b * f - c * e) / torch.clamp(denom, min=1e-30), 0.0, 1.0), torch.zeros_like(a))
    t = torch.where(eg, (b * s + f) / torch.clamp(e, min=1e-30), torch.zeros_like(e))

    s_t0 = torch.where(ag, torch.clamp(-c / torch.clamp(a, min=1e-30), 0.0, 1.0), torch.zeros_like(a))
    s_t1 = torch.where(ag, torch.clamp((b - c) / torch.clamp(a, min=1e-30), 0.0, 1.0), torch.zeros_like(a))
    s = torch.where(t < 0.0, s_t0, torch.where(t > 1.0, s_t1, s))
    t = torch.where(eg, torch.clamp(t, 0.0, 1.0), torch.zeros_like(e))
    s = torch.where(~ag, torch.zeros_like(a), torch.where(~eg, s_t0, s))

    df = r + s.unsqueeze(-1) * d1 - t.unsqueeze(-1) * d2
    return (df * df).sum(-1)


def reference(ta, tb, n_pairs):
    a = ta.reshape(n_pairs, 3, 3)
    b = tb.reshape(n_pairs, 3, 3)
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]

    vals = [
        _pt_tri_d2(a0, b0, b1, b2),
        _pt_tri_d2(a1, b0, b1, b2),
        _pt_tri_d2(a2, b0, b1, b2),
        _pt_tri_d2(b0, a0, a1, a2),
        _pt_tri_d2(b1, a0, a1, a2),
        _pt_tri_d2(b2, a0, a1, a2),
        _seg_seg_d2(a0, a1, b0, b1),
        _seg_seg_d2(a0, a1, b1, b2),
        _seg_seg_d2(a0, a1, b2, b0),
        _seg_seg_d2(a1, a2, b0, b1),
        _seg_seg_d2(a1, a2, b1, b2),
        _seg_seg_d2(a1, a2, b2, b0),
        _seg_seg_d2(a2, a0, b0, b1),
        _seg_seg_d2(a2, a0, b1, b2),
        _seg_seg_d2(a2, a0, b2, b0),
    ]
    return torch.stack(vals, dim=0).min(dim=0).values
