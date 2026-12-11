"""Metal (MLX) port of tri_tri_dist_sq: exact 3D triangle-to-triangle squared distance."""

HEADER = """
inline float pt_tri_d2_m(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = metal::dot(ab, ap), d2 = metal::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return metal::dot(ap, ap);
    float3 bp = p - b;
    float d3 = metal::dot(ab, bp), d4 = metal::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return metal::dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = (d1 - d3 > 1e-20f) ? (d1 / (d1 - d3)) : 0.0f;
        float3 df = ap - v * ab;
        return metal::dot(df, df);
    }
    float3 cp = p - c;
    float d5 = metal::dot(ab, cp), d6 = metal::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return metal::dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = (d2 - d6 > 1e-20f) ? (d2 / (d2 - d6)) : 0.0f;
        float3 df = ap - w * ac;
        return metal::dot(df, df);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float den = (d4 - d3) + (d5 - d6);
        float w = (den > 1e-20f) ? ((d4 - d3) / den) : 0.0f;
        float3 df = bp - w * (c - b);
        return metal::dot(df, df);
    }
    float den = va + vb + vc;
    if (den > 1e-20f) {
        float inv = 1.0f / den;
        float3 df = ap - ((vb * inv) * ab + (vc * inv) * ac);
        return metal::dot(df, df);
    }
    return metal::dot(ap, ap);
}

inline float seg_seg_d2_m(float3 p1, float3 q1, float3 p2, float3 q2) {
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r  = p1 - p2;
    float a = metal::dot(d1, d1), e = metal::dot(d2, d2), f = metal::dot(d2, r);
    float s = 0.0f, t = 0.0f;
    if (a <= 1e-20f && e <= 1e-20f) return metal::dot(r, r);
    if (a <= 1e-20f) {
        t = metal::clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = metal::dot(d1, r);
        if (e <= 1e-20f) {
            s = metal::clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = metal::dot(d1, d2);
            float denom = a * e - b * b;
            if (denom > 1e-12f * a * e) {
                s = metal::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = metal::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = metal::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    float3 df = r + s * d1 - t * d2;
    return metal::dot(df, df);
}
"""

SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i < uint(n_pairs[0])) {
        uint o = i * 9;
        float3 a0 = float3(ta[o+0], ta[o+1], ta[o+2]);
        float3 a1 = float3(ta[o+3], ta[o+4], ta[o+5]);
        float3 a2 = float3(ta[o+6], ta[o+7], ta[o+8]);
        float3 b0 = float3(tb[o+0], tb[o+1], tb[o+2]);
        float3 b1 = float3(tb[o+3], tb[o+4], tb[o+5]);
        float3 b2 = float3(tb[o+6], tb[o+7], tb[o+8]);

        float best = pt_tri_d2_m(a0, b0, b1, b2);
        best = metal::min(best, pt_tri_d2_m(a1, b0, b1, b2));
        best = metal::min(best, pt_tri_d2_m(a2, b0, b1, b2));
        best = metal::min(best, pt_tri_d2_m(b0, a0, a1, a2));
        best = metal::min(best, pt_tri_d2_m(b1, a0, a1, a2));
        best = metal::min(best, pt_tri_d2_m(b2, a0, a1, a2));

        best = metal::min(best, seg_seg_d2_m(a0, a1, b0, b1));
        best = metal::min(best, seg_seg_d2_m(a0, a1, b1, b2));
        best = metal::min(best, seg_seg_d2_m(a0, a1, b2, b0));
        best = metal::min(best, seg_seg_d2_m(a1, a2, b0, b1));
        best = metal::min(best, seg_seg_d2_m(a1, a2, b1, b2));
        best = metal::min(best, seg_seg_d2_m(a1, a2, b2, b0));
        best = metal::min(best, seg_seg_d2_m(a2, a0, b0, b1));
        best = metal::min(best, seg_seg_d2_m(a2, a0, b1, b2));
        best = metal::min(best, seg_seg_d2_m(a2, a0, b2, b0));
        out_d2[i] = best;
    }
"""

THREADGROUP = (256, 1, 1)


def grid(n_pairs):
    return (int(n_pairs), 1, 1)
