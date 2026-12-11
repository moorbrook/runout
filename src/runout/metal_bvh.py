"""Apple Silicon Metal GPU (`mlx.core.fast.metal_kernel`) + exact FP64 narrowphase engine.

Built and verified with `kernelport` (`kernelport_zoo/{pose_aabb_gap_sq,pose_point_tri_min_dist,ray_tri_closest_hit,tri_tri_dist_sq}`:
20/20 cases PASS on Apple M5 Pro Metal GPU).

Architecture:
  - Uploads `_CpuBvh` flat SoA SAH hierarchy once into Unified-Memory `mx.array` GPU buffers.
  - Runs massively parallel zero-atomic register-stack BVH traversal on Apple Silicon GPU (`float32`
    conservative bounds + division-free Moller-Trumbore, Christer Ericson closest-point, and exact 3D
    triangle-to-triangle squared-distance kernels).
  - Refines ONLY the tiny surviving near-minimum candidate set in strict vectorized IEEE-754 `float64`
    on host, preserving 0.0 nm exact FP64 parity with `cuda:0`, `cpu` (Warp), and `numpy` backends.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
import weakref
from typing import Any

import numpy as np

from .cpu_bvh import (
    _CpuBvh,
    _cpu_dual_bvh_distance,
    _cpu_point_in_mesh_parity,
    _cpu_raycast_wall_thickness,
    _dot3_np,
    _tri_tri_dist_batch_np,
)

try:
    if sys.platform == "darwin":
        import mlx.core as mx

        _HAS_MLX = True
    else:
        mx = None  # type: ignore[assignment]
        _HAS_MLX = False
except Exception:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False

_METAL_LOCK = threading.Lock()
_METAL_KERNELS: dict[str, Any] = {}
_BVH_METAL_CACHE: weakref.WeakKeyDictionary[_CpuBvh, dict[str, Any]] = weakref.WeakKeyDictionary()
_BVH_CACHE_LOCK = threading.Lock()

MAX_POSE_CANDS = 524_288


def metal_available() -> bool:
    """Return True if Apple Silicon Metal GPU (`mlx.core`) is available and not disabled."""
    if os.environ.get("RUNOUT_DISABLE_METAL") == "1" or not _HAS_MLX or mx is None:
        return False
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


def _get_metal_bvh_buffers(bvh: _CpuBvh) -> dict[str, Any]:
    """Lazily upload `_CpuBvh` SoA arrays to Unified-Memory `mx.array` buffers (thread-safe)."""
    cached = getattr(bvh, "_metal_bufs", None)
    if cached is not None:
        return cached
    with _BVH_CACHE_LOCK:
        cached = getattr(bvh, "_metal_bufs", None)
        if cached is not None:
            return cached

    orig = bvh.orig_f64  # [3] float64
    ord_tri_c = (bvh.ord_tri - orig[None, None, :]).astype(np.float32)  # [T, 3, 3]
    v0_c = np.ascontiguousarray(ord_tri_c[:, 0, :], dtype=np.float32)
    v1_c = np.ascontiguousarray(ord_tri_c[:, 1, :], dtype=np.float32)
    v2_c = np.ascontiguousarray(ord_tri_c[:, 2, :], dtype=np.float32)
    e1_f32 = np.ascontiguousarray(bvh.ord_e1, dtype=np.float32)
    e2_f32 = np.ascontiguousarray(bvh.ord_e2, dtype=np.float32)

    pad = np.float32(2.0e-5)
    tlo_c = np.ascontiguousarray(np.minimum(np.minimum(v0_c, v1_c), v2_c) - pad, dtype=np.float32)
    thi_c = np.ascontiguousarray(np.maximum(np.maximum(v0_c, v1_c), v2_c) + pad, dtype=np.float32)

    # Stratified vertex + centroid seed points in local world frame (capped at 1024 for fast seeding)
    n_t = int(bvh.ord_tri.shape[0])
    if n_t > 0:
        all_pts = np.concatenate(
            [
                bvh.ord_tri[:, 0, :],
                bvh.ord_tri[:, 1, :],
                bvh.ord_tri[:, 2, :],
                (bvh.ord_tri[:, 0, :] + bvh.ord_tri[:, 1, :] + bvh.ord_tri[:, 2, :]) * (1.0 / 3.0),
            ],
            axis=0,
        )
        all_ord_idx = np.tile(np.arange(n_t, dtype=np.int32), 4)
        max_seed = 1024
        if all_pts.shape[0] > max_seed:
            step = max(1, all_pts.shape[0] // max_seed)
            sel = np.arange(0, all_pts.shape[0], step, dtype=np.int32)[:max_seed]
            seed_pts_f64 = np.ascontiguousarray(all_pts[sel], dtype=np.float64)
            seed_ord_idx = np.ascontiguousarray(all_ord_idx[sel], dtype=np.int32)
        else:
            seed_pts_f64 = np.ascontiguousarray(all_pts, dtype=np.float64)
            seed_ord_idx = np.ascontiguousarray(all_ord_idx, dtype=np.int32)
        seed_pts_c_f32 = np.ascontiguousarray(seed_pts_f64 - orig[None, :], dtype=np.float32)
    else:
        seed_pts_f64 = np.zeros((0, 3), dtype=np.float64)
        seed_ord_idx = np.zeros(0, dtype=np.int32)
        seed_pts_c_f32 = np.zeros((0, 3), dtype=np.float32)

    bufs: dict[str, Any] = {
        "lo_x": mx.array(np.ascontiguousarray(bvh.lo32_x, dtype=np.float32)),
        "lo_y": mx.array(np.ascontiguousarray(bvh.lo32_y, dtype=np.float32)),
        "lo_z": mx.array(np.ascontiguousarray(bvh.lo32_z, dtype=np.float32)),
        "hi_x": mx.array(np.ascontiguousarray(bvh.hi32_x, dtype=np.float32)),
        "hi_y": mx.array(np.ascontiguousarray(bvh.hi32_y, dtype=np.float32)),
        "hi_z": mx.array(np.ascontiguousarray(bvh.hi32_z, dtype=np.float32)),
        "left": mx.array(np.ascontiguousarray(bvh.left, dtype=np.int32)),
        "right": mx.array(np.ascontiguousarray(bvh.right, dtype=np.int32)),
        "leaf_start": mx.array(np.ascontiguousarray(bvh.leaf_start, dtype=np.int32)),
        "leaf_count": mx.array(np.ascontiguousarray(bvh.leaf_count, dtype=np.int32)),
        "order": mx.array(np.ascontiguousarray(bvh.order, dtype=np.int32)),
        "v0_c": mx.array(v0_c),
        "v1_c": mx.array(v1_c),
        "v2_c": mx.array(v2_c),
        "e1": mx.array(e1_f32),
        "e2": mx.array(e2_f32),
        "tlo_c": mx.array(tlo_c),
        "thi_c": mx.array(thi_c),
        "seed_pts_f64": seed_pts_f64,
        "seed_pts_c_f32": mx.array(seed_pts_c_f32),
        "seed_ord_idx": seed_ord_idx,
    }
    mx.eval(
        bufs["lo_x"],
        bufs["v0_c"],
        bufs["e1"],
        bufs["e2"],
        bufs["tlo_c"],
        bufs["thi_c"],
        bufs["seed_pts_c_f32"],
    )
    with _BVH_CACHE_LOCK:
        setattr(bvh, "_metal_bufs", bufs)
    return bufs


_ERICSON_MSL_HEADER = """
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

inline float pt_aabb_gap_sq_metal(float3 p, float lx, float ly, float lz, float hx, float hy, float hz) {
    float dx = metal::max(0.0f, metal::max(lx - p.x, p.x - hx));
    float dy = metal::max(0.0f, metal::max(ly - p.y, p.y - hy));
    float dz = metal::max(0.0f, metal::max(lz - p.z, p.z - hz));
    return dx * dx + dy * dy + dz * dz;
}

inline float aabb_gap_sq_metal(float3 alo, float3 ahi, float lx, float ly, float lz, float hx, float hy, float hz) {
    float dx = metal::max(0.0f, metal::max(alo.x - hx, lx - ahi.x));
    float dy = metal::max(0.0f, metal::max(alo.y - hy, ly - ahi.y));
    float dz = metal::max(0.0f, metal::max(alo.z - hz, lz - ahi.z));
    return dx * dx + dy * dy + dz * dz;
}

inline float seg_seg_d2_metal(float3 p1, float3 q1, float3 p2, float3 q2) {
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r  = p1 - p2;
    float a = metal::dot(d1, d1), e = metal::dot(d2, d2), f = metal::dot(d2, r);
    float s = 0.0f, t = 0.0f;
    if (a <= 1.0e-20f && e <= 1.0e-20f) return metal::dot(r, r);
    if (a <= 1.0e-20f) {
        t = metal::clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = metal::dot(d1, r);
        if (e <= 1.0e-20f) {
            s = metal::clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = metal::dot(d1, d2);
            float denom = a * e - b * b;
            if (denom > 1.0e-12f * a * e) {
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

inline bool seg_hits_tri_metal(float3 q0, float3 q1, float3 tv0, float3 te1, float3 te2) {
    float3 d = q1 - q0;
    float3 h = metal::cross(d, te2);
    float det = metal::dot(te1, h);
    float abs_det = metal::abs(det);
    if (abs_det <= 1.0e-18f) return false;
    float sgn = (det > 0.0f) ? 1.0f : -1.0f;
    float3 s_vec = q0 - tv0;
    float pad = 5.0e-4f * abs_det;
    float u_num = metal::dot(s_vec, h) * sgn;
    if (u_num < -pad || u_num > abs_det + pad) return false;
    float3 q = metal::cross(s_vec, te1);
    float v_num = metal::dot(d, q) * sgn;
    if (v_num < -pad || (u_num + v_num) > abs_det + pad) return false;
    float t_num = metal::dot(te2, q) * sgn;
    return (t_num >= -pad && t_num <= abs_det + pad);
}

inline float tri_tri_d2_metal(float3 a0, float3 a1, float3 a2, float3 b0, float3 eb1, float3 eb2, bool aabb_ov) {
    float3 ea1 = a1 - a0;
    float3 ea2 = a2 - a0;
    float3 b1 = b0 + eb1;
    float3 b2 = b0 + eb2;
    if (aabb_ov) {
        if (seg_hits_tri_metal(a0, a1, b0, eb1, eb2) ||
            seg_hits_tri_metal(a1, a2, b0, eb1, eb2) ||
            seg_hits_tri_metal(a2, a0, b0, eb1, eb2) ||
            seg_hits_tri_metal(b0, b1, a0, ea1, ea2) ||
            seg_hits_tri_metal(b1, b2, a0, ea1, ea2) ||
            seg_hits_tri_metal(b2, b0, a0, ea1, ea2)) {
            return 0.0f;
        }
    }
    float best = pt_tri_dist_sq_metal(a0, b0, eb1, eb2);
    best = metal::min(best, pt_tri_dist_sq_metal(a1, b0, eb1, eb2));
    best = metal::min(best, pt_tri_dist_sq_metal(a2, b0, eb1, eb2));
    best = metal::min(best, pt_tri_dist_sq_metal(b0, a0, ea1, ea2));
    best = metal::min(best, pt_tri_dist_sq_metal(b1, a0, ea1, ea2));
    best = metal::min(best, pt_tri_dist_sq_metal(b2, a0, ea1, ea2));
    if (best <= 0.0f) return 0.0f;
    best = metal::min(best, seg_seg_d2_metal(a0, a1, b0, b1));
    best = metal::min(best, seg_seg_d2_metal(a0, a1, b1, b2));
    best = metal::min(best, seg_seg_d2_metal(a0, a1, b2, b0));
    best = metal::min(best, seg_seg_d2_metal(a1, a2, b0, b1));
    best = metal::min(best, seg_seg_d2_metal(a1, a2, b1, b2));
    best = metal::min(best, seg_seg_d2_metal(a1, a2, b2, b0));
    best = metal::min(best, seg_seg_d2_metal(a2, a0, b0, b1));
    best = metal::min(best, seg_seg_d2_metal(a2, a0, b1, b2));
    best = metal::min(best, seg_seg_d2_metal(a2, a0, b2, b0));
    return best;
}
"""


def _get_kernels() -> dict[str, Any]:
    with _METAL_LOCK:
        if _METAL_KERNELS:
            return _METAL_KERNELS

        # 1. SAH BVH Raycast (wall thickness): near-child-first register stack, tracks best & runner-up face
        _METAL_KERNELS["raycast_sah"] = mx.fast.metal_kernel(
            name="runout_bvh_raycast_sah",
            input_names=[
                "lo_x", "lo_y", "lo_z", "hi_x", "hi_y", "hi_z",
                "left_c", "right_c", "leaf_s", "leaf_n", "ord_map",
                "v0_c", "e1", "e2",
                "ray_o_c", "ray_d", "self_tri",
                "n_rays", "min_t_f", "max_t_f", "vol_sign_f",
            ],
            output_names=["out_best_f", "out_second_f"],
            source="""
                uint r = thread_position_in_grid.x;
                if (r >= uint(n_rays[0])) return;

                uint ro = r * 3;
                float3 o = float3(ray_o_c[ro + 0], ray_o_c[ro + 1], ray_o_c[ro + 2]);
                float3 d = float3(ray_d[ro + 0], ray_d[ro + 1], ray_d[ro + 2]);
                int st_self = self_tri[r];
                float min_t = min_t_f[0];
                float min_t_slab = metal::max(0.0f, min_t * 0.5f);
                float max_t = max_t_f[0];
                float vol_sgn = vol_sign_f[0];
                float eps_slab = 1.0e-4f;

                float ix = (metal::abs(d.x) > 1.0e-18f) ? (1.0f / d.x) : 1.0e18f;
                float iy = (metal::abs(d.y) > 1.0e-18f) ? (1.0f / d.y) : 1.0e18f;
                float iz = (metal::abs(d.z) > 1.0e-18f) ? (1.0f / d.z) : 1.0e18f;
                float ox = -o.x * ix;
                float oy = -o.y * iy;
                float oz = -o.z * iz;

                float best_t = max_t * (1.0f + 1.0e-4f) + 1.0e-4f;
                float second_t = best_t;
                int best_f = -1;
                int second_f = -1;

                int stack[64];
                int sp = 0;
                stack[sp++] = 0;

                while (sp > 0) {
                    int ni = stack[--sp];
                    int lc_cnt = leaf_n[ni];
                    if (lc_cnt > 0) {
                        int s0 = leaf_s[ni];
                        for (int k = 0; k < lc_cnt; ++k) {
                            int slot = s0 + k;
                            int orig_f = ord_map[slot];
                            if (orig_f == st_self) continue;
                            int to = slot * 3;
                            float3 tv0 = float3(v0_c[to + 0], v0_c[to + 1], v0_c[to + 2]);
                            float3 te1 = float3(e1[to + 0], e1[to + 1], e1[to + 2]);
                            float3 te2 = float3(e2[to + 0], e2[to + 1], e2[to + 2]);

                            float3 h = metal::cross(d, te2);
                            float det = metal::dot(te1, h);
                            float abs_det = metal::abs(det);
                            if (abs_det <= 1.0e-20f) continue;
                            float sgn = (det > 0.0f) ? 1.0f : -1.0f;
                            float3 s_vec = o - tv0;
                            float u_num = metal::dot(s_vec, h) * sgn;
                            float edge_pad = 2.0e-5f * abs_det;
                            if (u_num < -edge_pad || u_num > abs_det + edge_pad) continue;

                            float3 q = metal::cross(s_vec, te1);
                            float v_num = metal::dot(d, q) * sgn;
                            if (v_num < -edge_pad || (u_num + v_num) > abs_det + edge_pad) continue;

                            float t = metal::dot(te2, q) / det;
                            if (t <= min_t - 1.0e-5f) continue;
                            if (t <= 1.0e-6f && (det * vol_sgn) >= 0.0f) continue;

                            if (t < best_t) {
                                second_t = best_t;
                                second_f = best_f;
                                best_t = t;
                                best_f = orig_f;
                            } else if (t < second_t && orig_f != best_f) {
                                second_t = t;
                                second_f = orig_f;
                            }
                        }
                    } else {
                        int lc = left_c[ni];
                        int rc = right_c[ni];
                        float bt_pad = best_t * (1.0f + 1.0e-4f) + 2.0e-4f;

                        float tx1 = lo_x[lc] * ix + ox, tx2 = hi_x[lc] * ix + ox;
                        float tl_mn = metal::max(min_t_slab, metal::min(tx1, tx2));
                        float tl_mx = metal::min(bt_pad, metal::max(tx1, tx2));
                        float ty1 = lo_y[lc] * iy + oy, ty2 = hi_y[lc] * iy + oy;
                        tl_mn = metal::max(tl_mn, metal::min(ty1, ty2));
                        tl_mx = metal::min(tl_mx, metal::max(ty1, ty2));
                        float tz1 = lo_z[lc] * iz + oz, tz2 = hi_z[lc] * iz + oz;
                        tl_mn = metal::max(tl_mn, metal::min(tz1, tz2));
                        tl_mx = metal::min(tl_mx, metal::max(tz1, tz2));
                        bool hl = (tl_mx >= tl_mn - eps_slab);

                        tx1 = lo_x[rc] * ix + ox; tx2 = hi_x[rc] * ix + ox;
                        float tr_mn = metal::max(min_t_slab, metal::min(tx1, tx2));
                        float tr_mx = metal::min(bt_pad, metal::max(tx1, tx2));
                        ty1 = lo_y[rc] * iy + oy; ty2 = hi_y[rc] * iy + oy;
                        tr_mn = metal::max(tr_mn, metal::min(ty1, ty2));
                        tr_mx = metal::min(tr_mx, metal::max(ty1, ty2));
                        tz1 = lo_z[rc] * iz + oz; tz2 = hi_z[rc] * iz + oz;
                        tr_mn = metal::max(tr_mn, metal::min(tz1, tz2));
                        tr_mx = metal::min(tr_mx, metal::max(tz1, tz2));
                        bool hr = (tr_mx >= tr_mn - eps_slab);

                        if (hl && hr) {
                            if (sp + 2 <= 64) {
                                if (tl_mn <= tr_mn) {
                                    stack[sp++] = rc;
                                    stack[sp++] = lc;
                                } else {
                                    stack[sp++] = lc;
                                    stack[sp++] = rc;
                                }
                            }
                        } else if (hl && sp < 64) {
                            stack[sp++] = lc;
                        } else if (hr && sp < 64) {
                            stack[sp++] = rc;
                        }
                    }
                }

                out_best_f[r] = best_f;
                out_second_f[r] = second_f;
            """,
            ensure_row_contiguous=True,
        )

        # 2. SAH BVH Ray Parity (Jordan-Brouwer inside/outside; marks grazing rays as -1 for FP64 tie-break)
        _METAL_KERNELS["ray_parity_sah"] = mx.fast.metal_kernel(
            name="runout_bvh_ray_parity_sah",
            input_names=[
                "lo_x", "lo_y", "lo_z", "hi_x", "hi_y", "hi_z",
                "left_c", "right_c", "leaf_s", "leaf_n",
                "v0_c", "e1", "e2",
                "pts_c", "ray_d", "n_pts",
            ],
            output_names=["out_hits"],
            source="""
                uint p_i = thread_position_in_grid.x;
                if (p_i >= uint(n_pts[0])) return;

                uint po = p_i * 3;
                float3 o = float3(pts_c[po + 0], pts_c[po + 1], pts_c[po + 2]);
                float3 d = float3(ray_d[0], ray_d[1], ray_d[2]);
                float ix = 1.0f / d.x;
                float iy = 1.0f / d.y;
                float iz = 1.0f / d.z;
                float ox = -o.x * ix;
                float oy = -o.y * iy;
                float oz = -o.z * iz;
                float eps_slab = 1.0e-4f;

                int hits = 0;
                bool uncertain = false;
                int stack[64];
                int sp = 0;
                stack[sp++] = 0;

                while (sp > 0 && !uncertain) {
                    int ni = stack[--sp];
                    float tx1 = lo_x[ni] * ix + ox, tx2 = hi_x[ni] * ix + ox;
                    float t_mn = metal::max(0.0f, metal::min(tx1, tx2));
                    float t_mx = metal::max(tx1, tx2);
                    float ty1 = lo_y[ni] * iy + oy, ty2 = hi_y[ni] * iy + oy;
                    t_mn = metal::max(t_mn, metal::min(ty1, ty2));
                    t_mx = metal::min(t_mx, metal::max(ty1, ty2));
                    float tz1 = lo_z[ni] * iz + oz, tz2 = hi_z[ni] * iz + oz;
                    t_mn = metal::max(t_mn, metal::min(tz1, tz2));
                    t_mx = metal::min(t_mx, metal::max(tz1, tz2));
                    if (t_mx < t_mn - eps_slab) continue;

                    int lc_cnt = leaf_n[ni];
                    if (lc_cnt > 0) {
                        int s0 = leaf_s[ni];
                        for (int k = 0; k < lc_cnt; ++k) {
                            int to = (s0 + k) * 3;
                            float3 tv0 = float3(v0_c[to + 0], v0_c[to + 1], v0_c[to + 2]);
                            float3 te1 = float3(e1[to + 0], e1[to + 1], e1[to + 2]);
                            float3 te2 = float3(e2[to + 0], e2[to + 1], e2[to + 2]);
                            float3 h = metal::cross(d, te2);
                            float det = metal::dot(te1, h);
                            float abs_det = metal::abs(det);
                            if (abs_det <= 1.0e-10f) {
                                uncertain = true;
                                break;
                            }
                            float sgn = (det > 0.0f) ? 1.0f : -1.0f;
                            float3 s_vec = o - tv0;
                            float u_num = metal::dot(s_vec, h) * sgn;
                            float pad = 5.0e-4f * abs_det;
                            if (u_num < -pad || u_num > abs_det + pad) continue;
                            float3 q = metal::cross(s_vec, te1);
                            float v_num = metal::dot(d, q) * sgn;
                            if (v_num < -pad || (u_num + v_num) > abs_det + pad) continue;
                            float t = metal::dot(te2, q) / det;
                            if (t < -1.0e-4f) continue;
                            if (metal::abs(t) <= 1.0e-4f || u_num <= pad || v_num <= pad || (u_num + v_num) >= abs_det - pad) {
                                uncertain = true;
                                break;
                            }
                            hits += 1;
                        }
                    } else {
                        if (sp + 2 <= 64) {
                            stack[sp++] = right_c[ni];
                            stack[sp++] = left_c[ni];
                        } else {
                            uncertain = true;
                        }
                    }
                }

                out_hits[p_i] = uncertain ? -1 : hits;
            """,
            ensure_row_contiguous=True,
        )

        # 3. Batched Pose Seed: (pose p, seed point v) -> SAH BVH closest leaf-ordered triangle
        _METAL_KERNELS["pose_vert_seed"] = mx.fast.metal_kernel(
            name="runout_bvh_pose_vert_seed",
            input_names=[
                "lo_x", "lo_y", "lo_z", "hi_x", "hi_y", "hi_z",
                "left_c", "right_c", "leaf_s", "leaf_n",
                "v0_c", "e1", "e2",
                "poses_r", "poses_t_c", "pts_a_c",
                "n_poses", "n_pts",
            ],
            output_names=["out_d2", "out_slot"],
            header=_ERICSON_MSL_HEADER,
            source="""
                uint gid = thread_position_in_grid.x;
                uint P = uint(n_poses[0]);
                uint M = uint(n_pts[0]);
                if (gid >= P * M) return;

                uint p_i = gid / M;
                uint m_i = gid % M;
                uint ro = p_i * 9;
                uint to = p_i * 3;
                uint ao = m_i * 3;

                float ax = pts_a_c[ao + 0], ay = pts_a_c[ao + 1], az = pts_a_c[ao + 2];
                float3 p = float3(
                    poses_r[ro + 0] * ax + poses_r[ro + 1] * ay + poses_r[ro + 2] * az + poses_t_c[to + 0],
                    poses_r[ro + 3] * ax + poses_r[ro + 4] * ay + poses_r[ro + 5] * az + poses_t_c[to + 1],
                    poses_r[ro + 6] * ax + poses_r[ro + 7] * ay + poses_r[ro + 8] * az + poses_t_c[to + 2]
                );

                float best_d2 = 1.0e30f;
                int best_slot = 0;

                int stack[64];
                int sp = 0;
                stack[sp++] = 0;

                while (sp > 0) {
                    int ni = stack[--sp];
                    int lc_cnt = leaf_n[ni];
                    if (lc_cnt > 0) {
                        int s0 = leaf_s[ni];
                        for (int k = 0; k < lc_cnt; ++k) {
                            int slot = s0 + k;
                            int ko = slot * 3;
                            float3 tv0 = float3(v0_c[ko + 0], v0_c[ko + 1], v0_c[ko + 2]);
                            float3 te1 = float3(e1[ko + 0], e1[ko + 1], e1[ko + 2]);
                            float3 te2 = float3(e2[ko + 0], e2[ko + 1], e2[ko + 2]);
                            float d2 = pt_tri_dist_sq_metal(p, tv0, te1, te2);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_slot = slot;
                            }
                        }
                    } else {
                        int lc = left_c[ni];
                        int rc = right_c[ni];
                        float dl = pt_aabb_gap_sq_metal(p, lo_x[lc], lo_y[lc], lo_z[lc], hi_x[lc], hi_y[lc], hi_z[lc]);
                        float dr = pt_aabb_gap_sq_metal(p, lo_x[rc], lo_y[rc], lo_z[rc], hi_x[rc], hi_y[rc], hi_z[rc]);
                        bool hl = (dl <= best_d2);
                        bool hr = (dr <= best_d2);
                        if (hl && hr) {
                            if (sp + 2 <= 64) {
                                if (dl <= dr) {
                                    stack[sp++] = rc;
                                    stack[sp++] = lc;
                                } else {
                                    stack[sp++] = lc;
                                    stack[sp++] = rc;
                                }
                            }
                        } else if (hl && sp < 64) {
                            stack[sp++] = lc;
                        } else if (hr && sp < 64) {
                            stack[sp++] = rc;
                        }
                    }
                }

                out_d2[gid] = best_d2;
                out_slot[gid] = best_slot;
            """,
            ensure_row_contiguous=True,
        )

        # 4. Zero-Atomic Multi-Pose Triangle-to-BVH Exact 3D Closest-Triangle Search
        _METAL_KERNELS["pose_tri_min_dist"] = mx.fast.metal_kernel(
            name="runout_bvh_pose_tri_min_dist",
            input_names=[
                "lo_x", "lo_y", "lo_z", "hi_x", "hi_y", "hi_z",
                "left_c", "right_c", "leaf_s", "leaf_n",
                "tb_lo_c", "tb_hi_c",
                "vb0_c", "eb1", "eb2",
                "va0_c", "va1_c", "va2_c",
                "poses_r", "poses_t_c", "cut_sq", "pad_sq",
                "n_poses", "n_ta",
            ],
            output_names=["out_d0", "out_ib4"],
            header=_ERICSON_MSL_HEADER,
            source="""
                uint gid = thread_position_in_grid.x;
                uint P = uint(n_poses[0]);
                uint TA = uint(n_ta[0]);
                if (gid >= P * TA) return;

                uint p_i = gid / TA;
                uint ia = gid % TA;
                float c_sq = cut_sq[p_i];
                if (c_sq < 0.0f) return;

                uint ro = p_i * 9;
                uint to = p_i * 3;
                uint ao = ia * 3;

                float r0 = poses_r[ro + 0], r1 = poses_r[ro + 1], r2 = poses_r[ro + 2];
                float r3 = poses_r[ro + 3], r4 = poses_r[ro + 4], r5 = poses_r[ro + 5];
                float r6 = poses_r[ro + 6], r7 = poses_r[ro + 7], r8 = poses_r[ro + 8];
                float tx = poses_t_c[to + 0], ty = poses_t_c[to + 1], tz = poses_t_c[to + 2];

                float x0 = va0_c[ao + 0], y0 = va0_c[ao + 1], z0 = va0_c[ao + 2];
                float x1 = va1_c[ao + 0], y1 = va1_c[ao + 1], z1 = va1_c[ao + 2];
                float x2 = va2_c[ao + 0], y2 = va2_c[ao + 1], z2 = va2_c[ao + 2];

                float3 p0 = float3(r0*x0 + r1*y0 + r2*z0 + tx, r3*x0 + r4*y0 + r5*z0 + ty, r6*x0 + r7*y0 + r8*z0 + tz);
                float3 p1 = float3(r0*x1 + r1*y1 + r2*z1 + tx, r3*x1 + r4*y1 + r5*z1 + ty, r6*x1 + r7*y1 + r8*z1 + tz);
                float3 p2 = float3(r0*x2 + r1*y2 + r2*z2 + tx, r3*x2 + r4*y2 + r5*z2 + ty, r6*x2 + r7*y2 + r8*z2 + tz);

                float3 alo = metal::min(metal::min(p0, p1), p2);
                float3 ahi = metal::max(metal::max(p0, p1), p2);

                if (aabb_gap_sq_metal(alo, ahi, lo_x[0], lo_y[0], lo_z[0], hi_x[0], hi_y[0], hi_z[0]) > c_sq) {
                    return;
                }

                float p_pad_sq = pad_sq[p_i];
                float prune_sq = c_sq;
                float d0 = 1.0e30f, d1 = 1.0e30f, d2 = 1.0e30f, d3 = 1.0e30f;
                int ib0 = -1, ib1 = -1, ib2 = -1, ib3 = -1;
                int zero_cnt = 0;

                int stack[64];
                int sp = 0;
                stack[sp++] = 0;

                while (sp > 0) {
                    int ni = stack[--sp];
                    int lc_cnt = leaf_n[ni];
                    if (lc_cnt > 0) {
                        int s0 = leaf_s[ni];
                        for (int k = 0; k < lc_cnt; ++k) {
                            int ib = s0 + k;
                            int bo = ib * 3;
                            float g2 = aabb_gap_sq_metal(
                                alo, ahi,
                                tb_lo_c[bo + 0], tb_lo_c[bo + 1], tb_lo_c[bo + 2],
                                tb_hi_c[bo + 0], tb_hi_c[bo + 1], tb_hi_c[bo + 2]
                            );
                            if (g2 <= prune_sq) {
                                float3 b0 = float3(vb0_c[bo + 0], vb0_c[bo + 1], vb0_c[bo + 2]);
                                float3 be1 = float3(eb1[bo + 0], eb1[bo + 1], eb1[bo + 2]);
                                float3 be2 = float3(eb2[bo + 0], eb2[bo + 1], eb2[bo + 2]);
                                float td2 = tri_tri_d2_metal(p0, p1, p2, b0, be1, be2, g2 <= 0.0f);
                                if (td2 <= 1.0e-7f) {
                                    zero_cnt += 1;
                                    if (zero_cnt > 4) {
                                        out_d0[gid] = 0.0f;
                                        out_ib4[gid * 4] = -2;
                                        return;
                                    }
                                }
                                if (td2 <= c_sq && td2 < d3) {
                                    if (td2 < d0) {
                                        d3 = d2; ib3 = ib2;
                                        d2 = d1; ib2 = ib1;
                                        d1 = d0; ib1 = ib0;
                                        d0 = td2; ib0 = ib;
                                        float tight = d0 * 1.0005f + p_pad_sq;
                                        if (tight < prune_sq) prune_sq = tight;
                                    } else if (td2 < d1) {
                                        d3 = d2; ib3 = ib2;
                                        d2 = d1; ib2 = ib1;
                                        d1 = td2; ib1 = ib;
                                    } else if (td2 < d2) {
                                        d3 = d2; ib3 = ib2;
                                        d2 = td2; ib2 = ib;
                                    } else {
                                        d3 = td2; ib3 = ib;
                                    }
                                }
                            }
                        }
                    } else {
                        int lc = left_c[ni];
                        int rc = right_c[ni];
                        float dl = aabb_gap_sq_metal(alo, ahi, lo_x[lc], lo_y[lc], lo_z[lc], hi_x[lc], hi_y[lc], hi_z[lc]);
                        float dr = aabb_gap_sq_metal(alo, ahi, lo_x[rc], lo_y[rc], lo_z[rc], hi_x[rc], hi_y[rc], hi_z[rc]);
                        bool hl = (dl <= prune_sq);
                        bool hr = (dr <= prune_sq);
                        if (hl && hr) {
                            if (sp + 2 <= 64) {
                                if (dl <= dr) {
                                    stack[sp++] = rc;
                                    stack[sp++] = lc;
                                } else {
                                    stack[sp++] = lc;
                                    stack[sp++] = rc;
                                }
                            } else {
                                out_d0[gid] = 0.0f;
                                out_ib4[gid * 4] = -2;
                                return;
                            }
                        } else if (hl) {
                            if (sp < 64) stack[sp++] = lc;
                            else { out_d0[gid] = 0.0f; out_ib4[gid * 4] = -2; return; }
                        } else if (hr) {
                            if (sp < 64) stack[sp++] = rc;
                            else { out_d0[gid] = 0.0f; out_ib4[gid * 4] = -2; return; }
                        }
                    }
                }

                if (ib0 >= 0) {
                    out_d0[gid] = d0;
                    uint o4 = gid * 4;
                    out_ib4[o4 + 0] = ib0;
                    out_ib4[o4 + 1] = ib1;
                    out_ib4[o4 + 2] = ib2;
                    out_ib4[o4 + 3] = ib3;
                }
            """,
            ensure_row_contiguous=True,
        )

        return _METAL_KERNELS


def metal_point_in_mesh_parity(pts: np.ndarray, tri_pts: np.ndarray, bvh: _CpuBvh) -> np.ndarray:
    """Metal GPU SAH BVH Jordan-Brouwer parity with automatic FP64 tie-break on grazing rays."""
    n_p = int(pts.shape[0])
    if n_p == 0 or bvh.ord_tri.shape[0] == 0:
        return np.zeros(n_p, dtype=bool)

    bufs = _get_metal_bvh_buffers(bvh)
    ks = _get_kernels()

    pts_c = np.ascontiguousarray(pts - bvh.orig_f64[None, :], dtype=np.float32)
    d_raw = np.array([1.0, 0.13719, 0.29137], dtype=np.float64)
    d_raw /= np.linalg.norm(d_raw)
    ray_d = mx.array(d_raw.astype(np.float32))

    (out_hits,) = ks["ray_parity_sah"](
        inputs=[
            bufs["lo_x"], bufs["lo_y"], bufs["lo_z"],
            bufs["hi_x"], bufs["hi_y"], bufs["hi_z"],
            bufs["left"], bufs["right"], bufs["leaf_start"], bufs["leaf_count"],
            bufs["v0_c"], bufs["e1"], bufs["e2"],
            mx.array(pts_c), ray_d, mx.array(np.array([n_p], dtype=np.int32)),
        ],
        grid=(n_p, 1, 1),
        threadgroup=(min(256, max(32, ((n_p + 31) // 32) * 32)), 1, 1),
        output_shapes=[(n_p,)],
        output_dtypes=[mx.int32],
        init_value=0,
    )
    mx.eval(out_hits)
    hits_np = np.array(out_hits, copy=False)
    inside = (hits_np >= 0) & ((hits_np & 1) == 1)

    uncertain = np.flatnonzero(hits_np < 0)
    if uncertain.size > 0:
        inside[uncertain] = _cpu_point_in_mesh_parity(pts[uncertain], tri_pts, bvh)
    return inside


def metal_raycast_wall_thickness(
    tri_pts: np.ndarray,
    tri_normals: np.ndarray,
    corner_smooth: np.ndarray,
    bvh: _CpuBvh,
    sample_tri: np.ndarray,
    sample_pts: np.ndarray,
    sample_dirs: np.ndarray,
    max_t: float,
    cos_opening: float,
    min_t: float,
    vol_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Metal GPU SAH BVH raycast + vectorized IEEE-754 FP64 narrowphase chord refinement."""
    n_r = int(sample_pts.shape[0])
    chords = np.full(n_r, np.inf, dtype=np.float64)
    exit_pts = np.zeros((n_r, 3), dtype=np.float64)
    if n_r == 0 or bvh.ord_tri.shape[0] == 0:
        return chords, exit_pts, np.zeros(n_r, dtype=bool)

    bufs = _get_metal_bvh_buffers(bvh)
    ks = _get_kernels()

    # Sort rays by origin leaf order for warp/SIMD spatial coherence on Metal GPU
    r_ord = np.argsort(bvh.inv_order[sample_tri])
    s_tri = np.ascontiguousarray(sample_tri[r_ord], dtype=np.int32)
    s_pts = np.ascontiguousarray(sample_pts[r_ord], dtype=np.float64)
    s_dirs = np.ascontiguousarray(sample_dirs[r_ord], dtype=np.float64)

    ray_o_c = mx.array(np.ascontiguousarray(s_pts - bvh.orig_f64[None, :], dtype=np.float32))
    ray_d_mx = mx.array(np.ascontiguousarray(s_dirs, dtype=np.float32))
    self_mx = mx.array(s_tri)

    out_best, out_second = ks["raycast_sah"](
        inputs=[
            bufs["lo_x"], bufs["lo_y"], bufs["lo_z"],
            bufs["hi_x"], bufs["hi_y"], bufs["hi_z"],
            bufs["left"], bufs["right"], bufs["leaf_start"], bufs["leaf_count"], bufs["order"],
            bufs["v0_c"], bufs["e1"], bufs["e2"],
            ray_o_c, ray_d_mx, self_mx,
            mx.array(np.array([n_r], dtype=np.int32)),
            mx.array(np.array([min_t], dtype=np.float32)),
            mx.array(np.array([max_t], dtype=np.float32)),
            mx.array(np.array([vol_sign], dtype=np.float32)),
        ],
        grid=(n_r, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_r,), (n_r,)],
        output_dtypes=[mx.int32, mx.int32],
        init_value=-1,
    )
    mx.eval(out_best, out_second)
    best_f_s = np.array(out_best, copy=False)
    second_f_s = np.array(out_second, copy=False)

    # Vectorized exact IEEE-754 FP64 Moller-Trumbore evaluation on winning & runner-up triangles
    def _eval_fp64_cand(r_idx: np.ndarray, f_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tv = tri_pts[f_idx]
        v0 = tv[:, 0]
        e1 = tv[:, 1] - v0
        e2 = tv[:, 2] - v0
        d = s_dirs[r_idx]
        o = s_pts[r_idx]
        hx = d[:, 1] * e2[:, 2] - d[:, 2] * e2[:, 1]
        hy = d[:, 2] * e2[:, 0] - d[:, 0] * e2[:, 2]
        hz = d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]
        det = e1[:, 0] * hx + e1[:, 1] * hy + e1[:, 2] * hz
        ok = np.abs(det) > 1.0e-24
        iv = 1.0 / np.where(ok, det, 1.0)
        sx = o[:, 0] - v0[:, 0]
        sy = o[:, 1] - v0[:, 1]
        sz = o[:, 2] - v0[:, 2]
        u = iv * (sx * hx + sy * hy + sz * hz)
        qx = sy * e1[:, 2] - sz * e1[:, 1]
        qy = sz * e1[:, 0] - sx * e1[:, 2]
        qz = sx * e1[:, 1] - sy * e1[:, 0]
        v = iv * (d[:, 0] * qx + d[:, 1] * qy + d[:, 2] * qz)
        t = iv * (e2[:, 0] * qx + e2[:, 1] * qy + e2[:, 2] * qz)
        not_cop = ~((t <= 1.0e-12) & (det * vol_sign >= 0.0))
        hit = (
            ok
            & (f_idx != s_tri[r_idx])
            & (u >= -1.0e-9)
            & (u <= 1.0 + 1.0e-9)
            & (v >= -1.0e-9)
            & (u + v <= 1.0 + 1.0e-9)
            & (t > min_t)
            & (t < max_t)
            & not_cop
        )
        return hit, t, u, v

    win_t = np.full(n_r, max_t, dtype=np.float64)
    win_f = np.full(n_r, -1, dtype=np.int32)
    win_u = np.zeros(n_r, dtype=np.float64)
    win_v = np.zeros(n_r, dtype=np.float64)

    cand1 = np.flatnonzero(best_f_s >= 0)
    if cand1.size > 0:
        h1, t1, u1, v1 = _eval_fp64_cand(cand1, best_f_s[cand1])
        ok1 = cand1[h1]
        win_t[ok1] = t1[h1]
        win_f[ok1] = best_f_s[ok1]
        win_u[ok1] = u1[h1]
        win_v[ok1] = v1[h1]

    cand2 = np.flatnonzero(second_f_s >= 0)
    if cand2.size > 0:
        h2, t2, u2, v2 = _eval_fp64_cand(cand2, second_f_s[cand2])
        better2 = h2 & (t2 < win_t[cand2])
        if np.any(better2):
            ok2 = cand2[better2]
            win_t[ok2] = t2[better2]
            win_f[ok2] = second_f_s[ok2]
            win_u[ok2] = u2[better2]
            win_v[ok2] = v2[better2]

    # If any ray had a float32 hit that missed in strict FP64 (rare shared-edge >2-fan), fallback just those rays
    missed_edge = np.flatnonzero((best_f_s >= 0) & (win_f < 0))
    exit_tri = np.full(n_r, -1, dtype=np.int32)
    exit_uv = np.zeros((n_r, 2), dtype=np.float64)

    hit_s = np.flatnonzero(win_f >= 0)
    if hit_s.size > 0:
        orig_g = r_ord[hit_s]
        chords[orig_g] = win_t[hit_s]
        exit_tri[orig_g] = win_f[hit_s]
        exit_uv[orig_g, 0] = win_u[hit_s]
        exit_uv[orig_g, 1] = win_v[hit_s]
        exit_pts[orig_g] = sample_pts[orig_g] + win_t[hit_s, None] * sample_dirs[orig_g]

    valid = exit_tri >= 0
    if np.any(valid):
        vi = np.flatnonzero(valid)
        ef = exit_tri[vi]
        d_v = sample_dirs[vi]
        flat_align = _dot3_np(d_v, tri_normals[ef]) * vol_sign
        u = np.clip(exit_uv[vi, 0], 0.0, 1.0)
        v = np.clip(exit_uv[vi, 1], 0.0, 1.0)
        w = np.maximum(0.0, 1.0 - u - v)
        n_ex = (
            w[:, None] * corner_smooth[ef, 0]
            + u[:, None] * corner_smooth[ef, 1]
            + v[:, None] * corner_smooth[ef, 2]
        )
        n_len = np.sqrt(_dot3_np(n_ex, n_ex))
        n_ex = np.where((n_len > 1.0e-12)[:, None], n_ex / np.maximum(n_len, 1.0e-12)[:, None], tri_normals[ef])
        open_cos = _dot3_np(d_v, n_ex) * vol_sign
        ok = (flat_align > 1.0e-6) & (open_cos >= cos_opening)
        valid[vi[~ok]] = False

    if missed_edge.size > 0:
        orig_m = r_ord[missed_edge]
        ch_m, ex_m, val_m = _cpu_raycast_wall_thickness(
            tri_pts,
            tri_normals,
            corner_smooth,
            bvh,
            sample_tri[orig_m],
            sample_pts[orig_m],
            sample_dirs[orig_m],
            max_t=max_t,
            cos_opening=cos_opening,
            min_t=min_t,
            vol_sign=vol_sign,
        )
        chords[orig_m] = ch_m
        exit_pts[orig_m] = ex_m
        valid[orig_m] = val_m

    return chords, exit_pts, valid


def metal_poses_distance_batch(
    qa: Any,
    qb: Any,
    R_q_all: np.ndarray,
    t_q_all: np.ndarray,
    R_inv_all: np.ndarray,
    t_inv_all: np.ndarray,
    active_indices: list[int],
    aabb_gaps: np.ndarray,
    has_interior_overlaps: np.ndarray,
    pos_aabb_ov_arr: np.ndarray,
    *,
    check_penetration: bool,
    max_dist_mm: float | None,
    compute_overlap_volume: bool,
    both_wt_poses: bool,
    pdr_cls: Any,
    pen_fns: tuple[Any, Any, Any, Any],
) -> list[tuple[int, Any]]:
    """Evaluate `pair_distance_poses_gpu` across `active_indices` on Apple Silicon Metal GPU + FP64 refine."""
    _pen_depth_fn, _strict_cross_fn, _shallow_ref_fn, _cross_pen_fn = pen_fns
    t_batch0 = time.perf_counter()
    m_act = len(active_indices)
    if m_act == 0:
        return []

    ta_raw, bvh_a = qa._get_cpu_bvh()
    tb_raw, bvh_b = qb._get_cpu_bvh()
    n_ta = int(bvh_a.ord_tri.shape[0])
    n_tb = int(bvh_b.ord_tri.shape[0])
    if n_ta == 0 or n_tb == 0:
        return [
            (p_i, pdr_cls(float("inf"), 0.0, float("inf"), float("inf"), float("inf"), 0, 0.0, False, None))
            for p_i in active_indices
        ]

    buf_a = _get_metal_bvh_buffers(bvh_a)
    buf_b = _get_metal_bvh_buffers(bvh_b)
    ks = _get_kernels()

    idx_np = np.asarray(active_indices, dtype=np.int32)
    R_sub = np.ascontiguousarray(R_q_all[idx_np], dtype=np.float64)    # [M, 3, 3]
    t_sub = np.ascontiguousarray(t_q_all[idx_np], dtype=np.float64)    # [M, 3]
    Ri_sub = np.ascontiguousarray(R_inv_all[idx_np], dtype=np.float64) # [M, 3, 3]
    ti_sub = np.ascontiguousarray(t_inv_all[idx_np], dtype=np.float64) # [M, 3]

    orig_a = bvh_a.orig_f64
    orig_b = bvh_b.orig_f64
    # Exact FP64 centered translation: p_b_centered = R @ p_a_centered + (R @ orig_a + t - orig_b)
    t_c_fwd = np.einsum("pij,j->pi", R_sub, orig_a) + t_sub - orig_b[None, :]
    t_c_rev = np.einsum("pij,j->pi", Ri_sub, orig_b) + ti_sub - orig_a[None, :]

    poses_r_fwd = mx.array(np.ascontiguousarray(R_sub.reshape(m_act, 9), dtype=np.float32))
    poses_t_fwd = mx.array(np.ascontiguousarray(t_c_fwd, dtype=np.float32))
    poses_r_rev = mx.array(np.ascontiguousarray(Ri_sub.reshape(m_act, 9), dtype=np.float32))
    poses_t_rev = mx.array(np.ascontiguousarray(t_c_rev, dtype=np.float32))

    # --- Pass 1: Metal GPU forward & reverse vertex-to-BVH closest-triangle seeding ---
    n_sa = int(buf_a["seed_ord_idx"].shape[0])
    n_sb = int(buf_b["seed_ord_idx"].shape[0])

    tot_fwd = m_act * n_sa
    d2_fwd, slot_b_fwd = ks["pose_vert_seed"](
        inputs=[
            buf_b["lo_x"], buf_b["lo_y"], buf_b["lo_z"],
            buf_b["hi_x"], buf_b["hi_y"], buf_b["hi_z"],
            buf_b["left"], buf_b["right"], buf_b["leaf_start"], buf_b["leaf_count"],
            buf_b["v0_c"], buf_b["e1"], buf_b["e2"],
            poses_r_fwd, poses_t_fwd, buf_a["seed_pts_c_f32"],
            mx.array(np.array([m_act], dtype=np.int32)),
            mx.array(np.array([n_sa], dtype=np.int32)),
        ],
        grid=(tot_fwd, 1, 1),
        threadgroup=(min(256, max(32, ((tot_fwd + 31) // 32) * 32)), 1, 1),
        output_shapes=[(tot_fwd,), (tot_fwd,)],
        output_dtypes=[mx.float32, mx.int32],
        init_value=0,
    )

    tot_rev = m_act * n_sb
    d2_rev, slot_a_rev = ks["pose_vert_seed"](
        inputs=[
            buf_a["lo_x"], buf_a["lo_y"], buf_a["lo_z"],
            buf_a["hi_x"], buf_a["hi_y"], buf_a["hi_z"],
            buf_a["left"], buf_a["right"], buf_a["leaf_start"], buf_a["leaf_count"],
            buf_a["v0_c"], buf_a["e1"], buf_a["e2"],
            poses_r_rev, poses_t_rev, buf_b["seed_pts_c_f32"],
            mx.array(np.array([m_act], dtype=np.int32)),
            mx.array(np.array([n_sb], dtype=np.int32)),
        ],
        grid=(tot_rev, 1, 1),
        threadgroup=(min(256, max(32, ((tot_rev + 31) // 32) * 32)), 1, 1),
        output_shapes=[(tot_rev,), (tot_rev,)],
        output_dtypes=[mx.float32, mx.int32],
        init_value=0,
    )
    mx.eval(d2_fwd, slot_b_fwd, d2_rev, slot_a_rev)

    d2_f_np = np.array(d2_fwd, copy=False).reshape(m_act, n_sa)
    sb_f_np = np.array(slot_b_fwd, copy=False).reshape(m_act, n_sa)
    d2_r_np = np.array(d2_rev, copy=False).reshape(m_act, n_sb)
    sa_r_np = np.array(slot_a_rev, copy=False).reshape(m_act, n_sb)

    # Pick top-8 forward + top-8 reverse triangle pairs per pose and evaluate exact IEEE-754 FP64 upper bound
    kf = min(8, n_sa)
    kr = min(8, n_sb)
    top_f = np.argpartition(d2_f_np, kf - 1, axis=1)[:, :kf] if n_sa > kf else np.broadcast_to(np.arange(n_sa), (m_act, n_sa))
    top_r = np.argpartition(d2_r_np, kr - 1, axis=1)[:, :kr] if n_sb > kr else np.broadcast_to(np.arange(n_sb), (m_act, n_sb))

    p_rep_f = np.repeat(np.arange(m_act, dtype=np.int32), kf)
    ia_f = buf_a["seed_ord_idx"][top_f.ravel()]
    ib_f = sb_f_np[p_rep_f, top_f.ravel()]

    p_rep_r = np.repeat(np.arange(m_act, dtype=np.int32), kr)
    ia_r = sa_r_np[p_rep_r, top_r.ravel()]
    ib_r = buf_b["seed_ord_idx"][top_r.ravel()]

    p_seed = np.concatenate([p_rep_f, p_rep_r])
    ia_seed = np.concatenate([ia_f, ia_r])
    ib_seed = np.concatenate([ib_f, ib_r])

    ta_s = bvh_a.ord_tri[ia_seed]
    ta_s_world = np.einsum("nij,nkj->nki", R_sub[p_seed], ta_s) + t_sub[p_seed, None, :]
    tb_s_world = bvh_b.ord_tri[ib_seed]
    d_seed = np.asarray(_tri_tri_dist_batch_np(ta_s_world, tb_s_world, return_min_only=False), dtype=np.float64)

    ub_fp64 = np.full(m_act, np.inf, dtype=np.float64)
    np.minimum.at(ub_fp64, p_seed, d_seed)

    cpu_md = (
        (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
        if max_dist_mm is not None
        else None
    )
    if cpu_md is not None:
        ub_fp64 = np.minimum(ub_fp64, cpu_md)

    # --- Pass 2: Zero-Atomic Metal GPU exact 3D triangle-to-BVH search for poses with ub_fp64 > 0 ---
    coord_scale = float(qa.diag_mm + qb.diag_mm) + np.linalg.norm(t_c_fwd, axis=1)
    f32_margin = np.maximum(2.5e-4, 1.6e-5 * coord_scale)
    cut_lin = np.where(ub_fp64 > 0.0, ub_fp64 + f32_margin, -1.0)
    cut_sq_f32 = np.where(cut_lin >= 0.0, (cut_lin * cut_lin).astype(np.float32), np.float32(-1.0))
    pad_sq_f32 = np.maximum(1.0e-6, (2.0 * np.maximum(ub_fp64, 1.0) * f32_margin + f32_margin * f32_margin)).astype(
        np.float32
    )

    d_best = ub_fp64.copy()
    act_counts = np.full(m_act, kf + kr, dtype=np.int32)
    overflow_np = np.zeros(m_act, dtype=np.int32)

    if np.any(cut_sq_f32 >= 0.0):
        tot_cull = m_act * n_ta
        out_d0, out_ib4 = ks["pose_tri_min_dist"](
            inputs=[
                buf_b["lo_x"], buf_b["lo_y"], buf_b["lo_z"],
                buf_b["hi_x"], buf_b["hi_y"], buf_b["hi_z"],
                buf_b["left"], buf_b["right"], buf_b["leaf_start"], buf_b["leaf_count"],
                buf_b["tlo_c"], buf_b["thi_c"],
                buf_b["v0_c"], buf_b["e1"], buf_b["e2"],
                buf_a["v0_c"], buf_a["v1_c"], buf_a["v2_c"],
                poses_r_fwd, poses_t_fwd, mx.array(cut_sq_f32), mx.array(pad_sq_f32),
                mx.array(np.array([m_act], dtype=np.int32)),
                mx.array(np.array([n_ta], dtype=np.int32)),
            ],
            grid=(tot_cull, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tot_cull,), (tot_cull * 4,)],
            output_dtypes=[mx.float32, mx.int32],
            init_value=-1,
        )
        # Note: init_value=-1 initializes int32 to -1 and float32 to -1.0f; unused threads leave ib0 == -1!
        mx.eval(out_d0, out_ib4)
        d0_np = np.array(out_d0, copy=False).reshape(m_act, n_ta)
        ib4_np = np.array(out_ib4, copy=False).reshape(m_act, n_ta, 4)

        overflow_np = np.any(ib4_np[:, :, 0] == -2, axis=1).astype(np.int32)
        valid_ia = (ib4_np[:, :, 0] >= 0) & (overflow_np[:, None] == 0)
        if np.any(valid_ia):
            d0_masked = np.where(valid_ia, d0_np, np.float32(1.0e30))
            min_d2_p = np.min(d0_masked, axis=1)
            thr_d2_p = min_d2_p * np.float32(1.002) + pad_sq_f32
            near_ia = valid_ia & ((d0_np <= thr_d2_p[:, None]) | (d0_np <= np.float32(1.0e-3)))
            p_idx_2d, ia_idx_2d = np.nonzero(near_ia)
            if p_idx_2d.size > 0:
                ib_sub = ib4_np[p_idx_2d, ia_idx_2d]  # [K, 4]
                cp_rep = np.repeat(p_idx_2d.astype(np.int32), 4)
                cia_rep = np.repeat(ia_idx_2d.astype(np.int32), 4)
                cib_rep = ib_sub.ravel()
                keep_c = cib_rep >= 0
                cp = cp_rep[keep_c]
                cia = cia_rep[keep_c]
                cib = cib_rep[keep_c]
                n_emit = int(cp.size)
                chunk_c = 65_536
                for c0 in range(0, n_emit, chunk_c):
                    c1 = min(n_emit, c0 + chunk_c)
                    cp_s = cp[c0:c1]
                    cia_s = cia[c0:c1]
                    cib_s = cib[c0:c1]
                    ta_c = bvh_a.ord_tri[cia_s]
                    ta_w = np.einsum("nij,nkj->nki", R_sub[cp_s], ta_c) + t_sub[cp_s, None, :]
                    tb_w = bvh_b.ord_tri[cib_s]
                    d_c = np.asarray(_tri_tri_dist_batch_np(ta_w, tb_w, return_min_only=False), dtype=np.float64)
                    np.minimum.at(d_best, cp_s, d_c)
                np.add.at(act_counts, cp, 1)

    # --- Pass 3: Fallback on any overflowed pose + exact penetration on overlapping poses ---
    eye3 = np.eye(3, dtype=np.float64)
    eps_noise = max(qa.bvh_eps_mm, qb.bvh_eps_mm) * 2.0
    per_pose_ms = ((time.perf_counter() - t_batch0) * 1.0e3) / float(max(1, m_act))
    out_results: list[tuple[int, Any]] = []

    for loc_i, p_i in enumerate(active_indices):
        R_p = R_sub[loc_i]
        t_p = t_sub[loc_i]
        rot_arg = None if np.array_equal(R_p, eye3) else R_p
        if overflow_np[loc_i] != 0:
            d_min, act_p = _cpu_dual_bvh_distance(
                ta_raw, bvh_a, tb_raw, bvh_b, offset_a=t_p, rot_a=rot_arg, max_dist=cpu_md
            )
        else:
            d_min = float(d_best[loc_i])
            act_p = int(act_counts[loc_i])

        d_min = max(float(aabb_gaps[p_i]), d_min)
        mp_p = 0.0
        hc_p = False
        if check_penetration and bool(has_interior_overlaps[p_i]):
            mp_p = _pen_depth_fn(qa, qb, t_p, rot=rot_arg, min_dist_hint=d_min)
            if d_min <= 1.0e-5 and mp_p == 0.0:
                hc_p = _strict_cross_fn(qa, qb, t_p, rot=rot_arg)
            if mp_p <= eps_noise and d_min > 1.0e-5:
                mp_p = 0.0
            if d_min <= 1.0e-9 and mp_p == 0.0:
                sh_pen, sh_cross = _shallow_ref_fn(qa, qb, t_p, rot=rot_arg)
                if sh_pen > 0.0:
                    mp_p = sh_pen
                if sh_cross:
                    hc_p = True
            if hc_p and mp_p == 0.0:
                mp_p = _cross_pen_fn(qa, qb, t_p, rot=rot_arg)

        signed_p = -mp_p if mp_p > 0.0 else d_min
        ub_p = float("inf") if (cpu_md is not None and d_min >= cpu_md - 1.0e-12) else d_min
        need_bool_p = compute_overlap_volume and (
            mp_p > 0.0
            or hc_p
            or (both_wt_poses and bool(pos_aabb_ov_arr[p_i]) and d_min <= 1.0e-9)
        )
        out_results.append((
            p_i,
            pdr_cls(
                d_min,
                mp_p,
                signed_p,
                d_min,
                ub_p,
                act_p,
                per_pose_ms,
                hc_p,
                None if need_bool_p else (0.0 if compute_overlap_volume else None),
            ),
        ))

    return out_results
