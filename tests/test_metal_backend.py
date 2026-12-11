"""Regression cases for the optional Apple Silicon backend."""
from __future__ import annotations

import math

import numpy as np
import pytest

from runout import GpuBvhPart, metal_available, pair_distance_poses_gpu
from runout import metal_bvh

pytestmark = pytest.mark.skipif(not metal_available(), reason="requires Apple Metal")


def test_competing_near_edge_faces() -> None:
    # The vertical faces miss the diagonal of A by different distances.
    # Both lie within the padded intersection tolerance for a 400 mm edge.
    a = GpuBvhPart("a", [[0, 0, 0], [400, 0, 0], [0, 400, 0]], [[0, 1, 2]],
                   max_bvh_edge_mm=1000, device="metal")
    verts = []
    for x, gap in [(200, 0.18), (100, 0.12)]:
        y = 400 - x + gap
        verts.extend([[x, y, -1], [x + 1, y - 1, 1], [x, y, 1]])
    b = GpuBvhPart("b", verts, [[0, 1, 2], [3, 4, 5]], max_bvh_edge_mm=1000, device="metal")
    result, = pair_distance_poses_gpu(a, b, np.eye(4)[None], check_penetration=False)
    assert result.min_distance_mm == pytest.approx(0.12 / math.sqrt(2), abs=1e-11)


def test_retry_kernel_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    from runout.runtime import fp64_precision_self_test

    monkeypatch.setattr(metal_bvh, "_METAL_KERNELS", {})
    create_kernel = metal_bvh.mx.fast.metal_kernel

    def unavailable(**kwargs):
        if kwargs["name"] == "runout_bvh_ray_parity_sah":
            raise RuntimeError("interrupted compilation")
        return create_kernel(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(metal_bvh.mx.fast, "metal_kernel", unavailable)
        with pytest.raises(RuntimeError, match="interrupted compilation"):
            fp64_precision_self_test("metal")
    assert fp64_precision_self_test("metal")["passed"]


@pytest.mark.parametrize("depth", [60, 65])
def test_wall_exit_survives_deep_traversal(depth: int) -> None:
    from runout.cpu_bvh import _build_cpu_bvh

    target = np.array([[-1., -1., 1.], [1., -1., 1.], [-1., 1., 1.]])
    triangles = np.repeat(target[None], depth + 1, axis=0)
    triangles[1:, :, 0] += 3.
    bvh = _build_cpu_bvh(triangles)
    # A binary comb with deliberately loose, conservative bounds. Its leftmost
    # leaf owns the sole exit. Every descent leaves another pending sibling.
    nodes = 2 * depth + 1
    bvh.left = np.zeros(nodes, dtype=np.int32)
    bvh.right = np.zeros(nodes, dtype=np.int32)
    bvh.left[:depth] = np.arange(1, depth + 1)
    bvh.right[:depth] = np.arange(depth + 1, nodes)
    bvh.leaf_count = np.ones(nodes, dtype=np.int32)
    bvh.leaf_count[:depth] = 0
    bvh.leaf_start = np.zeros(nodes, dtype=np.int32)
    bvh.leaf_start[depth:] = bvh.inv_order
    for axis in "xyz":
        setattr(bvh, "lo32_" + axis, np.full(nodes, -10, dtype=np.float32))
        setattr(bvh, "hi32_" + axis, np.full(nodes, 10, dtype=np.float32))
    normals = np.tile([0., 0., 1.], (depth + 1, 1))
    chords, _, valid = metal_bvh.metal_raycast_wall_thickness(
        triangles, normals, np.repeat(normals[:, None], 3, axis=1), bvh,
        np.array([1]), np.array([[-0.4, -0.4, 0.]]), np.array([[0., 0., 1.]]),
        max_t=10., cos_opening=0.5, min_t=0.,
    )
    assert valid.tolist() == [True]
    assert chords.tolist() == [1.]


def test_pose_order_across_dispatch_boundary() -> None:
    verts = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    faces = [[0, 1, 2]]
    a = GpuBvhPart("a", verts, faces, device="metal")
    b = GpuBvhPart("b", verts, faces, device="metal")
    poses = np.repeat(np.eye(4)[None], 515, axis=0)
    poses[:, 2, 3] = np.arange(1, 516) / 16.
    result = pair_distance_poses_gpu(a, b, poses, check_penetration=False)
    assert [r.min_distance_mm for r in result] == poses[:, 2, 3].tolist()
