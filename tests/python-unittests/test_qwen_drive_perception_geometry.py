# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host-side geometry precompute for the Qwen-Drive BEV perception head.

These are the invariants the exported graphs silently depend on: array layout, the
integer conversion asymmetry, and the gather/scatter pair that replaces the
reference ``topk``/``scatter_add`` rebatch. Agreement with the released formula on
real calibration is checked against the reference implementation itself by
``qwen_drive_validation/perception_geometry_check.py``, which needs the source tree
and a GPU; nothing here does.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tensorrt_edgellm.models.qwen_drive import perception_geometry as geo

# A pinhole camera with a 500 px focal length on the 896x512 input the head was
# trained with, at 10 m along ego z, so the analytic projections stay readable.
_INTRINSIC = np.array([[500.0, 0.0, 448.0, 0.0], [0.0, 500.0, 256.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
_EGO2CAM = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 10.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
LIDAR2IMG = np.stack([_INTRINSIC @ _EGO2CAM, _INTRINSIC @ _EGO2CAM])
IDENTITY_LIDAR2IMG = np.tile(_INTRINSIC[None], (2, 1, 1))
LIDAR2EGO = np.tile(np.eye(4, dtype=np.float32)[None], (2, 1, 1))


def _translation(z: float) -> np.ndarray:
    ego = np.eye(4, dtype=np.float32)
    ego[2, 3] = z
    return ego[None]


def test_rig_constants_are_one_system():
    """Voxel grid, pillar split and feature levels have to agree with each other; a
    single edited constant shifts features without failing anywhere else."""
    assert np.allclose(
        (geo.DET_PC_RANGE[3:5] - geo.DET_PC_RANGE[0:2]) / geo.UVTR_VOXEL_SIZE[:2], geo.VOXEL_SHAPE[:2])
    assert (geo.DET_PC_RANGE[5] - geo.DET_PC_RANGE[2]) / geo.UVTR_VOXEL_SIZE[2] == pytest.approx(
        geo.VOXEL_SHAPE[2])
    tokens = np.prod(geo.SCA_SPATIAL_SHAPES, axis=1)
    assert geo.SCA_LEVEL_START_INDEX.tolist() == list(np.cumsum(tokens)[:-1])
    assert geo.SCA_SPATIAL_SHAPES.tolist() == [[64, 112], [32, 56], [16, 28], [8, 14]]


def test_frustum_matches_the_image_resolution():
    frustum = geo.build_frustum()
    assert frustum.shape == (56, 32, 118, 3)
    assert frustum.dtype == np.float32
    assert tuple(frustum[0, 0, 0]) == (0.0, 0.0, 1.0)
    assert tuple(frustum[-1, -1, -1]) == (880.0, 496.0, 59.5)
    assert np.all(np.diff(frustum[:, 0, 0, 0]) == 16.0)
    assert np.all(np.diff(frustum[0, :, 0, 1]) == 16.0)
    assert np.all(np.diff(frustum[0, 0, :, 2]) == 0.5)


def test_voxel_coords_layout_and_range():
    coords, mask = geo.build_voxel_coords(IDENTITY_LIDAR2IMG, LIDAR2EGO, geo.build_frustum())
    assert coords.shape == (2, 118, 32, 56, 4)
    assert coords.dtype == np.int32
    assert mask.shape == (2, 118, 32, 56) and mask.dtype == bool
    assert (coords[..., 0] == 0).all(), "batch index must stay zero for a single sweep"
    inside = coords[mask]
    assert inside.size
    assert (inside[..., 1:] >= 0).all()
    assert (inside[..., 1:] < np.array(geo.VOXEL_SHAPE)).all()


def test_voxel_coords_are_the_analytic_unprojection():
    # The frustum sample at pixel (448, 256) is the optical axis: at 1 m depth it
    # is ego (0, 0, 1), i.e. BEV cell (100, 100) on slab 9.
    frustum = np.zeros((1, 1, 1, 3), dtype=np.float32)
    frustum[0, 0, 0] = (448.0, 256.0, 1.0)
    coords, mask = geo.build_voxel_coords(IDENTITY_LIDAR2IMG[:1], LIDAR2EGO[:1], frustum)
    assert coords[0, 0, 0, 0].tolist() == [0, 100, 100, 9]
    assert bool(mask[0, 0, 0, 0])

    # 102.4 m beside the axis at 1 m depth: voxel -100, dropped rather than wrapped.
    frustum[0, 0, 0, 0] = -50760.0
    coords, mask = geo.build_voxel_coords(IDENTITY_LIDAR2IMG[:1], LIDAR2EGO[:1], frustum)
    assert coords[0, 0, 0, 0, 1] == -100
    assert not bool(mask[0, 0, 0, 0])


def test_voxel_index_conversion_truncates_toward_zero():
    """A point a little below the range lands on slab 0 and survives the bounds
    check; only a whole slab below does. The released kernel truncates, so the
    trained weights saw exactly this asymmetry."""
    frustum = np.zeros((1, 1, 1, 3), dtype=np.float32)
    frustum[0, 0, 0] = (448.0, 256.0, 1.0)
    for offset, index, valid in ((-5.5, 0, True), (-7.0, -1, False)):
        coords, mask = geo.build_voxel_coords(IDENTITY_LIDAR2IMG[:1], _translation(offset), frustum)
        assert coords[0, 0, 0, 0, 3] == index, f"lidar2ego z offset {offset}"
        assert bool(mask[0, 0, 0, 0]) == valid, f"lidar2ego z offset {offset}"


def test_voxel_scatter_segments_points_by_voxel():
    # Three valid frustum points in a 2x2 grid of one camera/sweep/depth, two of
    # them in the same voxel, ordered so that the shared voxel sorts last.
    packed_coords = np.zeros((1, 1, 2, 2, 4), dtype=np.int32)
    packed_coords[0, 0, 0, 0] = (0, 0, 0, 0)
    packed_coords[0, 0, 0, 1] = (0, 1, 2, 3)
    packed_coords[0, 0, 1, 0] = (0, 1, 2, 3)
    packed_mask = np.array([[[[True, True], [True, False]]]])

    tables = geo.voxel_scatter(packed_coords, packed_mask, num_cams=1, voxel_shape=(24, 24, 24))
    assert tables["coords"].tolist() == [[0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 2, 3]]
    assert tables["point_indices"].tolist() == [0, 1, 2]

    ranks = (tables["coords"][:, 1] * 24 * 24 + tables["coords"][:, 2] * 24 +
             tables["coords"][:, 3])
    sorted_ranks = ranks[tables["sort_indices"]]
    assert np.all(np.diff(sorted_ranks) >= 0), "the kernel walks ranks in order"
    assert tables["interval_starts"].tolist() == [0, 1]
    assert tables["interval_lengths"].tolist() == [1, 2]
    assert int(tables["interval_lengths"].sum()) == tables["coords"].shape[0]


def test_reference_points_layout():
    ref_2d, ref_3d = geo.build_reference_points()
    assert ref_2d.shape == (geo.BEV_H * geo.BEV_W, 2)
    assert ref_3d.shape == (geo.NUM_POINTS_IN_PILLAR, geo.BEV_H * geo.BEV_W, 3)
    assert ref_2d.dtype == ref_3d.dtype == np.float32
    assert ref_3d.min() >= 0.0 and ref_3d.max() <= 1.0

    # Every pillar of a query shares its BEV cell, and cells are row-major with x
    # varying fastest -- the order the exported BEV tokens are in.
    assert np.allclose(ref_3d[:, :, :2], ref_3d[0, :, :2][None])
    assert np.allclose(ref_2d, ref_3d[0, :, :2])
    assert np.all(np.diff(ref_3d[:, :, 2], axis=0) > 0)
    xs = (np.arange(geo.BEV_W) + 0.5) / geo.BEV_W
    ys = (np.arange(geo.BEV_H) + 0.5) / geo.BEV_H
    assert np.allclose(ref_2d[1], (xs[1], ys[0]))
    assert np.allclose(ref_2d[geo.BEV_W], (xs[0], ys[1]))


def test_project_reference_points_normalizes_and_masks():
    # Pillar centres of the BEV cell grid, at 10 m and 5 m in front of the camera.
    ref_3d = np.array([[[0.5, 0.5, 0.5]], [[0.5, 0.5, 0.0]], [[0.0, 0.0, 0.0]]],
                      dtype=np.float32)
    projection, bev_mask = geo.project_reference_points(ref_3d, LIDAR2IMG, LIDAR2EGO,
                                                        geo.DET_PC_RANGE, (512, 896))
    assert projection.shape == (2, 1, 3, 2) and bev_mask.shape == (2, 1, 3)
    assert projection.dtype == np.float32 and bev_mask.dtype == bool

    # Ego (0, 0, *) is on the axis, so it normalizes to the principal point.
    assert np.allclose(projection[:, 0, :2], 0.5, atol=1e-6)
    assert bev_mask[:, 0, :2].all()

    # Ego (-51.2, -51.2, -5) is at 500 * -51.2 / 5 + 448 = -4672 px: dropped.
    assert not bev_mask[:, 0, 2].any()

    # Below the camera plane the depth test wins instead of mirroring the point,
    # and the division by the clamped depth must not produce a NaN.
    below = np.array([[[1.0, 1.0, -1.0]]], dtype=np.float32)
    projection, bev_mask = geo.project_reference_points(below, LIDAR2IMG[:1], LIDAR2EGO[:1],
                                                        geo.DET_PC_RANGE, (512, 896))
    assert not bev_mask[0].any()
    assert np.isfinite(projection).all()


def test_sca_rebatch_gather_and_scatter_are_inverses():
    rng = np.random.RandomState(0)
    bev_mask = rng.rand(3, 17, 4) > 0.35
    capacity = 32
    tables = geo.build_sca_rebatch(bev_mask, capacity=capacity)

    assert tables["gather_indices"].shape == (3, capacity)
    assert tables["gather_indices"].dtype == np.int32
    assert tables["scatter_indices"].shape == (3, 17)
    assert tables["gather_mask"].shape == (3, capacity)
    assert tables["normalize"].shape == (17,)

    any_pillar = bev_mask.any(axis=-1)
    assert tables["valid_counts"].tolist() == any_pillar.sum(axis=-1).tolist()
    assert np.allclose(tables["normalize"], np.clip(any_pillar.sum(axis=0), 1, None))

    for cam in range(3):
        valid = np.flatnonzero(any_pillar[cam])
        count = int(tables["valid_counts"][cam])
        assert tables["gather_indices"][cam, :count].tolist() == valid.tolist()
        assert np.allclose(tables["gather_mask"][cam, :count], 1.0)
        assert np.allclose(tables["gather_mask"][cam, count:], 0.0)
        assert tables["scatter_indices"][cam, valid].tolist() == list(range(count))
        assert (tables["scatter_indices"][cam, ~any_pillar[cam]] == capacity).all()
        # Gathering the scatter table is the identity on valid rows: that is the
        # replacement for the reference scatter_add.
        assert np.array_equal(tables["gather_indices"][cam,
                                                      tables["scatter_indices"][cam, valid]], valid)


def test_sca_rebatch_rejects_an_overfull_capacity():
    with pytest.raises(ValueError, match="beyond the export capacity"):
        geo.build_sca_rebatch(np.ones((2, 6, 4), dtype=bool), capacity=5)


def test_occ_grid_windows():
    nuscenes, height, width = geo.build_occ_grid(geo.NUSCENES_OCC_PC_RANGE,
                                                 geo.NUSCENES_OCC_VOXEL_SIZE)
    assert nuscenes.shape == (1, geo.OCC_PILLAR_H, height, width, 3)
    assert (height, width) == (200, 200)
    assert nuscenes.dtype == np.float32
    assert nuscenes.min() >= -1.0 and nuscenes.max() <= 1.0

    # The nuScenes window is narrower than the detection BEV, so its grid stays
    # strictly inside; nuPlan covers it and nearly reaches the edge.
    assert nuscenes[..., 0].max() < 1.0 and nuscenes[..., 0].min() > -1.0
    nuplan, nuplan_h, nuplan_w = geo.build_occ_grid(geo.NUPLAN_OCC_PC_RANGE,
                                                    geo.NUPLAN_OCC_VOXEL_SIZE)
    assert (nuplan_h, nuplan_w) == (height, width)
    assert nuplan[..., 0].max() > nuscenes[..., 0].max()

    # The z axis spans the pillar and is constant over the BEV plane.
    assert np.allclose(nuscenes[..., 2], nuscenes[0, :, 0, 0, 2][:, None, None])
    assert np.all(np.diff(nuscenes[0, :, 0, 0, 2]) > 0)


def test_map_grid_crop():
    grid = geo.build_map_grid()
    assert grid.shape == (200, 400, 2)
    assert np.all(np.diff(grid[0, :, 0]) > 0)
    assert np.allclose(grid[0, :, 1], grid[0, 0, 1])
    assert np.all(np.diff(grid[:, 0, 1]) > 0)
    assert np.allclose(grid[:, 0, 0], grid[0, 0, 0])
    assert grid.min() > -1.0 and grid.max() < 1.0


def test_precompute_needs_no_torch():
    """The C++ runtime and the Python runner share this contract, so the module
    itself must stay numpy-only even though the package it lives in imports torch."""
    source = Path(geo.__file__)
    code = ("import sys, importlib.util;"
            f"spec = importlib.util.spec_from_file_location('geo', r'{source}');"
            "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module);"
            "assert 'torch' not in sys.modules, 'torch leaked into the geometry precompute'")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
