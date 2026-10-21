# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Calibration-only geometry for the Qwen-Drive BEV perception stack.

The perception head derives everything it samples from the frame calibration
(``lidar2img``/``lidar2ego``): the frustum unprojection into ego voxels, the BEV
reference points projected into each camera, the per-camera valid-query lists
SpatialCrossAttention rebatches with ``topk``/``scatter_add``, and the grids that
resample the BEV volume into the occupancy and map windows.

Those derivations use ``torch.inverse``, ``argsort``, ``topk`` and python-level
shapes, so they are data-dependent or unsupported by TensorRT, and they are
identical for every layer of the head. The exported graphs therefore take their
results as inputs instead of recomputing them, and this module is the single host
implementation of that precompute: float32 numpy arithmetic, so the Python runner
and the C++ runtime can share one contract, with torch used only to mint the
bfloat16 query lattice the checkpoint was trained against.

Returned arrays target batch size 1 and a single sweep, the only configuration
the released checkpoint infers with. Feature layouts (:data:`SCA_SPATIAL_SHAPES`,
:data:`BEV_SPATIAL_SHAPES`) are constants fixed by the 896x512 camera input the
model was trained on, and :data:`SCA_CAPACITY` bounds the rebatch padding.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch

__all__ = [
    "BEV_SPATIAL_SHAPES",
    "DET_PC_RANGE",
    "DET_VOXEL_SIZE",
    "NUPLAN_OCC_PC_RANGE",
    "NUPLAN_OCC_VOXEL_SIZE",
    "NUSCENES_OCC_PC_RANGE",
    "NUSCENES_OCC_VOXEL_SIZE",
    "SCA_SPATIAL_SHAPES",
    "axis_center_coords",
    "build_frustum",
    "build_map_grid",
    "build_occ_grid",
    "build_reference_points",
    "build_sca_rebatch",
    "build_voxel_coords",
    "project_reference_points",
    "voxel_scatter",
]

DET_PC_RANGE = np.array((-51.2, -51.2, -5.0, 51.2, 51.2, 5.4),
                        dtype=np.float32)
DET_VOXEL_SIZE = np.array((102.4 / 200, 102.4 / 200, 5.4 - -5.0),
                          dtype=np.float32)
NUSCENES_OCC_PC_RANGE = np.array((-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                                 dtype=np.float32)
NUSCENES_OCC_VOXEL_SIZE = np.array((80.0 / 200, 80.0 / 200, 6.4),
                                   dtype=np.float32)
NUPLAN_OCC_PC_RANGE = np.array((-50.0, -50.0, -4.0, 50.0, 50.0, 4.0),
                               dtype=np.float32)
NUPLAN_OCC_VOXEL_SIZE = np.array((100.0 / 200, 100.0 / 200, 8.0 / 16),
                                 dtype=np.float32)
MAP_XBOUND = (-30.0, 30.0, 0.15)
MAP_YBOUND = (-15.0, 15.0, 0.15)

FRUSTUM_RANGE = np.array((0.0, 0.0, 1.0, 896.0, 512.0, 60.0), dtype=np.float32)
FRUSTUM_SIZE = np.array((16.0, 16.0, 0.5), dtype=np.float32)

BEV_H = BEV_W = 200
OCC_PILLAR_H = 16
NUM_POINTS_IN_PILLAR = 4
# The UVTR voxel size differs from the detection one only in Z: the pillar axis
# is split into ``OCC_PILLAR_H`` slabs instead of one.
UVTR_VOXEL_SIZE = np.array(
    (DET_VOXEL_SIZE[0], DET_VOXEL_SIZE[1],
     (DET_PC_RANGE[5] - DET_PC_RANGE[2]) / OCC_PILLAR_H),
    dtype=np.float32)
VOXEL_SHAPE = (BEV_W, BEV_H, OCC_PILLAR_H)

BEV_SPATIAL_SHAPES = np.array(((BEV_H, BEV_W), ), dtype=np.int64)
BEV_LEVEL_START_INDEX = np.zeros(1, dtype=np.int64)
SCA_SPATIAL_SHAPES = np.array(((64, 112), (32, 56), (16, 28), (8, 14)),
                              dtype=np.int64)
SCA_LEVEL_START_INDEX = np.prod(SCA_SPATIAL_SHAPES,
                                axis=1).cumsum(dtype=np.int64)[:-1]

# SpatialCrossAttention processes a fixed number of rebatched queries per camera.
# The released checkpoint's rigs need at most ~10k of the 40k BEV queries per
# camera, so 10240 keeps the padding cost at ~1.4x the real work.
SCA_CAPACITY = 10240


def _arange(start: float, stop: float, step: float) -> np.ndarray:
    """``torch.arange`` in float32: ``ceil((stop - start) / step)`` values of
    ``start + i * step``, which differs from ``np.arange`` on the endpoint count."""
    count = max(
        int(np.ceil(
            (np.float32(stop) - np.float32(start)) / np.float32(step))), 0)
    return (np.float32(start) +
            np.arange(count, dtype=np.float32) * np.float32(step)).astype(
                np.float32)


def _round_bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 precision (ties to even) and widen back.

    The reference runs its geometry on the bfloat16 model tensor, so values that
    look float32 in the trace are only representable at bfloat16 granularity.
    """
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.array(rounded.view(np.float32))


def _first_transform(transform: np.ndarray, name: str) -> np.ndarray:
    """Reduce a calibration entry to one 4x4 float32 matrix.

    The loader stacks ``lidar2ego`` once per camera; the reference keeps only the
    first copy, and the rig is rigid so the copies are equal.
    """
    mat = np.asarray(transform, dtype=np.float32)
    while mat.ndim > 2:
        mat = mat[0]
    if mat.shape != (4, 4):
        raise ValueError(
            f"{name} must reduce to (4, 4), got {np.asarray(transform).shape}")
    return mat


def build_frustum(frustum_range: Sequence[float] = FRUSTUM_RANGE,
                  frustum_size: Sequence[float] = FRUSTUM_SIZE) -> np.ndarray:
    """The ``(W, H, D, 3)`` image-space frustum grid ``(u, v, depth)`` in float32.

    The reference keeps this grid out of the module state so that a bf16 model
    cast never touches it, and the unprojection below stays in float32 too.
    """
    axes = [
        _arange(float(frustum_range[i]), float(frustum_range[i + 3]),
                float(frustum_size[i])) for i in range(3)
    ]
    return np.stack(np.meshgrid(axes[0], axes[1], axes[2], indexing="ij"),
                    axis=-1).astype(np.float32)


def build_voxel_coords(
    lidar2img: np.ndarray,
    lidar2ego: np.ndarray,
    frustum: np.ndarray,
    pc_range: np.ndarray = DET_PC_RANGE,
    voxel_size: np.ndarray = UVTR_VOXEL_SIZE,
    voxel_shape: Sequence[int] = VOXEL_SHAPE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unproject the frustum grid into ego-frame voxel indices.

    ``lidar2img`` is ``(N_cam, 4, 4)``. Returns ``(coords, mask)`` shaped
    ``(N_cam, D, H, W, 4)`` int32 and ``(N_cam, D, H, W)`` bool, where the trailing
    coord axis is ``(batch, x, y, z)`` and ``batch`` is always 0.

    Index conversion truncates toward zero, so points a little below the range
    land on slab 0 and survive the bounds check; that is what the trained model
    saw, so it is kept.
    """
    matrices = np.asarray(lidar2img, dtype=np.float32)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(
            f"lidar2img must be (N_cam, 4, 4), got {matrices.shape}")
    n_cams = matrices.shape[0]
    ego = _first_transform(lidar2ego, "lidar2ego")
    width, height, depth = frustum.shape[:3]

    homogeneous = np.concatenate([
        frustum[..., :2] * frustum[..., 2:3],
        frustum[..., 2:3],
        np.ones(frustum.shape[:3] + (1, ), dtype=np.float32),
    ],
                                 axis=-1).reshape(-1, 4)

    rays = np.einsum("nij,qj->nqi", np.linalg.inv(matrices), homogeneous)
    ego_points = np.einsum("ij,nqj->nqi", ego, rays)
    xyz = np.trunc(
        (ego_points[..., :3] - pc_range[:3]) / voxel_size[:3]).astype(np.int32)
    coords = np.concatenate(
        [np.zeros(xyz.shape[:2] + (1, ), dtype=np.int32), xyz], axis=-1)
    coords = coords.reshape(n_cams, width, height, depth,
                            4).transpose(0, 3, 2, 1, 4)

    x_max, y_max, z_max = (int(v) for v in voxel_shape)
    mask = ((coords[..., 1] >= 0) & (coords[..., 1] < x_max) &
            (coords[..., 2] >= 0) & (coords[..., 2] < y_max) &
            (coords[..., 3] >= 0) & (coords[..., 3] < z_max))
    return coords, mask


def voxel_scatter(
        coords: np.ndarray,
        mask: np.ndarray,
        num_cams: int,
        voxel_shape: Sequence[int] = VOXEL_SHAPE) -> Dict[str, np.ndarray]:
    """Flatten, rank and segment the valid frustum points for the voxel-pool kernel.

    Mirrors the bookkeeping ``voxel_pool_depth`` does before launching its
    kernel: every surviving point gets a flat voxel ``rank``, points are grouped
    by rank, and the group boundaries in the sorted order become
    ``interval_starts``/``interval_lengths``.

    Only the boundaries matter, not the order inside a tie, so any stable sort of
    ``ranks`` reproduces the reference.
    """
    x_size, y_size, z_size = (int(v) for v in voxel_shape)
    depth, height, width = mask.shape[1:4]

    flat_mask = mask.reshape(-1)
    point_indices = np.flatnonzero(flat_mask).astype(np.int32)
    flat_coords = coords.reshape(-1, 4)[flat_mask].astype(np.int32)
    camera_indices = (point_indices // (depth * height * width)) % num_cams
    ranks = (flat_coords[:, 0] * num_cams * x_size * y_size * z_size +
             camera_indices * x_size * y_size * z_size +
             flat_coords[:, 1] * y_size * z_size + flat_coords[:, 2] * z_size +
             flat_coords[:, 3])

    order = np.argsort(ranks, kind="stable").astype(np.int32)
    sorted_ranks = ranks[order]
    starts = np.flatnonzero(
        np.concatenate(([True], sorted_ranks[1:]
                        != sorted_ranks[:-1]))).astype(np.int32)
    lengths = np.diff(np.concatenate(
        (starts, [sorted_ranks.shape[0]]))).astype(np.int32)
    return {
        "coords": flat_coords,
        "point_indices": point_indices,
        "sort_indices": order,
        "interval_starts": starts,
        "interval_lengths": lengths,
    }


def _bf_linspace(start: float, stop: float, num: int,
                 divisor: float) -> np.ndarray:
    """The reference query lattice: ``torch.linspace`` in bfloat16, then divided.

    The checkpoint was fit against ``torch.linspace(..., dtype=bfloat16)``, whose
    bfloat16 accumulation does not equal a float32 grid rounded to bfloat16 (it
    drifts by one lattice step in the middle of the range). Generating it with
    torch is the only way to hand the heads the same sampling positions, so this
    one call is the exception to the numpy-only rule above; the result stays a
    float32 array, and everything downstream is calibration arithmetic only.
    """
    grid = torch.linspace(start, stop, num, dtype=torch.bfloat16) / divisor
    return grid.float().numpy().astype(np.float32)


def build_reference_points(
    bev_h: int = BEV_H,
    bev_w: int = BEV_W,
    num_points_in_pillar: int = NUM_POINTS_IN_PILLAR,
    pillar_height: float = 10.4,
) -> Tuple[np.ndarray, np.ndarray]:
    """BEV reference points, normalized to ``[0, 1]`` in the BEV window.

    Returns ``(ref_2d, ref_3d)`` shaped ``(bev_h * bev_w, 2)`` for temporal
    self-attention and ``(num_points_in_pillar, bev_h * bev_w, 3)`` for the camera
    projection, both query-major in row-major ``(y, x)`` order. The values are
    bfloat16-quantized because the reference hands them straight to the attention
    layers, which sample in the model dtype.
    """
    xs = _bf_linspace(0.5, bev_w - 0.5, bev_w, bev_w)
    ys = _bf_linspace(0.5, bev_h - 0.5, bev_h, bev_h)
    ref_2d = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]),
                      axis=-1).reshape(-1, 2).astype(np.float32)

    zs = _bf_linspace(0.5, pillar_height - 0.5, num_points_in_pillar,
                      pillar_height)
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    ref_3d = np.stack((grid_x, grid_y, grid_z), axis=-1)
    ref_3d = ref_3d.transpose(2, 1, 0, 3).reshape(num_points_in_pillar, -1, 3)
    return ref_2d, ref_3d.astype(np.float32)


def project_reference_points(
    ref_3d: np.ndarray,
    lidar2img: np.ndarray,
    lidar2ego: np.ndarray,
    pc_range: np.ndarray = DET_PC_RANGE,
    image_shape: Sequence[int] = (512, 896),
) -> Tuple[np.ndarray, np.ndarray]:
    """Project ego-frame BEV pillars into every camera.

    ``image_shape`` is the ``(height, width)`` of the *first* camera: the
    reference divides every camera's u by ``img_shape[0][1]`` and v by
    ``img_shape[0][0]``, which is exact for a rig resized to a common size and is
    reproduced as-is.

    The calibration and the metric rescale are quantized to bfloat16 because the
    reference builds both through its bfloat16 model tensor before widening to
    float32; the projection itself then runs in float32. Dropping either rounding
    moves near-camera sampling locations by tens of pixels and flips the frame
    border mask.

    Returns ``(reference_points_cam, bev_mask)`` shaped
    ``(N_cam, num_query, num_points_in_pillar, 2)`` float32 and
    ``(N_cam, num_query, num_points_in_pillar)`` bool, where the coordinates are
    normalized pixels and the mask drops points behind the camera or outside the
    frame.
    """
    matrices = _round_bf16(np.asarray(lidar2img, dtype=np.float32))
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(
            f"lidar2img must be (N_cam, 4, 4), got {matrices.shape}")
    img_h, img_w = float(image_shape[0]), float(image_shape[1])

    points = np.asarray(ref_3d, dtype=np.float32).copy()
    for axis in range(3):
        span = np.float32(float(pc_range[axis + 3]) - float(pc_range[axis]))
        origin = np.float32(float(pc_range[axis]))
        points[..., axis] = _round_bf16(
            _round_bf16(points[..., axis] * span) + origin)
    points = np.concatenate(
        [points, np.ones(points.shape[:-1] + (1, ), dtype=np.float32)],
        axis=-1)

    # Reference points are ego-frame: compose lidar2img with the ego->lidar
    # inverse before projecting.
    ego = _round_bf16(_first_transform(lidar2ego, "lidar2ego"))
    camera_matrices = matrices @ np.linalg.inv(ego)
    projected = np.einsum("cij,pqj->pqci", camera_matrices, points)

    valid_depth = projected[..., 2:3] > 1e-5
    uv = projected[..., 0:2] / np.maximum(projected[..., 2:3],
                                          np.float32(1e-5))
    uv[..., 0] /= img_w
    uv[..., 1] /= img_h
    in_frame = (uv[..., 1:2] > 0.0) & (uv[..., 1:2] < 1.0) & (
        uv[..., 0:1] > 0.0) & (uv[..., 0:1] < 1.0)
    bev_mask = np.nan_to_num(
        (valid_depth & in_frame).astype(np.uint8)).astype(bool)
    uv = np.nan_to_num(uv)

    # The pillar axis moves last, matching the reference permute that SpatialCross
    # Attention and the voxel queue both index by (N_cam, query, pillar).
    return uv.transpose(2, 1, 0,
                        3).astype(np.float32), bev_mask.transpose(2, 1, 0,
                                                                  3)[..., 0]


def build_sca_rebatch(bev_mask: np.ndarray,
                      capacity: int = SCA_CAPACITY) -> Dict[str, np.ndarray]:
    """Static-capacity rebatch tables for SpatialCrossAttention.

    ``bev_mask`` is ``(N_cam, num_query, num_points_in_pillar)`` as returned by
    :func:`project_reference_points`. The reference gathers, per camera, the
    ``topk`` valid queries and scatters the attention results back into the BEV
    grid; here each camera's gather list is padded to ``capacity`` and the scatter
    becomes a gather with the inverse permutation, whose absent entries point at a
    reserved all-zero row ``capacity``.

    Keys: ``gather_indices`` ``(N_cam, capacity)`` int32, ``gather_mask``
    ``(N_cam, capacity)`` float32 (zero on padded rows), ``scatter_indices``
    ``(N_cam, num_query)`` int32, ``valid_counts`` ``(N_cam,)`` int32 and
    ``normalize`` ``(num_query,)`` float32 (cameras seeing the query, >= 1).
    """
    n_cams, num_query, _ = bev_mask.shape
    any_pillar = bev_mask.any(axis=-1)
    valid_counts = any_pillar.sum(axis=-1).astype(np.int32)
    if int(valid_counts.max()) > capacity:
        raise ValueError(
            f"SpatialCrossAttention needs {int(valid_counts.max())} query slots, "
            f"beyond the export capacity {capacity}")

    gather_indices = np.zeros((n_cams, capacity), dtype=np.int32)
    gather_mask = np.zeros((n_cams, capacity), dtype=np.float32)
    scatter_indices = np.full((n_cams, num_query), capacity, dtype=np.int32)
    for cam in range(n_cams):
        valid = np.flatnonzero(any_pillar[cam]).astype(np.int32)
        count = int(valid_counts[cam])
        gather_indices[cam, :count] = valid
        gather_mask[cam, :count] = 1.0
        scatter_indices[cam, valid] = np.arange(count, dtype=np.int32)
    return {
        "gather_indices": gather_indices,
        "gather_mask": gather_mask,
        "scatter_indices": scatter_indices,
        "valid_counts": valid_counts,
        "normalize": np.clip(any_pillar.sum(axis=0), 1,
                             None).astype(np.float32),
    }


def axis_center_coords(target_min: float, target_max: float, source_min: float,
                       source_max: float, source_size: int,
                       target_size: int) -> np.ndarray:
    """Normalized center coordinates of a resampling window inside its source.

    Same arithmetic as the reference helper, including the clamp to ``[-1, 1]``
    that turns out-of-range occupancy voxels into edge samples.
    """
    source_size = max(int(source_size), 1)
    target_size = max(int(target_size), 1)
    source_step = (source_max - source_min) / max(float(source_size), 1e-6)
    source_center0 = source_min + 0.5 * source_step
    target_step = (target_max - target_min) / max(float(target_size), 1e-6)
    target_centers = target_min + (np.arange(target_size, dtype=np.float64) +
                                   0.5) * target_step
    source_index = (target_centers - source_center0) / max(source_step, 1e-6)
    if source_size > 1:
        normalized = 2.0 * source_index / float(source_size - 1) - 1.0
    else:
        normalized = np.zeros_like(source_index)
    return np.clip(normalized, -1.0, 1.0)


def build_occ_grid(
        occ_pc_range: np.ndarray,
        occ_voxel_size: np.ndarray,
        det_pc_range: np.ndarray = DET_PC_RANGE,
        bev_h: int = BEV_H,
        bev_w: int = BEV_W,
        occ_pillar_h: int = OCC_PILLAR_H) -> Tuple[np.ndarray, int, int]:
    """``(1, occ_pillar_h, target_h, target_w, 3)`` grid_sample coordinates ``(x, y, z)``.

    Also returns the target height and width, which the occupancy head's output
    shape depends on and which differ between the nuScenes and nuPlan ranges.
    """
    sx0, sy0, sz0, sx1, sy1, sz1 = (float(v) for v in det_pc_range)
    tx0, ty0, tz0, tx1, ty1, tz1 = (float(v) for v in occ_pc_range)
    target_w = max(
        int(round((tx1 - tx0) / max(float(occ_voxel_size[0]), 1e-6))), 1)
    target_h = max(
        int(round((ty1 - ty0) / max(float(occ_voxel_size[1]), 1e-6))), 1)
    xs = axis_center_coords(tx0, tx1, sx0, sx1, bev_w, target_w)
    ys = axis_center_coords(ty0, ty1, sy0, sy1, bev_h, target_h)
    zs = axis_center_coords(tz0, tz1, sz0, sz1, occ_pillar_h, occ_pillar_h)
    grid_z, grid_y, grid_x = np.meshgrid(zs, ys, xs, indexing="ij")
    grid = np.stack((grid_x, grid_y, grid_z), axis=-1).astype(np.float32)
    return grid[None], target_h, target_w


def build_map_grid(det_pc_range: np.ndarray = DET_PC_RANGE,
                   det_voxel_size: np.ndarray = DET_VOXEL_SIZE,
                   map_xbound: Sequence[float] = MAP_XBOUND,
                   map_ybound: Sequence[float] = MAP_YBOUND) -> np.ndarray:
    """``(map_h, map_w, 2)`` grid_sample coordinates cropping the map window.

    The reference normalizes by the detection BEV half-extent rather than by the
    grid size; that is what the released weights were trained with, so it is
    reproduced verbatim.
    """
    dx, dy = float(map_xbound[2]), float(map_ybound[2])
    scale_x = -float(det_pc_range[0] + det_voxel_size[0] / 2.0)
    scale_y = -float(det_pc_range[1] + det_voxel_size[1] / 2.0)
    norm_x = _arange(
        float(map_xbound[0]) + dx / 2.0, float(map_xbound[1]), dx) / scale_x
    norm_y = _arange(
        float(map_ybound[0]) + dy / 2.0, float(map_ybound[1]), dy) / scale_y
    grid_y, grid_x = np.meshgrid(norm_y, norm_x, indexing="ij")
    return np.stack((grid_x, grid_y), axis=2).astype(np.float32)
