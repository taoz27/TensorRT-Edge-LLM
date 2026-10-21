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
"""Mint the calibration tensors the C++ perception geometry port is checked against.

``cpp/multimodal/perception/perceptionGeometry.cpp`` re-implements
``tensorrt_edgellm/models/qwen_drive/perception_geometry.py`` on the host, and the
two must agree value for value, including the bfloat16 quantization the reference
inherits from running its geometry on the model tensor. This script is the shared
oracle: it writes the reference output of both the frozen real constants and a
synthetic rig that is small enough to compare in full into one little-endian file
the unit test reads.

Run from the repository root:

    python3 unittests/resources/gen_perception_geometry_golden.py
"""

import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tensorrt_edgellm.models.qwen_drive import perception_geometry as geo

DTYPES = {"f4": 0, "i4": 1, "i8": 2, "u1": 3}
MAGIC = b"QDGEOM"
VERSION = 1

# Synthetic rig: two cameras, a 4x2x3 frustum, a 4x4 BEV grid and a 2-slab pillar. The
# voxel edge is coarser than the pixel footprint on purpose, so several frustum points
# land in one voxel and the interval table has groups longer than one.
SYN = {
    "det_pc_range": np.array((-4.0, -4.0, -2.0, 4.0, 4.0, 2.0), np.float32),
    "det_voxel_size": np.array((2.0, 2.0, 4.0), np.float32),
    "occ_pc_range": np.array((-2.0, -2.0, -1.0, 2.0, 2.0, 1.0), np.float32),
    "occ_voxel_size": np.array((1.0, 1.0, 1.0), np.float32),
    "nuplan_occ_pc_range": np.array((-3.0, -3.0, -1.5, 3.0, 3.0, 1.5),
                                    np.float32),
    "nuplan_occ_voxel_size": np.array((0.5, 0.5, 1.5), np.float32),
    "map_xbound": (-1.0, 1.0, 0.25),
    "map_ybound": (-0.5, 0.5, 0.25),
    "frustum_range": np.array((0.0, 0.0, 1.0, 16.0, 8.0, 4.0), np.float32),
    "frustum_size": np.array((4.0, 4.0, 1.0), np.float32),
    "bev_h": 4,
    "bev_w": 4,
    "occ_pillar_h": 2,
    "points_in_pillar": 2,
    "sca_capacity": 16,
    "image_height": 8,
    "image_width": 16,
}


def synthetic_calibration():
    """Two pinhole cameras that split the BEV grid on depth, frame edge and sign.

    Camera 0 looks along -x and camera 1 along -y, both centered on the ground plane, so
    the queries behind the cameras, off the frame sides and above the horizon each drop
    out for a different reason. The intrinsics are exact in bfloat16; only the ego
    offset is not, which is what the reference quantizes there.
    """
    fx, fy = 4.0, 4.0
    cx, cy = 8.0, 4.0
    cameras = [
        np.array(((0.0, fx, 0.0, cx), (0.0, 0.0, -fy, cy),
                  (-1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                 dtype=np.float32),
        np.array(((fx, 0.0, 0.0, cx), (0.0, 0.0, -fy, cy),
                  (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                 dtype=np.float32),
    ]
    lidar2ego = np.array(((1.0, 0.0, 0.0, 0.5), (0.0, 1.0, 0.0, -0.25),
                          (0.0, 0.0, 1.0, 0.125), (0.0, 0.0, 0.0, 1.0)),
                         dtype=np.float32)
    return np.stack(cameras), lidar2ego


def uvtr_voxel_size(det_pc_range, det_voxel_size, occ_pillar_h):
    """The pillar-split voxel size build_voxel_coords defaults to."""
    return np.array((det_voxel_size[0], det_voxel_size[1],
                     (det_pc_range[5] - det_pc_range[2]) / occ_pillar_h),
                    dtype=np.float32)


def geometry_for(cfg, lidar2img, lidar2ego, occ_pc_range, occ_voxel_size):
    """Every calibration-derived array of one rig, keyed by golden tensor name."""
    det_pc_range = cfg["det_pc_range"]
    voxel_shape = (cfg["bev_w"], cfg["bev_h"], cfg["occ_pillar_h"])
    coords, mask = geo.build_voxel_coords(
        lidar2img, lidar2ego,
        geo.build_frustum(cfg["frustum_range"], cfg["frustum_size"]),
        det_pc_range,
        uvtr_voxel_size(det_pc_range, cfg["det_voxel_size"],
                        cfg["occ_pillar_h"]), voxel_shape)
    scatter = geo.voxel_scatter(coords, mask, lidar2img.shape[0], voxel_shape)

    ref_2d, ref_3d = geo.build_reference_points(
        cfg["bev_h"],
        cfg["bev_w"],
        cfg["points_in_pillar"],
        pillar_height=float(det_pc_range[5]) - float(det_pc_range[2]))
    projected, bev_mask = geo.project_reference_points(
        ref_3d, lidar2img, lidar2ego, det_pc_range,
        (cfg["image_height"], cfg["image_width"]))
    rebatch = geo.build_sca_rebatch(bev_mask, cfg["sca_capacity"])
    occ_grid, occ_h, occ_w = geo.build_occ_grid(occ_pc_range, occ_voxel_size,
                                                det_pc_range, cfg["bev_h"],
                                                cfg["bev_w"],
                                                cfg["occ_pillar_h"])
    map_grid = geo.build_map_grid(det_pc_range, cfg["det_voxel_size"],
                                  cfg["map_xbound"], cfg["map_ybound"])
    return {
        "coords":
        scatter["coords"].astype("<i4"),
        "point_indices":
        scatter["point_indices"].astype("<i4"),
        "sort_indices":
        scatter["sort_indices"].astype("<i4"),
        "interval_starts":
        scatter["interval_starts"].astype("<i4"),
        "interval_lengths":
        scatter["interval_lengths"].astype("<i4"),
        "ref_2d":
        ref_2d.astype("<f4"),
        "ref_3d":
        ref_3d.astype("<f4"),
        "reference_points_cam":
        projected.astype("<f4"),
        "bev_mask":
        bev_mask.astype(np.uint8).astype("<u1"),
        "sca_gather_indices":
        rebatch["gather_indices"].astype(np.int64).astype("<i8"),
        "sca_gather_mask":
        rebatch["gather_mask"].astype("<f4"),
        "sca_scatter_indices":
        rebatch["scatter_indices"].astype(np.int64).astype("<i8"),
        "sca_normalize":
        rebatch["normalize"].astype("<f4"),
        "sca_valid_counts":
        rebatch["valid_counts"].astype("<i4"),
        "occ_grid":
        occ_grid[0].astype("<f4"),
        "occ_size":
        np.array((occ_h, occ_w), dtype="<i4"),
        "map_grid":
        map_grid.astype("<f4"),
        "map_size":
        np.array(map_grid.shape[:2], dtype="<i4"),
    }


def write(entries, path):
    with open(path, "wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<ii", VERSION, len(entries)))
        for name, array in entries:
            encoded = np.ascontiguousarray(array)
            code = DTYPES[encoded.dtype.str[1:]]
            handle.write(struct.pack("<i", len(name)))
            handle.write(name.encode())
            handle.write(struct.pack("<ii", code, encoded.ndim))
            for dim in encoded.shape:
                handle.write(struct.pack("<q", int(dim)))
            handle.write(struct.pack("<q", encoded.size))
            handle.write(encoded.tobytes())


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "perception_geometry_golden.bin")
    entries = []

    lidar2img, lidar2ego = synthetic_calibration()
    for key, array in geometry_for(SYN, lidar2img, lidar2ego,
                                   SYN["occ_pc_range"],
                                   SYN["occ_voxel_size"]).items():
        entries.append((f"syn/{key}", array))
    for key, array in geometry_for(SYN, lidar2img, lidar2ego,
                                   SYN["nuplan_occ_pc_range"],
                                   SYN["nuplan_occ_voxel_size"]).items():
        if key in ("occ_grid", "occ_size"):
            entries.append((f"syn/nuplan_{key}", array))

    # The released checkpoint's constants, which the C++ defaults must reproduce.
    real = geometry_for(
        {
            **SYN,
            "det_pc_range": geo.DET_PC_RANGE,
            "det_voxel_size": geo.DET_VOXEL_SIZE,
            "frustum_range": geo.FRUSTUM_RANGE,
            "frustum_size": geo.FRUSTUM_SIZE,
            "bev_h": geo.BEV_H,
            "bev_w": geo.BEV_W,
            "occ_pillar_h": geo.OCC_PILLAR_H,
            "points_in_pillar": geo.NUM_POINTS_IN_PILLAR,
            "sca_capacity": int(geo.SCA_CAPACITY),
            "map_xbound": geo.MAP_XBOUND,
            "map_ybound": geo.MAP_YBOUND,
        }, lidar2img[:1], lidar2ego, geo.NUSCENES_OCC_PC_RANGE,
        geo.NUSCENES_OCC_VOXEL_SIZE)
    # Only the calibration-free parts transfer: the query lattice axes and the two
    # resampling windows. A single synthetic camera projects the 200x200 BEV grid,
    # and the frustum tables run over 1.7M points, so both stay out of the fixture.
    ref_2d = real["ref_2d"].reshape(geo.BEV_H, geo.BEV_W, 2)
    entries.append(("real/ref2d_axis_x", ref_2d[0, :, 0]))
    entries.append(("real/ref2d_axis_y", ref_2d[:, 0, 1]))
    entries.append(("real/ref3d_axis_z", real["ref_3d"][:, 0, 2]))
    entries.append(
        ("real/bf_linspace_bev",
         torch.linspace(0.5, geo.BEV_W - 0.5, geo.BEV_W,
                        dtype=torch.bfloat16).float().numpy().astype("<f4")))
    entries.append(
        ("real/bf_linspace_pillar",
         torch.linspace(0.5,
                        float(geo.DET_PC_RANGE[5]) -
                        float(geo.DET_PC_RANGE[2]) - 0.5,
                        geo.NUM_POINTS_IN_PILLAR,
                        dtype=torch.bfloat16).float().numpy().astype("<f4")))
    occ = real["occ_grid"]
    entries.append(("real/occ_nuscenes_axis_x", occ[0, 0, :, 0]))
    entries.append(("real/occ_nuscenes_axis_y", occ[0, :, 0, 1]))
    entries.append(("real/occ_nuscenes_axis_z", occ[:, 0, 0, 2]))
    entries.append(("real/occ_nuscenes_size", real["occ_size"]))
    map_grid = real["map_grid"]
    entries.append(("real/map_axis_x", map_grid[0, :, 0]))
    entries.append(("real/map_axis_y", map_grid[:, 0, 1]))
    entries.append(("real/map_size", real["map_size"]))

    nuplan = geometry_for(
        {
            **SYN,
            "det_pc_range": geo.DET_PC_RANGE,
            "det_voxel_size": geo.DET_VOXEL_SIZE,
            "bev_h": geo.BEV_H,
            "bev_w": geo.BEV_W,
            "occ_pillar_h": geo.OCC_PILLAR_H,
            "points_in_pillar": geo.NUM_POINTS_IN_PILLAR,
            "sca_capacity": int(geo.SCA_CAPACITY),
        }, lidar2img[:1], lidar2ego, geo.NUPLAN_OCC_PC_RANGE,
        geo.NUPLAN_OCC_VOXEL_SIZE)
    occ = nuplan["occ_grid"]
    entries.append(("real/occ_nuplan_axis_x", occ[0, 0, :, 0]))
    entries.append(("real/occ_nuplan_axis_y", occ[0, :, 0, 1]))
    entries.append(("real/occ_nuplan_axis_z", occ[:, 0, 0, 2]))
    entries.append(("real/occ_nuplan_size", nuplan["occ_size"]))

    write(entries, out_path)
    print(
        f"wrote {out_path} ({os.path.getsize(out_path)} bytes, {len(entries)} tensors)"
    )


if __name__ == "__main__":
    main()
