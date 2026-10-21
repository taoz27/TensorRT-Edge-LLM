/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace perception
{

/*!
 * \brief Host precompute of the calibration-derived tensors the BEV perception engines consume.
 *
 * The perception heads derive their sampling from the frame calibration (lidar2img / lidar2ego): the frustum
 * unprojection into ego voxels, the BEV reference points projected into every camera, the per-camera
 * visible-query lists SpatialCrossAttention rebatches, and the grids that resample the BEV volume into the
 * occupancy and map windows. Those derivations need matrix inversion, argsort, topk and data-dependent shapes,
 * so the exported graphs take their results as inputs instead of recomputing them.
 *
 * Every value here must stay numerically identical to the Python reference,
 * `tensorrt_edgellm/models/qwen_drive/perception_geometry.py`, which mints the tables the engines were exported
 * and validated against. The reference rounds parts of the derivation to bfloat16 because it builds them on the
 * bfloat16 model tensor; roundToBf16 and bfLinspace below reproduce that quantization, including torch's
 * linspace accumulation, which is not a float32 grid rounded to bfloat16.
 */

//! \brief Occupancy resampling window to build; selects between the two ranges the checkpoint was trained on.
enum class OccTarget
{
    kNuScenes,
    kNuPlan,
};

/*!
 * \brief Geometry constants frozen from the released Qwen-Drive perception configuration.
 *
 * Feature layouts and capacities are part of the exported graph shape, so a mismatch cannot be repaired at
 * runtime: the engine build and this precompute must agree.
 */
struct GeometryConfig
{
    //! \brief BEV detection window in metres: {x0, y0, z0, x1, y1, z1}.
    std::array<float, 6> detPcRange{{-51.2F, -51.2F, -5.0F, 51.2F, 51.2F, 5.4F}};
    //! \brief Detection voxel edge in metres: {x, y, z}. The z extent is the whole window.
    std::array<float, 3> detVoxelSize{
        {static_cast<float>(102.4 / 200.0), static_cast<float>(102.4 / 200.0), static_cast<float>(5.4 - -5.0)}};
    //! \brief nuScenes-family occupancy window.
    std::array<float, 6> occPcRange{{-40.0F, -40.0F, -1.0F, 40.0F, 40.0F, 5.4F}};
    std::array<float, 3> occVoxelSize{{static_cast<float>(80.0 / 200.0), static_cast<float>(80.0 / 200.0), 6.4F}};
    //! \brief nuPlan-family occupancy window.
    std::array<float, 6> nuplanOccPcRange{{-50.0F, -50.0F, -4.0F, 50.0F, 50.0F, 4.0F}};
    std::array<float, 3> nuplanOccVoxelSize{
        {static_cast<float>(100.0 / 200.0), static_cast<float>(100.0 / 200.0), static_cast<float>(8.0 / 16.0)}};
    //! \brief Map-window {min, max, step} in metres. Kept in double, as the configuration list is.
    std::array<double, 3> mapXbound{{-30.0, 30.0, 0.15}};
    std::array<double, 3> mapYbound{{-15.0, 15.0, 0.15}};
    //! \brief Frustum grid bounds: {u0, v0, depth0, u1, v1, depth1} in pixels / metres.
    std::array<float, 6> frustumRange{{0.0F, 0.0F, 1.0F, 896.0F, 512.0F, 60.0F}};
    //! \brief Frustum grid step: {du, dv, ddepth}.
    std::array<float, 3> frustumSize{{16.0F, 16.0F, 0.5F}};
    int64_t bevH{200};
    int64_t bevW{200};
    //! \brief Number of slabs the BEV pillar is split into for the occupancy branch.
    int64_t occPillarH{16};
    //! \brief Sampling depth per pillar for the camera cross-attention.
    int64_t pointsInPillar{4};
    //! \brief Per-camera query slots SpatialCrossAttention rebatches to; frames needing more raise.
    int64_t scaCapacity{10240};
};

/*!
 * \brief One frame's camera calibration, as it arrives from the scene loader.
 *
 * lidar2img maps ego-frame points to homogeneous pixel coordinates per camera; lidar2ego is the rigid
 * ego-to-lidar transform whose inverse turns the camera matrices into ego-frame projectors.
 */
struct CameraCalibration
{
    //! \brief (numCameras, 4, 4) row-major.
    std::vector<float> lidar2Img;
    //! \brief (4, 4) row-major, identical for every camera on a rigid rig.
    std::vector<float> lidar2Ego;
    //! \brief (height, width) of the first camera; the reference normalizes every camera by it.
    int64_t imageHeight{512};
    int64_t imageWidth{896};

    int64_t numCameras() const noexcept
    {
        return static_cast<int64_t>(lidar2Img.size()) / 16;
    }
};

/*!
 * \brief The voxel-pool index inputs of the view-transform engine, in engine input order.
 *
 * The frustum grid is visited in (camera, depth, height, width) order and only the points that land inside the
 * BEV window survive, so the row counts vary per frame. The exported graph pads every array to a fixed capacity;
 * the caller appends the zero rows.
 */
struct VoxelPoolInputs
{
    //! \brief (numPoints, 4) int32: {batch always 0, x, y, z} voxel indices.
    std::vector<int32_t> coords;
    //! \brief (numPoints,) int32 flat frustum index of each surviving point.
    std::vector<int32_t> pointIndices;
    //! \brief (numPoints,) int32 stable argsort of the voxel ranks.
    std::vector<int32_t> sortIndices;
    //! \brief (numIntervals,) int32 group starts in sorted order.
    std::vector<int32_t> intervalStarts;
    //! \brief (numIntervals,) int32 group lengths.
    std::vector<int32_t> intervalLengths;
};

//! \brief BEV query lattice, normalized to [0, 1] inside the BEV window.
struct ReferencePoints
{
    //! \brief (bevH * bevW, 2) float32, temporal self-attention.
    std::vector<float> ref2D;
    //! \brief (pointsInPillar, bevH * bevW, 3) float32, camera projection.
    std::vector<float> ref3D;
};

//! \brief BEV pillars projected into every camera, in normalized pixel coordinates.
struct ProjectedReferences
{
    //! \brief (numCameras, numBev, pointsInPillar, 2) float32.
    std::vector<float> referencePointsCam;
    //! \brief (numCameras, numBev, pointsInPillar) 0/1: in front of the camera and inside the frame.
    std::vector<uint8_t> bevMask;
};

//! \brief Fixed-capacity rebatch tables for SpatialCrossAttention.
struct ScaTables
{
    //! \brief (numCameras, scaCapacity) int32 query index of each gathered slot.
    std::vector<int64_t> gatherIndices;
    //! \brief (numCameras, scaCapacity) float32, zero on padded slots.
    std::vector<float> gatherMask;
    //! \brief (numCameras, numBev) int32 inverse permutation; unseen queries point at the reserved row.
    std::vector<int64_t> scatterIndices;
    //! \brief (numBev,) float32 number of cameras seeing the query, clamped to >= 1 because it divides.
    std::vector<float> normalize;
    //! \brief (numCameras,) int32 real gather length per camera.
    std::vector<int32_t> validCounts;
};

//! \brief Occupancy resampling window over the BEV volume.
struct OccGrid
{
    //! \brief (occPillarH, height, width, 3) float32 grid_sample coordinates {x, y, z}.
    std::vector<float> grid;
    int64_t height{0};
    int64_t width{0};
};

//! \brief The heads-engine calibration inputs for one frame.
struct HeadsGeometry
{
    ReferencePoints references;
    ProjectedReferences projected;
    ScaTables sca;
    OccGrid occ;
    //! \brief (mapH, mapW, 2) float32 grid_sample coordinates {x, y}.
    std::vector<float> mapGrid;
    int64_t mapHeight{0};
    int64_t mapWidth{0};
};

/*!
 * \brief torch.arange in float32: ceil((stop - start) / step) values of start + i * step.
 *
 * The endpoint count differs from a naive float32 loop because the count is computed from the rounded operands.
 */
std::vector<float> arangeF32(float start, float stop, float step);

//! \brief Round float32 to bfloat16 precision (ties to even) and widen back.
float roundToBf16(float value);

/*!
 * \brief torch.linspace(start, stop, num) evaluated in bfloat16 and widened to float32.
 *
 * The checkpoint was fit against this lattice, whose accumulation drifts by up to one step in the middle of the
 * range relative to a float32 grid rounded to bfloat16.
 */
std::vector<float> bfLinspace(double start, double stop, int64_t num);

//! \brief Normalized center coordinates of a resampling window inside its source, clamped to [-1, 1].
std::vector<float> axisCenterCoords(
    double targetMin, double targetMax, double sourceMin, double sourceMax, int64_t sourceSize, int64_t targetSize);

/*!
 * \brief Unproject the calibration frustum grid into ego voxels and segment it for the voxel-pool kernel.
 * \throw std::runtime_error when the calibration shape is not (numCameras, 4, 4).
 */
VoxelPoolInputs buildVoxelPoolInputs(GeometryConfig const& cfg, CameraCalibration const& calibration);

/*!
 * \brief Gauss-Jordan inverse of a 4x4 row-major transform, evaluated in double and rounded once per entry.
 * \throw std::runtime_error when the matrix is singular.
 */
std::array<float, 16> invertTransform(std::array<float, 16> const& transform);

//! \brief BEV query lattice for the temporal self-attention and the camera projection.
ReferencePoints buildReferencePoints(GeometryConfig const& cfg);

/*!
 * \brief Project cfg-derived pillars into every camera and mask the off-frame ones.
 * \param ref3D (pointsInPillar, numBev, 3) as returned by buildReferencePoints.
 * \throw std::runtime_error when the calibration shape is not (numCameras, 4, 4).
 */
ProjectedReferences projectReferencePoints(
    GeometryConfig const& cfg, CameraCalibration const& calibration, std::vector<float> const& ref3D);

/*!
 * \brief Rebatch tables for the visible queries of every camera.
 * \throw std::runtime_error when a camera sees more than \p capacity queries.
 */
ScaTables buildScaRebatch(GeometryConfig const& cfg, ProjectedReferences const& projected);

//! \brief Occupancy resampling window for one dataset family.
OccGrid buildOccGrid(GeometryConfig const& cfg, OccTarget target);

//! \brief Map-window resampling grid {x, y}, out-parameter for its height and width.
std::vector<float> buildMapGrid(GeometryConfig const& cfg, int64_t& mapHeight, int64_t& mapWidth);

/*!
 * \brief Run the whole heads-engine calibration precompute for one frame.
 * \throw std::runtime_error on a malformed calibration or an over-capacity camera.
 */
HeadsGeometry buildHeadsGeometry(GeometryConfig const& cfg, CameraCalibration const& calibration, OccTarget target);

} // namespace perception
} // namespace rt
} // namespace trt_edgellm
