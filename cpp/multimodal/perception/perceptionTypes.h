/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

/*!
 * \brief One decoded Qwen-Drive BEV detection, in the lidar frame the checkpoint was trained in.
 */
struct PerceptionDetection
{
    //! \brief {x, y, z, w, l, h, yaw, vx, vy} with z at the box bottom face.
    std::array<float, 9> box{};
    float score{0.0F};
    int32_t label{0};
};

/*!
 * \brief The three Qwen-Drive perception heads decoded for one frame.
 *
 * Host-side types on purpose: the decoding is done outside the engines, so a frame leaves the GPU as plain
 * class indices and boxes.
 */
struct PerceptionOutput
{
    std::vector<PerceptionDetection> detections;
    //! \brief (bevH, bevW, occPillarH) occupancy class per voxel.
    std::vector<uint8_t> occupancy;
    //! \brief (mapHeight, mapWidth) map class per cell.
    std::vector<uint8_t> semanticMap;
    int32_t mapHeight{0};
    int32_t mapWidth{0};
};

} // namespace rt
} // namespace trt_edgellm
