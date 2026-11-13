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

#include <NvInferRuntime.h>

#include <cuda_runtime.h>

#include <cstddef>

namespace trt_edgellm
{
namespace kernel
{

//! Per-level feature geometry, baked at build time from the plugin attribute.
//! The level start token offsets are precomputed so the kernel never reads a
//! shape table from global memory.
struct MsDeformAttnGeometry
{
    static constexpr int32_t kMaxLevels{8};

    int32_t height[kMaxLevels]; //!< feature map height per level
    int32_t width[kMaxLevels];  //!< feature map width per level
    int32_t start[kMaxLevels];  //!< first value token of the level
    int32_t numLevels;
};

//! One multi-scale deformable attention launch: bilinear sampling of the
//! token-major value bank at normalised locations, weighted and accumulated in
//! float32. All tensors are in the model-native layouts, so no transpose runs
//! before or after the kernel.
struct MsDeformAttnParams
{
    void const* value;     //!< [batch, numValue, numHeads, headDim]
    void const* locations; //!< [batch, numQuery, numHeads, numLevels, numPoints, 2]
    void const* weights;   //!< [batch, numQuery, numHeads, numLevels, numPoints]
    void* output;          //!< [batch, numQuery, numHeads * headDim]

    MsDeformAttnGeometry geometry;

    int32_t batch;
    int32_t numValue;
    int32_t numHeads;
    int32_t headDim;
    int32_t numQuery;
    int32_t numPoints;
};

//! One thread per output element; consecutive lanes cover one (head, channel)
//! segment of the value bank and the output, and every location/weight load is
//! a warp broadcast. Interpolation and accumulation run in float32 regardless
//! of the tensor types.
//!
//! \throws std::runtime_error when the location/weight types are neither the
//! value type nor float32
void msDeformAttn(nvinfer1::DataType valueType, nvinfer1::DataType locationType,
    nvinfer1::DataType weightType, MsDeformAttnParams const& params, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
