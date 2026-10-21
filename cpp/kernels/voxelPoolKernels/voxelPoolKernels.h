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

#include <NvInferRuntime.h>

#include <cuda_runtime.h>

namespace trt_edgellm
{
namespace kernel
{

//! Device buffers of one depth-weighted frustum-to-voxel pooling launch.
//! Every index table is produced on the host by the perception geometry
//! precompute, so the kernel only ever reads the rows the interval table refers
//! to; the padded tail of ``coords`` and ``pointIndices`` stays untouched.
struct VoxelPoolParams
{
    void const* imgFeats;           //!< [batch * numCams, channels, plane]
    void const* imgDepth;           //!< [batch * numCams, depthBins, plane]
    int32_t const* coords;          //!< [paddedPoints][4]: (batch, x, y, z)
    int32_t const* pointIndices;    //!< [paddedPoints]: flat (batch, cam, depthBin, pixel)
    int32_t const* sortIndices;     //!< [paddedPoints]: point row of each sorted position
    int32_t const* intervalStarts;  //!< [numIntervals]: first sorted position
    int32_t const* intervalLengths; //!< [numIntervals]: sorted positions, zero marks padding

    int32_t numCams;
    int32_t channels;  //!< feature width of imgFeats
    int32_t plane;     //!< height * width shared by imgFeats and imgDepth
    int32_t depthBins; //!< width of imgDepth
    int32_t xSize;     //!< voxels per output row
    int32_t ySize;
    int32_t zSize;

    void* output; //!< [batch, channels, zSize, ySize, xSize], same element type as the inputs
};

//! Accumulate ``params.imgFeats * params.imgDepth`` into the voxel grid.
//!
//! Intervals are sorted by (batch, x, y, z, cam), so the intervals that share a
//! voxel are consecutive and one block owns each voxel: it sums the runs of all
//! of them and writes its voxel exactly once. Contributions and the cross-camera
//! sum are accumulated in float32.
//!
//! The caller must zero the output first -- voxels no interval reaches are never
//! written.
//!
//! \throws std::runtime_error if the data type is not one of kFLOAT, kHALF, kBF16
void voxelPool(nvinfer1::DataType dataType, VoxelPoolParams const& params, int32_t numIntervals, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
