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

#include "voxelPoolKernels.h"

#include "common/checkMacros.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace trt_edgellm
{
namespace kernel
{
namespace
{

constexpr int32_t kCoordsRank{4};
constexpr int32_t kPointTile{64};
//! Grid-stride bound: the interval table is padded to the frustum ceiling, so most
//! blocks only ever visit the zero-length rows of the padded tail.
constexpr int32_t kMaxBlocks{131072};

template <typename T>
__device__ __forceinline__ float toFloat(T value);

template <>
__device__ __forceinline__ float toFloat<float>(float value)
{
    return value;
}

template <>
__device__ __forceinline__ float toFloat<__half>(__half value)
{
    return __half2float(value);
}

template <>
__device__ __forceinline__ float toFloat<__nv_bfloat16>(__nv_bfloat16 value)
{
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float value);

template <>
__device__ __forceinline__ float fromFloat<float>(float value)
{
    return value;
}

template <>
__device__ __forceinline__ __half fromFloat<__half>(float value)
{
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float value)
{
    return __float2bfloat16_rn(value);
}

//! Target voxel of an interval, taken from its first point: every point of the
//! interval lands in the same voxel by construction of the host sort key.
struct VoxelKey
{
    int64_t flat;
    int32_t batch;
    int32_t x;
    int32_t y;
    int32_t z;
};

__device__ __forceinline__ VoxelKey intervalVoxel(VoxelPoolParams const& params, int32_t interval)
{
    int32_t const row = params.sortIndices[params.intervalStarts[interval]];
    VoxelKey key;
    key.batch = params.coords[kCoordsRank * row];
    key.x = params.coords[kCoordsRank * row + 1];
    key.y = params.coords[kCoordsRank * row + 2];
    key.z = params.coords[kCoordsRank * row + 3];
    key.flat = ((static_cast<int64_t>(key.batch) * params.xSize + key.x) * params.ySize + key.y) * params.zSize + key.z;
    return key;
}

__device__ __forceinline__ int64_t intervalVoxelFlat(VoxelPoolParams const& params, int32_t interval)
{
    return intervalVoxel(params, interval).flat;
}

template <typename T>
__global__ void voxelPoolKernel(VoxelPoolParams const params, int32_t numIntervals)
{
    __shared__ int32_t sGroupEnd;
    __shared__ int64_t sFeatOffset[kPointTile];
    __shared__ float sDepthValue[kPointTile];

    T const* const feats = static_cast<T const*>(params.imgFeats);
    T const* const depth = static_cast<T const*>(params.imgDepth);
    T* const output = static_cast<T*>(params.output);

    int32_t const channels = params.channels;
    int64_t const plane = params.plane;
    int64_t const depthSlab = static_cast<int64_t>(params.depthBins) * plane;
    int64_t const camSlab = depthSlab * params.numCams;
    int64_t const featImage = static_cast<int64_t>(channels) * plane;

    for (int32_t interval = blockIdx.x; interval < numIntervals; interval += gridDim.x)
    {
        // A zero length only ever comes from the padded tail, which follows every
        // real interval, so it also ends the voxel group.
        if (params.intervalLengths[interval] == 0)
        {
            continue;
        }
        VoxelKey const key = intervalVoxel(params, interval);
        // Intervals sharing a voxel are consecutive: the lowest one owns the voxel.
        if (interval > 0 && intervalVoxelFlat(params, interval - 1) == key.flat)
        {
            continue;
        }
        if (threadIdx.x == 0)
        {
            int32_t end = interval + 1;
            while (end < numIntervals && params.intervalLengths[end] != 0 && intervalVoxelFlat(params, end) == key.flat)
            {
                ++end;
            }
            sGroupEnd = end;
        }
        __syncthreads();

        float acc = 0.f;
        for (int32_t member = interval; member < sGroupEnd; ++member)
        {
            int64_t const start = params.intervalStarts[member];
            int64_t const length = params.intervalLengths[member];
            for (int64_t offset = 0; offset < length; offset += kPointTile)
            {
                int32_t const tile = static_cast<int32_t>(std::min<int64_t>(kPointTile, length - offset));
                if (static_cast<int32_t>(threadIdx.x) < tile)
                {
                    int64_t const point = params.pointIndices[params.sortIndices[start + offset + threadIdx.x]];
                    int64_t const image = (point / camSlab) * params.numCams + (point / depthSlab) % params.numCams;
                    int64_t const pixel = point % plane;
                    sFeatOffset[threadIdx.x] = image * featImage + pixel;
                    sDepthValue[threadIdx.x]
                        = toFloat(depth[(image * params.depthBins + (point % depthSlab) / plane) * plane + pixel]);
                }
                __syncthreads();
                if (static_cast<int32_t>(threadIdx.x) < channels)
                {
                    int64_t const channelOffset = static_cast<int64_t>(threadIdx.x) * plane;
                    for (int32_t t = 0; t < tile; ++t)
                    {
                        acc += toFloat(feats[sFeatOffset[t] + channelOffset]) * sDepthValue[t];
                    }
                }
            }
        }

        if (static_cast<int32_t>(threadIdx.x) < channels)
        {
            int64_t const out
                = (((static_cast<int64_t>(key.batch) * channels + threadIdx.x) * params.zSize + key.z) * params.ySize
                      + key.y)
                    * params.xSize
                + key.x;
            output[out] = fromFloat<T>(acc);
        }
        __syncthreads();
    }
}

} // namespace

void voxelPool(nvinfer1::DataType dataType, VoxelPoolParams const& params, int32_t numIntervals, cudaStream_t stream)
{
    check::check(params.imgFeats != nullptr && params.imgDepth != nullptr && params.coords != nullptr
            && params.pointIndices != nullptr && params.sortIndices != nullptr && params.intervalStarts != nullptr
            && params.intervalLengths != nullptr && params.output != nullptr,
        "voxelPool: null device buffer");
    check::check(numIntervals > 0 && params.numCams > 0 && params.channels > 0 && params.plane > 0
            && params.depthBins > 0 && params.xSize > 0 && params.ySize > 0 && params.zSize > 0,
        "voxelPool: invalid pooling geometry");

    int32_t const threads = std::min(1024, std::max(32, ((params.channels + 31) / 32) * 32));
    int32_t const blocks = static_cast<int32_t>(std::min<int64_t>(numIntervals, kMaxBlocks));

    switch (dataType)
    {
    case nvinfer1::DataType::kFLOAT:
        voxelPoolKernel<float><<<blocks, threads, 0, stream>>>(params, numIntervals);
        break;
    case nvinfer1::DataType::kHALF:
        voxelPoolKernel<__half><<<blocks, threads, 0, stream>>>(params, numIntervals);
        break;
    case nvinfer1::DataType::kBF16:
        voxelPoolKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(params, numIntervals);
        break;
    default: check::check(false, "voxelPool: unsupported data type " + std::to_string(static_cast<int32_t>(dataType)));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernel
} // namespace trt_edgellm
