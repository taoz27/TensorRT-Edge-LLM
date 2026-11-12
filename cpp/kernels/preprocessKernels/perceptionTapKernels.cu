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

#include "perceptionTapKernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace trt_edgellm
{
namespace kernel
{
namespace
{

constexpr int32_t kThreads{128};

//! float32 to bfloat16 round-to-nearest-even, matching the host rounding the reference export used.
//! Spelled out instead of __float2bfloat16_rn so the bit pattern is identical for every input, including
//! NaN payloads that the host path would narrow rather than canonicalize.
__device__ __forceinline__ uint16_t narrowToBf16Bits(float value)
{
    uint32_t const bits = __float_as_uint(value);
    uint32_t const lsb = (bits >> 16U) & 1U;
    return static_cast<uint16_t>(((bits + 0x7FFFU + lsb) & 0xFFFF0000U) >> 16U);
}

__device__ __forceinline__ uint16_t tapValueToBf16(uint16_t const* source, int64_t index, bool halfSource)
{
    return halfSource ? narrowToBf16Bits(__half2float(__ushort_as_half(source[index]))) : source[index];
}

//! One block per output row: it resolves the merge-block row it reads and rewrites it in place.
__global__ void unblockVisionTapKernel(uint16_t* __restrict__ dst, uint16_t const* __restrict__ src, int32_t gridWidth,
    int32_t merge, int32_t rowsPerCamera, int64_t dim, bool halfSource)
{
    int64_t const row = blockIdx.x;
    int64_t const camera = row / rowsPerCamera;
    int64_t const local = row - camera * rowsPerCamera;
    int32_t const rasterRow = static_cast<int32_t>(local / gridWidth);
    int32_t const rasterColumn = static_cast<int32_t>(local - static_cast<int64_t>(rasterRow) * gridWidth);

    int32_t const blocksPerRow = gridWidth / merge;
    int32_t const blockH = rasterRow / merge;
    int32_t const blockW = rasterColumn / merge;
    int32_t const inside = (rasterRow % merge) * merge + (rasterColumn % merge);
    int64_t const from
        = camera * rowsPerCamera + static_cast<int64_t>((blockH * blocksPerRow + blockW) * merge * merge + inside);

    uint16_t const* source = src + from * dim;
    uint16_t* destination = dst + row * dim;
    for (int64_t k = threadIdx.x; k < dim; k += blockDim.x)
    {
        destination[k] = tapValueToBf16(source, k, halfSource);
    }
}

//! One block per gathered row; the row index comes from a device table so the prompt layout stays on device.
__global__ void gatherImageTokenRowsKernel(uint16_t* __restrict__ dst, uint16_t const* __restrict__ src,
    int64_t const* __restrict__ imageRows, int64_t hiddenSize, bool halfSource)
{
    int64_t const row = blockIdx.x;
    uint16_t const* source = src + imageRows[row] * hiddenSize;
    uint16_t* destination = dst + row * hiddenSize;
    for (int64_t k = threadIdx.x; k < hiddenSize; k += blockDim.x)
    {
        destination[k] = tapValueToBf16(source, k, halfSource);
    }
}

} // namespace

void unblockVisionTapToBf16(void* dst, void const* src, int32_t numCameras, int32_t gridHeight, int32_t gridWidth,
    int32_t merge, int64_t dim, bool halfSource, cudaStream_t stream)
{
    if (merge <= 0 || gridHeight % merge != 0 || gridWidth % merge != 0)
    {
        throw std::runtime_error("the pre-merge patch grid " + std::to_string(gridHeight) + "x"
            + std::to_string(gridWidth) + " does not divide by a merge block of " + std::to_string(merge));
    }
    int32_t const rowsPerCamera = gridHeight * gridWidth;
    int64_t const rows = static_cast<int64_t>(numCameras) * rowsPerCamera;
    unblockVisionTapKernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(static_cast<uint16_t*>(dst),
        static_cast<uint16_t const*>(src), gridWidth, merge, rowsPerCamera, dim, halfSource);
}

void gatherImageTokenRowsToBf16(void* dst, void const* src, void const* imageRows, int64_t numTokens,
    int64_t hiddenSize, bool halfSource, cudaStream_t stream)
{
    gatherImageTokenRowsKernel<<<static_cast<unsigned int>(numTokens), kThreads, 0, stream>>>(
        static_cast<uint16_t*>(dst), static_cast<uint16_t const*>(src), static_cast<int64_t const*>(imageRows),
        hiddenSize, halfSource);
}

} // namespace kernel
} // namespace trt_edgellm
