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

#include "kernels/msDeformAttnKernels/msDeformAttnKernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace trt_edgellm
{
namespace kernel
{
namespace
{

constexpr int32_t kTHREADS_PER_BLOCK{256};

template <typename T>
__device__ __forceinline__ float toFloat(T value)
{
    return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float toFloat<__nv_bfloat16>(__nv_bfloat16 value)
{
    return __bfloat162float(value);
}

template <>
__device__ __forceinline__ float toFloat<__half>(__half value)
{
    return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float value)
{
    return static_cast<T>(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float value)
{
    return __float2bfloat16(value);
}

template <>
__device__ __forceinline__ __half fromFloat<__half>(float value)
{
    return __float2half(value);
}

template <typename T, typename LocT, typename WeightT>
__global__ void msDeformAttnKernel(MsDeformAttnParams params)
{
    T const* value = static_cast<T const*>(params.value);
    LocT const* locations = static_cast<LocT const*>(params.locations);
    WeightT const* weights = static_cast<WeightT const*>(params.weights);
    T* output = static_cast<T*>(params.output);

    int64_t const total = static_cast<int64_t>(params.batch) * params.numQuery * params.numHeads
        * params.headDim;
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
    {
        return;
    }

    // Channel fastest: a warp covers one (head, channel) segment of the value
    // bank and the output, so both sides read and write contiguous sectors.
    int64_t rest = index;
    int32_t const channel = static_cast<int32_t>(rest % params.headDim);
    rest /= params.headDim;
    int32_t const head = static_cast<int32_t>(rest % params.numHeads);
    rest /= params.numHeads;
    int32_t const query = static_cast<int32_t>(rest % params.numQuery);
    int32_t const batch = static_cast<int32_t>(rest / params.numQuery);

    int64_t const tokenStride = static_cast<int64_t>(params.numHeads) * params.headDim;
    int64_t const valueBatchBase = static_cast<int64_t>(batch) * params.numValue * tokenStride
        + static_cast<int64_t>(head) * params.headDim + channel;
    // (batch, query, head) fixed: the (level, point) walk is a linear scan of
    // both the locations and the weights.
    int64_t sampleIndex = (static_cast<int64_t>(batch) * params.numQuery + query)
        * params.numHeads * params.geometry.numLevels * params.numPoints
        + static_cast<int64_t>(head) * params.geometry.numLevels * params.numPoints;

    float acc = 0.F;
    for (int32_t level = 0; level < params.geometry.numLevels; ++level)
    {
        int32_t const height = params.geometry.height[level];
        int32_t const width = params.geometry.width[level];
        int64_t const levelBase = valueBatchBase
            + static_cast<int64_t>(params.geometry.start[level]) * tokenStride;

        for (int32_t point = 0; point < params.numPoints; ++point, ++sampleIndex)
        {
            float const locW = toFloat(locations[sampleIndex * 2]);
            float const locH = toFloat(locations[sampleIndex * 2 + 1]);
            float const weight = toFloat(weights[sampleIndex]);
            float const hIm = locH * height - 0.5F;
            float const wIm = locW * width - 0.5F;

            // Fully outside: every corner tap is either out of bounds or has
            // zero weight, which is grid_sample's zero padding.
            if (hIm > -1.F && wIm > -1.F && hIm < height && wIm < width)
            {
                int32_t const hLow = static_cast<int32_t>(floorf(hIm));
                int32_t const wLow = static_cast<int32_t>(floorf(wIm));
                int32_t const hHigh = hLow + 1;
                int32_t const wHigh = wLow + 1;
                float const lh = hIm - hLow;
                float const lw = wIm - wLow;
                float const hh = 1.F - lh;
                float const hw = 1.F - lw;

                float val = 0.F;
                if (hLow >= 0 && wLow >= 0)
                {
                    val += hh * hw * toFloat(value[levelBase + (static_cast<int64_t>(hLow) * width + wLow)
                        * tokenStride]);
                }
                if (hLow >= 0 && wHigh <= width - 1)
                {
                    val += hh * lw * toFloat(value[levelBase + (static_cast<int64_t>(hLow) * width + wHigh)
                        * tokenStride]);
                }
                if (hHigh <= height - 1 && wLow >= 0)
                {
                    val += lh * hw * toFloat(value[levelBase + (static_cast<int64_t>(hHigh) * width + wLow)
                        * tokenStride]);
                }
                if (hHigh <= height - 1 && wHigh <= width - 1)
                {
                    val += lh * lw * toFloat(value[levelBase + (static_cast<int64_t>(hHigh) * width + wHigh)
                        * tokenStride]);
                }
                acc += val * weight;
            }
        }
    }
    output[index] = fromFloat<T>(acc);
}

template <typename T, typename LocT, typename WeightT>
void launch(MsDeformAttnParams const& params, cudaStream_t stream)
{
    int64_t const total = static_cast<int64_t>(params.batch) * params.numQuery * params.numHeads
        * params.headDim;
    if (total <= 0)
    {
        return;
    }
    int64_t const blocks = (total + kTHREADS_PER_BLOCK - 1) / kTHREADS_PER_BLOCK;
    if (blocks > 0x7FFFFFFFLL)
    {
        throw std::runtime_error("ms_deform_attn output exceeds the grid limit");
    }
    msDeformAttnKernel<T, LocT, WeightT>
        <<<static_cast<uint32_t>(blocks), kTHREADS_PER_BLOCK, 0, stream>>>(params);
}

template <typename T>
void dispatchTypes(nvinfer1::DataType self, nvinfer1::DataType locationType,
    nvinfer1::DataType weightType, MsDeformAttnParams const& params, cudaStream_t stream)
{
    // The plugin only admits the value type and float32 for the locations and
    // the weights, so two bits select one of four instantiations.
    if ((locationType != self && locationType != nvinfer1::DataType::kFLOAT)
        || (weightType != self && weightType != nvinfer1::DataType::kFLOAT))
    {
        throw std::runtime_error("unsupported ms_deform_attn location/weight type combination");
    }
    if (locationType == nvinfer1::DataType::kFLOAT)
    {
        if (weightType == nvinfer1::DataType::kFLOAT)
        {
            launch<T, float, float>(params, stream);
        }
        else
        {
            launch<T, float, T>(params, stream);
        }
        return;
    }
    if (weightType == nvinfer1::DataType::kFLOAT)
    {
        launch<T, T, float>(params, stream);
    }
    else
    {
        launch<T, T, T>(params, stream);
    }
}

} // namespace

void msDeformAttn(nvinfer1::DataType valueType, nvinfer1::DataType locationType,
    nvinfer1::DataType weightType, MsDeformAttnParams const& params, cudaStream_t stream)
{
    switch (valueType)
    {
    case nvinfer1::DataType::kBF16:
        dispatchTypes<__nv_bfloat16>(valueType, locationType, weightType, params, stream);
        break;
    case nvinfer1::DataType::kHALF:
        dispatchTypes<__half>(valueType, locationType, weightType, params, stream);
        break;
    case nvinfer1::DataType::kFLOAT:
        dispatchTypes<float>(valueType, locationType, weightType, params, stream);
        break;
    default: throw std::runtime_error("unsupported ms_deform_attn value type");
    }
}

} // namespace kernel
} // namespace trt_edgellm
