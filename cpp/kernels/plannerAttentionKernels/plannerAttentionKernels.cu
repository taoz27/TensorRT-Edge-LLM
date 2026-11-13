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

#include "plannerAttentionKernels.h"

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

constexpr int32_t kWarpsPerBlock{32};
constexpr int32_t kThreadsPerBlock{kWarpsPerBlock * 32};
//! Head size 256 gives each lane 8 consecutive channels, i.e. one 16 B vector.
constexpr int32_t kHeadDim{256};
constexpr int32_t kDimsPerLane{kHeadDim / 32};
constexpr int32_t kMergeThreads{256};
constexpr int32_t kMaxSplits{64};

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

//! Load the lane's 16 B slice of one head row into float lanes. Row starts are
//! multiples of the (16 B aligned) head size, so the vector loads stay aligned.
template <typename T>
__device__ __forceinline__ void loadLaneSlice(T const* row, int32_t lane, float (&dst)[kDimsPerLane]);

template <>
__device__ __forceinline__ void loadLaneSlice<float>(float const* row, int32_t lane, float (&dst)[kDimsPerLane])
{
    static_assert(kDimsPerLane == 8, "float lanes load two float4 vectors");
    float4 const* src = reinterpret_cast<float4 const*>(row + lane * kDimsPerLane);
    float4 const lo = src[0];
    float4 const hi = src[1];
    dst[0] = lo.x;
    dst[1] = lo.y;
    dst[2] = lo.z;
    dst[3] = lo.w;
    dst[4] = hi.x;
    dst[5] = hi.y;
    dst[6] = hi.z;
    dst[7] = hi.w;
}

template <>
__device__ __forceinline__ void loadLaneSlice<__half>(__half const* row, int32_t lane, float (&dst)[kDimsPerLane])
{
    static_assert(kDimsPerLane == 8, "halves load one 16 B vector of four half2 pairs");
    __half2 pairs[4];
    *reinterpret_cast<uint4*>(pairs) = *reinterpret_cast<uint4 const*>(row + lane * kDimsPerLane);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        float2 const expanded = __half22float2(pairs[i]);
        dst[2 * i] = expanded.x;
        dst[2 * i + 1] = expanded.y;
    }
}

template <>
__device__ __forceinline__ void loadLaneSlice<__nv_bfloat16>(
    __nv_bfloat16 const* row, int32_t lane, float (&dst)[kDimsPerLane])
{
    static_assert(kDimsPerLane == 8, "bf16 lanes load one 16 B vector of four bf16x2 pairs");
    __nv_bfloat162 pairs[4];
    *reinterpret_cast<uint4*>(pairs) = *reinterpret_cast<uint4 const*>(row + lane * kDimsPerLane);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        float2 const expanded = __bfloat1622float2(pairs[i]);
        dst[2 * i] = expanded.x;
        dst[2 * i + 1] = expanded.y;
    }
}

template <typename T>
__device__ __forceinline__ void storeLaneSlice(T* row, int32_t lane, float const (&src)[kDimsPerLane]);

template <>
__device__ __forceinline__ void storeLaneSlice<float>(float* row, int32_t lane, float const (&src)[kDimsPerLane])
{
    float4* dst = reinterpret_cast<float4*>(row + lane * kDimsPerLane);
    dst[0] = make_float4(src[0], src[1], src[2], src[3]);
    dst[1] = make_float4(src[4], src[5], src[6], src[7]);
}

template <>
__device__ __forceinline__ void storeLaneSlice<__half>(
    __half* row, int32_t lane, float const (&src)[kDimsPerLane])
{
    __half2 pairs[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        pairs[i] = __floats2half2_rn(src[2 * i], src[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(row + lane * kDimsPerLane) = *reinterpret_cast<uint4*>(pairs);
}

template <>
__device__ __forceinline__ void storeLaneSlice<__nv_bfloat16>(
    __nv_bfloat16* row, int32_t lane, float const (&src)[kDimsPerLane])
{
    __nv_bfloat162 pairs[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        pairs[i] = __floats2bfloat162_rn(src[2 * i], src[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(row + lane * kDimsPerLane) = *reinterpret_cast<uint4*>(pairs);
}

//! All-lanes reduction: the butterfly keeps the full sum in every lane, which
//! the caller needs because each lane keeps its own softmax state.
__device__ __forceinline__ float warpSum(float value)
{
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1)
    {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

//! Online-softmax update of one query row against one key. ``active`` is false
//! for the padding rows of the last row pass; those warps still join the
//! reduction but skip both vector loads and the state update.
template <typename T>
__device__ __forceinline__ void accumulateKey(T const* keyRow, T const* valueRow, int32_t lane,
    float const (&query)[kDimsPerLane], float (&acc)[kDimsPerLane], float& runningMax, float& runningSum,
    float scale, bool active)
{
    float score = 0.f;
    if (active)
    {
        float key[kDimsPerLane];
        loadLaneSlice<T>(keyRow, lane, key);
#pragma unroll
        for (int32_t d = 0; d < kDimsPerLane; ++d)
        {
            score = fmaf(query[d], key[d], score);
        }
    }
    score = warpSum(score);
    if (!active)
    {
        return;
    }

    score *= scale;
    float const newMax = fmaxf(runningMax, score);
    float const rescale = __expf(runningMax - newMax);
    float const weight = __expf(score - newMax);
    runningSum = runningSum * rescale + weight;
    runningMax = newMax;

    float value[kDimsPerLane];
    loadLaneSlice<T>(valueRow, lane, value);
#pragma unroll
    for (int32_t d = 0; d < kDimsPerLane; ++d)
    {
        acc[d] = fmaf(weight, value[d], acc[d] * rescale);
    }
}

template <typename T>
__global__ void plannerAttentionSplitKernel(PlannerAttentionParams const params)
{
    int32_t const lane = threadIdx.x & 31;
    int32_t const warp = threadIdx.x >> 5;
    int32_t const head = blockIdx.y;
    int32_t const batch = blockIdx.z;
    int32_t const split = blockIdx.x;

    int32_t const headsPerGroup = params.numHeads / params.numKvHeads;
    int32_t const kvHead = head / headsPerGroup;
    int64_t const headDim = params.headDim;

    int32_t sceneLength = params.sceneLengths[batch];
    sceneLength = sceneLength < 0 ? 0 : sceneLength;
    sceneLength = sceneLength > params.sceneCapacity ? params.sceneCapacity : sceneLength;

    int32_t const chunk = (sceneLength + params.numSplits - 1) / params.numSplits;
    int32_t const sceneStart = split * chunk;
    int32_t const sceneEnd = sceneStart + chunk < sceneLength ? sceneStart + chunk : sceneLength;
    // The waypoint keys are attended exactly once, so only split 0 carries them.
    bool const ownsExpert = split == 0;

    T const* const sceneKey = static_cast<T const*>(params.sceneKey)
        + (static_cast<int64_t>(batch) * params.numKvHeads + kvHead) * params.sceneCapacity * headDim;
    T const* const sceneValue = static_cast<T const*>(params.sceneValue)
        + (static_cast<int64_t>(batch) * params.numKvHeads + kvHead) * params.sceneCapacity * headDim;
    T const* const expertKey = static_cast<T const*>(params.expertKey)
        + (static_cast<int64_t>(batch) * params.numKvHeads + kvHead) * params.expertLen * headDim;
    T const* const expertValue = static_cast<T const*>(params.expertValue)
        + (static_cast<int64_t>(batch) * params.numKvHeads + kvHead) * params.expertLen * headDim;

    int64_t const queryHeadOffset = (static_cast<int64_t>(batch) * params.numHeads + head) * params.queryLen;
    T const* const query = static_cast<T const*>(params.query) + queryHeadOffset * headDim;

    int64_t const rowCount = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen;
    float* const accPartial = static_cast<float*>(params.workspace);
    float* const mlPartial = accPartial + static_cast<int64_t>(params.numSplits) * rowCount * headDim;
    int64_t const rowBase = queryHeadOffset;

    int32_t const passes = (params.queryLen + kWarpsPerBlock - 1) / kWarpsPerBlock;
    for (int32_t pass = 0; pass < passes; ++pass)
    {
        int32_t const row = pass * kWarpsPerBlock + warp;
        bool const active = row < params.queryLen;

        float querySlice[kDimsPerLane];
        float acc[kDimsPerLane];
        float runningMax = -INFINITY;
        float runningSum = 0.f;
        if (active)
        {
            loadLaneSlice<T>(query + static_cast<int64_t>(row) * headDim, lane, querySlice);
#pragma unroll
            for (int32_t d = 0; d < kDimsPerLane; ++d)
            {
                acc[d] = 0.f;
            }
        }

        for (int32_t key = sceneStart; key < sceneEnd; ++key)
        {
            accumulateKey<T>(sceneKey + static_cast<int64_t>(key) * headDim,
                sceneValue + static_cast<int64_t>(key) * headDim, lane, querySlice, acc, runningMax, runningSum,
                params.scale, active);
        }
        if (ownsExpert)
        {
            for (int32_t key = 0; key < params.expertLen; ++key)
            {
                accumulateKey<T>(expertKey + static_cast<int64_t>(key) * headDim,
                    expertValue + static_cast<int64_t>(key) * headDim, lane, querySlice, acc, runningMax,
                    runningSum, params.scale, active);
            }
        }

        if (!active)
        {
            continue;
        }
        int64_t const partialOffset = static_cast<int64_t>(split) * rowCount * headDim
            + (rowBase + row) * headDim;
        storeLaneSlice<float>(accPartial + partialOffset, lane, acc);
        if (lane == 0)
        {
            int64_t const mlOffset = (rowBase + row) * params.numSplits + split;
            mlPartial[2 * mlOffset] = runningMax;
            mlPartial[2 * mlOffset + 1] = runningSum;
        }
    }
}

//! Merge the per-split (m, l, accumulator) triples of one query row. Every
//! split contributes ``exp(m_split - m_max)`` weights, so splits that scanned no
//! keys drop out while an empty row (all splits at ``l == 0``) yields zeros.
template <typename T>
__global__ void plannerAttentionMergeKernel(PlannerAttentionParams const params)
{
    int32_t const row = blockIdx.z;
    int32_t const head = blockIdx.y;
    int32_t const batch = blockIdx.x;

    int64_t const headDim = params.headDim;
    int64_t const rowCount = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen;
    int64_t const rowIndex = (static_cast<int64_t>(batch) * params.numHeads + head) * params.queryLen + row;

    float const* const accPartial = static_cast<float const*>(params.workspace);
    float const* const mlPartial
        = accPartial + static_cast<int64_t>(params.numSplits) * rowCount * headDim
        + rowIndex * params.numSplits * 2;

    __shared__ float sWeight[kMaxSplits];
    __shared__ float sInvSum;

    if (threadIdx.x == 0)
    {
        float maxScore = -INFINITY;
        for (int32_t split = 0; split < params.numSplits; ++split)
        {
            maxScore = fmaxf(maxScore, mlPartial[2 * split]);
        }
        float sum = 0.f;
        for (int32_t split = 0; split < params.numSplits; ++split)
        {
            float const splitMax = mlPartial[2 * split];
            float const weight = splitMax == -INFINITY ? 0.f : __expf(splitMax - maxScore);
            sWeight[split] = weight;
            sum += weight * mlPartial[2 * split + 1];
        }
        sInvSum = sum > 0.f ? 1.f / sum : 0.f;
    }
    __syncthreads();

    T* const output = static_cast<T*>(params.output) + rowIndex * headDim;
    for (int32_t d = threadIdx.x; d < params.headDim; d += kMergeThreads)
    {
        float merged = 0.f;
        for (int32_t split = 0; split < params.numSplits; ++split)
        {
            merged += sWeight[split] * accPartial[(static_cast<int64_t>(split) * rowCount + rowIndex) * headDim + d];
        }
        output[d] = fromFloat<T>(merged * sInvSum);
    }
}

} // namespace

size_t plannerAttentionWorkspaceSize(PlannerAttentionParams const& params)
{
    int64_t const rows = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen;
    int64_t const accBytes = static_cast<int64_t>(params.numSplits) * rows * params.headDim * sizeof(float);
    int64_t const mlBytes = rows * params.numSplits * 2 * sizeof(float);
    return static_cast<size_t>(accBytes + mlBytes);
}

void plannerAttention(nvinfer1::DataType dataType, PlannerAttentionParams const& params, cudaStream_t stream)
{
    check::check(params.query != nullptr && params.sceneKey != nullptr && params.sceneValue != nullptr
            && params.expertKey != nullptr && params.expertValue != nullptr && params.sceneLengths != nullptr
            && params.output != nullptr && params.workspace != nullptr,
        "plannerAttention: null device buffer");
    check::check(params.batch > 0 && params.numHeads > 0 && params.numKvHeads > 0 && params.queryLen > 0
            && params.sceneCapacity > 0 && params.expertLen >= 0 && params.numSplits > 0
            && params.numSplits <= kMaxSplits && params.headDim == kHeadDim
            && params.numHeads % params.numKvHeads == 0,
        "plannerAttention: invalid attention geometry");
    // The per-split partials are written with 16 B vector stores and every row
    // offset is a whole number of head vectors, so the base pointer decides it.
    check::check(reinterpret_cast<uintptr_t>(params.workspace) % 16u == 0,
        "plannerAttention: workspace must be 16 B aligned");

    dim3 const splitGrid(params.numSplits, params.numHeads, params.batch);
    dim3 const mergeGrid(params.batch, params.numHeads, params.queryLen);
    switch (dataType)
    {
    case nvinfer1::DataType::kFLOAT:
        plannerAttentionSplitKernel<float><<<splitGrid, kThreadsPerBlock, 0, stream>>>(params);
        plannerAttentionMergeKernel<float><<<mergeGrid, kMergeThreads, 0, stream>>>(params);
        break;
    case nvinfer1::DataType::kHALF:
        plannerAttentionSplitKernel<__half><<<splitGrid, kThreadsPerBlock, 0, stream>>>(params);
        plannerAttentionMergeKernel<__half><<<mergeGrid, kMergeThreads, 0, stream>>>(params);
        break;
    case nvinfer1::DataType::kBF16:
        plannerAttentionSplitKernel<__nv_bfloat16><<<splitGrid, kThreadsPerBlock, 0, stream>>>(params);
        plannerAttentionMergeKernel<__nv_bfloat16><<<mergeGrid, kMergeThreads, 0, stream>>>(params);
        break;
    default:
        check::check(
            false, "plannerAttention: unsupported data type " + std::to_string(static_cast<int32_t>(dataType)));
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace
{

//! FP16 staging operates on 16 B vectors, which spans 8 half-sized elements.
constexpr int32_t kStageVec{8};
constexpr int32_t kStageThreads{256};

template <typename T>
__device__ __forceinline__ void cvt8ToHalf(T const* src, __half* dst)
{
    static_assert(sizeof(T) == 2, "staging vectors hold eight 16-bit elements");
    T in[8];
    *reinterpret_cast<uint4*>(in) = *reinterpret_cast<uint4 const*>(src);
    __half out[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i)
    {
        out[i] = fromFloat<__half>(toFloat<T>(in[i]));
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(out);
}

template <typename T>
__device__ __forceinline__ void cvt8FromHalf(__half const* src, T* dst)
{
    static_assert(sizeof(T) == 2, "staging vectors hold eight 16-bit elements");
    __half in[8];
    *reinterpret_cast<uint4*>(in) = *reinterpret_cast<uint4 const*>(src);
    T out[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i)
    {
        out[i] = fromFloat<T>(toFloat<__half>(in[i]));
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(out);
}

//! One thread per (page token, 8-wide head slice). The waypoint (expert) rows
//! land first so a single cumulative length covers both key sources.
template <typename T>
__global__ void stagePoolKernel(PlannerAttentionFmhaParams params)
{
    int32_t const headDim = params.headDim;
    int32_t const rowElems = params.numKvHeads * headDim;
    int64_t const tokens = static_cast<int64_t>(params.pagesPerSeq) * params.tokensPerPage;
    int32_t const vecPerToken = rowElems / kStageVec;
    int64_t const total = static_cast<int64_t>(params.batch) * tokens * vecPerToken;

    bool const isValue = blockIdx.z == 1;
    T const* expert = static_cast<T const*>(isValue ? params.expertValue : params.expertKey);
    T const* scene = static_cast<T const*>(isValue ? params.sceneValue : params.sceneKey);
    __half* pool = static_cast<__half*>(params.pool) + (isValue ? static_cast<int64_t>(params.batch) * tokens * rowElems : 0);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x)
    {
        int32_t const b = static_cast<int32_t>(idx / (tokens * vecPerToken));
        int64_t const inBatch = idx % (tokens * vecPerToken);
        int32_t const token = static_cast<int32_t>(inBatch / vecPerToken);
        int32_t const vec = static_cast<int32_t>(inBatch % vecPerToken);
        int32_t const h = (vec * kStageVec) / headDim;
        int32_t const d = (vec * kStageVec) % headDim;

        __half* dst = pool + (static_cast<int64_t>(b) * tokens + token) * rowElems + static_cast<int64_t>(vec) * kStageVec;
        int32_t const live = params.sceneLengths[b];
        if (token < params.expertLen)
        {
            int64_t const src = (static_cast<int64_t>(b) * params.numKvHeads + h) * params.expertLen * headDim
                + static_cast<int64_t>(token) * headDim + d;
            cvt8ToHalf<T>(expert + src, dst);
        }
        else if (token - params.expertLen < live)
        {
            int64_t const src = (static_cast<int64_t>(b) * params.numKvHeads + h) * params.sceneCapacity * headDim
                + static_cast<int64_t>(token - params.expertLen) * headDim + d;
            cvt8ToHalf<T>(scene + src, dst);
        }
        else
        {
            // Trailing page slots stay zero: the FMHA still loads the whole tile
            // and a garbage payload could leak NaN through the score mask.
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void stageMetaKernel(PlannerAttentionFmhaParams params)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    params.cuKvSeqLens[0] = 0;
    int32_t cumulative = 0;
    for (int32_t b = 0; b < params.batch; ++b)
    {
        for (int32_t page = 0; page < params.pagesPerSeq; ++page)
        {
            params.pageTable[(2 * b + 0) * params.pagesPerSeq + page] = b * params.pagesPerSeq + page;
            params.pageTable[(2 * b + 1) * params.pagesPerSeq + page] = (params.batch + b) * params.pagesPerSeq + page;
        }
        cumulative += params.expertLen + params.sceneLengths[b];
        params.cuKvSeqLens[b + 1] = cumulative;
    }
}

//! The FMHA wants Q/O as [batch, queryLen, numHeads, headDim]; the graph keeps
//! the head-major layout, so this transposes one way or the other.
template <typename T, bool kTO_TOKEN_MAJOR>
__global__ void stageQueryKernel(PlannerAttentionFmhaParams params)
{
    int32_t const headDim = params.headDim;
    int32_t const vecPerRow = headDim / kStageVec;
    int64_t const total = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen * vecPerRow;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x)
    {
        int64_t const inBatch = idx / (static_cast<int64_t>(params.numHeads) * params.queryLen * vecPerRow);
        int64_t const rest = idx % (static_cast<int64_t>(params.numHeads) * params.queryLen * vecPerRow);
        int32_t const head = static_cast<int32_t>(rest / (static_cast<int64_t>(params.queryLen) * vecPerRow));
        int64_t const rowVec = rest % (static_cast<int64_t>(params.queryLen) * vecPerRow);
        int32_t const row = static_cast<int32_t>(rowVec / vecPerRow);
        int32_t const vec = static_cast<int32_t>(rowVec % vecPerRow);

        int64_t const headMajor = (inBatch * params.numHeads * params.queryLen + static_cast<int64_t>(head) * params.queryLen
                                      + row)
                * headDim
            + static_cast<int64_t>(vec) * kStageVec;
        int64_t const tokenMajor = (inBatch * params.queryLen * params.numHeads + static_cast<int64_t>(row) * params.numHeads
                                      + head)
                * headDim
            + static_cast<int64_t>(vec) * kStageVec;

        if constexpr (kTO_TOKEN_MAJOR)
        {
            cvt8ToHalf<T>(static_cast<T const*>(params.query) + headMajor,
                static_cast<__half*>(params.queryFp16) + tokenMajor);
        }
        else
        {
            cvt8FromHalf<T>(static_cast<__half const*>(params.outputFp16) + tokenMajor,
                static_cast<T*>(params.output) + headMajor);
        }
    }
}

} // namespace

size_t plannerAttentionFmhaWorkspaceSize(PlannerAttentionFmhaParams const& params)
{
    int64_t const rowElems = static_cast<int64_t>(params.numKvHeads) * params.headDim;
    int64_t const tokens = static_cast<int64_t>(params.pagesPerSeq) * params.tokensPerPage;
    int64_t const poolBytes = static_cast<int64_t>(params.batch) * 2 * tokens * rowElems * sizeof(__half);
    int64_t const pageTableBytes = static_cast<int64_t>(params.batch) * 2 * params.pagesPerSeq * sizeof(int32_t);
    int64_t const lensBytes = (static_cast<int64_t>(params.batch) + 1) * sizeof(int32_t);
    int64_t const queryBytes
        = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen * params.headDim * sizeof(__half);
    return static_cast<size_t>(poolBytes + pageTableBytes + lensBytes + 2 * queryBytes + 32);
}

void plannerAttentionStageFmha(
    nvinfer1::DataType dataType, PlannerAttentionFmhaParams const& params, cudaStream_t stream)
{
    check::check(params.query != nullptr && params.sceneKey != nullptr && params.sceneValue != nullptr
            && params.expertKey != nullptr && params.expertValue != nullptr && params.sceneLengths != nullptr
            && params.pool != nullptr && params.pageTable != nullptr && params.cuKvSeqLens != nullptr
            && params.queryFp16 != nullptr,
        "plannerAttentionStageFmha: null device buffer");
    check::check(params.headDim % kStageVec == 0 && params.pagesPerSeq > 0 && params.tokensPerPage > 0,
        "plannerAttentionStageFmha: invalid staging geometry");

    stageMetaKernel<<<1, 1, 0, stream>>>(params);

    int64_t const rowElems = static_cast<int64_t>(params.numKvHeads) * params.headDim;
    int64_t const tokens = static_cast<int64_t>(params.pagesPerSeq) * params.tokensPerPage;
    int64_t const poolVectors = static_cast<int64_t>(params.batch) * tokens * (rowElems / kStageVec);
    int32_t const poolBlocks = static_cast<int32_t>(std::min<int64_t>(4096, (poolVectors + kStageThreads - 1) / kStageThreads));

    int64_t const queryVectors = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen
        * (params.headDim / kStageVec);
    int32_t const queryBlocks
        = static_cast<int32_t>(std::min<int64_t>(4096, (queryVectors + kStageThreads - 1) / kStageThreads));

    switch (dataType)
    {
    case nvinfer1::DataType::kHALF:
        stagePoolKernel<__half><<<dim3(poolBlocks, 1, 2), kStageThreads, 0, stream>>>(params);
        stageQueryKernel<__half, true><<<queryBlocks, kStageThreads, 0, stream>>>(params);
        break;
    case nvinfer1::DataType::kBF16:
        stagePoolKernel<__nv_bfloat16><<<dim3(poolBlocks, 1, 2), kStageThreads, 0, stream>>>(params);
        stageQueryKernel<__nv_bfloat16, true><<<queryBlocks, kStageThreads, 0, stream>>>(params);
        break;
    default:
        check::check(false, "plannerAttentionStageFmha: FP16 or BF16 expected");
    }
    CUDA_CHECK(cudaGetLastError());
}

void plannerAttentionUnstageFmha(
    nvinfer1::DataType dataType, PlannerAttentionFmhaParams const& params, cudaStream_t stream)
{
    check::check(params.output != nullptr && params.outputFp16 != nullptr, "plannerAttentionUnstageFmha: null output");
    int64_t const queryVectors = static_cast<int64_t>(params.batch) * params.numHeads * params.queryLen
        * (params.headDim / kStageVec);
    int32_t const queryBlocks
        = static_cast<int32_t>(std::min<int64_t>(4096, (queryVectors + kStageThreads - 1) / kStageThreads));
    switch (dataType)
    {
    case nvinfer1::DataType::kHALF:
        stageQueryKernel<__half, false><<<queryBlocks, kStageThreads, 0, stream>>>(params);
        break;
    case nvinfer1::DataType::kBF16:
        stageQueryKernel<__nv_bfloat16, false><<<queryBlocks, kStageThreads, 0, stream>>>(params);
        break;
    default:
        check::check(false, "plannerAttentionUnstageFmha: FP16 or BF16 expected");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernel
} // namespace trt_edgellm
