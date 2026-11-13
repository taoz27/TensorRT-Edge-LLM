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
#include <cstdint>

namespace trt_edgellm
{
namespace kernel
{

//! One planner joint-attention launch: the waypoint queries attend to the
//! snapshot scene K/V (only the first ``sceneLengths[batch]`` rows are live)
//! plus the layer's own waypoint K/V. The split-KV layout turns the single
//! serial CTA of the fused GEMM into ``numSplits`` CTAs per head so the scene
//! range can be scanned in parallel.
struct PlannerAttentionParams
{
    void const* query;           //!< [batch, numHeads, queryLen, headDim]
    void const* sceneKey;        //!< [batch, numKvHeads, sceneCapacity, headDim]
    void const* sceneValue;      //!< [batch, numKvHeads, sceneCapacity, headDim]
    void const* expertKey;       //!< [batch, numKvHeads, expertLen, headDim]
    void const* expertValue;     //!< [batch, numKvHeads, expertLen, headDim]
    int32_t const* sceneLengths; //!< [batch]: live scene columns per request
    void* output;                //!< [batch, numHeads, queryLen, headDim]
    void* workspace;             //!< per-split partials, sized by plannerAttentionWorkspaceSize

    int32_t batch;
    int32_t numHeads;
    int32_t numKvHeads;
    int32_t headDim; //!< 256, the only tiling this kernel instantiates
    int32_t queryLen;
    int32_t sceneCapacity;
    int32_t expertLen;
    int32_t numSplits;
    float scale; //!< softmax scale applied to the raw QK^T dot products
};

//! Bytes of per-split partial (m, l, accumulator) storage for one launch.
size_t plannerAttentionWorkspaceSize(PlannerAttentionParams const& params);

//! Staging buffers for the paged FMHA path. The scene snapshot and the layer's
//! own waypoint keys share one FP16 paged pool so a single dense non-causal
//! attention call covers both, truncated per request by ``cuKvSeqLens``.
struct PlannerAttentionFmhaParams
{
    void const* query;           //!< [batch, numHeads, queryLen, headDim]
    void const* sceneKey;        //!< [batch, numKvHeads, sceneCapacity, headDim]
    void const* sceneValue;      //!< [batch, numKvHeads, sceneCapacity, headDim]
    void const* expertKey;       //!< [batch, numKvHeads, expertLen, headDim]
    void const* expertValue;     //!< [batch, numKvHeads, expertLen, headDim]
    int32_t const* sceneLengths; //!< [batch]: live scene columns per request
    void* output;                //!< [batch, numHeads, queryLen, headDim]

    void* pool;        //!< FP16 [batch, 2, pagesPerSeq, tokensPerPage, numKvHeads, headDim]
    int32_t* pageTable; //!< [batch, 2, pagesPerSeq]
    int32_t* cuKvSeqLens; //!< [batch + 1]
    void* queryFp16;   //!< FP16 [batch, queryLen, numHeads, headDim]
    void* outputFp16;  //!< FP16 [batch, queryLen, numHeads, headDim]

    int32_t batch;
    int32_t numHeads;
    int32_t numKvHeads;
    int32_t headDim;
    int32_t queryLen;
    int32_t sceneCapacity;
    int32_t expertLen;
    int32_t pagesPerSeq;  //!< covers expertLen + sceneCapacity, page rounded up
    int32_t tokensPerPage; //!< fixed by the precompiled FMHA tile width
};

//! Bytes of pool + metadata + FP16 query/output staging for one FMHA launch.
size_t plannerAttentionFmhaWorkspaceSize(PlannerAttentionFmhaParams const& params);

//! Builds the page table / cumulative lengths, packs expert + scene K/V into the
//! FP16 pool and transposes the query to [batch, queryLen, numHeads, headDim].
void plannerAttentionStageFmha(
    nvinfer1::DataType dataType, PlannerAttentionFmhaParams const& params, cudaStream_t stream);

//! Transposes the FP16 attention result back to [batch, numHeads, queryLen, headDim]
//! in the model's data type.
void plannerAttentionUnstageFmha(
    nvinfer1::DataType dataType, PlannerAttentionFmhaParams const& params, cudaStream_t stream);

//! Two-phase split-KV attention: one CTA per (split, query head, batch) writes
//! its partial softmax state, then one CTA per (batch, query head, query row)
//! merges the splits and writes the bf16 output. The scene segment of split 0
//! also carries the expert (waypoint) keys, so no key is counted twice.
//!
//! \throws std::runtime_error if the data type is not one of kFLOAT, kHALF, kBF16
void plannerAttention(nvinfer1::DataType dataType, PlannerAttentionParams const& params, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
