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

#include <cuda_runtime.h>

#include <cstdint>

namespace trt_edgellm
{
namespace kernel
{

//! Move the visual patch tap into its perception binding, narrowing fp16 to bfloat16 and rewriting the rows
//! from the merge-block order the vision engine emits to the (row, column) raster order the view transform
//! was exported against.
//!
//! Inputs:
//!     src [GPU, Half or BF16]: [numCameras * gridHeight * gridWidth, dim], merge-block order
//! Outputs:
//!     dst [GPU, BF16]: [numCameras * gridHeight * gridWidth, dim], raster order
//!
//! \param gridHeight, gridWidth Pre-merge patch grid of one camera; both must divide by \p merge.
//! \throws std::runtime_error if a grid extent does not divide by the merge block.
void unblockVisionTapToBf16(void* dst, void const* src, int32_t numCameras, int32_t gridHeight, int32_t gridWidth,
    int32_t merge, int64_t dim, bool halfSource, cudaStream_t stream);

//! Gather the image-token rows of the LLM hidden states into their perception binding, narrowing fp16 to
//! bfloat16.
//!
//! Inputs:
//!     src [GPU, Half or BF16]: [rows, hiddenSize], the LLM output
//!     imageRows [GPU, Int64]: [numTokens] rows to gather, in (camera, row, column) order
//! Outputs:
//!     dst [GPU, BF16]: [numTokens, hiddenSize]
void gatherImageTokenRowsToBf16(void* dst, void const* src, void const* imageRows, int64_t numTokens,
    int64_t hiddenSize, bool halfSource, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
