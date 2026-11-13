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

#include "kernels/plannerAttentionKernels/plannerAttentionKernels.h"

#include <NvInferRuntime.h>

#include <string>
#include <vector>

namespace trt_edgellm::plugins
{

//! Qwen-Drive planner joint attention as a split-KV layer.
//!
//! The exported graph used to concatenate the scene and waypoint K/V and build a
//! ``[B, 1, query_len, capacity + query_len]`` additive mask out of
//! ``scene_lengths``, then hand the whole thing to a single fused attention
//! kernel. That kernel ran one CTA per query head and therefore could neither
//! fill the SM array nor skip the padded tail of the scene cache. This plugin
//! drops both materialisations: the kernel reads ``scene_lengths`` directly and
//! partitions ``[0, scene_lengths[b])`` across ``num_splits`` CTAs.
class PlannerAttentionPlugin : public nvinfer1::IPluginV3,
                               public nvinfer1::IPluginV3OneCore,
                               public nvinfer1::IPluginV3OneBuild,
                               public nvinfer1::IPluginV3OneRuntime
{
public:
    PlannerAttentionPlugin(std::string const& name, int32_t numQHeads, int32_t numKvHeads, int32_t headSize,
        int32_t queryLen, int32_t sceneCapacity, int32_t expertLen, float scale, int32_t numSplits);
    explicit PlannerAttentionPlugin(std::string const& name, nvinfer1::PluginFieldCollection const* fields);
    ~PlannerAttentionPlugin() override = default;

    nvinfer1::IPluginCapability* getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override;
    nvinfer1::IPluginV3* clone() noexcept override;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;

    int32_t getNbOutputs() const noexcept override;
    int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs, nvinfer1::DataType const* inputTypes,
        int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(nvinfer1::DimsExprs const* inputs, int32_t nbInputs, nvinfer1::DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs, int32_t nbOutputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, nvinfer1::DynamicPluginTensorDesc const* inOut, int32_t nbInputs,
        int32_t nbOutputs) noexcept override;
    int32_t configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc, nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in, int32_t nbInputs, nvinfer1::PluginTensorDesc const* out,
        int32_t nbOutputs) noexcept override;
    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext* context) noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

private:
    //! Check the per-tensor shapes against the attributes baked at build time.
    bool validateContract(nvinfer1::Dims const* inputs, nvinfer1::Dims const& output) const noexcept;
    //! True when the precompiled d256 dense non-causal paged FMHA can serve this layer.
    bool fmhaEnabled() const noexcept;
    int32_t fmhaPagesPerSeq() const noexcept;

    static constexpr int32_t kFmhaTokensPerPage{128};

    std::string mLayerName;
    std::string mNamespace;
    int32_t mNumQHeads{0};
    int32_t mNumKvHeads{0};
    int32_t mHeadSize{0};
    int32_t mQueryLen{0};
    int32_t mSceneCapacity{0};
    int32_t mExpertLen{0};
    float mScale{0.F};
    int32_t mNumSplits{0};
    std::vector<nvinfer1::PluginField> mDataToSerialize;
    nvinfer1::PluginFieldCollection mFCToSerialize{};
};

class PlannerAttentionPluginCreator : public nvinfer1::IPluginCreatorV3One
{
public:
    PlannerAttentionPluginCreator() = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    nvinfer1::IPluginV3* createPlugin(
        char const* name, nvinfer1::PluginFieldCollection const* fc, nvinfer1::TensorRTPhase phase) noexcept override;

private:
    std::vector<nvinfer1::PluginField> mPluginAttributes;
    nvinfer1::PluginFieldCollection mFieldCollection{};
    std::string mNamespace;
};

} // namespace trt_edgellm::plugins
