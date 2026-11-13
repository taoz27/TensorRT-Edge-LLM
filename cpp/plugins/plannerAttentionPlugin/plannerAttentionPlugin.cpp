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

#include "plannerAttentionPlugin.h"

#include "common/logger.h"

#ifdef CUTE_DSL_FMHA_BLACKWELL_ENABLED
#include "kernels/contextAttentionKernels/cuteDslFMHARunner.h"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace trt_edgellm::plugins
{
namespace
{
constexpr char const* kPLUGIN_NAME{"PlannerAttentionPlugin"};
constexpr char const* kPLUGIN_VERSION{"1"};

constexpr int32_t kIN_QUERY_IDX{0};
constexpr int32_t kIN_SCENE_KEY_IDX{1};
constexpr int32_t kIN_SCENE_VALUE_IDX{2};
constexpr int32_t kIN_EXPERT_KEY_IDX{3};
constexpr int32_t kIN_EXPERT_VALUE_IDX{4};
constexpr int32_t kIN_SCENE_LENGTHS_IDX{5};
constexpr int32_t kNUM_INPUTS{6};
constexpr int32_t kNUM_OUTPUTS{1};

std::optional<int64_t> parsePluginIntField(std::string const& fieldName, PluginFieldCollection const* fc)
{
    if (fc == nullptr)
    {
        return std::nullopt;
    }
    for (int32_t i = 0; i < fc->nbFields; ++i)
    {
        PluginField const& pluginField = fc->fields[i];
        if (fieldName != pluginField.name || pluginField.length != 1 || pluginField.data == nullptr)
        {
            continue;
        }
        if (pluginField.type == PluginFieldType::kINT32)
        {
            return static_cast<int64_t>(*static_cast<int32_t const*>(pluginField.data));
        }
        if (pluginField.type == PluginFieldType::kINT64)
        {
            return *static_cast<int64_t const*>(pluginField.data);
        }
    }
    return std::nullopt;
}

std::optional<float> parsePluginFloatField(std::string const& fieldName, PluginFieldCollection const* fc)
{
    if (fc == nullptr)
    {
        return std::nullopt;
    }
    for (int32_t i = 0; i < fc->nbFields; ++i)
    {
        PluginField const& pluginField = fc->fields[i];
        if (fieldName != pluginField.name || pluginField.length != 1 || pluginField.data == nullptr)
        {
            continue;
        }
        if (pluginField.type == PluginFieldType::kFLOAT32)
        {
            return *static_cast<float const*>(pluginField.data);
        }
        if (pluginField.type == PluginFieldType::kFLOAT64)
        {
            return static_cast<float>(*static_cast<double const*>(pluginField.data));
        }
    }
    return std::nullopt;
}

bool isFeatureType(DataType type)
{
    return type == DataType::kFLOAT || type == DataType::kHALF || type == DataType::kBF16;
}
} // namespace

REGISTER_TENSORRT_PLUGIN(PlannerAttentionPluginCreator);

PlannerAttentionPlugin::PlannerAttentionPlugin(std::string const& name, int32_t numQHeads, int32_t numKvHeads,
    int32_t headSize, int32_t queryLen, int32_t sceneCapacity, int32_t expertLen, float scale, int32_t numSplits)
    : mLayerName(name)
    , mNumQHeads(numQHeads)
    , mNumKvHeads(numKvHeads)
    , mHeadSize(headSize)
    , mQueryLen(queryLen)
    , mSceneCapacity(sceneCapacity)
    , mExpertLen(expertLen)
    , mScale(scale)
    , mNumSplits(numSplits)
{
}

PlannerAttentionPlugin::PlannerAttentionPlugin(std::string const& name, PluginFieldCollection const* fields)
    : PlannerAttentionPlugin(name, 0, 0, 0, 0, 0, 0, 0.F, 0)
{
    mNumQHeads = static_cast<int32_t>(parsePluginIntField("num_q_heads", fields).value_or(0));
    mNumKvHeads = static_cast<int32_t>(parsePluginIntField("num_kv_heads", fields).value_or(0));
    mHeadSize = static_cast<int32_t>(parsePluginIntField("head_size", fields).value_or(0));
    mQueryLen = static_cast<int32_t>(parsePluginIntField("query_len", fields).value_or(0));
    mSceneCapacity = static_cast<int32_t>(parsePluginIntField("scene_capacity", fields).value_or(0));
    mExpertLen = static_cast<int32_t>(parsePluginIntField("expert_len", fields).value_or(0));
    mScale = parsePluginFloatField("scale", fields).value_or(0.F);
    mNumSplits = static_cast<int32_t>(parsePluginIntField("num_splits", fields).value_or(0));
}

IPluginCapability* PlannerAttentionPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    try
    {
        if (type == PluginCapabilityType::kBUILD)
        {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME)
        {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
        return static_cast<IPluginV3OneCore*>(this);
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("PlannerAttentionPlugin: capability lookup failed: %s", error.what());
        return nullptr;
    }
}

IPluginV3* PlannerAttentionPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new PlannerAttentionPlugin(
            mLayerName, mNumQHeads, mNumKvHeads, mHeadSize, mQueryLen, mSceneCapacity, mExpertLen, mScale, mNumSplits);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("PlannerAttentionPlugin: clone failed: %s", error.what());
        return nullptr;
    }
}

char const* PlannerAttentionPlugin::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* PlannerAttentionPlugin::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

char const* PlannerAttentionPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void PlannerAttentionPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

int32_t PlannerAttentionPlugin::getNbOutputs() const noexcept
{
    return kNUM_OUTPUTS;
}

int32_t PlannerAttentionPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    if (outputTypes == nullptr || inputTypes == nullptr || nbOutputs != kNUM_OUTPUTS || nbInputs != kNUM_INPUTS
        || !isFeatureType(inputTypes[kIN_QUERY_IDX]))
    {
        return -1;
    }
    for (int32_t i = kIN_SCENE_KEY_IDX; i <= kIN_EXPERT_VALUE_IDX; ++i)
    {
        if (inputTypes[i] != inputTypes[kIN_QUERY_IDX])
        {
            return -1;
        }
    }
    outputTypes[0] = inputTypes[kIN_QUERY_IDX];
    return 0;
}

int32_t PlannerAttentionPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* /* shapeInputs */, int32_t /* nbShapeInputs */, DimsExprs* outputs, int32_t nbOutputs,
    IExprBuilder& /* exprBuilder */) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS
        || inputs[kIN_QUERY_IDX].nbDims != 4)
    {
        return -1;
    }
    // The output is exactly the query shape: one attended vector per waypoint.
    outputs[0] = inputs[kIN_QUERY_IDX];
    return 0;
}

bool PlannerAttentionPlugin::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    if (inOut == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS || pos < 0
        || pos >= nbInputs + nbOutputs)
    {
        return false;
    }
    PluginTensorDesc const& desc = inOut[pos].desc;
    if (desc.format != PluginFormat::kLINEAR)
    {
        return false;
    }
    if (pos == kIN_SCENE_LENGTHS_IDX)
    {
        return desc.type == DataType::kINT32;
    }
    return desc.type == inOut[kIN_QUERY_IDX].desc.type;
}

int32_t PlannerAttentionPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("PlannerAttentionPlugin: expected six inputs and one output");
        return -1;
    }
    Dims inputs[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        inputs[i] = in[i].max;
    }
    if (!validateContract(inputs, out[0].max))
    {
        LOG_ERROR(
            "PlannerAttentionPlugin: %s expects q [B,%d,%d,%d], scene K/V [B,%d,%d,%d], expert K/V [B,%d,%d,%d] "
            "and scene_lengths [B] int32",
            mLayerName.c_str(), mNumQHeads, mQueryLen, mHeadSize, mNumKvHeads, mSceneCapacity, mHeadSize,
            mNumKvHeads, mExpertLen, mHeadSize);
        return -1;
    }
    return 0;
}

size_t PlannerAttentionPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    DynamicPluginTensorDesc const* /* outputs */, int32_t /* nbOutputs */) const noexcept
{
    if (inputs == nullptr || nbInputs != kNUM_INPUTS)
    {
        return 0;
    }
    // TRT allocates the workspace for the largest profile shape, so the split
    // partials are sized from the max batch rather than the runtime batch.
    int32_t batch = inputs[kIN_QUERY_IDX].max.nbDims == 4 ? inputs[kIN_QUERY_IDX].max.d[0] : -1;
    if (batch < 0)
    {
        batch = 1;
    }
    kernel::PlannerAttentionParams params{};
    params.batch = batch;
    params.numHeads = mNumQHeads;
    params.headDim = mHeadSize;
    params.queryLen = mQueryLen;
    params.numSplits = mNumSplits;
    size_t const splitBytes = kernel::plannerAttentionWorkspaceSize(params);
    if (!fmhaEnabled())
    {
        return splitBytes;
    }

    kernel::PlannerAttentionFmhaParams fmha{};
    fmha.batch = batch;
    fmha.numHeads = mNumQHeads;
    fmha.numKvHeads = mNumKvHeads;
    fmha.headDim = mHeadSize;
    fmha.queryLen = mQueryLen;
    fmha.sceneCapacity = mSceneCapacity;
    fmha.expertLen = mExpertLen;
    fmha.pagesPerSeq = fmhaPagesPerSeq();
    fmha.tokensPerPage = kFmhaTokensPerPage;
    return std::max(splitBytes, kernel::plannerAttentionFmhaWorkspaceSize(fmha));
}

bool PlannerAttentionPlugin::fmhaEnabled() const noexcept
{
#ifdef CUTE_DSL_FMHA_BLACKWELL_ENABLED
    if (mHeadSize != 256 || mNumKvHeads <= 0 || mNumQHeads % mNumKvHeads != 0 || mNumSplits <= 0)
    {
        return false;
    }
    static bool const supported = []
    {
        int32_t device = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        {
            return false;
        }
        return CuteDslFMHARunner::canImplement(256, prop.major * 10 + prop.minor);
    }();
    return supported;
#else
    return false;
#endif
}

int32_t PlannerAttentionPlugin::fmhaPagesPerSeq() const noexcept
{
    int32_t const total = mExpertLen + mSceneCapacity;
    return (total + kFmhaTokensPerPage - 1) / kFmhaTokensPerPage;
}

int32_t PlannerAttentionPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    if (inputDesc == nullptr || outputDesc == nullptr || inputs == nullptr || outputs == nullptr
        || outputs[0] == nullptr || workspace == nullptr)
    {
        LOG_ERROR("PlannerAttentionPlugin: %s null descriptors or buffers", mLayerName.c_str());
        return -1;
    }
    Dims dims[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        dims[i] = inputDesc[i].dims;
    }
    if (!validateContract(dims, outputDesc[0].dims))
    {
        LOG_ERROR("PlannerAttentionPlugin: %s runtime shapes do not match the built graph", mLayerName.c_str());
        return -1;
    }

#ifdef CUTE_DSL_FMHA_BLACKWELL_ENABLED
    if (fmhaEnabled() && (outputDesc[0].type == DataType::kBF16 || outputDesc[0].type == DataType::kHALF))
    {
        try
        {
            kernel::PlannerAttentionFmhaParams fmha{};
            fmha.query = inputs[kIN_QUERY_IDX];
            fmha.sceneKey = inputs[kIN_SCENE_KEY_IDX];
            fmha.sceneValue = inputs[kIN_SCENE_VALUE_IDX];
            fmha.expertKey = inputs[kIN_EXPERT_KEY_IDX];
            fmha.expertValue = inputs[kIN_EXPERT_VALUE_IDX];
            fmha.sceneLengths = static_cast<int32_t const*>(inputs[kIN_SCENE_LENGTHS_IDX]);
            fmha.output = outputs[0];
            fmha.batch = outputDesc[0].dims.d[0];
            fmha.numHeads = mNumQHeads;
            fmha.numKvHeads = mNumKvHeads;
            fmha.headDim = mHeadSize;
            fmha.queryLen = mQueryLen;
            fmha.sceneCapacity = mSceneCapacity;
            fmha.expertLen = mExpertLen;
            fmha.pagesPerSeq = fmhaPagesPerSeq();
            fmha.tokensPerPage = kFmhaTokensPerPage;

            int32_t const batch = fmha.batch;
            int32_t const tokens = fmha.pagesPerSeq * fmha.tokensPerPage;
            int64_t const rowElems = static_cast<int64_t>(fmha.numKvHeads) * fmha.headDim;
            int64_t const queryElems = static_cast<int64_t>(batch) * fmha.numHeads * fmha.queryLen * fmha.headDim;

            uint8_t* cursor = static_cast<uint8_t*>(workspace);
            auto const take = [&cursor](int64_t bytes)
            {
                cursor += (16 - (reinterpret_cast<uintptr_t>(cursor) % 16)) % 16;
                void* slice = cursor;
                cursor += bytes;
                return slice;
            };
            fmha.pool = take(static_cast<int64_t>(batch) * 2 * tokens * rowElems * sizeof(uint16_t));
            fmha.pageTable = static_cast<int32_t*>(take(static_cast<int64_t>(batch) * 2 * fmha.pagesPerSeq * sizeof(int32_t)));
            fmha.cuKvSeqLens = static_cast<int32_t*>(take((static_cast<int64_t>(batch) + 1) * sizeof(int32_t)));
            fmha.queryFp16 = take(queryElems * sizeof(uint16_t));
            fmha.outputFp16 = take(queryElems * sizeof(uint16_t));

            kernel::plannerAttentionStageFmha(outputDesc[0].type, fmha, stream);

            CuteDslFMHARunner runner(mNumQHeads, mNumKvHeads, mHeadSize, batch, mQueryLen, tokens);
            bool const ok = runner.runPaged(fmha.queryFp16, fmha.pool, fmha.pageTable, fmha.outputFp16,
                fmha.cuKvSeqLens, 2 * batch * fmha.pagesPerSeq, fmha.pagesPerSeq, kFmhaTokensPerPage,
                DataType::kHALF, stream, mScale, INT_MAX, /* fp8Input */ false, 1.0F, 1.0F, 1.0F,
                /* isCausal */ false);
            if (!ok)
            {
                LOG_ERROR("PlannerAttentionPlugin: %s paged FMHA dispatch failed", mLayerName.c_str());
                return -1;
            }
            kernel::plannerAttentionUnstageFmha(outputDesc[0].type, fmha, stream);
        }
        catch (std::exception const& error)
        {
            LOG_ERROR("PlannerAttentionPlugin: %s paged FMHA attention failed: %s", mLayerName.c_str(), error.what());
            return -1;
        }
        return 0;
    }
#endif

    kernel::PlannerAttentionParams params{};
    params.query = inputs[kIN_QUERY_IDX];
    params.sceneKey = inputs[kIN_SCENE_KEY_IDX];
    params.sceneValue = inputs[kIN_SCENE_VALUE_IDX];
    params.expertKey = inputs[kIN_EXPERT_KEY_IDX];
    params.expertValue = inputs[kIN_EXPERT_VALUE_IDX];
    params.sceneLengths = static_cast<int32_t const*>(inputs[kIN_SCENE_LENGTHS_IDX]);
    params.output = outputs[0];
    params.workspace = workspace;
    params.batch = outputDesc[0].dims.d[0];
    params.numHeads = mNumQHeads;
    params.numKvHeads = mNumKvHeads;
    params.headDim = mHeadSize;
    params.queryLen = mQueryLen;
    params.sceneCapacity = mSceneCapacity;
    params.expertLen = mExpertLen;
    params.numSplits = mNumSplits;
    params.scale = mScale;

    try
    {
        kernel::plannerAttention(outputDesc[0].type, params, stream);
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("PlannerAttentionPlugin: %s attention failed: %s", mLayerName.c_str(), error.what());
        return -1;
    }
    return 0;
}

bool PlannerAttentionPlugin::validateContract(Dims const* inputs, Dims const& output) const noexcept
{
    if (inputs == nullptr)
    {
        return false;
    }
    Dims const& query = inputs[kIN_QUERY_IDX];
    if (query.nbDims != 4 || query.d[0] <= 0 || query.d[1] != mNumQHeads || query.d[2] != mQueryLen
        || query.d[3] != mHeadSize)
    {
        return false;
    }
    int32_t const batch = query.d[0];
    for (int32_t idx : {kIN_SCENE_KEY_IDX, kIN_SCENE_VALUE_IDX})
    {
        Dims const& scene = inputs[idx];
        if (scene.nbDims != 4 || scene.d[0] != batch || scene.d[1] != mNumKvHeads || scene.d[2] != mSceneCapacity
            || scene.d[3] != mHeadSize)
        {
            return false;
        }
    }
    for (int32_t idx : {kIN_EXPERT_KEY_IDX, kIN_EXPERT_VALUE_IDX})
    {
        Dims const& expert = inputs[idx];
        if (expert.nbDims != 4 || expert.d[0] != batch || expert.d[1] != mNumKvHeads || expert.d[2] != mExpertLen
            || expert.d[3] != mHeadSize)
        {
            return false;
        }
    }
    Dims const& lengths = inputs[kIN_SCENE_LENGTHS_IDX];
    if (lengths.nbDims != 1 || lengths.d[0] != batch)
    {
        return false;
    }
    return output.nbDims == 4 && output.d[0] == batch && output.d[1] == mNumQHeads && output.d[2] == mQueryLen
        && output.d[3] == mHeadSize;
}

int32_t PlannerAttentionPlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("PlannerAttentionPlugin: %s expects six inputs and one output", mLayerName.c_str());
        return -1;
    }
    Dims dims[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        dims[i] = in[i].dims;
    }
    return validateContract(dims, out[0].dims) ? 0 : -1;
}

IPluginV3* PlannerAttentionPlugin::attachToContext(IPluginResourceContext* /* context */) noexcept
{
    return clone();
}

PluginFieldCollection const* PlannerAttentionPlugin::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back("num_q_heads", &mNumQHeads, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("num_kv_heads", &mNumKvHeads, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("head_size", &mHeadSize, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("query_len", &mQueryLen, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("scene_capacity", &mSceneCapacity, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("expert_len", &mExpertLen, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("scale", &mScale, PluginFieldType::kFLOAT32, 1);
    mDataToSerialize.emplace_back("num_splits", &mNumSplits, PluginFieldType::kINT32, 1);
    mFCToSerialize.nbFields = static_cast<int32_t>(mDataToSerialize.size());
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

char const* PlannerAttentionPluginCreator::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* PlannerAttentionPluginCreator::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

PluginFieldCollection const* PlannerAttentionPluginCreator::getFieldNames() noexcept
{
    static std::vector<PluginField> const defaults{
        PluginField("num_q_heads", nullptr, PluginFieldType::kINT32, 1),
        PluginField("num_kv_heads", nullptr, PluginFieldType::kINT32, 1),
        PluginField("head_size", nullptr, PluginFieldType::kINT32, 1),
        PluginField("query_len", nullptr, PluginFieldType::kINT32, 1),
        PluginField("scene_capacity", nullptr, PluginFieldType::kINT32, 1),
        PluginField("expert_len", nullptr, PluginFieldType::kINT32, 1),
        PluginField("scale", nullptr, PluginFieldType::kFLOAT32, 1),
        PluginField("num_splits", nullptr, PluginFieldType::kINT32, 1),
    };
    mPluginAttributes = defaults;
    mFieldCollection.nbFields = static_cast<int32_t>(mPluginAttributes.size());
    mFieldCollection.fields = mPluginAttributes.data();
    return &mFieldCollection;
}

char const* PlannerAttentionPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void PlannerAttentionPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

IPluginV3* PlannerAttentionPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase /* phase */) noexcept
{
    if (name == nullptr)
    {
        LOG_ERROR("PlannerAttentionPluginCreator: plugin name must not be null");
        return nullptr;
    }
    try
    {
        int32_t const numQHeads = static_cast<int32_t>(parsePluginIntField("num_q_heads", fc).value_or(0));
        int32_t const numKvHeads = static_cast<int32_t>(parsePluginIntField("num_kv_heads", fc).value_or(0));
        int32_t const headSize = static_cast<int32_t>(parsePluginIntField("head_size", fc).value_or(0));
        int32_t const queryLen = static_cast<int32_t>(parsePluginIntField("query_len", fc).value_or(0));
        int32_t const sceneCapacity = static_cast<int32_t>(parsePluginIntField("scene_capacity", fc).value_or(0));
        int32_t const expertLen = static_cast<int32_t>(parsePluginIntField("expert_len", fc).value_or(0));
        float const scale = parsePluginFloatField("scale", fc).value_or(0.F);
        int32_t const numSplits = static_cast<int32_t>(parsePluginIntField("num_splits", fc).value_or(0));
        if (numQHeads <= 0 || numKvHeads <= 0 || numQHeads % numKvHeads != 0 || headSize <= 0 || queryLen <= 0
            || sceneCapacity <= 0 || expertLen < 0 || numSplits <= 0 || scale <= 0.F)
        {
            LOG_ERROR("PlannerAttentionPluginCreator: %s got an invalid attention geometry", name);
            return nullptr;
        }
        auto* plugin = new PlannerAttentionPlugin(
            name, numQHeads, numKvHeads, headSize, queryLen, sceneCapacity, expertLen, scale, numSplits);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("PlannerAttentionPluginCreator: creation failed: %s", error.what());
        return nullptr;
    }
}

} // namespace trt_edgellm::plugins
