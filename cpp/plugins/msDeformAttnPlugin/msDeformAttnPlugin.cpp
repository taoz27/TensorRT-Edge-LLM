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

#include "msDeformAttnPlugin.h"

#include "common/logger.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace trt_edgellm::plugins
{
namespace
{
constexpr char const* kPLUGIN_NAME{"MsDeformAttnPlugin"};
constexpr char const* kPLUGIN_VERSION{"1"};

constexpr int32_t kIN_VALUE_IDX{0};
constexpr int32_t kIN_LOCATIONS_IDX{1};
constexpr int32_t kIN_WEIGHTS_IDX{2};
constexpr int32_t kNUM_INPUTS{3};
constexpr int32_t kNUM_OUTPUTS{1};

std::vector<int32_t> parsePluginIntListField(std::string const& fieldName, PluginFieldCollection const* fc)
{
    if (fc == nullptr)
    {
        return {};
    }
    for (int32_t i = 0; i < fc->nbFields; ++i)
    {
        PluginField const& pluginField = fc->fields[i];
        if (fieldName != pluginField.name || pluginField.data == nullptr || pluginField.length <= 0)
        {
            continue;
        }
        if (pluginField.type == PluginFieldType::kINT32)
        {
            int32_t const* values = static_cast<int32_t const*>(pluginField.data);
            return std::vector<int32_t>(values, values + pluginField.length);
        }
        // The ONNX parser hands INTS attributes over as int64 values.
        if (pluginField.type == PluginFieldType::kINT64)
        {
            int64_t const* values = static_cast<int64_t const*>(pluginField.data);
            return std::vector<int32_t>(values, values + pluginField.length);
        }
    }
    return {};
}

bool isFeatureType(DataType type)
{
    return type == DataType::kFLOAT || type == DataType::kHALF || type == DataType::kBF16;
}
} // namespace

REGISTER_TENSORRT_PLUGIN(MsDeformAttnPluginCreator);

MsDeformAttnPlugin::MsDeformAttnPlugin(std::string const& name, std::vector<int32_t> spatialShapes)
    : mLayerName(name)
    , mSpatialShapes(std::move(spatialShapes))
{
}

MsDeformAttnPlugin::MsDeformAttnPlugin(std::string const& name, PluginFieldCollection const* fields)
    : MsDeformAttnPlugin(name, parsePluginIntListField("spatial_shapes", fields))
{
}

IPluginCapability* MsDeformAttnPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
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
        LOG_ERROR("MsDeformAttnPlugin: capability lookup failed: %s", error.what());
        return nullptr;
    }
}

IPluginV3* MsDeformAttnPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new MsDeformAttnPlugin(mLayerName, mSpatialShapes);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("MsDeformAttnPlugin: clone failed: %s", error.what());
        return nullptr;
    }
}

char const* MsDeformAttnPlugin::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* MsDeformAttnPlugin::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

char const* MsDeformAttnPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void MsDeformAttnPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

int32_t MsDeformAttnPlugin::getNbOutputs() const noexcept
{
    return kNUM_OUTPUTS;
}

int32_t MsDeformAttnPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    if (outputTypes == nullptr || inputTypes == nullptr || nbOutputs != kNUM_OUTPUTS || nbInputs != kNUM_INPUTS
        || !isFeatureType(inputTypes[kIN_VALUE_IDX]))
    {
        return -1;
    }
    outputTypes[0] = inputTypes[kIN_VALUE_IDX];
    return 0;
}

int32_t MsDeformAttnPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* /* shapeInputs */, int32_t /* nbShapeInputs */, DimsExprs* outputs, int32_t nbOutputs,
    IExprBuilder& exprBuilder) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS
        || inputs[kIN_VALUE_IDX].nbDims != 4 || inputs[kIN_LOCATIONS_IDX].nbDims != 6
        || inputs[kIN_WEIGHTS_IDX].nbDims != 5)
    {
        return -1;
    }
    // [batch, numQuery, numHeads * headDim]: the head/channel axes of the value
    // bank collapse into one contiguous output row per query.
    outputs[0].nbDims = 3;
    outputs[0].d[0] = inputs[kIN_VALUE_IDX].d[0];
    outputs[0].d[1] = inputs[kIN_LOCATIONS_IDX].d[1];
    outputs[0].d[2] = exprBuilder.operation(
        DimensionOperation::kPROD, *inputs[kIN_VALUE_IDX].d[2], *inputs[kIN_VALUE_IDX].d[3]);
    return 0;
}

bool MsDeformAttnPlugin::supportsFormatCombination(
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
    DataType const valueType = inOut[kIN_VALUE_IDX].desc.type;
    if (pos == kIN_VALUE_IDX || pos == nbInputs)
    {
        return desc.type == valueType && isFeatureType(desc.type);
    }
    // The locations and the weights may keep the value type or stay float32 —
    // the host geometry feeding the locations is float32.
    return desc.type == valueType || desc.type == DataType::kFLOAT;
}

int32_t MsDeformAttnPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("MsDeformAttnPlugin: %s expects three inputs and one output", mLayerName.c_str());
        return -1;
    }
    Dims inputs[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        inputs[i] = in[i].max;
    }
    if (!validateContract(inputs, out[0].max))
    {
        LOG_ERROR("MsDeformAttnPlugin: %s expects value [B,V,H,D], locations [B,Q,H,L,P,2], "
            "weights [B,Q,H,L,P] and spatial_shapes whose areas sum to V",
            mLayerName.c_str());
        return -1;
    }
    return 0;
}

size_t MsDeformAttnPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* /* inputs */, int32_t /* nbInputs */,
    DynamicPluginTensorDesc const* /* outputs */, int32_t /* nbOutputs */) const noexcept
{
    return 0;
}

kernel::MsDeformAttnGeometry MsDeformAttnPlugin::buildGeometry() const noexcept
{
    kernel::MsDeformAttnGeometry geometry{};
    int32_t const numLevels = std::min<int32_t>(static_cast<int32_t>(mSpatialShapes.size()) / 2,
        kernel::MsDeformAttnGeometry::kMaxLevels);
    geometry.numLevels = numLevels;
    int32_t start = 0;
    for (int32_t level = 0; level < numLevels; ++level)
    {
        geometry.height[level] = mSpatialShapes[2 * level];
        geometry.width[level] = mSpatialShapes[2 * level + 1];
        geometry.start[level] = start;
        start += geometry.height[level] * geometry.width[level];
    }
    return geometry;
}

int32_t MsDeformAttnPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* /* workspace */, cudaStream_t stream) noexcept
{
    if (inputDesc == nullptr || outputDesc == nullptr || inputs == nullptr || outputs == nullptr
        || outputs[0] == nullptr)
    {
        LOG_ERROR("MsDeformAttnPlugin: %s null descriptors or buffers", mLayerName.c_str());
        return -1;
    }
    Dims dims[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        dims[i] = inputDesc[i].dims;
    }
    if (!validateContract(dims, outputDesc[0].dims))
    {
        LOG_ERROR("MsDeformAttnPlugin: %s runtime shapes do not match the built graph", mLayerName.c_str());
        return -1;
    }

    kernel::MsDeformAttnParams params{};
    params.value = inputs[kIN_VALUE_IDX];
    params.locations = inputs[kIN_LOCATIONS_IDX];
    params.weights = inputs[kIN_WEIGHTS_IDX];
    params.output = outputs[0];
    params.geometry = buildGeometry();
    params.batch = dims[kIN_VALUE_IDX].d[0];
    params.numValue = dims[kIN_VALUE_IDX].d[1];
    params.numHeads = dims[kIN_VALUE_IDX].d[2];
    params.headDim = dims[kIN_VALUE_IDX].d[3];
    params.numQuery = dims[kIN_LOCATIONS_IDX].d[1];
    params.numPoints = dims[kIN_LOCATIONS_IDX].d[4];

    try
    {
        kernel::msDeformAttn(
            inputDesc[kIN_VALUE_IDX].type, inputDesc[kIN_LOCATIONS_IDX].type, inputDesc[kIN_WEIGHTS_IDX].type, params,
            stream);
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("MsDeformAttnPlugin: %s attention failed: %s", mLayerName.c_str(), error.what());
        return -1;
    }
    return 0;
}

bool MsDeformAttnPlugin::validateContract(Dims const* inputs, Dims const& output) const noexcept
{
    if (inputs == nullptr)
    {
        return false;
    }
    int32_t const numLevels = static_cast<int32_t>(mSpatialShapes.size()) / 2;
    if (mSpatialShapes.empty() || mSpatialShapes.size() % 2 != 0
        || numLevels > kernel::MsDeformAttnGeometry::kMaxLevels)
    {
        return false;
    }
    for (int32_t dim : mSpatialShapes)
    {
        if (dim <= 0)
        {
            return false;
        }
    }
    Dims const& value = inputs[kIN_VALUE_IDX];
    if (value.nbDims != 4 || value.d[0] <= 0 || value.d[1] <= 0 || value.d[2] <= 0 || value.d[3] <= 0)
    {
        return false;
    }
    int64_t area = 0;
    for (int32_t level = 0; level < numLevels; ++level)
    {
        area += static_cast<int64_t>(mSpatialShapes[2 * level]) * mSpatialShapes[2 * level + 1];
    }
    if (area != value.d[1])
    {
        return false;
    }
    Dims const& locations = inputs[kIN_LOCATIONS_IDX];
    if (locations.nbDims != 6 || locations.d[0] != value.d[0] || locations.d[1] <= 0
        || locations.d[2] != value.d[2] || locations.d[3] != numLevels || locations.d[4] <= 0
        || locations.d[5] != 2)
    {
        return false;
    }
    Dims const& weights = inputs[kIN_WEIGHTS_IDX];
    if (weights.nbDims != 5 || weights.d[0] != value.d[0] || weights.d[1] != locations.d[1]
        || weights.d[2] != value.d[2] || weights.d[3] != numLevels || weights.d[4] != locations.d[4])
    {
        return false;
    }
    return output.nbDims == 3 && output.d[0] == value.d[0] && output.d[1] == locations.d[1]
        && output.d[2] == value.d[2] * value.d[3];
}

int32_t MsDeformAttnPlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("MsDeformAttnPlugin: %s expects three inputs and one output", mLayerName.c_str());
        return -1;
    }
    Dims dims[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        dims[i] = in[i].dims;
    }
    return validateContract(dims, out[0].dims) ? 0 : -1;
}

IPluginV3* MsDeformAttnPlugin::attachToContext(IPluginResourceContext* /* context */) noexcept
{
    return clone();
}

PluginFieldCollection const* MsDeformAttnPlugin::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back(
        "spatial_shapes", mSpatialShapes.data(), PluginFieldType::kINT32, mSpatialShapes.size());
    mFCToSerialize.nbFields = static_cast<int32_t>(mDataToSerialize.size());
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

char const* MsDeformAttnPluginCreator::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* MsDeformAttnPluginCreator::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

PluginFieldCollection const* MsDeformAttnPluginCreator::getFieldNames() noexcept
{
    static std::vector<PluginField> const defaults{
        PluginField("spatial_shapes", nullptr, PluginFieldType::kINT32, 1),
    };
    mPluginAttributes = defaults;
    mFieldCollection.nbFields = static_cast<int32_t>(mPluginAttributes.size());
    mFieldCollection.fields = mPluginAttributes.data();
    return &mFieldCollection;
}

char const* MsDeformAttnPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void MsDeformAttnPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

IPluginV3* MsDeformAttnPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase /* phase */) noexcept
{
    if (name == nullptr)
    {
        LOG_ERROR("MsDeformAttnPluginCreator: plugin name must not be null");
        return nullptr;
    }
    try
    {
        std::vector<int32_t> const spatialShapes = parsePluginIntListField("spatial_shapes", fc);
        int32_t const numLevels = static_cast<int32_t>(spatialShapes.size()) / 2;
        bool const valid = !spatialShapes.empty() && spatialShapes.size() % 2 == 0
            && numLevels <= kernel::MsDeformAttnGeometry::kMaxLevels
            && std::all_of(spatialShapes.begin(), spatialShapes.end(), [](int32_t dim) { return dim > 0; });
        if (!valid)
        {
            for (int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i)
            {
                PluginField const& field = fc->fields[i];
                LOG_ERROR("MsDeformAttnPluginCreator: field %d name=%s type=%d length=%d", i,
                    field.name != nullptr ? field.name : "<null>", static_cast<int32_t>(field.type),
                    field.length);
            }
            LOG_ERROR("MsDeformAttnPluginCreator: %s got an invalid spatial_shapes attribute", name);
            return nullptr;
        }
        auto* plugin = new MsDeformAttnPlugin(name, spatialShapes);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("MsDeformAttnPluginCreator: creation failed: %s", error.what());
        return nullptr;
    }
}

} // namespace trt_edgellm::plugins
