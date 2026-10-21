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

#include "voxelPoolPlugin.h"

#include "common/logger.h"
#include "common/tensor.h"

#include <cuda_runtime_api.h>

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
constexpr char const* kPLUGIN_NAME{"VoxelPoolPlugin"};
constexpr char const* kPLUGIN_VERSION{"1"};

constexpr int32_t kIN_FEATS_IDX{0};
constexpr int32_t kIN_DEPTH_IDX{1};
constexpr int32_t kIN_COORDS_IDX{2};
constexpr int32_t kIN_POINT_INDICES_IDX{3};
constexpr int32_t kIN_SORT_INDICES_IDX{4};
constexpr int32_t kIN_INTERVAL_STARTS_IDX{5};
constexpr int32_t kIN_INTERVAL_LENGTHS_IDX{6};
constexpr int32_t kNUM_INPUTS{7};
constexpr int32_t kNUM_OUTPUTS{1};
constexpr int32_t kCoordsColumns{4};

std::optional<int32_t> parsePluginIntField(std::string const& fieldName, PluginFieldCollection const* fc)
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
            return *static_cast<int32_t const*>(pluginField.data);
        }
        if (pluginField.type == PluginFieldType::kINT64)
        {
            return static_cast<int32_t>(*static_cast<int64_t const*>(pluginField.data));
        }
    }
    return std::nullopt;
}

bool isFeatureType(DataType type)
{
    return type == DataType::kFLOAT || type == DataType::kHALF || type == DataType::kBF16;
}

//! The pooling tables describe one frame each: the point rows of ``coords``,
//! ``pointIndices`` and ``sortIndices`` must agree, the two interval vectors must
//! agree, and the volume must be the grid the attributes were exported for.
bool checkContract(Dims const* inputs, Dims const& output, int32_t numCams, int32_t xSize, int32_t ySize, int32_t zSize)
{
    if (numCams <= 0 || xSize <= 0 || ySize <= 0 || zSize <= 0)
    {
        return false;
    }
    Dims const& feats = inputs[kIN_FEATS_IDX];
    Dims const& depth = inputs[kIN_DEPTH_IDX];
    if (feats.nbDims != 4 || feats.d[0] <= 0 || feats.d[0] % numCams != 0 || feats.d[1] <= 0 || feats.d[2] <= 0
        || feats.d[3] <= 0)
    {
        return false;
    }
    if (depth.nbDims != 4 || depth.d[0] != feats.d[0] || depth.d[1] <= 0 || depth.d[2] != feats.d[2]
        || depth.d[3] != feats.d[3])
    {
        return false;
    }
    Dims const& coords = inputs[kIN_COORDS_IDX];
    if (coords.nbDims != 2 || coords.d[0] <= 0 || coords.d[1] != kCoordsColumns)
    {
        return false;
    }
    if (inputs[kIN_POINT_INDICES_IDX].nbDims != 1 || inputs[kIN_POINT_INDICES_IDX].d[0] != coords.d[0]
        || inputs[kIN_SORT_INDICES_IDX].nbDims != 1 || inputs[kIN_SORT_INDICES_IDX].d[0] != coords.d[0])
    {
        return false;
    }
    Dims const& lengths = inputs[kIN_INTERVAL_LENGTHS_IDX];
    if (lengths.nbDims != 1 || lengths.d[0] <= 0 || inputs[kIN_INTERVAL_STARTS_IDX].nbDims != 1
        || inputs[kIN_INTERVAL_STARTS_IDX].d[0] != lengths.d[0])
    {
        return false;
    }
    return output.nbDims == 5 && output.d[0] == feats.d[0] / numCams && output.d[1] == feats.d[1]
        && output.d[2] == zSize && output.d[3] == ySize && output.d[4] == xSize;
}
} // namespace

REGISTER_TENSORRT_PLUGIN(VoxelPoolPluginCreator);

VoxelPoolPlugin::VoxelPoolPlugin(std::string const& name, int32_t numCams, int32_t xSize, int32_t ySize, int32_t zSize)
    : mLayerName(name)
    , mNumCams(numCams)
    , mXSize(xSize)
    , mYSize(ySize)
    , mZSize(zSize)
{
}

VoxelPoolPlugin::VoxelPoolPlugin(std::string const& name, PluginFieldCollection const* fields)
    : VoxelPoolPlugin(name, 0, 0, 0, 0)
{
    mNumCams = parsePluginIntField("num_cams", fields).value_or(0);
    mXSize = parsePluginIntField("x_size", fields).value_or(0);
    mYSize = parsePluginIntField("y_size", fields).value_or(0);
    mZSize = parsePluginIntField("z_size", fields).value_or(0);
}

IPluginCapability* VoxelPoolPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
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
        LOG_ERROR("VoxelPoolPlugin: capability lookup failed: %s", error.what());
        return nullptr;
    }
}

IPluginV3* VoxelPoolPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new VoxelPoolPlugin(mLayerName, mNumCams, mXSize, mYSize, mZSize);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("VoxelPoolPlugin: clone failed: %s", error.what());
        return nullptr;
    }
}

char const* VoxelPoolPlugin::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* VoxelPoolPlugin::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

char const* VoxelPoolPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void VoxelPoolPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

int32_t VoxelPoolPlugin::getNbOutputs() const noexcept
{
    return kNUM_OUTPUTS;
}

int32_t VoxelPoolPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    if (outputTypes == nullptr || inputTypes == nullptr || nbOutputs != kNUM_OUTPUTS || nbInputs != kNUM_INPUTS
        || !isFeatureType(inputTypes[kIN_FEATS_IDX]) || inputTypes[kIN_DEPTH_IDX] != inputTypes[kIN_FEATS_IDX])
    {
        return -1;
    }
    outputTypes[0] = inputTypes[kIN_FEATS_IDX];
    return 0;
}

int32_t VoxelPoolPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* /* shapeInputs */,
    int32_t /* nbShapeInputs */, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS
        || inputs[0].nbDims != 4 || mNumCams <= 0 || mXSize <= 0 || mYSize <= 0 || mZSize <= 0
        || inputs[0].d[0] == nullptr || inputs[0].d[1] == nullptr)
    {
        return -1;
    }
    outputs[0].nbDims = 5;
    // The exporter always sends num_cams images per frame, so the division is exact.
    outputs[0].d[0]
        = exprBuilder.operation(DimensionOperation::kFLOOR_DIV, *inputs[0].d[0], *exprBuilder.constant(mNumCams));
    outputs[0].d[1] = inputs[0].d[1];
    outputs[0].d[2] = exprBuilder.constant(mZSize);
    outputs[0].d[3] = exprBuilder.constant(mYSize);
    outputs[0].d[4] = exprBuilder.constant(mXSize);
    return 0;
}

bool VoxelPoolPlugin::supportsFormatCombination(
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
    if (pos == kIN_FEATS_IDX)
    {
        return isFeatureType(desc.type);
    }
    if (pos >= kIN_COORDS_IDX && pos < kNUM_INPUTS)
    {
        return desc.type == DataType::kINT32;
    }
    // The depth map and the pooled volume follow the feature data type.
    return desc.type == inOut[kIN_FEATS_IDX].desc.type;
}

int32_t VoxelPoolPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("VoxelPoolPlugin: expected seven inputs and one output");
        return -1;
    }
    Dims inputs[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        inputs[i] = in[i].opt;
    }
    if (!checkContract(inputs, out[0].opt, mNumCams, mXSize, mYSize, mZSize))
    {
        LOG_ERROR(
            "VoxelPoolPlugin: %s expects [N,C,H,W] feature and depth maps, [P,4] coords, four [P] index "
            "vectors padded to equal row counts, and a [N/num_cams, C, %d, %d, %d] volume",
            mLayerName.c_str(), mZSize, mYSize, mXSize);
        return -1;
    }
    return 0;
}

size_t VoxelPoolPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* /* inputs */, int32_t /* nbInputs */,
    DynamicPluginTensorDesc const* /* outputs */, int32_t /* nbOutputs */) const noexcept
{
    return 0;
}

int32_t VoxelPoolPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* /* workspace */, cudaStream_t stream) noexcept
{
    if (!validateRuntimeContract(inputDesc, outputDesc) || inputs == nullptr || outputs == nullptr
        || outputs[0] == nullptr)
    {
        LOG_ERROR("VoxelPoolPlugin: %s invalid runtime descriptors or null buffers", mLayerName.c_str());
        return -1;
    }
    Dims const& feats = inputDesc[kIN_FEATS_IDX].dims;
    Dims const& volume = outputDesc[0].dims;

    kernel::VoxelPoolParams params{};
    params.imgFeats = inputs[kIN_FEATS_IDX];
    params.imgDepth = inputs[kIN_DEPTH_IDX];
    params.coords = static_cast<int32_t const*>(inputs[kIN_COORDS_IDX]);
    params.pointIndices = static_cast<int32_t const*>(inputs[kIN_POINT_INDICES_IDX]);
    params.sortIndices = static_cast<int32_t const*>(inputs[kIN_SORT_INDICES_IDX]);
    params.intervalStarts = static_cast<int32_t const*>(inputs[kIN_INTERVAL_STARTS_IDX]);
    params.intervalLengths = static_cast<int32_t const*>(inputs[kIN_INTERVAL_LENGTHS_IDX]);
    params.numCams = mNumCams;
    params.channels = feats.d[1];
    params.plane = feats.d[2] * feats.d[3];
    params.depthBins = inputDesc[kIN_DEPTH_IDX].dims.d[1];
    params.xSize = mXSize;
    params.ySize = mYSize;
    params.zSize = mZSize;
    params.output = outputs[0];

    int64_t elements = 1;
    for (int32_t dim = 0; dim < volume.nbDims; ++dim)
    {
        elements *= volume.d[dim];
    }
    // Voxels that no interval reaches keep their zero contribution.
    if (cudaMemsetAsync(outputs[0], 0, elements * rt::utils::getTypeSize(outputDesc[0].type), stream) != cudaSuccess)
    {
        LOG_ERROR("VoxelPoolPlugin: %s failed to clear the voxel volume", mLayerName.c_str());
        return -1;
    }
    try
    {
        kernel::voxelPool(outputDesc[0].type, params, inputDesc[kIN_INTERVAL_LENGTHS_IDX].dims.d[0], stream);
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("VoxelPoolPlugin: %s pooling failed: %s", mLayerName.c_str(), error.what());
        return -1;
    }
    return 0;
}

bool VoxelPoolPlugin::validateRuntimeContract(
    PluginTensorDesc const* inputs, PluginTensorDesc const* output) const noexcept
{
    if (inputs == nullptr || output == nullptr)
    {
        return false;
    }
    Dims descs[kNUM_INPUTS];
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        descs[i] = inputs[i].dims;
    }
    return checkContract(descs, output[0].dims, mNumCams, mXSize, mYSize, mZSize);
}

int32_t VoxelPoolPlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (nbInputs != kNUM_INPUTS || nbOutputs != kNUM_OUTPUTS)
    {
        LOG_ERROR("VoxelPoolPlugin: %s expects seven inputs and one output", mLayerName.c_str());
        return -1;
    }
    return validateRuntimeContract(in, out) ? 0 : -1;
}

IPluginV3* VoxelPoolPlugin::attachToContext(IPluginResourceContext* /* context */) noexcept
{
    return clone();
}

PluginFieldCollection const* VoxelPoolPlugin::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back("num_cams", &mNumCams, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("x_size", &mXSize, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("y_size", &mYSize, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("z_size", &mZSize, PluginFieldType::kINT32, 1);
    mFCToSerialize.nbFields = static_cast<int32_t>(mDataToSerialize.size());
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

char const* VoxelPoolPluginCreator::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* VoxelPoolPluginCreator::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

PluginFieldCollection const* VoxelPoolPluginCreator::getFieldNames() noexcept
{
    static std::vector<PluginField> const defaults{
        PluginField("num_cams", nullptr, PluginFieldType::kINT32, 1),
        PluginField("x_size", nullptr, PluginFieldType::kINT32, 1),
        PluginField("y_size", nullptr, PluginFieldType::kINT32, 1),
        PluginField("z_size", nullptr, PluginFieldType::kINT32, 1),
    };
    mPluginAttributes = defaults;
    mFieldCollection.nbFields = static_cast<int32_t>(mPluginAttributes.size());
    mFieldCollection.fields = mPluginAttributes.data();
    return &mFieldCollection;
}

char const* VoxelPoolPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void VoxelPoolPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

IPluginV3* VoxelPoolPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase /* phase */) noexcept
{
    if (name == nullptr)
    {
        LOG_ERROR("VoxelPoolPluginCreator: plugin name must not be null");
        return nullptr;
    }
    try
    {
        int32_t const numCams = parsePluginIntField("num_cams", fc).value_or(0);
        int32_t const xSize = parsePluginIntField("x_size", fc).value_or(0);
        int32_t const ySize = parsePluginIntField("y_size", fc).value_or(0);
        int32_t const zSize = parsePluginIntField("z_size", fc).value_or(0);
        if (numCams <= 0 || xSize <= 0 || ySize <= 0 || zSize <= 0)
        {
            LOG_ERROR("VoxelPoolPluginCreator: %s requires positive num_cams, x_size, y_size and z_size", name);
            return nullptr;
        }
        auto* plugin = new VoxelPoolPlugin(name, numCams, xSize, ySize, zSize);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("VoxelPoolPluginCreator: creation failed: %s", error.what());
        return nullptr;
    }
}

} // namespace trt_edgellm::plugins
