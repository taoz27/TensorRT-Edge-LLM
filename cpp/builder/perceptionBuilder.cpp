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

#include "perceptionBuilder.h"
#include "builderUtils.h"
#include "common/bindingNames.h"
#include "common/fileUtils.h"
#include "common/logger.h"
#include "common/trtUtils.h"
#include "common/version.h"

#include <vector>

using namespace trt_edgellm;

namespace trt_edgellm
{
namespace builder
{

namespace
{

//! Perception components, in data-flow order. Each one is a directory under the
//! ONNX root and becomes <name>.engine under the engine directory.
std::vector<std::string> const kComponents{"view_transform", "heads"};

} // namespace

PerceptionBuilder::PerceptionBuilder(std::filesystem::path const& onnxDir, std::filesystem::path const& engineDir)
    : mOnnxDir(onnxDir)
    , mEngineDir(engineDir)
{
}

bool PerceptionBuilder::build()
{
    auto pluginHandles = loadEdgellmPluginLib();

    if (!parseConfig())
    {
        LOG_ERROR("Failed to parse perception config from %s", mOnnxDir.string().c_str());
        return false;
    }

    if (!std::filesystem::exists(mEngineDir))
    {
        if (!std::filesystem::create_directories(mEngineDir))
        {
            LOG_ERROR("Failed to create directory %s", mEngineDir.string().c_str());
            return false;
        }
        LOG_INFO("Created directory %s for saving perception engines.", mEngineDir.string().c_str());
    }

    for (auto const& component : kComponents)
    {
        if (!buildComponent(component))
        {
            LOG_ERROR("Failed to build the %s perception engine", component.c_str());
            return false;
        }
    }

    if (!copyConfig())
    {
        LOG_ERROR("Failed to copy config to engine directory");
        return false;
    }

    return true;
}

bool PerceptionBuilder::parseConfig()
{
    std::string configPath = (mOnnxDir / "config.json").string();
    if (!loadJsonConfig(configPath, mModelConfig))
    {
        return false;
    }

    std::string const modelVersion = mModelConfig.value(binding_names::kEdgellmVersion, "");
    version::checkVersion(modelVersion);

    if (!mModelConfig.contains("engines"))
    {
        LOG_ERROR("engines binding contract not found in %s", configPath.c_str());
        return false;
    }
    for (auto const& component : kComponents)
    {
        if (!mModelConfig["engines"].contains(component))
        {
            LOG_ERROR(
                "component '%s' is missing from the engines contract in %s", component.c_str(), configPath.c_str());
            return false;
        }
    }

    return true;
}

bool PerceptionBuilder::buildComponent(std::string const& component)
{
    auto [builder, network] = createBuilderAndNetwork();
    if (!builder || !network)
    {
        return false;
    }

    std::string onnxPath = (mOnnxDir / component / "model.onnx").string();
    auto parser = parseOnnxModel(network.get(), onnxPath);
    if (!parser)
    {
        LOG_ERROR("Failed to parse ONNX model from %s", onnxPath.c_str());
        return false;
    }

    LOG_DEBUG("%s", printNetworkInfo(network.get(), component).c_str());

    // The export pads every geometry table to the configured capacity, so there are
    // no dynamic dimensions and TensorRT must not be handed an optimization profile.
    for (int32_t i = 0; i < network->getNbInputs(); ++i)
    {
        nvinfer1::Dims const dims = network->getInput(i)->getDimensions();
        for (int32_t d = 0; d < dims.nbDims; ++d)
        {
            if (dims.d[d] < 0)
            {
                LOG_ERROR("Static-shape requirement violated: %s input '%s' is dynamic", component.c_str(),
                    network->getInput(i)->getName());
                return false;
            }
        }
    }

    auto config = createBuilderConfig(builder.get());
    if (!config)
    {
        return false;
    }

    std::string engineFilePath = (mEngineDir / (component + ".engine")).string();
    if (!buildAndSerializeEngine(builder.get(), network.get(), config.get(), engineFilePath))
    {
        LOG_ERROR("Failed to build and serialize engine to %s", engineFilePath.c_str());
        return false;
    }

    return true;
}

bool PerceptionBuilder::copyConfig()
{
    std::string const dstPath = (mEngineDir / "config.json").string();
    if (!file_io::copyFile((mOnnxDir / "config.json").string(), dstPath))
    {
        LOG_ERROR("Failed to copy config.json to %s", dstPath.c_str());
        return false;
    }
    LOG_INFO("Saved perception config to %s", dstPath.c_str());
    return true;
}

} // namespace builder
} // namespace trt_edgellm
