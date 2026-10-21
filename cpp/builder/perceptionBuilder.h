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

#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>

using Json = nlohmann::json;

namespace trt_edgellm
{

namespace builder
{

//! Builder class for the Qwen-Drive BEV perception engines.
//!
//! Perception is exported as two independent static-shape graphs, so this builder
//! produces one engine per component:
//!   <onnxDir>/view_transform/model.onnx -> <engineDir>/view_transform.engine
//!   <onnxDir>/heads/model.onnx          -> <engineDir>/heads.engine
//! The view-transform graph carries the voxel pooling plugin, which is why the
//! plugin library has to be loaded before the ONNX parser runs.
class PerceptionBuilder
{
public:
    //! Constructor for PerceptionBuilder.
    //! @param onnxDir Directory containing config.json and the per-component ONNX sub-directories
    //! @param engineDir Directory where the engines and the copied config.json are written
    PerceptionBuilder(std::filesystem::path const& onnxDir, std::filesystem::path const& engineDir);

    //! Destructor.
    ~PerceptionBuilder() noexcept = default;

    //! Build both perception engines.
    //! @return true if every component built and the config was copied, false otherwise
    bool build();

private:
    std::filesystem::path mOnnxDir;   //!< Directory containing the perception ONNX graphs
    std::filesystem::path mEngineDir; //!< Directory for the built engines
    Json mModelConfig;                //!< Parsed model configuration (from config.json)

    //! Parse config.json and check that it declares every perception component.
    //! @return true if parsing was successful, false otherwise
    bool parseConfig();

    //! Build the engine for one perception component.
    //! @param component Component name, also the ONNX sub-directory and engine file stem
    //! @return true if the engine was built and serialized, false otherwise
    bool buildComponent(std::string const& component);

    //! Copy the model configuration next to the engines.
    //! @return true if copying was successful, false otherwise
    bool copyConfig();
};

} // namespace builder
} // namespace trt_edgellm
