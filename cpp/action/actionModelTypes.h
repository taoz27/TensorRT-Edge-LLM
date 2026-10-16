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

#include <string>

namespace trt_edgellm
{
namespace action
{

//! Enum for supported action / trajectory head model types
enum class ActionModelType
{
    ALPAMAYO1,  //!< Alpamayo 1 trajectory prediction (flow-matching head)
    QWEN_DRIVE, //!< Qwen-Drive planning expert (clean-endpoint flow matching)
    UNKNOWN     //!< Unknown or unsupported action model type
};

//! Convert string to ActionModelType enum
//! @param modelTypeStr String representation of action model type (config.json "model_type")
//! @return Corresponding ActionModelType enum value
inline ActionModelType stringToActionModelType(std::string const& modelTypeStr)
{
    if (modelTypeStr == "alpamayo_r1")
        return ActionModelType::ALPAMAYO1;
    if (modelTypeStr == "qwen_drive_planning_expert")
        return ActionModelType::QWEN_DRIVE;
    return ActionModelType::UNKNOWN;
}

} // namespace action
} // namespace trt_edgellm
