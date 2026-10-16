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

#include "action/actionKvBatch.h"
#include "action/actionModelTypes.h"
#include "common/tensor.h"
#include "common/trtUtils.h"
#include "runtime/hybridCacheManager.h"
#include "runtime/llmRuntimeUtils.h"
#include "runtime/state/externalWeightManager.h"
#include "tokenizer/tokenizer.h"

#include <NvInfer.h>
#include <array>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

//! \brief Configuration parsed from the Qwen-Drive planner engine's config.json
struct QwenDriveActionConfig
{
    float ropeTheta{0.0F};       //!< RoPE base frequency (from rope_theta)
    int32_t mropeSectionH{0};    //!< MRoPE frequency pairs for height dimension (from rope_scaling.mrope_section[1])
    int32_t mropeSectionW{0};    //!< MRoPE frequency pairs for width dimension (from rope_scaling.mrope_section[2])
    int32_t rotaryDim{0};        //!< Rotated channels per head (from rotary_dim)
    int32_t numHiddenLayers{0};  //!< Planner transformer layers (from num_hidden_layers)
    int32_t numKVSources{0};     //!< Scene KV slots = num_hidden_layers / layers_per_kv
    int32_t numKVHeads{0};       //!< Key-value heads of the VLM attention layers (from num_key_value_heads)
    int32_t headDim{0};          //!< Head dimension (from head_dim)
    int32_t layersPerKv{0};      //!< Planner layers sharing one scene KV slot (from layers_per_kv)
    int32_t nWaypoints{0};       //!< Predicted future poses (from n_waypoints)
    int32_t actionDim{0};        //!< Per-waypoint dimensions: x, y, heading (from action_dim)
    int32_t numHistoryPoints{0}; //!< Ego history poses (from num_history_points)
    int32_t numDenoiseSteps{0};  //!< Flow-matching Euler steps (from num_denoise_steps)
    float minOneMinusT{0.1F};    //!< Floor for the remaining-time divisor (from min_one_minus_t)
    float noiseInitStd{1.0F};    //!< Std of the initial noise draw (from noise_init_std)
    std::array<float, 3> trajectoryScale{165.0F, 25.0F, 1.5703125F}; //!< Normalized-to-physical scale
    int32_t navCommandClasses{0};  //!< Navigation command one-hot width (from nav_command_classes)
    int32_t maxKVCacheCapacity{0}; //!< Fixed scene KV capacity (from builder_config.max_kv_cache_capacity)
    //! VLM absolute layer index per scene KV slot (from full_attention_layers);
    //! slot j gathers the KV of fullAttentionLayers[j].
    std::vector<int32_t> fullAttentionLayers;
};

//! \brief Qwen-Drive planning expert: clean-endpoint flow-matching head over the VLM scene KV.
//!
//! Consumes the VLM KV cache after generation (or DIRECT prefill) and integrates 50
//! waypoints over \ref QwenDriveActionConfig::numDenoiseSteps Euler steps. The graph
//! covers one denoising step; the loop, noise draws and denormalization live here.
class QwenDriveActionRunner
{
public:
    //! \brief Load action engine, config, and allocate tensors
    //! \param engineDir Path to directory containing action.engine and config.json
    //! \param checkpointDir Original model checkpoint used for runtime weights
    //! \param stream CUDA stream for operations
    //! \param kvCacheConfig KV cache layout from the LLM (from KVCacheManager::Config())
    //! \throws std::runtime_error If engine loading, configuration parsing, or allocation fails.
    //!
    //! The LLM must carry exactly num_hidden_layers / layers_per_kv attention layers
    //! (D-B10) and the scene KV slots map to the VLM layers listed in full_attention_layers.
    QwenDriveActionRunner(std::string const& engineDir, std::string const& checkpointDir, cudaStream_t stream,
        KVCacheManager::Config const& kvCacheConfig);

    ~QwenDriveActionRunner() noexcept = default;

    //! \brief Get the required context memory size for this engine
    //! \return Required context memory size in bytes
    int64_t getRequiredContextMemorySize() const;

    //! \brief Set shared context memory for the execution context
    //! \param sharedContextMemory Tensor containing the shared device memory (must be on GPU)
    //! \return True on success, false if the tensor is too small
    //! \note The tensor size must be >= getRequiredContextMemorySize(). Must be called before sampleTrajectory().
    bool setContextMemory(rt::Tensor& sharedContextMemory);

    //! \brief Get action head model type
    //! \return Action model type
    action::ActionModelType getModelType() const noexcept
    {
        return mModelType;
    }

    //! \brief Set the random seed used when drawing the per-sample noise trajectories
    //! \param seed Base seed; sample k of a request draws from seed + k
    void setNoiseSeed(int32_t seed) noexcept
    {
        mNoiseSeed = seed;
    }

    //! \brief Set a binary file to append the per-request noise draws to (validation only).
    //!
    //! Each preprocess() call appends one segment: int32 row count, then the raw
    //! float32 noise rows (row-major nWaypoints x actionDim). The file lets the
    //! official PyTorch sampler replay the exact C++ noise via monkeypatching.
    //! Empty path (default) disables dumping.
    void setNoiseDumpPath(std::string const& path) noexcept
    {
        mNoiseDumpPath = path;
    }

    //! \brief Get the max scene KV capacity the action engine was built with
    //! \return Maximum KV cache capacity (from builder_config in engine config.json)
    int32_t getMaxKVCacheCapacity() const noexcept
    {
        return mConfig.maxKVCacheCapacity;
    }

    //! \brief Run the flow-matching denoise loop and return physical trajectories for all
    //! dense action-batch rows (one row per noise sample).
    //! Call preprocess() once per request before this.
    //! \param stream CUDA stream for operations
    //! \param kvcache KV cache page pool containing the VLM outputs
    //! \param batch Dense action-local page table, lengths, and positional metadata
    //! \return Per-row trajectories of nWaypoints (x, y, heading); heading wrapped to [-pi, pi)
    std::vector<std::vector<std::array<float, 3>>> sampleTrajectory(
        cudaStream_t stream, HybridCacheManager const& kvcache, ActionKvBatchView const& batch);

    /*!
     * \brief Validate planning requests, close DIRECT-mode turns, and draw per-sample noise.
     *
     * For every request with planningMode != NONE: verifies its PlanningScene, appends the
     * ChatML turn ending ([im_end] + newline tokens) to its inputIds in DIRECT mode (the
     * model was trained to plan from a closed empty assistant turn), and records the scene
     * for sampleTrajectory(). Noise rows are expanded per sample, each drawn from its own
     * reproducible seed (seed + sample index, matching the official sampler).
     *
     * \return True on success, false if validation fails or the expanded rows exceed capacity
     */
    bool preprocess(LLMGenerationRequest const& request, std::vector<std::vector<int32_t>>& batchedInputIds,
        tokenizer::Tokenizer const* tokenizer);

private:
    //! \brief Allocate tensors for the action runner
    void allocateTensors(KVCacheManager::Config const& kvCacheConfig);

    //! \brief Reshape batch-sized tensors to activeBatchSize
    //! \return false if any reshape fails
    bool reshapeActionTensorsForActiveBatch(int32_t activeBatchSize);

    //! \brief Draw one noise trajectory row from generator seeded with seed + sampleIdx
    void initializeNoiseRow(float* row, int32_t sampleIdx);

    //! \brief Set TensorRT input shapes for the current active batch (dynamic batch dim).
    void setDynamicInputShapes(int32_t activeBatchSize);

    //! \brief Load model fields from config.json
    bool parseModelConfig(std::string const& configPath);

    cudaStream_t mStream{nullptr};
    action::ActionModelType mModelType{action::ActionModelType::UNKNOWN};
    int32_t mNoiseSeed{0};           //!< Base seed for per-sample noise draws
    std::string mNoiseDumpPath;      //!< Optional binary file receiving the per-request noise draws
    QwenDriveActionConfig mConfig{}; //!< Model configuration parsed from config.json

    AuxStreamSet mAuxStreams{};
    std::unique_ptr<nvinfer1::IRuntime> mRuntime{nullptr};
    std::unique_ptr<nvinfer1::ICudaEngine> mEngine{nullptr};
    std::unique_ptr<nvinfer1::IExecutionContext> mContext{nullptr};
    std::unique_ptr<ExternalWeightManager> mExternalWeights{nullptr};

    rt::Tensor mNoiseTrajectoryDevice;
    rt::Tensor mNoiseTrajectoryHost;
    rt::Tensor mDenoisedTrajectoryDevice;
    rt::Tensor mDenoisedTrajectoryHost;
    rt::Tensor mTimeStepsT0Device;
    rt::Tensor mTimeStepsT1Device;
    rt::Tensor mTimeStepsT0Host;
    rt::Tensor mTimeStepsT1Host;
    rt::Tensor mRopeCosSinDevice;
    rt::Tensor mPositionIdsHost;
    rt::Tensor mPositionIdsDevice;
    rt::Tensor mRopePositionIdsHost;
    rt::Tensor mRopePositionIdsDevice;
    rt::Tensor mHistoryHost;
    rt::Tensor mHistoryDevice;
    rt::Tensor mHistoryVelocityHost;
    rt::Tensor mHistoryVelocityDevice;
    rt::Tensor mHistoryAccelerationHost;
    rt::Tensor mHistoryAccelerationDevice;
    rt::Tensor mEgoStatusHost;
    rt::Tensor mEgoStatusDevice;
    rt::Tensor mNavCommandHost;
    rt::Tensor mNavCommandDevice;

    //! Per-sample scene rows, in dense action-batch order (request-major, then sample).
    std::vector<PlanningScene> mScenes;

    //! Allocated max batch for action staging (min of engine profile and KV cache maxBatchSize).
    int32_t mMaxActionBatchSize{0};
    //! Fixed scene KV capacity dimension the engine was built with.
    int32_t mSceneCapacity{0};
    std::vector<rt::Tensor> mSceneKCache;
    std::vector<rt::Tensor> mSceneVCache;
};

} // namespace rt
} // namespace trt_edgellm
