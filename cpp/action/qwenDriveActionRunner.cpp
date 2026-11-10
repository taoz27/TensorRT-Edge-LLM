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

#include "qwenDriveActionRunner.h"
#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/pagedKvTypes.h"
#include "common/trtUtils.h"
#include "kernels/kvCacheUtilKernels/kvCacheUtilsKernels.h"
#include "kernels/posEncoding/initializeCosSinCache.h"
#include "profiling/layerProfiler.h"
#include "profiling/metrics.h"
#include "profiling/nvtx_wrapper.h"
#include "profiling/timer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <vector>

using namespace trt_edgellm;
using namespace nvinfer1;
using Json = nlohmann::json;

namespace trt_edgellm
{
namespace rt
{

namespace
{

constexpr char const* kImEndTokenStr = "<|im_end|>";
constexpr char const* kImStartTokenStr = "<|im_start|>";
constexpr float kPi = 3.14159265358979323846F;
constexpr float kTwoPi = 6.28318530717958647692F;

//! torch.remainder semantics: result of (angle + pi) mod 2pi shifted to [-pi, pi).
float wrapHeading(float heading)
{
    float wrapped = std::fmod(heading + kPi, kTwoPi);
    if (wrapped < 0.0F)
    {
        wrapped += kTwoPi;
    }
    return wrapped - kPi;
}

} // namespace

bool QwenDriveActionRunner::preprocess(LLMGenerationRequest const& request,
    std::vector<std::vector<int32_t>>& batchedInputIds, tokenizer::Tokenizer const* tokenizer)
{
    int32_t const requestBatchSize = static_cast<int32_t>(request.requests.size());
    if (requestBatchSize > static_cast<int32_t>(batchedInputIds.size()))
    {
        LOG_ERROR(
            "batchedInputIds (%zu) is smaller than the request batch (%d)", batchedInputIds.size(), requestBatchSize);
        return false;
    }

    std::vector<tokenizer::Rank> newlineIds;
    std::vector<tokenizer::Rank> assistantHeaderIds;
    tokenizer::Rank imEndId = -1;
    for (int32_t i = 0; i < requestBatchSize; ++i)
    {
        LLMGenerationRequest::Request const& req = request.requests[i];
        if (req.planningMode == PlanningMode::NONE)
        {
            continue;
        }

        if (!req.planningScene)
        {
            LOG_ERROR("Request %d asks for planning (mode %d) but carries no planningScene.", i,
                static_cast<int32_t>(req.planningMode));
            return false;
        }
        PlanningScene const& scene = *req.planningScene;
        if (scene.navCommand < 0 || scene.navCommand >= mConfig.navCommandClasses)
        {
            LOG_ERROR("Request %d nav command %d outside [0, %d).", i, scene.navCommand, mConfig.navCommandClasses);
            return false;
        }
        if (scene.numSamples < 1)
        {
            LOG_ERROR("Request %d asks for %d trajectory samples.", i, scene.numSamples);
            return false;
        }

        // The official planning prompts carry the bare assistant header (no thinking
        // prefix), while the deployed chat template appends a thinking suffix after it
        // for the VQA path. Truncate back to the header so the scene KV snapshot sees
        // the official prompt; DIRECT then closes the turn, REASONING keeps it open
        // for generation (the later append-prefill closes it).
        if (imEndId < 0)
        {
            tokenizer::TokenToRanks const& specialTokens = tokenizer->getSpecialTokensEncoder();
            auto const itEnd = specialTokens.find(kImEndTokenStr);
            if (itEnd == specialTokens.end())
            {
                LOG_ERROR("Special token %s not found in tokenizer.", kImEndTokenStr);
                return false;
            }
            imEndId = itEnd->second;
            auto const itStart = specialTokens.find(kImStartTokenStr);
            if (itStart == specialTokens.end())
            {
                LOG_ERROR("Special token %s not found in tokenizer.", kImStartTokenStr);
                return false;
            }
            newlineIds = tokenizer->encode("\n");
            if (newlineIds.empty())
            {
                LOG_ERROR("Tokenizer produced no ids for the newline turn-ending token.");
                return false;
            }
            std::vector<tokenizer::Rank> assistantIds = tokenizer->encode("assistant");
            if (assistantIds.empty())
            {
                LOG_ERROR("Tokenizer produced no ids for the assistant role.");
                return false;
            }
            assistantHeaderIds.push_back(itStart->second);
            assistantHeaderIds.insert(assistantHeaderIds.end(), assistantIds.begin(), assistantIds.end());
            assistantHeaderIds.insert(assistantHeaderIds.end(), newlineIds.begin(), newlineIds.end());
        }
        std::vector<int32_t>& tokenIds = batchedInputIds[i];
        auto headerIt
            = std::find_end(tokenIds.begin(), tokenIds.end(), assistantHeaderIds.begin(), assistantHeaderIds.end());
        if (headerIt == tokenIds.end())
        {
            LOG_ERROR("Planning prompt of request %d does not end with an assistant turn header.", i);
            return false;
        }
        tokenIds.resize(static_cast<size_t>(std::distance(tokenIds.begin(), headerIt)) + assistantHeaderIds.size());
        if (req.planningMode == PlanningMode::DIRECT)
        {
            tokenIds.push_back(imEndId);
            tokenIds.insert(tokenIds.end(), newlineIds.begin(), newlineIds.end());
        }
    }

    // Expand per-sample rows (request-major) and draw each row's noise from its own
    // reproducible seed: sample k of any request uses seed + k, matching the official
    // sampler so a candidate is identical drawn alone or inside a batch.
    mScenes.clear();
    int32_t totalRows = 0;
    for (int32_t i = 0; i < requestBatchSize; ++i)
    {
        LLMGenerationRequest::Request const& req = request.requests[i];
        if (req.planningMode == PlanningMode::NONE || !req.planningScene)
        {
            continue;
        }
        for (int32_t k = 0; k < req.planningScene->numSamples; ++k, ++totalRows)
        {
            if (totalRows >= mMaxActionBatchSize)
            {
                LOG_ERROR("Expanded action batch (%d rows) exceeds engine max batch size %d.", totalRows,
                    mMaxActionBatchSize);
                mScenes.clear();
                return false;
            }
            mScenes.push_back(*req.planningScene);
            initializeNoiseRow(static_cast<float*>(mNoiseTrajectoryHost.rawPointer())
                    + static_cast<size_t>(totalRows) * mConfig.nWaypoints * mConfig.actionDim,
                k);
        }
    }

    if (!mNoiseDumpPath.empty() && totalRows > 0)
    {
        std::ofstream dump(mNoiseDumpPath, std::ios::binary | std::ios::app);
        if (dump)
        {
            int32_t const rows = totalRows;
            size_t const elemCount = static_cast<size_t>(rows) * mConfig.nWaypoints * mConfig.actionDim;
            dump.write(reinterpret_cast<char const*>(&rows), sizeof(rows));
            dump.write(static_cast<char const*>(mNoiseTrajectoryHost.rawPointer()),
                static_cast<std::streamsize>(elemCount * sizeof(float)));
        }
        else
        {
            LOG_WARNING("Could not open noise dump file %s; skipping dump.", mNoiseDumpPath.c_str());
        }
    }
    return true;
}

QwenDriveActionRunner::QwenDriveActionRunner(std::string const& engineDir, std::string const& checkpointDir,
    cudaStream_t stream, KVCacheManager::Config const& kvCacheConfig)
    : mStream(stream)
{
    LOG_DEBUG("Loading Qwen-Drive action runner from %s", engineDir.c_str());

    std::string actionEnginePath = engineDir + "/action.engine";

    mRuntime = std::unique_ptr<IRuntime>(createInferRuntime(gLogger));
    ELLM_CHECK(mRuntime, "Failed to create TensorRT runtime");

    mEngine = deserializeCudaEngineFromFile(*mRuntime, actionEnginePath);

    mContext = std::unique_ptr<IExecutionContext>(
        mEngine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
    ELLM_CHECK(mContext, "Failed to create execution context");
    // Layer timings are only recorded while the shared singleton is enabled by the caller.
    mContext->setProfiler(&layerProfiler::LayerProfiler::getInstance());

    bool const profileSet = mContext->setOptimizationProfileAsync(0, stream);
    ELLM_CHECK(profileSet, "Failed to set optimization profile");

    setNonBlockingAuxStreams(mContext.get(), mEngine.get(), mAuxStreams);

    bool const configParsed = parseModelConfig(engineDir + "/config.json");
    ELLM_CHECK(configParsed, "Failed to parse model config");

    // The expert reads one scene KV source per layers_per_kv planner layers; the VLM
    // must carry exactly that many attention (KV-holding) layers (D-B10).
    ELLM_CHECK(kvCacheConfig.numAttentionLayers == mConfig.numKVSources,
        "Qwen-Drive planner expects " + std::to_string(mConfig.numKVSources) + " scene KV sources but the LLM has "
            + std::to_string(kvCacheConfig.numAttentionLayers) + " attention layers");

    mExternalWeights = std::make_unique<ExternalWeightManager>();
    mExternalWeights->load(engineDir, engineDir + "/config.json", stream, checkpointDir);
    if (mExternalWeights->size() > 0)
    {
        mExternalWeights->bindToContext(*mEngine, *mContext, "action");
    }

    try
    {
        allocateTensors(kvCacheConfig);
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("QwenDriveActionRunner tensor allocation failed: %s", e.what());
        throw;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int64_t QwenDriveActionRunner::getRequiredContextMemorySize() const
{
    return mEngine ? mEngine->getDeviceMemorySizeV2() : 0;
}

bool QwenDriveActionRunner::setContextMemory(rt::Tensor& sharedContextMemory)
{
    int64_t const requiredSize = getRequiredContextMemorySize();
    if (sharedContextMemory.getMemoryCapacity() < requiredSize)
    {
        LOG_ERROR("Shared context memory (%zu bytes) is smaller than action engine requires (%zu bytes)",
            static_cast<size_t>(sharedContextMemory.getMemoryCapacity()), static_cast<size_t>(requiredSize));
        return false;
    }
    mContext->setDeviceMemoryV2(sharedContextMemory.rawPointer(), sharedContextMemory.getMemoryCapacity());
    return true;
}

void QwenDriveActionRunner::setDynamicInputShapes(int32_t activeBatchSize)
{
    Dims const noiseShape = {3, {activeBatchSize, mConfig.nWaypoints, mConfig.actionDim}};
    Dims const timeStepsShape = {1, {activeBatchSize}};
    Dims const lengthsShape = {1, {activeBatchSize}};
    Dims const ropeCosShape = {3, {activeBatchSize, mConfig.nWaypoints, mConfig.rotaryDim}};
    Dims const posIdShape = {2, {activeBatchSize, mConfig.nWaypoints}};
    Dims const historyShape = {3, {activeBatchSize, mConfig.numHistoryPoints, mConfig.actionDim}};
    Dims const dynamicsShape = {3, {activeBatchSize, mConfig.numHistoryPoints, 2}};
    Dims const egoShape = {2, {activeBatchSize, 8}};
    Dims const navShape = {1, {activeBatchSize}};
    Dims const kvShape = {4,
        {activeBatchSize, static_cast<int64_t>(mConfig.numKVHeads), static_cast<int64_t>(mSceneCapacity),
            mConfig.headDim}};

    bool status = true;
    status &= mContext->setInputShape(binding_names::kNoiseTrajectory, noiseShape);
    status &= mContext->setInputShape(binding_names::kTimeStepsT0, timeStepsShape);
    status &= mContext->setInputShape(binding_names::kTimeStepsT1, timeStepsShape);
    status &= mContext->setInputShape(binding_names::kSceneLengths, lengthsShape);
    status &= mContext->setInputShape(binding_names::kRopeCosSin, ropeCosShape);
    status &= mContext->setInputShape(binding_names::kActionAttentionPosId, posIdShape);
    status &= mContext->setInputShape(binding_names::kSceneHistory, historyShape);
    status &= mContext->setInputShape(binding_names::kSceneHistoryVelocity, dynamicsShape);
    status &= mContext->setInputShape(binding_names::kSceneHistoryAcceleration, dynamicsShape);
    status &= mContext->setInputShape(binding_names::kSceneEgoStatus, egoShape);
    status &= mContext->setInputShape(binding_names::kSceneNavCommand, navShape);
    for (int32_t j = 0; j < mConfig.numKVSources; ++j)
    {
        status &= mContext->setInputShape(binding_names::formatSceneKCacheName(j).c_str(), kvShape);
        status &= mContext->setInputShape(binding_names::formatSceneVCacheName(j).c_str(), kvShape);
    }
    if (!status)
    {
        LOG_ERROR("setDynamicInputShapes failed for activeBatchSize=%d", activeBatchSize);
        throw std::runtime_error("setDynamicInputShapes failed");
    }
}

std::vector<std::vector<std::array<float, 3>>> QwenDriveActionRunner::sampleTrajectory(
    cudaStream_t stream, HybridCacheManager const& kvcache, ActionKvBatchView const& batch)
{
    int32_t const activeBatchSize = batch.batchSize;
    TIME_STAGE(metrics::StageNames::kACTION_INFERENCE, stream);
    NVTX_SCOPED_RANGE(nvtx_action_sample,
        ("QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=" + std::to_string(activeBatchSize) + "]").c_str(), nvtx_colors::PURPLE);

    std::vector<std::vector<std::array<float, 3>>> result;
    if (activeBatchSize <= 0 || activeBatchSize > mMaxActionBatchSize)
    {
        LOG_ERROR("Invalid action batch size %d (maximum %d)", activeBatchSize, mMaxActionBatchSize);
        return result;
    }
    if (static_cast<int32_t>(mScenes.size()) != activeBatchSize)
    {
        LOG_ERROR(
            "Action batch rows (%d) do not match the preprocessed scene rows (%zu)", activeBatchSize, mScenes.size());
        return result;
    }

    if (!reshapeActionTensorsForActiveBatch(activeBatchSize))
    {
        LOG_ERROR("reshapeActionTensorsForActiveBatch failed for activeBatchSize=%d", activeBatchSize);
        return result;
    }

    if (batch.kvLengthsHost.getDeviceType() != DeviceType::kCPU
        || batch.kvLengthsDevice.getDeviceType() != DeviceType::kGPU
        || batch.kvLengthsHost.getDataType() != DataType::kINT32
        || batch.kvLengthsDevice.getDataType() != DataType::kINT32
        || batch.kvLengthsHost.getShape().volume() < activeBatchSize
        || batch.kvLengthsDevice.getShape().volume() < activeBatchSize
        || static_cast<int32_t>(batch.mropeDeltas.size()) != activeBatchSize)
    {
        LOG_ERROR("Invalid action KV batch view for batch size %d", activeBatchSize);
        return result;
    }
    int32_t const* const lengthsHost = batch.kvLengthsHost.dataPointer<int32_t>();
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        if (lengthsHost[b] <= 0 || lengthsHost[b] > mSceneCapacity)
        {
            LOG_ERROR(
                "Invalid action KV cache length for row %d: %d (scene capacity %d)", b, lengthsHost[b], mSceneCapacity);
            return result;
        }
    }

    setDynamicInputShapes(activeBatchSize);

    bool setEngineIOStatus{true};
    setEngineIOStatus &= mContext->setTensorAddress(
        binding_names::kSceneLengths, const_cast<void*>(batch.kvLengthsDevice.rawPointer()));
    setEngineIOStatus
        &= mContext->setTensorAddress(binding_names::kNoiseTrajectory, mNoiseTrajectoryDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kTimeStepsT0, mTimeStepsT0Device.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kTimeStepsT1, mTimeStepsT1Device.rawPointer());
    setEngineIOStatus
        &= mContext->setTensorAddress(binding_names::kDenoisedTrajectory, mDenoisedTrajectoryDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kRopeCosSin, mRopeCosSinDevice.rawPointer());
    setEngineIOStatus
        &= mContext->setTensorAddress(binding_names::kActionAttentionPosId, mPositionIdsDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kSceneHistory, mHistoryDevice.rawPointer());
    setEngineIOStatus
        &= mContext->setTensorAddress(binding_names::kSceneHistoryVelocity, mHistoryVelocityDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(
        binding_names::kSceneHistoryAcceleration, mHistoryAccelerationDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kSceneEgoStatus, mEgoStatusDevice.rawPointer());
    setEngineIOStatus &= mContext->setTensorAddress(binding_names::kSceneNavCommand, mNavCommandDevice.rawPointer());

    KVCacheManager::Config const& kvConfig = kvcache.getKVCacheManager().getConfig();
    size_t const elemSize = rt::utils::getTypeSize(kvConfig.kvCacheType);
    for (int32_t j = 0; j < mConfig.numKVSources; ++j)
    {
        rt::Tensor& kCacheBlock = mSceneKCache[static_cast<size_t>(j)];
        rt::Tensor& vCacheBlock = mSceneVCache[static_cast<size_t>(j)];
        kernel::gatherPagedKVToHeadMajor(kvcache.getCombinedKVCache(mConfig.fullAttentionLayers[j]).rawPointer(),
            kCacheBlock.rawPointer(), vCacheBlock.rawPointer(), batch.pageTable.kernelView().dataPointer<int32_t>(),
            batch.kvLengthsDevice.dataPointer<int32_t>(), batch.pageTable.maxPagesPerSeq(), activeBatchSize,
            mSceneCapacity, mConfig.numKVHeads, mConfig.headDim, elemSize, stream);
        setEngineIOStatus
            &= mContext->setTensorAddress(binding_names::formatSceneKCacheName(j).c_str(), kCacheBlock.rawPointer());
        setEngineIOStatus
            &= mContext->setTensorAddress(binding_names::formatSceneVCacheName(j).c_str(), vCacheBlock.rawPointer());
    }

    if (!setEngineIOStatus)
    {
        LOG_ERROR("Failed to bind action engine input tensors.");
        throw std::runtime_error("Failed to bind input tensors.");
    }

    // attention_pos_id indexes the per-batch flattened rope table: row (b, w) at b * L + w.
    int32_t* positionIdsPtr = static_cast<int32_t*>(mPositionIdsHost.rawPointer());
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        for (int32_t w = 0; w < mConfig.nWaypoints; ++w)
        {
            positionIdsPtr[b * mConfig.nWaypoints + w] = b * mConfig.nWaypoints + w;
        }
    }

    // Waypoint rotary positions anchor + 1 .. anchor + L for every MRoPE section,
    // mirroring the official _waypoint_positions.
    int64_t* mropePosPtr = static_cast<int64_t*>(mRopePositionIdsHost.rawPointer());
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        int64_t const basePos = batch.mropeDeltas[static_cast<size_t>(b)] + static_cast<int64_t>(lengthsHost[b]);
        for (int32_t dim = 0; dim < 3; ++dim)
        {
            for (int32_t w = 0; w < mConfig.nWaypoints; ++w)
            {
                mropePosPtr[b * mConfig.nWaypoints * 3 + dim * mConfig.nWaypoints + w]
                    = static_cast<int64_t>(w) + 1 + basePos;
            }
        }
    }

    // Scene conditioning rows, one per noise sample.
    float* historyPtr = static_cast<float*>(mHistoryHost.rawPointer());
    float* velocityPtr = static_cast<float*>(mHistoryVelocityHost.rawPointer());
    float* accelerationPtr = static_cast<float*>(mHistoryAccelerationHost.rawPointer());
    float* egoPtr = static_cast<float*>(mEgoStatusHost.rawPointer());
    int32_t* navPtr = static_cast<int32_t*>(mNavCommandHost.rawPointer());
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        PlanningScene const& scene = mScenes[static_cast<size_t>(b)];
        for (int32_t h = 0; h < mConfig.numHistoryPoints; ++h)
        {
            for (int32_t d = 0; d < mConfig.actionDim; ++d)
            {
                historyPtr[b * mConfig.numHistoryPoints * mConfig.actionDim + h * mConfig.actionDim + d]
                    = scene.history[static_cast<size_t>(h)][static_cast<size_t>(d)];
            }
            for (int32_t d = 0; d < 2; ++d)
            {
                velocityPtr[b * mConfig.numHistoryPoints * 2 + h * 2 + d]
                    = scene.historyVelocity[static_cast<size_t>(h)][static_cast<size_t>(d)];
                accelerationPtr[b * mConfig.numHistoryPoints * 2 + h * 2 + d]
                    = scene.historyAcceleration[static_cast<size_t>(h)][static_cast<size_t>(d)];
            }
        }
        float* ego = egoPtr + b * 8;
        ego[0] = scene.egoVelocity[0];
        ego[1] = scene.egoVelocity[1];
        ego[2] = scene.egoAcceleration[0];
        ego[3] = scene.egoAcceleration[1];
        ego[4] = scene.drivingCommand[0];
        ego[5] = scene.drivingCommand[1];
        ego[6] = scene.drivingCommand[2];
        ego[7] = scene.drivingCommand[3];
        navPtr[b] = scene.navCommand;
    }

    // Copy host-staged inputs to device
    size_t const batchBytes = static_cast<size_t>(activeBatchSize);
    CUDA_CHECK(cudaMemcpyAsync(mRopePositionIdsDevice.rawPointer(), mRopePositionIdsHost.rawPointer(),
        batchBytes * 3ULL * static_cast<size_t>(mConfig.nWaypoints) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(mPositionIdsDevice.rawPointer(), mPositionIdsHost.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.nWaypoints) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(mHistoryDevice.rawPointer(), mHistoryHost.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.numHistoryPoints) * mConfig.actionDim * sizeof(float),
        cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(mHistoryVelocityDevice.rawPointer(), mHistoryVelocityHost.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.numHistoryPoints) * 2 * sizeof(float), cudaMemcpyHostToDevice,
        stream));
    CUDA_CHECK(cudaMemcpyAsync(mHistoryAccelerationDevice.rawPointer(), mHistoryAccelerationHost.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.numHistoryPoints) * 2 * sizeof(float), cudaMemcpyHostToDevice,
        stream));
    CUDA_CHECK(cudaMemcpyAsync(mEgoStatusDevice.rawPointer(), mEgoStatusHost.rawPointer(),
        batchBytes * 8 * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(mNavCommandDevice.rawPointer(), mNavCommandHost.rawPointer(),
        batchBytes * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(mNoiseTrajectoryDevice.rawPointer(), mNoiseTrajectoryHost.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.nWaypoints) * mConfig.actionDim * sizeof(float),
        cudaMemcpyHostToDevice, stream));

    kernel::initializeMRopeCosSin(static_cast<float*>(mRopeCosSinDevice.rawPointer()),
        static_cast<int64_t*>(mRopePositionIdsDevice.rawPointer()), mConfig.ropeTheta,
        static_cast<int64_t>(mConfig.rotaryDim), mConfig.nWaypoints, activeBatchSize, true, mConfig.mropeSectionH,
        mConfig.mropeSectionW, stream);

    float* t0Host = static_cast<float*>(mTimeStepsT0Host.rawPointer());
    float* t1Host = static_cast<float*>(mTimeStepsT1Host.rawPointer());
    // Run the flow-matching denoise loop; the graph applies the Euler update, so each
    // step feeds (x, t0, t1) and re-feeds the result as the next x.
    for (int32_t i = 0; i < mConfig.numDenoiseSteps; ++i)
    {
        float const t0 = static_cast<float>(i) / mConfig.numDenoiseSteps;
        float const t1 = static_cast<float>(i + 1) / mConfig.numDenoiseSteps;
        for (int32_t b = 0; b < activeBatchSize; ++b)
        {
            t0Host[b] = t0;
            t1Host[b] = t1;
        }

        CUDA_CHECK(cudaMemcpyAsync(mTimeStepsT0Device.rawPointer(), mTimeStepsT0Host.rawPointer(),
            batchBytes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(mTimeStepsT1Device.rawPointer(), mTimeStepsT1Host.rawPointer(),
            batchBytes * sizeof(float), cudaMemcpyHostToDevice, stream));

        if (!mContext->enqueueV3(stream))
        {
            LOG_ERROR("enqueueV3 failed at denoise step %d", i);
            return result;
        }

        CUDA_CHECK(cudaMemcpyAsync(mNoiseTrajectoryDevice.rawPointer(), mDenoisedTrajectoryDevice.rawPointer(),
            batchBytes * static_cast<size_t>(mConfig.nWaypoints) * mConfig.actionDim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }

    // Copy result back to host
    CUDA_CHECK(cudaMemcpyAsync(mDenoisedTrajectoryHost.rawPointer(), mDenoisedTrajectoryDevice.rawPointer(),
        batchBytes * static_cast<size_t>(mConfig.nWaypoints) * mConfig.actionDim * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // The graph outputs normalized trajectories; map back to metres/radians and wrap
    // the heading (official denormalize_trajectory).
    result.resize(activeBatchSize);
    float const* trajectories = static_cast<float const*>(mDenoisedTrajectoryHost.rawPointer());
    int32_t const rowElems = mConfig.nWaypoints * mConfig.actionDim;
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        result[b].reserve(mConfig.nWaypoints);
        float const* row = trajectories + b * rowElems;
        for (int32_t w = 0; w < mConfig.nWaypoints; ++w)
        {
            result[b].push_back({row[w * 3] * mConfig.trajectoryScale[0], row[w * 3 + 1] * mConfig.trajectoryScale[1],
                wrapHeading(row[w * 3 + 2] * mConfig.trajectoryScale[2])});
        }
    }
    return result;
}

bool QwenDriveActionRunner::parseModelConfig(std::string const& configPath)
{
    Json jsonConfig;
    std::ifstream configFile(configPath);
    if (!configFile.is_open())
    {
        LOG_ERROR("Failed to open config file: %s", configPath.c_str());
        return false;
    }
    try
    {
        jsonConfig = Json::parse(configFile);
        configFile.close();
    }
    catch (Json::parse_error const& e)
    {
        LOG_ERROR("Failed to parse config file %s with error: %s", configPath.c_str(), e.what());
        return false;
    }

    try
    {
        mConfig.ropeTheta = jsonConfig.at("rope_theta").get<float>();
        mConfig.rotaryDim = jsonConfig.at("rotary_dim").get<int32_t>();
        mConfig.numHiddenLayers = jsonConfig.at("num_hidden_layers").get<int32_t>();
        mConfig.numKVHeads = jsonConfig.at("num_key_value_heads").get<int32_t>();
        mConfig.headDim = jsonConfig.at("head_dim").get<int32_t>();
        mConfig.layersPerKv = jsonConfig.at("layers_per_kv").get<int32_t>();
        mConfig.nWaypoints = jsonConfig.at("n_waypoints").get<int32_t>();
        mConfig.actionDim = jsonConfig.at("action_dim").get<int32_t>();
        mConfig.numHistoryPoints = jsonConfig.at("num_history_points").get<int32_t>();
        mConfig.numDenoiseSteps = jsonConfig.at("num_denoise_steps").get<int32_t>();
        mConfig.minOneMinusT = jsonConfig.at("min_one_minus_t").get<float>();
        mConfig.noiseInitStd = jsonConfig.at("noise_init_std").get<float>();
        mConfig.navCommandClasses = jsonConfig.at("nav_command_classes").get<int32_t>();
        mConfig.fullAttentionLayers = jsonConfig.at("full_attention_layers").get<std::vector<int32_t>>();
        auto const scale = jsonConfig.at("trajectory_scale").get<std::vector<float>>();
        if (scale.size() != 3)
        {
            LOG_ERROR("trajectory_scale must have 3 elements in %s", configPath.c_str());
            return false;
        }
        std::copy(scale.begin(), scale.end(), mConfig.trajectoryScale.begin());
    }
    catch (Json::exception const& e)
    {
        LOG_ERROR("Failed to read required fields from %s: %s", configPath.c_str(), e.what());
        return false;
    }

    auto const modelTypeStr = jsonConfig.at("model_type").get<std::string>();
    mModelType = action::stringToActionModelType(modelTypeStr);
    if (mModelType != action::ActionModelType::QWEN_DRIVE)
    {
        LOG_ERROR("QwenDriveActionRunner cannot load action model_type '%s'", modelTypeStr.c_str());
        return false;
    }

    if (mConfig.layersPerKv <= 0 || mConfig.numHiddenLayers % mConfig.layersPerKv != 0)
    {
        LOG_ERROR("num_hidden_layers (%d) must be divisible by layers_per_kv (%d)", mConfig.numHiddenLayers,
            mConfig.layersPerKv);
        return false;
    }
    mConfig.numKVSources = mConfig.numHiddenLayers / mConfig.layersPerKv;
    if (static_cast<int32_t>(mConfig.fullAttentionLayers.size()) != mConfig.numKVSources)
    {
        LOG_ERROR("full_attention_layers must list %d VLM layers, got %zu", mConfig.numKVSources,
            mConfig.fullAttentionLayers.size());
        return false;
    }

    auto const& ropeParams = jsonConfig.contains("rope_scaling") ? jsonConfig["rope_scaling"] : jsonConfig;
    if (ropeParams.contains("mrope_section"))
    {
        auto section = ropeParams["mrope_section"].get<std::vector<int32_t>>();
        if (section.size() >= 3)
        {
            mConfig.mropeSectionH = section[1];
            mConfig.mropeSectionW = section[2];
        }
    }
    if (mConfig.mropeSectionH <= 0 || mConfig.mropeSectionW <= 0
        || mConfig.mropeSectionH + mConfig.mropeSectionW > mConfig.rotaryDim / 2)
    {
        LOG_ERROR("Failed to parse mrope_section from action config. Got H=%d, W=%d (rotaryDim=%d)",
            mConfig.mropeSectionH, mConfig.mropeSectionW, mConfig.rotaryDim);
        return false;
    }

    if (jsonConfig.contains("builder_config") && jsonConfig["builder_config"].contains("max_kv_cache_capacity"))
    {
        mConfig.maxKVCacheCapacity = jsonConfig["builder_config"]["max_kv_cache_capacity"].get<int32_t>();
    }
    else
    {
        LOG_ERROR("max_kv_cache_capacity not found in builder_config section of %s", configPath.c_str());
        return false;
    }
    if (mConfig.maxKVCacheCapacity <= 0)
    {
        LOG_ERROR("Invalid max_kv_cache_capacity %d in %s", mConfig.maxKVCacheCapacity, configPath.c_str());
        return false;
    }
    mSceneCapacity = mConfig.maxKVCacheCapacity;

    return true;
}

void QwenDriveActionRunner::allocateTensors(KVCacheManager::Config const& kvCacheConfig)
{
    Dims const maxNoise = mEngine->getProfileShape(binding_names::kNoiseTrajectory, 0, OptProfileSelector::kMAX);
    int32_t const maxBatch = std::min(static_cast<int32_t>(maxNoise.d[0]), kvCacheConfig.maxBatchSize);
    mMaxActionBatchSize = maxBatch;

    nvinfer1::Dims noiseShape = mContext->getTensorShape(binding_names::kNoiseTrajectory);
    int32_t const numWaypoints = static_cast<int32_t>(noiseShape.d[1]);
    int32_t const actionDim = static_cast<int32_t>(noiseShape.d[2]);
    if (numWaypoints != mConfig.nWaypoints || actionDim != mConfig.actionDim)
    {
        throw std::runtime_error("Engine noise_trajectory geometry disagrees with the action config: ("
            + std::to_string(numWaypoints) + "," + std::to_string(actionDim) + ") vs ("
            + std::to_string(mConfig.nWaypoints) + "," + std::to_string(mConfig.actionDim) + ")");
    }

    rt::Coords noiseCoords({maxBatch, mConfig.nWaypoints, mConfig.actionDim});
    mNoiseTrajectoryDevice = rt::Tensor(
        noiseCoords, rt::DeviceType::kGPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mNoiseTrajectoryDevice");
    mNoiseTrajectoryHost = rt::Tensor(
        noiseCoords, rt::DeviceType::kCPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mNoiseTrajectoryHost");
    mDenoisedTrajectoryDevice = rt::Tensor(noiseCoords, rt::DeviceType::kGPU, nvinfer1::DataType::kFLOAT,
        "QwenDriveActionRunner::mDenoisedTrajectoryDevice");
    mDenoisedTrajectoryHost = rt::Tensor(noiseCoords, rt::DeviceType::kCPU, nvinfer1::DataType::kFLOAT,
        "QwenDriveActionRunner::mDenoisedTrajectoryHost");

    mTimeStepsT0Device = rt::Tensor(
        {maxBatch}, rt::DeviceType::kGPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mTimeStepsT0Device");
    mTimeStepsT1Device = rt::Tensor(
        {maxBatch}, rt::DeviceType::kGPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mTimeStepsT1Device");
    mTimeStepsT0Host = rt::Tensor(
        {maxBatch}, rt::DeviceType::kCPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mTimeStepsT0Host");
    mTimeStepsT1Host = rt::Tensor(
        {maxBatch}, rt::DeviceType::kCPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mTimeStepsT1Host");

    mRopeCosSinDevice = rt::Tensor({maxBatch, mConfig.nWaypoints, mConfig.rotaryDim}, rt::DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mRopeCosSinDevice");

    mPositionIdsHost = rt::Tensor({maxBatch, mConfig.nWaypoints}, rt::DeviceType::kCPU, nvinfer1::DataType::kINT32,
        "QwenDriveActionRunner::mPositionIdsHost");
    mPositionIdsDevice = rt::Tensor({maxBatch, mConfig.nWaypoints}, rt::DeviceType::kGPU, nvinfer1::DataType::kINT32,
        "QwenDriveActionRunner::mPositionIdsDevice");

    mRopePositionIdsHost = rt::Tensor({maxBatch, 3, mConfig.nWaypoints}, rt::DeviceType::kCPU,
        nvinfer1::DataType::kINT64, "QwenDriveActionRunner::mRopePositionIdsHost");
    mRopePositionIdsDevice = rt::Tensor({maxBatch, 3, mConfig.nWaypoints}, rt::DeviceType::kGPU,
        nvinfer1::DataType::kINT64, "QwenDriveActionRunner::mRopePositionIdsDevice");

    mHistoryHost = rt::Tensor({maxBatch, mConfig.numHistoryPoints, mConfig.actionDim}, rt::DeviceType::kCPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryHost");
    mHistoryDevice = rt::Tensor({maxBatch, mConfig.numHistoryPoints, mConfig.actionDim}, rt::DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryDevice");
    mHistoryVelocityHost = rt::Tensor({maxBatch, mConfig.numHistoryPoints, 2}, rt::DeviceType::kCPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryVelocityHost");
    mHistoryVelocityDevice = rt::Tensor({maxBatch, mConfig.numHistoryPoints, 2}, rt::DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryVelocityDevice");
    mHistoryAccelerationHost = rt::Tensor({maxBatch, mConfig.numHistoryPoints, 2}, rt::DeviceType::kCPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryAccelerationHost");
    mHistoryAccelerationDevice = rt::Tensor({maxBatch, mConfig.numHistoryPoints, 2}, rt::DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mHistoryAccelerationDevice");
    mEgoStatusHost = rt::Tensor(
        {maxBatch, 8}, rt::DeviceType::kCPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mEgoStatusHost");
    mEgoStatusDevice = rt::Tensor(
        {maxBatch, 8}, rt::DeviceType::kGPU, nvinfer1::DataType::kFLOAT, "QwenDriveActionRunner::mEgoStatusDevice");
    mNavCommandHost = rt::Tensor(
        {maxBatch}, rt::DeviceType::kCPU, nvinfer1::DataType::kINT32, "QwenDriveActionRunner::mNavCommandHost");
    mNavCommandDevice = rt::Tensor(
        {maxBatch}, rt::DeviceType::kGPU, nvinfer1::DataType::kINT32, "QwenDriveActionRunner::mNavCommandDevice");

    rt::Coords const sceneCacheShape{maxBatch, mConfig.numKVHeads, mSceneCapacity, mConfig.headDim};
    mSceneKCache.resize(static_cast<size_t>(mConfig.numKVSources));
    mSceneVCache.resize(static_cast<size_t>(mConfig.numKVSources));
    for (int32_t j = 0; j < mConfig.numKVSources; ++j)
    {
        mSceneKCache[static_cast<size_t>(j)] = rt::Tensor(
            sceneCacheShape, DeviceType::kGPU, kvCacheConfig.kvCacheType, "QwenDriveActionRunner::mSceneKCache");
        mSceneVCache[static_cast<size_t>(j)] = rt::Tensor(
            sceneCacheShape, DeviceType::kGPU, kvCacheConfig.kvCacheType, "QwenDriveActionRunner::mSceneVCache");
    }
}

bool QwenDriveActionRunner::reshapeActionTensorsForActiveBatch(int32_t activeBatchSize)
{
    bool ok = true;
    ok &= mNoiseTrajectoryDevice.reshape({activeBatchSize, mConfig.nWaypoints, mConfig.actionDim});
    ok &= mNoiseTrajectoryHost.reshape({activeBatchSize, mConfig.nWaypoints, mConfig.actionDim});
    ok &= mDenoisedTrajectoryDevice.reshape({activeBatchSize, mConfig.nWaypoints, mConfig.actionDim});
    ok &= mDenoisedTrajectoryHost.reshape({activeBatchSize, mConfig.nWaypoints, mConfig.actionDim});
    ok &= mTimeStepsT0Host.reshape({activeBatchSize});
    ok &= mTimeStepsT1Host.reshape({activeBatchSize});
    ok &= mRopeCosSinDevice.reshape({activeBatchSize, mConfig.nWaypoints, mConfig.rotaryDim});
    ok &= mPositionIdsHost.reshape({activeBatchSize, mConfig.nWaypoints});
    ok &= mPositionIdsDevice.reshape({activeBatchSize, mConfig.nWaypoints});
    ok &= mRopePositionIdsHost.reshape({activeBatchSize, 3, mConfig.nWaypoints});
    ok &= mRopePositionIdsDevice.reshape({activeBatchSize, 3, mConfig.nWaypoints});
    ok &= mHistoryHost.reshape({activeBatchSize, mConfig.numHistoryPoints, mConfig.actionDim});
    ok &= mHistoryDevice.reshape({activeBatchSize, mConfig.numHistoryPoints, mConfig.actionDim});
    ok &= mHistoryVelocityHost.reshape({activeBatchSize, mConfig.numHistoryPoints, 2});
    ok &= mHistoryVelocityDevice.reshape({activeBatchSize, mConfig.numHistoryPoints, 2});
    ok &= mHistoryAccelerationHost.reshape({activeBatchSize, mConfig.numHistoryPoints, 2});
    ok &= mHistoryAccelerationDevice.reshape({activeBatchSize, mConfig.numHistoryPoints, 2});
    ok &= mEgoStatusHost.reshape({activeBatchSize, 8});
    ok &= mEgoStatusDevice.reshape({activeBatchSize, 8});
    ok &= mNavCommandHost.reshape({activeBatchSize});
    ok &= mNavCommandDevice.reshape({activeBatchSize});
    if (!ok)
    {
        LOG_ERROR("Tensor reshape for active batch size failed.");
    }
    return ok;
}

void QwenDriveActionRunner::initializeNoiseRow(float* row, int32_t sampleIdx)
{
    size_t const elemCount = static_cast<size_t>(mConfig.nWaypoints) * static_cast<size_t>(mConfig.actionDim);
    std::mt19937 generator(static_cast<std::mt19937::result_type>(mNoiseSeed + sampleIdx));
    std::normal_distribution<float> dist(0.0F, mConfig.noiseInitStd);
    for (size_t i = 0; i < elemCount; ++i)
    {
        row[i] = dist(generator);
    }
}

} // namespace rt
} // namespace trt_edgellm
