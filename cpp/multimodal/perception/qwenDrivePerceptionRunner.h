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

#include "common/tensor.h"
#include "common/trtUtils.h"
#include "multimodal/perception/perceptionGeometry.h"

#include <NvInfer.h>
#include <array>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

/*!
 * \brief What the exported perception engines were built for, parsed from their config.json.
 *
 * The geometry block carries the sampling constants the graphs were shaped with; the rest are the head
 * decoding parameters. Neither can be repaired at runtime, so the runner checks both against the engine
 * bindings it loaded.
 */
struct QwenDrivePerceptionConfig
{
    perception::GeometryConfig geometry;
    int32_t numCameras{0};
    int32_t maxVoxelPoints{0};
    int32_t scaCapacity{0};
    //! \brief (height, width) of the pre-merge ViT patch grid the view transform reads per camera.
    int32_t vitGridHeight{0};
    int32_t vitGridWidth{0};
    //! \brief (height, width) of the merged image-token grid, i.e. the LLM rows one camera contributes.
    int32_t llmGridHeight{0};
    int32_t llmGridWidth{0};
    int32_t detNumClasses{0};
    int32_t detCodeSize{0};
    int32_t maxNumBoxes{0};
    int32_t occNumClasses{0};
    int32_t mapNumClasses{0};
    std::array<float, 6> postCenterRange{{-61.2F, -61.2F, -10.0F, 61.2F, 61.2F, 10.0F}};
    //! \brief Minimum class score a decoded box must reach to be reported.
    float scoreThreshold{0.3F};

    //! \brief Number of LLM image rows a frame must supply: one grid per camera.
    int64_t numImageTokens() const noexcept
    {
        return static_cast<int64_t>(numCameras) * llmGridHeight * llmGridWidth;
    }
};

/*!
 * \brief One decoded detection, transformed into the lidar frame the checkpoint was trained in.
 */
struct PerceptionDetection
{
    //! \brief {x, y, z, w, l, h, yaw, vx, vy} with z at the box bottom face.
    std::array<float, 9> box{};
    float score{0.0F};
    int32_t label{0};
};

/*!
 * \brief The three perception heads decoded for one frame.
 */
struct PerceptionOutput
{
    std::vector<PerceptionDetection> detections;
    //! \brief (bevH, bevW, occPillarH) occupancy class per voxel.
    std::vector<uint8_t> occupancy;
    //! \brief (mapHeight, mapWidth) map class per cell.
    std::vector<uint8_t> semanticMap;
    int32_t mapHeight{0};
    int32_t mapWidth{0};
};

/*!
 * \brief Qwen-Drive BEV perception: the view-transform and heads engines plus host-side geometry and decoding.
 *
 * Both engines are fully static, so a frame only changes binding contents: the camera calibration goes
 * through \ref perception::buildVoxelPoolInputs and \ref perception::buildHeadsGeometry, the two feature taps
 * are converted from the engines' fp16 to the perception graphs' bf16, and the head outputs are decoded on the
 * host (NMS-free top-k, denormalization, ego-to-lidar) exactly as the reference postprocessor does.
 */
class QwenDrivePerceptionRunner
{
public:
    /*!
     * \brief Load both engines, parse config.json and allocate every binding buffer.
     * \param engineDir Directory holding `view_transform.engine`, `heads.engine` and `config.json`.
     * \param stream CUDA stream used for all transfers and both enqueue calls.
     * \throws std::runtime_error on a missing/failed engine load, a malformed config, or an allocation that
     *         disagrees with the engine bindings.
     */
    QwenDrivePerceptionRunner(std::string const& engineDir, cudaStream_t stream);

    ~QwenDrivePerceptionRunner() noexcept = default;

    QwenDrivePerceptionRunner(QwenDrivePerceptionRunner const&) = delete;
    QwenDrivePerceptionRunner& operator=(QwenDrivePerceptionRunner const&) = delete;

    /*!
     * \brief Context memory required by the engines.
     *
     * The two contexts never run concurrently, so one buffer of this size serves both.
     */
    int64_t getRequiredContextMemorySize() const noexcept;

    //! \brief Provide the shared context memory; must be called before infer() if the engines are user-managed.
    bool setContextMemory(rt::Tensor& contextMemory);

    /*!
     * \brief Run one frame of perception and decode the three heads.
     *
     * \param calibration Per-frame camera calibration; the camera count must match the engines.
     * \param datasetType "nuplan" or "nuscenes", selecting the occupancy resampling window.
     * \param patchFeatures GPU `[numCameras * vitGridHeight * vitGridWidth, vitDim]` visual patch tap, in
     *        (camera, row, column) order.
     * \param hiddenStates GPU `[rows, hiddenSize]` LLM output, of which the image-token rows are read.
     * \param imageTokenPositions Row indices in \p hiddenStates of the image tokens, in (camera, row, column)
     *        order of the merged grid; must be \ref QwenDrivePerceptionConfig::numImageTokens entries.
     */
    bool infer(perception::CameraCalibration const& calibration, std::string const& datasetType,
        rt::Tensor const& patchFeatures, rt::Tensor const& hiddenStates,
        std::vector<int64_t> const& imageTokenPositions, PerceptionOutput& output);

    QwenDrivePerceptionConfig const& getConfig() const noexcept
    {
        return mConfig;
    }

private:
    void parseModelConfig(std::string const& configPath);

    /*!
     * \brief Read the rig facts out of the engine bindings and check them against config.json.
     * \throw std::runtime_error when a binding disagrees with the sidecar config.
     *
     * The graphs are fully static, so their binding shapes are the authoritative rig: camera count, frustum
     * extent, BEV lattice and pooling capacity all come out of them.
     */
    void applyEngineContract();

    /*!
     * \brief Allocate a device buffer for every binding of one engine, and a pinned host mirror where the host
     *        supplies or consumes it.
     *
     * Bindings shared by both engines (the view-transform outputs that are the heads inputs) keep the buffer
     * created by the first engine, so the second one reuses it instead of double-allocating.
     */
    void allocateEngine(nvinfer1::ICudaEngine& engine);

    //! \brief Point every engine IO of one context at its allocated buffer.
    bool bindEngine(nvinfer1::IExecutionContext& context, nvinfer1::ICudaEngine& engine);

    //! \brief Copy the host mirror of one binding to its device buffer.
    void upload(std::string const& name);

    //! \brief Ensure the half-precision hidden-state staging covers \p elements values.
    void ensureHiddenStage(int64_t elements);

    /*!
     * \brief Stage one feature tap into the host mirror of \p binding and upload it.
     *
     * The visual and LLM engines emit half precision while the perception graphs were exported in bfloat16, so a
     * half tap is read back and rounded in the mirror before the single upload. A bfloat16 tap is copied over.
     * \throw std::runtime_error on a shape mismatch or an unsupported tap precision.
     */
    void stageTap(rt::Tensor const& tap, std::string const& binding);

    /*!
     * \brief Fill every host binding from one frame's calibration and feature taps.
     * \throw std::runtime_error when the calibration or a tap disagrees with the engine contract.
     */
    void prepareInputs(perception::CameraCalibration const& calibration, perception::OccTarget target,
        rt::Tensor const& patchFeatures, rt::Tensor const& hiddenStates,
        std::vector<int64_t> const& imageTokenPositions);

    /*!
     * \brief Decode the three head outputs that are already in their host mirrors.
     * \throw std::runtime_error when an output shape is not what the decoder assumes.
     */
    void decodeHeads(PerceptionOutput& output, perception::CameraCalibration const& calibration);

    cudaStream_t mStream{nullptr};
    QwenDrivePerceptionConfig mConfig{};

    std::unique_ptr<nvinfer1::IRuntime> mRuntime{nullptr};
    std::unique_ptr<nvinfer1::ICudaEngine> mViewEngine{nullptr};
    std::unique_ptr<nvinfer1::ICudaEngine> mHeadsEngine{nullptr};
    //! \brief Aux streams of both contexts, in {view_transform, heads} order; must outlive the contexts.
    std::array<AuxStreamSet, 2> mAuxStreams{};
    std::unique_ptr<nvinfer1::IExecutionContext> mViewContext{nullptr};
    std::unique_ptr<nvinfer1::IExecutionContext> mHeadsContext{nullptr};

    //! \brief Engine bindings by name; the shared feature tensors serve both contexts.
    std::unordered_map<std::string, rt::Tensor> mDevice;
    //! \brief Pinned host mirrors of the same bindings, filled per frame then uploaded.
    std::unordered_map<std::string, rt::Tensor> mHost;

    //! \brief fp16 hidden-state window covering the image tokens of the current prompt.
    rt::Tensor mHiddenStage;
};

} // namespace rt
} // namespace trt_edgellm
