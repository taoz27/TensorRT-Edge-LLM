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
#include "multimodal/perception/perceptionTypes.h"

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
 * \brief What the exported perception engine was built for, parsed from its config.json.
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
 * \brief Qwen-Drive BEV perception: the fused engine plus host-side geometry and decoding.
 *
 * The engine is fully static, so a frame only changes binding contents: the camera calibration goes
 * through \ref perception::buildVoxelPoolInputs and \ref perception::buildHeadsGeometry once per rig, the two
 * feature taps are converted from the engines' fp16 to the perception graph's bf16 on device for every frame, and
 * the head outputs are decoded on the host (NMS-free top-k, denormalization, ego-to-lidar) exactly as the
 * reference postprocessor does.
 */
class QwenDrivePerceptionRunner
{
public:
    /*!
     * \brief Load the engine, parse config.json and allocate every binding buffer.
     * \param engineDir Directory holding `perception.engine` and `config.json`.
     * \param stream CUDA stream used for all transfers and the enqueue call.
     * \throws std::runtime_error on a missing/failed engine load, a malformed config, or an allocation that
     *         disagrees with the engine bindings.
     */
    QwenDrivePerceptionRunner(std::string const& engineDir, cudaStream_t stream);

    ~QwenDrivePerceptionRunner() noexcept = default;

    QwenDrivePerceptionRunner(QwenDrivePerceptionRunner const&) = delete;
    QwenDrivePerceptionRunner& operator=(QwenDrivePerceptionRunner const&) = delete;

    /*!
     * \brief Context memory required by the engine.
     */
    int64_t getRequiredContextMemorySize() const noexcept;

    //! \brief Provide the shared context memory; must be called before infer() if the engine is user-managed.
    bool setContextMemory(rt::Tensor& contextMemory);

    /*!
     * \brief Run one frame of perception and decode the three heads.
     *
     * \param calibration Per-frame camera calibration; the camera count must match the engines.
     * \param datasetType "nuplan" or "nuscenes", selecting the occupancy resampling window.
     * \param patchFeatures GPU `[numCameras * vitGridHeight * vitGridWidth, vitDim]` visual patch tap, in the
     *        vision engine's merge-block row order.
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
     * \brief Allocate a device buffer for every binding of the engine, and a pinned host mirror where the host
     *        supplies or consumes it.
     */
    void allocateEngine(nvinfer1::ICudaEngine& engine);

    //! \brief Point every engine IO of one context at its allocated buffer.
    bool bindEngine(nvinfer1::IExecutionContext& context, nvinfer1::ICudaEngine& engine);

    //! \brief Copy the host mirror of one binding to its device buffer.
    void upload(std::string const& name);

    /*!
     * \brief Convert the visual patch tap into its binding on device.
     * \throw std::runtime_error on a shape mismatch, an unsupported tap precision or a grid that does not
     *        divide into the merge blocks the vision engine emitted.
     */
    void stageVisionTap(rt::Tensor const& patchFeatures);

    /*!
     * \brief Gather the image-token rows of the LLM hidden states into their binding on device.
     * \throw std::runtime_error when the positions or the tap disagree with the engine contract.
     */
    void stageHiddenStateTap(rt::Tensor const& hiddenStates, std::vector<int64_t> const& imageTokenPositions);

    /*!
     * \brief Derive the rig inputs (frustum unprojection, BEV projection, rebatch tables, resampling grids) into
     *        their host mirrors and upload them.
     *
     * Every value is a function of the calibration and the occupancy target only, so \ref prepareInputs calls this
     * once per rig instead of once per frame.
     * \throw std::runtime_error when the calibration disagrees with the engine contract.
     */
    void prepareGeometry(perception::CameraCalibration const& calibration, perception::OccTarget target);

    /*!
     * \brief Fill the frame bindings from one frame's feature taps.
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
    std::unique_ptr<nvinfer1::ICudaEngine> mEngine{nullptr};
    //! \brief Aux streams of the context; must outlive it.
    AuxStreamSet mAuxStreams{};
    std::unique_ptr<nvinfer1::IExecutionContext> mContext{nullptr};

    //! \brief Engine bindings by name.
    std::unordered_map<std::string, rt::Tensor> mDevice;
    //! \brief Pinned host mirrors of the bindings the host fills and decodes; the feature taps live only on device.
    std::unordered_map<std::string, rt::Tensor> mHost;
    //! \brief Hash of the calibration and occupancy target the uploaded rig inputs were derived from.
    uint64_t mGeometryKey{0};
    //! \brief Whether the rig inputs of \ref mGeometryKey are resident on the device.
    bool mGeometryBuilt{false};

    //! \brief Pinned staging of the image-token row indices of the current prompt.
    rt::Tensor mImageTokenRowsHost;
    //! \brief Device copy of the same rows, read by the gather kernel.
    rt::Tensor mImageTokenRows;
};

} // namespace rt
} // namespace trt_edgellm
