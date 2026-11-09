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

#include "multimodal/perception/qwenDrivePerceptionRunner.h"
#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/trtUtils.h"
#include "profiling/metrics.h"
#include "profiling/timer.h"

#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

using Json = nlohmann::json;

namespace trt_edgellm
{
namespace rt
{
namespace
{

// The perception graphs are fully static and were exported with these binding names.
char const* kImgVitFeats = "img_vit_feats";
char const* kImgLLMFeats = "img_llm_feats";
char const* kVoxelCoords = "voxel_coords";
char const* kPointIndices = "point_indices";
char const* kSortIndices = "sort_indices";
char const* kIntervalStarts = "interval_starts";
char const* kIntervalLengths = "interval_lengths";
char const* kRef2D = "ref_2d";
char const* kReferencePointsCam = "reference_points_cam";
char const* kScaGatherIndices = "sca_gather_indices";
char const* kScaGatherMask = "sca_gather_mask";
char const* kScaScatterIndices = "sca_scatter_indices";
char const* kScaNormalize = "sca_normalize";
char const* kOccGrid = "occ_grid";
char const* kMapGrid = "map_grid";
char const* kClsScores = "all_cls_scores";
char const* kBBoxPreds = "all_bbox_preds";
char const* kOccPred = "occ_pred";
char const* kSegPreds = "seg_preds";

//! \brief Bindings the host prepares for one frame; all of them are uploaded before the view transform runs.
std::vector<std::string> const& stagedInputs()
{
    static std::vector<std::string> const names = {kImgVitFeats, kImgLLMFeats, kVoxelCoords, kPointIndices,
        kSortIndices, kIntervalStarts, kIntervalLengths, kRef2D, kReferencePointsCam, kScaGatherIndices, kScaGatherMask,
        kScaScatterIndices, kScaNormalize, kOccGrid, kMapGrid};
    return names;
}

/*!
 * \brief Outputs the host decodes; the rest stay on device because the other engine consumes them.
 */
bool isDecodedOutput(std::string const& name)
{
    static std::unordered_set<std::string> const names = {kClsScores, kBBoxPreds, kOccPred, kSegPreds};
    return names.count(name) != 0;
}

template <typename T>
constexpr nvinfer1::DataType engineType()
{
    if constexpr (std::is_same_v<T, int32_t>)
    {
        return nvinfer1::DataType::kINT32;
    }
    else if constexpr (std::is_same_v<T, int64_t>)
    {
        return nvinfer1::DataType::kINT64;
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return nvinfer1::DataType::kFLOAT;
    }
    else
    {
        static_assert(sizeof(T) == 0, "staging type has no TensorRT counterpart");
    }
}

/*!
 * \brief Copy one host table into its binding mirror.
 * \param padded When true the geometry has fewer rows than the static graph and the tail is zeroed, as the
 *        reference export does; otherwise the table must fill the binding exactly.
 * \throw std::runtime_error on a dtype or shape disagreement with the engine.
 */
template <typename T>
void fillBinding(rt::Tensor& mirror, std::string const& name, std::vector<T> const& values, bool padded)
{
    if (mirror.getDataType() != engineType<T>())
    {
        throw std::runtime_error(name + ": binding is " + getDataTypeString(mirror.getDataType()));
    }
    int64_t const bytes = static_cast<int64_t>(values.size()) * static_cast<int64_t>(sizeof(T));
    int64_t const capacity = mirror.getMemoryCapacity();
    if (bytes > capacity || (!padded && bytes != capacity))
    {
        throw std::runtime_error(name + ": " + std::to_string(bytes) + " byte table does not fit the "
            + std::to_string(capacity) + " byte binding");
    }
    std::memcpy(mirror.rawPointer(), values.data(), static_cast<size_t>(bytes));
    // Stale rows from an earlier frame would make a result depend on the frame before it.
    if (bytes < capacity)
    {
        std::memset(static_cast<char*>(mirror.rawPointer()) + bytes, 0, static_cast<size_t>(capacity - bytes));
    }
}

//! \brief IEEE-754 binary16 value widened to float32.
float halfToFloat(uint16_t bits)
{
    __half_raw const raw{bits};
    return __half2float(half(raw));
}

//! \brief IEEE-754 bfloat16 value widened to float32.
float bfloat16ToFloat(uint16_t bits)
{
    uint32_t const wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0F;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

/*!
 * \brief Reinterpret the half-precision contents of \p data as bfloat16, rounding in place.
 *
 * Both formats are two bytes wide, so the mirror can hold the half bit patterns until they are narrowed to the
 * eight mantissa bits the perception graphs were exported with.
 */
void convertHalfToBfloat16(void* data, int64_t elements)
{
    uint16_t* raw = static_cast<uint16_t*>(data);
    for (int64_t i = 0; i < elements; ++i)
    {
        float const rounded = perception::roundToBf16(halfToFloat(raw[i]));
        uint32_t wide = 0;
        std::memcpy(&wide, &rounded, sizeof(wide));
        raw[i] = static_cast<uint16_t>(wide >> 16);
    }
}

template <std::size_t N>
std::array<float, N> readFloatArray(Json const& config, std::string const& key)
{
    auto const values = config.at(key).get<std::vector<double>>();
    if (values.size() != N)
    {
        throw std::runtime_error(
            key + ": expected " + std::to_string(N) + " entries, got " + std::to_string(values.size()));
    }
    std::array<float, N> out{};
    for (std::size_t i = 0; i < N; ++i)
    {
        out[i] = static_cast<float>(values[i]);
    }
    return out;
}

template <std::size_t N>
std::array<double, N> readDoubleArray(Json const& config, std::string const& key)
{
    auto const values = config.at(key).get<std::vector<double>>();
    if (values.size() != N)
    {
        throw std::runtime_error(
            key + ": expected " + std::to_string(N) + " entries, got " + std::to_string(values.size()));
    }
    std::array<double, N> out{};
    for (std::size_t i = 0; i < N; ++i)
    {
        out[i] = values[i];
    }
    return out;
}

int32_t readInt(Json const& config, std::string const& key)
{
    return config.at(key).get<int32_t>();
}

std::string readString(Json const& config, std::string const& key)
{
    return config.at(key).get<std::string>();
}

Json const& readElement(Json const& config, std::string const& key, int64_t index)
{
    return config.at(key).at(static_cast<size_t>(index));
}

//! \brief Static binding shape, or a throw naming the offending tensor.
nvinfer1::Dims staticShape(nvinfer1::ICudaEngine const& engine, std::string const& name, std::string const& tag)
{
    nvinfer1::Dims const dims = engine.getTensorShape(name.c_str());
    if (hasDynamicDims(dims))
    {
        throw std::runtime_error(tag + "." + name + ": expected a static shape, got " + dimsToString(dims));
    }
    return dims;
}

std::array<float, 16> asTransform(std::vector<float> const& values)
{
    if (values.size() != 16)
    {
        throw std::runtime_error("a 4x4 transform needs 16 values, got " + std::to_string(values.size()));
    }
    std::array<float, 16> out{};
    std::copy(values.begin(), values.end(), out.begin());
    return out;
}

/*!
 * \brief NMS-free top-k decode of the detection head: the reference NMSFreeCoder plus the ego-to-lidar step.
 *
 * Rows of \p bboxPreds carry the raw code {x, y, log w, log l, z, log h, sin yaw, cos yaw, vx, vy} in the ego
 * frame. Reported boxes are in the lidar frame with z at the box bottom, so the range filter runs on the ego
 * centre before the transform.
 */
std::vector<PerceptionDetection> decodeDetections(uint16_t const* clsScores, uint16_t const* bboxPreds,
    int32_t numQueries, int32_t numClasses, int32_t maxNumBoxes, std::array<float, 6> const& postCenterRange,
    float scoreThreshold, std::array<float, 16> const& ego2Lidar)
{
    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(static_cast<size_t>(numQueries) * static_cast<size_t>(numClasses));
    for (int32_t i = 0; i < numQueries * numClasses; ++i)
    {
        float const logit = bfloat16ToFloat(clsScores[i]);
        ranked.emplace_back(1.0F / (1.0F + std::exp(-logit)), i);
    }
    // torch.topk keeps the lower flat index among equal scores, which is the order the reference decoded in.
    std::sort(
        ranked.begin(), ranked.end(), [](std::pair<float, int32_t> const& lhs, std::pair<float, int32_t> const& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });

    std::vector<PerceptionDetection> detections;
    int32_t const keep = std::min(maxNumBoxes, static_cast<int32_t>(ranked.size()));
    for (int32_t k = 0; k < keep; ++k)
    {
        int32_t const flat = ranked[k].second;
        if (ranked[k].first < scoreThreshold)
        {
            continue;
        }
        std::array<float, 10> code;
        for (int32_t i = 0; i < 10; ++i)
        {
            code[i] = bfloat16ToFloat(bboxPreds[static_cast<size_t>(flat / numClasses) * 10 + i]);
        }
        float const x = code[0];
        float const y = code[1];
        float const z = code[4];
        if (x < postCenterRange[0] || y < postCenterRange[1] || z < postCenterRange[2] || x > postCenterRange[3]
            || y > postCenterRange[4] || z > postCenterRange[5])
        {
            continue;
        }
        float const width = std::exp(code[2]);
        float const length = std::exp(code[3]);
        float const height = std::exp(code[5]);
        float const vx = code[8];
        float const vy = code[9];

        PerceptionDetection detection;
        detection.score = ranked[k].first;
        detection.label = flat % numClasses;
        detection.box = {x * ego2Lidar[0] + y * ego2Lidar[1] + z * ego2Lidar[2] + ego2Lidar[3],
            x * ego2Lidar[4] + y * ego2Lidar[5] + z * ego2Lidar[6] + ego2Lidar[7],
            x * ego2Lidar[8] + y * ego2Lidar[9] + z * ego2Lidar[10] + ego2Lidar[11] - 0.5F * height, width, length,
            height, std::atan2(code[6], code[7]) + std::atan2(ego2Lidar[4], ego2Lidar[0]),
            vx * ego2Lidar[0] + vy * ego2Lidar[1], vx * ego2Lidar[4] + vy * ego2Lidar[5]};
        detections.push_back(detection);
    }
    return detections;
}

//! \brief Per-position argmax over the trailing class axis of a bfloat16 volume; first maximum wins.
std::vector<uint8_t> argmaxTrailingAxis(uint16_t const* data, int64_t positions, int64_t classes)
{
    std::vector<uint8_t> labels(static_cast<size_t>(positions));
    for (int64_t i = 0; i < positions; ++i)
    {
        int64_t best = 0;
        float bestValue = bfloat16ToFloat(data[static_cast<size_t>(i) * static_cast<size_t>(classes)]);
        for (int64_t c = 1; c < classes; ++c)
        {
            float const value
                = bfloat16ToFloat(data[static_cast<size_t>(i) * static_cast<size_t>(classes) + static_cast<size_t>(c)]);
            if (value > bestValue)
            {
                bestValue = value;
                best = c;
            }
        }
        labels[static_cast<size_t>(i)] = static_cast<uint8_t>(best);
    }
    return labels;
}

//! \brief Per-position argmax over the class axis of a [1, classes, cells] bfloat16 map.
std::vector<uint8_t> argmaxClassAxis(uint16_t const* data, int64_t classes, int64_t cells)
{
    std::vector<uint8_t> labels(static_cast<size_t>(cells));
    for (int64_t cell = 0; cell < cells; ++cell)
    {
        int64_t best = 0;
        float bestValue = bfloat16ToFloat(data[cell]);
        for (int64_t c = 1; c < classes; ++c)
        {
            float const value = bfloat16ToFloat(data[static_cast<size_t>(c) * static_cast<size_t>(cells) + cell]);
            if (value > bestValue)
            {
                bestValue = value;
                best = c;
            }
        }
        labels[static_cast<size_t>(cell)] = static_cast<uint8_t>(best);
    }
    return labels;
}

} // namespace

QwenDrivePerceptionRunner::QwenDrivePerceptionRunner(std::string const& engineDir, cudaStream_t stream)
    : mStream(stream)
{
    LOG_DEBUG("Loading Qwen-Drive perception runner from %s", engineDir.c_str());

    mRuntime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(gLogger));
    ELLM_CHECK(mRuntime, "Failed to create TensorRT runtime");
    mViewEngine = deserializeCudaEngineFromFile(*mRuntime, engineDir + "/view_transform.engine");
    mHeadsEngine = deserializeCudaEngineFromFile(*mRuntime, engineDir + "/heads.engine");

    mViewContext = std::unique_ptr<nvinfer1::IExecutionContext>(
        mViewEngine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    mHeadsContext = std::unique_ptr<nvinfer1::IExecutionContext>(
        mHeadsEngine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    ELLM_CHECK(mViewContext && mHeadsContext, "Failed to create the perception execution contexts");
    ELLM_CHECK(
        mViewContext->setOptimizationProfileAsync(0, stream) && mHeadsContext->setOptimizationProfileAsync(0, stream),
        "Failed to set the perception optimization profile");
    setNonBlockingAuxStreams(mViewContext.get(), mViewEngine.get(), mAuxStreams[0]);
    setNonBlockingAuxStreams(mHeadsContext.get(), mHeadsEngine.get(), mAuxStreams[1]);

    parseModelConfig(engineDir + "/config.json");
    applyEngineContract();
    allocateEngine(*mViewEngine);
    allocateEngine(*mHeadsEngine);
    ELLM_CHECK(bindEngine(*mViewContext, *mViewEngine) && bindEngine(*mHeadsContext, *mHeadsEngine),
        "Failed to bind the perception engine tensors");

    CUDA_CHECK(cudaStreamSynchronize(stream));
    LOG_INFO("Qwen-Drive perception runner ready: %d cameras, %d pooling points", mConfig.numCameras,
        mConfig.maxVoxelPoints);
}

int64_t QwenDrivePerceptionRunner::getRequiredContextMemorySize() const noexcept
{
    int64_t const view = mViewEngine ? mViewEngine->getDeviceMemorySizeV2() : 0;
    int64_t const heads = mHeadsEngine ? mHeadsEngine->getDeviceMemorySizeV2() : 0;
    return std::max(view, heads);
}

bool QwenDrivePerceptionRunner::setContextMemory(rt::Tensor& sharedContextMemory)
{
    int64_t const requiredSize = getRequiredContextMemorySize();
    if (sharedContextMemory.getMemoryCapacity() < requiredSize)
    {
        LOG_ERROR("Shared context memory (%lld bytes) is smaller than the perception engines require (%lld bytes)",
            static_cast<long long>(sharedContextMemory.getMemoryCapacity()), static_cast<long long>(requiredSize));
        return false;
    }
    // Only one context is ever in flight, so both may claim the whole buffer.
    mViewContext->setDeviceMemoryV2(sharedContextMemory.rawPointer(), sharedContextMemory.getMemoryCapacity());
    mHeadsContext->setDeviceMemoryV2(sharedContextMemory.rawPointer(), sharedContextMemory.getMemoryCapacity());
    return true;
}

void QwenDrivePerceptionRunner::parseModelConfig(std::string const& configPath)
{
    std::ifstream configFile(configPath);
    ELLM_CHECK(configFile.is_open(), "Failed to open perception config: " + configPath);
    Json config;
    try
    {
        config = Json::parse(configFile);
        configFile.close();
        if (readString(config, "model_type") != "qwen_drive_perception")
        {
            throw std::runtime_error(
                "config.json describes a " + readString(config, "model_type") + " model, not qwen_drive_perception");
        }

        auto& geometry = mConfig.geometry;
        Json const det = config.at("det");
        Json const occ = config.at("occ");
        Json const map = config.at("map");
        geometry.detPcRange = readFloatArray<6>(det, "pc_range");
        geometry.detVoxelSize = readFloatArray<3>(det, "voxel_size");
        geometry.occPcRange = readFloatArray<6>(occ, "pc_range");
        geometry.occVoxelSize = readFloatArray<3>(occ, "voxel_size");
        geometry.nuplanOccPcRange = readFloatArray<6>(occ, "nuplan_pc_range");
        geometry.nuplanOccVoxelSize = readFloatArray<3>(occ, "nuplan_voxel_size");
        geometry.mapXbound = readDoubleArray<3>(map, "xbound");
        geometry.mapYbound = readDoubleArray<3>(map, "ybound");
        geometry.frustumRange = readFloatArray<6>(config, "frustum_range");
        geometry.frustumSize = readFloatArray<3>(config, "frustum_size");
        geometry.bevH = readElement(config, "bev_size", 0).get<int64_t>();
        geometry.bevW = readElement(config, "bev_size", 1).get<int64_t>();
        geometry.pointsInPillar = readInt(config, "points_in_pillar");
        geometry.occPillarH = readInt(config, "occ_pillar_h");
        geometry.scaCapacity = readInt(config, "sca_capacity");

        mConfig.numCameras = readInt(config, "num_cams");
        mConfig.maxVoxelPoints = readInt(config, "max_voxel_points");
        mConfig.scaCapacity = readInt(config, "sca_capacity");
        mConfig.detNumClasses = readInt(det, "num_classes");
        mConfig.detCodeSize = readInt(det, "code_size");
        mConfig.maxNumBoxes = readInt(det, "max_num_boxes");
        mConfig.occNumClasses = readInt(occ, "num_classes");
        mConfig.mapNumClasses = readInt(map, "num_classes");
        mConfig.postCenterRange = readFloatArray<6>(det, "post_center_range");
    }
    catch (Json::exception const& e)
    {
        throw std::runtime_error("Failed to read perception config " + configPath + ": " + e.what());
    }
}

void QwenDrivePerceptionRunner::applyEngineContract()
{
    auto& geometry = mConfig.geometry;
    nvinfer1::Dims const vit = staticShape(*mViewEngine, kImgVitFeats, "view_transform");
    nvinfer1::Dims const llm = staticShape(*mViewEngine, kImgLLMFeats, "view_transform");
    nvinfer1::Dims const coords = staticShape(*mViewEngine, kVoxelCoords, "view_transform");
    nvinfer1::Dims const ref2D = staticShape(*mHeadsEngine, kRef2D, "heads");
    nvinfer1::Dims const refCam = staticShape(*mHeadsEngine, kReferencePointsCam, "heads");
    nvinfer1::Dims const gather = staticShape(*mHeadsEngine, kScaGatherIndices, "heads");
    nvinfer1::Dims const occGrid = staticShape(*mHeadsEngine, kOccGrid, "heads");

    auto require = [](bool condition, std::string const& what) {
        if (!condition)
        {
            throw std::runtime_error("config.json and the engines disagree on " + what);
        }
    };
    require(vit.nbDims == 4 && llm.nbDims == 4 && coords.nbDims == 2 && ref2D.nbDims == 2 && refCam.nbDims == 4
            && gather.nbDims == 2 && occGrid.nbDims == 5,
        "the binding ranks");
    require(mConfig.numCameras == vit.d[0] && mConfig.numCameras == refCam.d[0], "the camera count");
    require(mConfig.maxVoxelPoints == coords.d[0] && coords.d[1] == 4, "the voxel pool capacity");
    require(mConfig.scaCapacity == gather.d[1], "the SpatialCrossAttention capacity");
    require(geometry.bevH * geometry.bevW == ref2D.d[0] && geometry.bevH * geometry.bevW == refCam.d[1],
        "the BEV query lattice");
    require(geometry.pointsInPillar == refCam.d[2], "the sampling depth per pillar");
    require(geometry.occPillarH == occGrid.d[1] && occGrid.d[4] == 3, "the occupancy pillar count");
    require(mConfig.detCodeSize == 10 && mConfig.occNumClasses <= 255 && mConfig.mapNumClasses <= 255,
        "the detection code layout");

    mConfig.vitGridHeight = vit.d[1];
    mConfig.vitGridWidth = vit.d[2];
    mConfig.llmGridHeight = llm.d[1];
    mConfig.llmGridWidth = llm.d[2];

    // The pooling capacity is the whole frustum grid, so an export whose frustum has fewer points either dropped
    // them by construction or was made for another rig.
    int64_t const frustumPoints
        = static_cast<int64_t>(
              perception::arangeF32(geometry.frustumRange[0], geometry.frustumRange[3], geometry.frustumSize[0]).size())
        * static_cast<int64_t>(
            perception::arangeF32(geometry.frustumRange[1], geometry.frustumRange[4], geometry.frustumSize[1]).size())
        * static_cast<int64_t>(
            perception::arangeF32(geometry.frustumRange[2], geometry.frustumRange[5], geometry.frustumSize[2]).size())
        * mConfig.numCameras;
    require(frustumPoints == mConfig.maxVoxelPoints, "the frustum grid size");
}

void QwenDrivePerceptionRunner::allocateEngine(nvinfer1::ICudaEngine& engine)
{
    for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
    {
        std::string const name{engine.getIOTensorName(i)};
        nvinfer1::Dims const dims = staticShape(engine, name, "perception");
        nvinfer1::DataType const type = engine.getTensorDataType(name.c_str());
        std::string const label = "QwenDrivePerceptionRunner::" + name;
        mDevice.try_emplace(name, rt::Coords(dims), rt::DeviceType::kGPU, type, label);
        if (!isEngineOutput(engine, name) || isDecodedOutput(name))
        {
            mHost.try_emplace(name, rt::Coords(dims), rt::DeviceType::kCPU, type, label);
        }
    }
}

bool QwenDrivePerceptionRunner::bindEngine(nvinfer1::IExecutionContext& context, nvinfer1::ICudaEngine& engine)
{
    bool status = true;
    for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
    {
        std::string const name{engine.getIOTensorName(i)};
        auto const buffer = mDevice.find(name);
        if (buffer == mDevice.end())
        {
            LOG_ERROR("Perception binding %s has no buffer", name.c_str());
            return false;
        }
        status = context.setTensorAddress(name.c_str(), buffer->second.rawPointer()) && status;
    }
    return status;
}

void QwenDrivePerceptionRunner::upload(std::string const& name)
{
    rt::Tensor const& host = mHost.at(name);
    rt::Tensor& device = mDevice.at(name);
    CUDA_CHECK(cudaMemcpyAsync(device.rawPointer(), host.rawPointer(), static_cast<size_t>(host.getMemoryCapacity()),
        cudaMemcpyHostToDevice, mStream));
}

void QwenDrivePerceptionRunner::ensureHiddenStage(int64_t elements)
{
    if (mHiddenStage.getMemoryCapacity() >= elements * 2)
    {
        return;
    }
    mHiddenStage = rt::Tensor(
        {elements}, rt::DeviceType::kCPU, nvinfer1::DataType::kHALF, "QwenDrivePerceptionRunner::mHiddenStage");
}

void QwenDrivePerceptionRunner::stageTap(rt::Tensor const& tap, std::string const& binding)
{
    rt::Tensor& mirror = mHost.at(binding);
    int64_t const elements = mirror.getShape().volume();
    if (tap.getShape().volume() != elements)
    {
        throw std::runtime_error(binding + ": tap carries " + std::to_string(tap.getShape().volume())
            + " values, the perception graph wants " + std::to_string(elements));
    }
    bool const half = tap.getDataType() == nvinfer1::DataType::kHALF;
    if (!half && tap.getDataType() != nvinfer1::DataType::kBF16)
    {
        throw std::runtime_error(
            binding + ": tap is " + getDataTypeString(tap.getDataType()) + ", expected FLOAT16 or BFLOAT16");
    }
    CUDA_CHECK(cudaMemcpyAsync(
        mirror.rawPointer(), tap.rawPointer(), static_cast<size_t>(elements * 2), cudaMemcpyDeviceToHost, mStream));
    CUDA_CHECK(cudaStreamSynchronize(mStream));
    if (half)
    {
        convertHalfToBfloat16(mirror.rawPointer(), elements);
    }
    if (binding == kImgVitFeats)
    {
        unblockVisionTap(mirror);
    }
}

void QwenDrivePerceptionRunner::unblockVisionTap(rt::Tensor& mirror)
{
    int32_t const gridH = mConfig.vitGridHeight;
    int32_t const gridW = mConfig.vitGridWidth;
    int32_t const merge = gridH / mConfig.llmGridHeight;
    int32_t const blocksW = gridW / merge;
    int64_t const dim = mirror.getTRTDims().d[3];
    int64_t const rowsPerCamera = static_cast<int64_t>(gridH) * gridW;
    int64_t const rows = static_cast<int64_t>(mConfig.numCameras) * rowsPerCamera;

    if (mVitStage.getMemoryCapacity() < rows * dim * 2)
    {
        mVitStage = rt::Tensor(
            {rows * dim}, rt::DeviceType::kCPU, nvinfer1::DataType::kHALF, "QwenDrivePerceptionRunner::mVitStage");
    }
    uint16_t const* source = static_cast<uint16_t const*>(mirror.rawPointer());
    uint16_t* destination = static_cast<uint16_t*>(mVitStage.rawPointer());
    for (int32_t cam = 0; cam < mConfig.numCameras; ++cam)
    {
        uint16_t const* camSource = source + cam * rowsPerCamera * dim;
        uint16_t* camDestination = destination + cam * rowsPerCamera * dim;
        for (int32_t blockH = 0; blockH < gridH / merge; ++blockH)
        {
            for (int32_t blockW = 0; blockW < blocksW; ++blockW)
            {
                for (int32_t i = 0; i < merge; ++i)
                {
                    for (int32_t j = 0; j < merge; ++j)
                    {
                        int64_t const from = (static_cast<int64_t>(blockH * blocksW + blockW) * merge + i) * merge + j;
                        int64_t const to = (blockH * merge + i) * gridW + blockW * merge + j;
                        std::memcpy(camDestination + to * dim, camSource + from * dim, static_cast<size_t>(dim * 2));
                    }
                }
            }
        }
    }
    std::memcpy(mirror.rawPointer(), mVitStage.rawPointer(), static_cast<size_t>(rows * dim * 2));
}

void QwenDrivePerceptionRunner::prepareInputs(perception::CameraCalibration const& calibration,
    perception::OccTarget target, rt::Tensor const& patchFeatures, rt::Tensor const& hiddenStates,
    std::vector<int64_t> const& imageTokenPositions)
{
    auto const& geometry = mConfig.geometry;
    perception::VoxelPoolInputs const voxel = perception::buildVoxelPoolInputs(geometry, calibration);
    if (static_cast<int64_t>(voxel.coords.size()) / 4 > mConfig.maxVoxelPoints)
    {
        throw std::runtime_error(std::to_string(voxel.coords.size() / 4) + " voxel pool points exceed the capacity of "
            + std::to_string(mConfig.maxVoxelPoints));
    }
    fillBinding(mHost.at(kVoxelCoords), kVoxelCoords, voxel.coords, true);
    fillBinding(mHost.at(kPointIndices), kPointIndices, voxel.pointIndices, true);
    fillBinding(mHost.at(kSortIndices), kSortIndices, voxel.sortIndices, true);
    fillBinding(mHost.at(kIntervalStarts), kIntervalStarts, voxel.intervalStarts, true);
    fillBinding(mHost.at(kIntervalLengths), kIntervalLengths, voxel.intervalLengths, true);

    perception::HeadsGeometry const heads = perception::buildHeadsGeometry(geometry, calibration, target);
    fillBinding(mHost.at(kRef2D), kRef2D, heads.references.ref2D, false);
    fillBinding(mHost.at(kReferencePointsCam), kReferencePointsCam, heads.projected.referencePointsCam, false);
    fillBinding(mHost.at(kScaGatherIndices), kScaGatherIndices, heads.sca.gatherIndices, false);
    fillBinding(mHost.at(kScaGatherMask), kScaGatherMask, heads.sca.gatherMask, false);
    fillBinding(mHost.at(kScaScatterIndices), kScaScatterIndices, heads.sca.scatterIndices, false);
    fillBinding(mHost.at(kScaNormalize), kScaNormalize, heads.sca.normalize, false);
    fillBinding(mHost.at(kOccGrid), kOccGrid, heads.occ.grid, false);
    fillBinding(mHost.at(kMapGrid), kMapGrid, heads.mapGrid, false);

    stageTap(patchFeatures, kImgVitFeats);

    // The merged image rows are a strided window of the LLM output, so one transfer covers all of them and the
    // rows are then placed in the (camera, row, column) order the view transform was exported with.
    int64_t const needed = mConfig.numImageTokens();
    if (static_cast<int64_t>(imageTokenPositions.size()) != needed)
    {
        throw std::runtime_error(std::to_string(imageTokenPositions.size()) + " image token positions, the rig needs "
            + std::to_string(needed));
    }
    nvinfer1::Dims const hiddenDims = hiddenStates.getTRTDims();
    if (hiddenDims.nbDims != 2)
    {
        throw std::runtime_error("hidden_states must be a [rows, hidden] matrix");
    }
    nvinfer1::Dims const llmBinding = mViewEngine->getTensorShape(kImgLLMFeats);
    if (hiddenDims.d[1] != llmBinding.d[3])
    {
        throw std::runtime_error("hidden_states has " + std::to_string(hiddenDims.d[1])
            + " columns, the LLM feature binding wants " + std::to_string(llmBinding.d[3]));
    }
    bool const half = hiddenStates.getDataType() == nvinfer1::DataType::kHALF;
    if (!half && hiddenStates.getDataType() != nvinfer1::DataType::kBF16)
    {
        throw std::runtime_error("hidden_states is " + std::string(getDataTypeString(hiddenStates.getDataType()))
            + ", expected FLOAT16 or BFLOAT16");
    }
    int64_t const hiddenSize = hiddenDims.d[1];
    auto const bounds = std::minmax_element(imageTokenPositions.begin(), imageTokenPositions.end());
    int64_t const first = *bounds.first;
    int64_t const last = *bounds.second;
    if (first < 0 || last >= hiddenDims.d[0])
    {
        throw std::runtime_error("image token positions span rows [" + std::to_string(first) + ", "
            + std::to_string(last) + "], outside the " + std::to_string(hiddenDims.d[0]) + " available rows");
    }
    int64_t const window = last - first + 1;
    ensureHiddenStage(window * hiddenSize);
    CUDA_CHECK(cudaMemcpyAsync(mHiddenStage.rawPointer(),
        static_cast<char const*>(hiddenStates.rawPointer()) + first * hiddenSize * 2,
        static_cast<size_t>(window * hiddenSize * 2), cudaMemcpyDeviceToHost, mStream));
    CUDA_CHECK(cudaStreamSynchronize(mStream));

    rt::Tensor& mirror = mHost.at(kImgLLMFeats);
    uint16_t* destination = static_cast<uint16_t*>(mirror.rawPointer());
    uint16_t const* source = static_cast<uint16_t const*>(mHiddenStage.rawPointer());
    for (int64_t row = 0; row < needed; ++row)
    {
        int64_t const origin = imageTokenPositions[static_cast<size_t>(row)] - first;
        std::memcpy(destination + row * hiddenSize, source + origin * hiddenSize, static_cast<size_t>(hiddenSize * 2));
    }
    if (half)
    {
        convertHalfToBfloat16(mirror.rawPointer(), needed * hiddenSize);
    }
}

void QwenDrivePerceptionRunner::decodeHeads(PerceptionOutput& output, perception::CameraCalibration const& calibration)
{
    output = PerceptionOutput{};
    nvinfer1::Dims const clsDims = mHost.at(kClsScores).getTRTDims();
    nvinfer1::Dims const bboxDims = mHost.at(kBBoxPreds).getTRTDims();
    if (clsDims.nbDims != 4 || clsDims.d[1] != 1 || bboxDims.nbDims != 4 || bboxDims.d[0] != clsDims.d[0]
        || bboxDims.d[2] != clsDims.d[2] || bboxDims.d[3] != mConfig.detCodeSize)
    {
        throw std::runtime_error("the detection head outputs do not have the [layers, 1, queries, code] layout");
    }
    int32_t const numQueries = clsDims.d[2];
    int32_t const numClasses = clsDims.d[3];
    int64_t const lastLayer = clsDims.d[0] - 1;
    uint16_t const* clsScores = static_cast<uint16_t const*>(mHost.at(kClsScores).rawPointer())
        + static_cast<size_t>(lastLayer * numQueries * numClasses);
    uint16_t const* bboxPreds = static_cast<uint16_t const*>(mHost.at(kBBoxPreds).rawPointer())
        + static_cast<size_t>(lastLayer * numQueries * mConfig.detCodeSize);

    std::array<float, 16> const ego2Lidar = perception::invertTransform(asTransform(calibration.lidar2Ego));
    output.detections = decodeDetections(clsScores, bboxPreds, numQueries, numClasses, mConfig.maxNumBoxes,
        mConfig.postCenterRange, mConfig.scoreThreshold, ego2Lidar);

    nvinfer1::Dims const occDims = mHost.at(kOccPred).getTRTDims();
    if (occDims.nbDims != 5 || occDims.d[0] != 1 || occDims.d[4] != mConfig.occNumClasses)
    {
        throw std::runtime_error("the occupancy head is not a [1, height, width, pillars, classes] volume");
    }
    output.occupancy = argmaxTrailingAxis(static_cast<uint16_t const*>(mHost.at(kOccPred).rawPointer()),
        occDims.d[1] * occDims.d[2] * occDims.d[3], occDims.d[4]);

    nvinfer1::Dims const segDims = mHost.at(kSegPreds).getTRTDims();
    if (segDims.nbDims != 4 || segDims.d[0] != 1 || segDims.d[1] != mConfig.mapNumClasses)
    {
        throw std::runtime_error("the map head is not a [1, classes, height, width] map");
    }
    output.mapHeight = segDims.d[2];
    output.mapWidth = segDims.d[3];
    output.semanticMap = argmaxClassAxis(
        static_cast<uint16_t const*>(mHost.at(kSegPreds).rawPointer()), segDims.d[1], segDims.d[2] * segDims.d[3]);
}

bool QwenDrivePerceptionRunner::infer(perception::CameraCalibration const& calibration, std::string const& datasetType,
    rt::Tensor const& patchFeatures, rt::Tensor const& hiddenStates, std::vector<int64_t> const& imageTokenPositions,
    PerceptionOutput& output)
{
    perception::OccTarget target;
    if (datasetType == "nuplan")
    {
        target = perception::OccTarget::kNuPlan;
    }
    else if (datasetType == "nuscenes")
    {
        target = perception::OccTarget::kNuScenes;
    }
    else
    {
        LOG_ERROR("Unsupported perception dataset type %s", datasetType.c_str());
        return false;
    }
    if (calibration.numCameras() != mConfig.numCameras)
    {
        LOG_ERROR("Calibration carries %lld cameras but the engines were built for %d",
            static_cast<long long>(calibration.numCameras()), mConfig.numCameras);
        return false;
    }

    // Perception runs between prefill and the first decode step, so without its own stage its cost would be
    // attributed to llm_generation.
    TIME_STAGE(metrics::StageNames::kPERCEPTION_INFERENCE, mStream);
    try
    {
        prepareInputs(calibration, target, patchFeatures, hiddenStates, imageTokenPositions);
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Qwen-Drive perception input preparation failed: %s", e.what());
        return false;
    }

    for (std::string const& name : stagedInputs())
    {
        upload(name);
    }
    if (!mViewContext->enqueueV3(mStream) || !mHeadsContext->enqueueV3(mStream))
    {
        LOG_ERROR("Qwen-Drive perception enqueueV3 failed");
        return false;
    }
    for (char const* name : {kClsScores, kBBoxPreds, kOccPred, kSegPreds})
    {
        rt::Tensor const& device = mDevice.at(name);
        CUDA_CHECK(cudaMemcpyAsync(mHost.at(name).rawPointer(), device.rawPointer(),
            static_cast<size_t>(device.getMemoryCapacity()), cudaMemcpyDeviceToHost, mStream));
    }
    CUDA_CHECK(cudaStreamSynchronize(mStream));

    try
    {
        decodeHeads(output, calibration);
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Qwen-Drive perception decoding failed: %s", e.what());
        return false;
    }
    return true;
}

} // namespace rt
} // namespace trt_edgellm
