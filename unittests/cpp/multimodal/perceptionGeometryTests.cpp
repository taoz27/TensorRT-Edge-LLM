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

/*!
 * \file
 * \brief Parity checks between the C++ perception geometry precompute and the Python reference.
 *
 * Goldens come from `unittests/resources/gen_perception_geometry_golden.py`, which runs
 * `tensorrt_edgellm/models/qwen_drive/perception_geometry.py` on a synthetic rig and on the frozen
 * checkpoint constants. Discrete outputs (voxel indices, rebatch tables, validity masks) must match exactly,
 * because one flipped entry changes what the engines sample. Continuous outputs are compared with a tolerance:
 * the reference inverts its camera matrices with float32 LAPACK while this port inverts in double and rounds
 * once, so projections and resampling windows can differ in the last ulps.
 */

#include "multimodal/perception/perceptionGeometry.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace trt_edgellm::rt::perception;

namespace
{
constexpr int32_t kI64 = 2;
constexpr int32_t kU8 = 3;

struct Golden
{
    int32_t dtype{0};
    std::vector<int64_t> dims;
    std::vector<uint8_t> bytes;

    int64_t elementSize() const noexcept
    {
        return dtype == kI64 ? 8 : (dtype == kU8 ? 1 : 4);
    }

    int64_t size() const noexcept
    {
        return static_cast<int64_t>(bytes.size()) / elementSize();
    }

    float f32(int64_t i) const
    {
        float value;
        std::memcpy(&value, bytes.data() + i * 4, sizeof(value));
        return value;
    }

    int64_t integer(int64_t i) const
    {
        if (dtype == kI64)
        {
            int64_t value;
            std::memcpy(&value, bytes.data() + i * 8, sizeof(value));
            return value;
        }
        if (dtype == kU8)
        {
            return bytes[static_cast<size_t>(i)];
        }
        int32_t value;
        std::memcpy(&value, bytes.data() + i * 4, sizeof(value));
        return value;
    }
};

class GoldenFile
{
public:
    explicit GoldenFile(std::string const& path)
    {
        std::ifstream file(path, std::ios::binary);
        mOpen = static_cast<bool>(file);
        if (!mOpen)
        {
            return;
        }
        char magic[6];
        file.read(magic, sizeof(magic));
        int32_t version = 0;
        int32_t count = 0;
        file.read(reinterpret_cast<char*>(&version), sizeof(version));
        file.read(reinterpret_cast<char*>(&count), sizeof(count));
        mValid = std::string(magic, sizeof(magic)) == "QDGEOM" && version == 1 && count > 0;
        for (int32_t t = 0; t < count && mValid; ++t)
        {
            int32_t nameLength = 0;
            file.read(reinterpret_cast<char*>(&nameLength), sizeof(nameLength));
            std::string name(static_cast<size_t>(nameLength), '\0');
            file.read(name.data(), nameLength);
            Golden entry;
            int32_t rank = 0;
            file.read(reinterpret_cast<char*>(&entry.dtype), sizeof(entry.dtype));
            file.read(reinterpret_cast<char*>(&rank), sizeof(rank));
            entry.dims.resize(static_cast<size_t>(rank));
            for (int32_t d = 0; d < rank; ++d)
            {
                file.read(reinterpret_cast<char*>(&entry.dims[static_cast<size_t>(d)]), sizeof(int64_t));
            }
            int64_t elements = 0;
            file.read(reinterpret_cast<char*>(&elements), sizeof(elements));
            entry.bytes.resize(static_cast<size_t>(elements * entry.elementSize()));
            file.read(reinterpret_cast<char*>(entry.bytes.data()), static_cast<std::streamsize>(entry.bytes.size()));
            mValid = mValid && file.good();
            mEntries.emplace(std::move(name), std::move(entry));
        }
    }

    bool isOpen() const noexcept
    {
        return mOpen;
    }

    bool isValid() const noexcept
    {
        return mValid;
    }

    bool has(std::string const& name) const
    {
        return mEntries.count(name) != 0;
    }

    Golden const& at(std::string const& name) const
    {
        return mEntries.at(name);
    }

    //! \brief First scalar of a one- or two-element size tensor.
    int64_t scalar(std::string const& name, int64_t index = 0) const
    {
        return at(name).integer(index);
    }

private:
    bool mOpen{false};
    bool mValid{false};
    std::map<std::string, Golden> mEntries;
};

//! \brief Column of a stacked (x, y, z) grid laid out as (z, y, x, components): axis 0 at component 0.
std::vector<float> gridXAxis(std::vector<float> const& grid, int64_t width)
{
    std::vector<float> axis(static_cast<size_t>(width));
    for (int64_t x = 0; x < width; ++x)
    {
        axis[static_cast<size_t>(x)] = grid[static_cast<size_t>(x) * 3];
    }
    return axis;
}

//! \brief Column of a stacked (x, y) grid laid out as (y, x, components): axis 0 at component 0.
std::vector<float> mapXAxis(std::vector<float> const& grid, int64_t width)
{
    std::vector<float> axis(static_cast<size_t>(width));
    for (int64_t x = 0; x < width; ++x)
    {
        axis[static_cast<size_t>(x)] = grid[static_cast<size_t>(x) * 2];
    }
    return axis;
}

class PerceptionGeometryTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        mGoldens = std::make_unique<GoldenFile>(
            std::string(PROJECT_ROOT_DIR) + "/unittests/resources/perception_geometry_golden.bin");
        ASSERT_TRUE(mGoldens->isOpen()) << "run unittests/resources/gen_perception_geometry_golden.py";
        ASSERT_TRUE(mGoldens->isValid()) << "unsupported golden version or truncated file";
    }

    void expectExactInts(std::string const& name, std::vector<int32_t> const& actual) const
    {
        ASSERT_TRUE(mGoldens->has(name)) << name;
        auto const& expected = mGoldens->at(name);
        ASSERT_EQ(expected.size(), static_cast<int64_t>(actual.size())) << name;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            ASSERT_EQ(expected.integer(static_cast<int64_t>(i)), actual[i]) << name << "[" << i << "]";
        }
    }

    void expectExactInts64(std::string const& name, std::vector<int64_t> const& actual) const
    {
        ASSERT_TRUE(mGoldens->has(name)) << name;
        auto const& expected = mGoldens->at(name);
        ASSERT_EQ(expected.size(), static_cast<int64_t>(actual.size())) << name;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            ASSERT_EQ(expected.integer(static_cast<int64_t>(i)), actual[i]) << name << "[" << i << "]";
        }
    }

    //! \brief Used where the reference output is bfloat16-quantized, so the comparison has no slack.
    void expectExactFloats(std::string const& name, std::vector<float> const& actual) const
    {
        ASSERT_TRUE(mGoldens->has(name)) << name;
        auto const& expected = mGoldens->at(name);
        ASSERT_EQ(expected.size(), static_cast<int64_t>(actual.size())) << name;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            ASSERT_EQ(expected.f32(static_cast<int64_t>(i)), actual[i])
                << name << "[" << i << "] golden=" << expected.f32(static_cast<int64_t>(i)) << " actual=" << actual[i];
        }
    }

    void expectCloseFloats(std::string const& name, std::vector<float> const& actual, double tolerance) const
    {
        ASSERT_TRUE(mGoldens->has(name)) << name;
        auto const& expected = mGoldens->at(name);
        ASSERT_EQ(expected.size(), static_cast<int64_t>(actual.size())) << name;
        double worst = 0.0;
        int64_t worstIndex = -1;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            float const reference = expected.f32(static_cast<int64_t>(i));
            double const diff = std::fabs(static_cast<double>(actual[i]) - static_cast<double>(reference));
            double const relative = diff / std::max(std::fabs(static_cast<double>(reference)), 1.0e-3);
            if (relative > worst)
            {
                worst = relative;
                worstIndex = static_cast<int64_t>(i);
            }
        }
        EXPECT_LT(worst, tolerance) << name << " worst relative diff " << worst << " at index " << worstIndex;
    }

    void expectMask(std::string const& name, std::vector<uint8_t> const& actual) const
    {
        ASSERT_TRUE(mGoldens->has(name)) << name;
        auto const& expected = mGoldens->at(name);
        ASSERT_EQ(expected.size(), static_cast<int64_t>(actual.size())) << name;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            ASSERT_EQ(expected.integer(static_cast<int64_t>(i)), actual[i]) << name << "[" << i << "]";
        }
    }

    std::unique_ptr<GoldenFile> mGoldens;
};

//! \brief The synthetic rig of gen_perception_geometry_golden.py.
GeometryConfig syntheticConfig()
{
    GeometryConfig cfg;
    cfg.detPcRange = {{-4.0F, -4.0F, -2.0F, 4.0F, 4.0F, 2.0F}};
    cfg.detVoxelSize = {{2.0F, 2.0F, 4.0F}};
    cfg.occPcRange = {{-2.0F, -2.0F, -1.0F, 2.0F, 2.0F, 1.0F}};
    cfg.occVoxelSize = {{1.0F, 1.0F, 1.0F}};
    cfg.nuplanOccPcRange = {{-3.0F, -3.0F, -1.5F, 3.0F, 3.0F, 1.5F}};
    cfg.nuplanOccVoxelSize = {{0.5F, 0.5F, 1.5F}};
    cfg.mapXbound = {{-1.0, 1.0, 0.25}};
    cfg.mapYbound = {{-0.5, 0.5, 0.25}};
    cfg.frustumRange = {{0.0F, 0.0F, 1.0F, 16.0F, 8.0F, 4.0F}};
    cfg.frustumSize = {{4.0F, 4.0F, 1.0F}};
    cfg.bevH = 4;
    cfg.bevW = 4;
    cfg.occPillarH = 2;
    cfg.pointsInPillar = 2;
    cfg.scaCapacity = 16;
    return cfg;
}

CameraCalibration syntheticCalibration()
{
    float const cameras[2][16]
        = {{0.0F, 4.0F, 0.0F, 8.0F, 0.0F, 0.0F, -4.0F, 4.0F, -1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F},
            {4.0F, 0.0F, 0.0F, 8.0F, 0.0F, 0.0F, -4.0F, 4.0F, 0.0F, -1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F}};
    float const ego[16]
        = {1.0F, 0.0F, 0.0F, 0.5F, 0.0F, 1.0F, 0.0F, -0.25F, 0.0F, 0.0F, 1.0F, 0.125F, 0.0F, 0.0F, 0.0F, 1.0F};
    CameraCalibration calibration;
    calibration.lidar2Img.assign(&cameras[0][0], &cameras[0][0] + 32);
    calibration.lidar2Ego.assign(ego, ego + 16);
    calibration.imageHeight = 8;
    calibration.imageWidth = 16;
    return calibration;
}

TEST_F(PerceptionGeometryTest, VoxelPoolTablesMatchReference)
{
    auto const inputs = buildVoxelPoolInputs(syntheticConfig(), syntheticCalibration());
    expectExactInts("syn/coords", inputs.coords);
    expectExactInts("syn/point_indices", inputs.pointIndices);
    expectExactInts("syn/sort_indices", inputs.sortIndices);
    expectExactInts("syn/interval_starts", inputs.intervalStarts);
    expectExactInts("syn/interval_lengths", inputs.intervalLengths);
    // Groups longer than one are the point of giving the synthetic voxel edge a coarse pitch.
    EXPECT_GT(*std::max_element(inputs.intervalLengths.begin(), inputs.intervalLengths.end()), 1);
}

TEST_F(PerceptionGeometryTest, ReferencePointsMatchReference)
{
    auto const refs = buildReferencePoints(syntheticConfig());
    expectExactFloats("syn/ref_2d", refs.ref2D);
    expectExactFloats("syn/ref_3d", refs.ref3D);
}

TEST_F(PerceptionGeometryTest, ProjectionAndMaskMatchReference)
{
    auto const cfg = syntheticConfig();
    auto const refs = buildReferencePoints(cfg);
    auto const projected = projectReferencePoints(cfg, syntheticCalibration(), refs.ref3D);
    expectCloseFloats("syn/reference_points_cam", projected.referencePointsCam, 1.0e-5);
    expectMask("syn/bev_mask", projected.bevMask);
}

TEST_F(PerceptionGeometryTest, ScaRebatchMatchesReference)
{
    auto const cfg = syntheticConfig();
    auto const refs = buildReferencePoints(cfg);
    auto const projected = projectReferencePoints(cfg, syntheticCalibration(), refs.ref3D);
    auto const tables = buildScaRebatch(cfg, projected);
    expectExactInts64("syn/sca_gather_indices", tables.gatherIndices);
    expectExactFloats("syn/sca_gather_mask", tables.gatherMask);
    expectExactInts64("syn/sca_scatter_indices", tables.scatterIndices);
    expectExactFloats("syn/sca_normalize", tables.normalize);
    expectExactInts("syn/sca_valid_counts", tables.validCounts);
    EXPECT_GT(tables.validCounts[0], 0);
    EXPECT_LT(tables.validCounts[0], cfg.scaCapacity);
}

TEST_F(PerceptionGeometryTest, ResamplingWindowsMatchReference)
{
    auto const cfg = syntheticConfig();
    auto const occ = buildOccGrid(cfg, OccTarget::kNuScenes);
    EXPECT_EQ(occ.height, mGoldens->scalar("syn/occ_size", 0));
    EXPECT_EQ(occ.width, mGoldens->scalar("syn/occ_size", 1));
    expectCloseFloats("syn/occ_grid", occ.grid, 1.0e-6);

    auto const nuplan = buildOccGrid(cfg, OccTarget::kNuPlan);
    EXPECT_EQ(nuplan.height, mGoldens->scalar("syn/nuplan_occ_size", 0));
    EXPECT_EQ(nuplan.width, mGoldens->scalar("syn/nuplan_occ_size", 1));
    expectCloseFloats("syn/nuplan_occ_grid", nuplan.grid, 1.0e-6);

    int64_t mapHeight = 0;
    int64_t mapWidth = 0;
    auto const mapGrid = buildMapGrid(cfg, mapHeight, mapWidth);
    EXPECT_EQ(mapHeight, mGoldens->scalar("syn/map_size", 0));
    EXPECT_EQ(mapWidth, mGoldens->scalar("syn/map_size", 1));
    expectCloseFloats("syn/map_grid", mapGrid, 1.0e-6);
}

TEST_F(PerceptionGeometryTest, HeadsGeometryRunsEveryStage)
{
    auto const cfg = syntheticConfig();
    auto const geometry = buildHeadsGeometry(cfg, syntheticCalibration(), OccTarget::kNuScenes);
    expectExactFloats("syn/ref_2d", geometry.references.ref2D);
    expectMask("syn/bev_mask", geometry.projected.bevMask);
    expectExactInts64("syn/sca_scatter_indices", geometry.sca.scatterIndices);
    expectCloseFloats("syn/occ_grid", geometry.occ.grid, 1.0e-6);
    expectCloseFloats("syn/map_grid", geometry.mapGrid, 1.0e-6);
}

TEST_F(PerceptionGeometryTest, FrozenConstantsMatchReference)
{
    GeometryConfig const cfg;
    int64_t mapHeight = 0;
    int64_t mapWidth = 0;

    // The query lattice is pure bfloat16 arithmetic, including torch's linspace accumulation.
    expectExactFloats("real/bf_linspace_bev", bfLinspace(0.5, static_cast<double>(cfg.bevW) - 0.5, cfg.bevW));
    double const pillarHeight = static_cast<double>(cfg.detPcRange[5]) - static_cast<double>(cfg.detPcRange[2]);
    expectExactFloats("real/bf_linspace_pillar", bfLinspace(0.5, pillarHeight - 0.5, cfg.pointsInPillar));

    auto const refs = buildReferencePoints(cfg);
    std::vector<float> axisX(static_cast<size_t>(cfg.bevW));
    std::vector<float> axisY(static_cast<size_t>(cfg.bevH));
    for (int64_t x = 0; x < cfg.bevW; ++x)
    {
        axisX[static_cast<size_t>(x)] = refs.ref2D[static_cast<size_t>(x) * 2];
    }
    for (int64_t y = 0; y < cfg.bevH; ++y)
    {
        axisY[static_cast<size_t>(y)] = refs.ref2D[static_cast<size_t>(y * cfg.bevW) * 2 + 1];
    }
    expectExactFloats("real/ref2d_axis_x", axisX);
    expectExactFloats("real/ref2d_axis_y", axisY);
    std::vector<float> axisZ(static_cast<size_t>(cfg.pointsInPillar));
    for (int64_t p = 0; p < cfg.pointsInPillar; ++p)
    {
        axisZ[static_cast<size_t>(p)] = refs.ref3D[static_cast<size_t>(p * cfg.bevH * cfg.bevW) * 3 + 2];
    }
    expectExactFloats("real/ref3d_axis_z", axisZ);

    auto const nuscenes = buildOccGrid(cfg, OccTarget::kNuScenes);
    EXPECT_EQ(nuscenes.height, mGoldens->scalar("real/occ_nuscenes_size", 0));
    EXPECT_EQ(nuscenes.width, mGoldens->scalar("real/occ_nuscenes_size", 1));
    expectCloseFloats("real/occ_nuscenes_axis_x", gridXAxis(nuscenes.grid, nuscenes.width), 1.0e-6);

    auto const nuplan = buildOccGrid(cfg, OccTarget::kNuPlan);
    EXPECT_EQ(nuplan.height, mGoldens->scalar("real/occ_nuplan_size", 0));
    EXPECT_EQ(nuplan.width, mGoldens->scalar("real/occ_nuplan_size", 1));
    expectCloseFloats("real/occ_nuplan_axis_x", gridXAxis(nuplan.grid, nuplan.width), 1.0e-6);

    auto const mapGrid = buildMapGrid(cfg, mapHeight, mapWidth);
    EXPECT_EQ(mapHeight, mGoldens->scalar("real/map_size", 0));
    EXPECT_EQ(mapWidth, mGoldens->scalar("real/map_size", 1));
    expectCloseFloats("real/map_axis_x", mapXAxis(mapGrid, mapWidth), 1.0e-6);
}

TEST_F(PerceptionGeometryTest, Bf16RoundingIsTiesToEven)
{
    EXPECT_EQ(roundToBf16(199.5F), 200.0F);
    EXPECT_EQ(roundToBf16(200.5F), 200.0F);
    EXPECT_EQ(roundToBf16(101.25F), 101.0F);
    EXPECT_EQ(roundToBf16(0.3F), 0.30078125F);
    EXPECT_EQ(roundToBf16(-199.5F), -200.0F);
}

TEST_F(PerceptionGeometryTest, ArangeUsesTorchEndpointCount)
{
    // ceil((8 - 0) / 4) values, so the endpoint stays out even when it divides evenly.
    auto const values = arangeF32(0.0F, 8.0F, 4.0F);
    ASSERT_EQ(values.size(), 2U);
    EXPECT_EQ(values[1], 4.0F);
    EXPECT_TRUE(arangeF32(1.0F, 1.0F, 0.5F).empty());
}

TEST_F(PerceptionGeometryTest, OverCapacityCameraRaises)
{
    auto const cfg = syntheticConfig();
    ProjectedReferences allValid;
    allValid.referencePointsCam.assign(static_cast<size_t>(2 * cfg.bevH * cfg.bevW * cfg.pointsInPillar * 2), 0.5F);
    allValid.bevMask.assign(static_cast<size_t>(2 * cfg.bevH * cfg.bevW * cfg.pointsInPillar), 1U);

    auto const tables = buildScaRebatch(cfg, allValid);
    EXPECT_EQ(tables.validCounts[0], cfg.bevH * cfg.bevW);

    GeometryConfig smallCapacity = cfg;
    smallCapacity.scaCapacity = cfg.bevH * cfg.bevW - 1;
    EXPECT_THROW(buildScaRebatch(smallCapacity, allValid), std::runtime_error);
}

TEST_F(PerceptionGeometryTest, MalformedCalibrationRaises)
{
    auto const cfg = syntheticConfig();
    auto calibration = syntheticCalibration();
    EXPECT_NO_THROW(buildVoxelPoolInputs(cfg, calibration));

    calibration.lidar2Ego.resize(15);
    EXPECT_THROW(buildVoxelPoolInputs(cfg, calibration), std::runtime_error);
    EXPECT_THROW(buildHeadsGeometry(cfg, calibration, OccTarget::kNuScenes), std::runtime_error);
}

} // namespace
