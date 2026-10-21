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

#include "multimodal/perception/perceptionGeometry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace trt_edgellm
{
namespace rt
{
namespace perception
{

namespace
{
//! \brief One 4x4 row-major camera transform.
using Mat4 = std::array<float, 16>;

void validateCalibration(CameraCalibration const& calibration)
{
    if (calibration.lidar2Ego.size() != 16 || calibration.lidar2Img.size() % 16 != 0 || calibration.numCameras() <= 0)
    {
        throw std::runtime_error(
            "Qwen-Drive perception calibration must be (numCameras, 4, 4) lidar2img plus one 4x4 lidar2ego");
    }
}

//! \brief Gauss-Jordan inverse of a 4x4 in double, rounded once to float32 per entry.
Mat4 invertMat4(Mat4 const& m)
{
    double a[4][8];
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            a[r][c] = m[static_cast<size_t>(r * 4 + c)];
            a[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; ++col)
    {
        int pivot = col;
        for (int r = col + 1; r < 4; ++r)
        {
            if (std::abs(a[r][col]) > std::abs(a[pivot][col]))
            {
                pivot = r;
            }
        }
        if (a[pivot][col] == 0.0)
        {
            throw std::runtime_error("Qwen-Drive perception calibration contains a singular camera matrix");
        }
        if (pivot != col)
        {
            for (int c = 0; c < 8; ++c)
            {
                std::swap(a[col][c], a[pivot][c]);
            }
        }
        double const scale = a[col][col];
        for (int c = 0; c < 8; ++c)
        {
            a[col][c] /= scale;
        }
        for (int r = 0; r < 4; ++r)
        {
            if (r == col)
            {
                continue;
            }
            double const factor = a[r][col];
            for (int c = 0; c < 8; ++c)
            {
                a[r][c] -= factor * a[col][c];
            }
        }
    }
    Mat4 inv;
    for (size_t r = 0; r < 4; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            inv[r * 4 + c] = static_cast<float>(a[r][c + 4]);
        }
    }
    return inv;
}

//! \brief float32 4x4 product, matching the contraction order of the reference matmul.
Mat4 multiplyMat4(Mat4 const& a, Mat4 const& b)
{
    Mat4 out{};
    for (size_t r = 0; r < 4; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            float acc = 0.0F;
            for (size_t k = 0; k < 4; ++k)
            {
                acc += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = acc;
        }
    }
    return out;
}

//! \brief float32 4-vector product.
std::array<float, 4> multiplyVec4(Mat4 const& m, std::array<float, 4> const& v)
{
    std::array<float, 4> out{};
    for (size_t r = 0; r < 4; ++r)
    {
        float acc = 0.0F;
        for (size_t k = 0; k < 4; ++k)
        {
            acc += m[r * 4 + k] * v[k];
        }
        out[r] = acc;
    }
    return out;
}

std::array<float, 4> projectPoint(Mat4 const& m, float u, float v, float depth)
{
    return multiplyVec4(m, {u * depth, v * depth, depth, 1.0F});
}

Mat4 roundMat4(Mat4 const& m)
{
    Mat4 out;
    std::transform(m.begin(), m.end(), out.begin(), roundToBf16);
    return out;
}

//! \brief np.nan_to_num on float32: NaN to zero, infinities to the finite extreme.
float nanToNum(float value)
{
    if (std::isnan(value))
    {
        return 0.0F;
    }
    if (value == std::numeric_limits<float>::infinity())
    {
        return std::numeric_limits<float>::max();
    }
    if (value == -std::numeric_limits<float>::infinity())
    {
        return -std::numeric_limits<float>::max();
    }
    return value;
}

//! \brief Python's round() into an int: ties to even.
int64_t roundToEven(double value)
{
    return static_cast<int64_t>(std::nearbyint(value));
}
} // namespace

std::vector<float> arangeF32(float start, float stop, float step)
{
    int64_t const count = std::max<int64_t>(static_cast<int64_t>(std::ceil((stop - start) / step)), 0);
    std::vector<float> values(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i)
    {
        values[static_cast<size_t>(i)] = start + static_cast<float>(i) * step;
    }
    return values;
}

float roundToBf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t const lsb = (bits >> 16U) & 1U;
    bits = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    float rounded;
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

std::vector<float> bfLinspace(double start, double stop, int64_t num)
{
    if (num <= 0)
    {
        return {};
    }
    if (num == 1)
    {
        return {roundToBf16(static_cast<float>(start == stop ? start : 0.0))};
    }
    float const first = roundToBf16(static_cast<float>(start));
    float const last = roundToBf16(static_cast<float>(stop));
    float const range = roundToBf16(last - first);
    float const step = roundToBf16(range / static_cast<float>(num - 1));
    int64_t const halfway = num / 2;
    std::vector<float> values(static_cast<size_t>(num));
    for (int64_t i = 0; i < num; ++i)
    {
        if (i < halfway)
        {
            values[static_cast<size_t>(i)] = roundToBf16(first + roundToBf16(step * static_cast<float>(i)));
        }
        else
        {
            values[static_cast<size_t>(i)] = roundToBf16(last - roundToBf16(step * static_cast<float>(num - i - 1)));
        }
    }
    return values;
}

std::vector<float> axisCenterCoords(
    double targetMin, double targetMax, double sourceMin, double sourceMax, int64_t sourceSize, int64_t targetSize)
{
    sourceSize = std::max<int64_t>(sourceSize, 1);
    targetSize = std::max<int64_t>(targetSize, 1);
    double const sourceStep = (sourceMax - sourceMin) / std::max(static_cast<double>(sourceSize), 1e-6);
    double const sourceCenter0 = sourceMin + 0.5 * sourceStep;
    double const targetStep = (targetMax - targetMin) / std::max(static_cast<double>(targetSize), 1e-6);
    std::vector<float> values(static_cast<size_t>(targetSize));
    for (int64_t i = 0; i < targetSize; ++i)
    {
        double const center = targetMin + (static_cast<double>(i) + 0.5) * targetStep;
        double const sourceIndex = (center - sourceCenter0) / std::max(sourceStep, 1e-6);
        double normalized = 0.0;
        if (sourceSize > 1)
        {
            normalized = 2.0 * sourceIndex / static_cast<double>(sourceSize - 1) - 1.0;
        }
        values[static_cast<size_t>(i)] = static_cast<float>(std::clamp(normalized, -1.0, 1.0));
    }
    return values;
}

std::array<float, 16> invertTransform(std::array<float, 16> const& transform)
{
    return invertMat4(transform);
}

VoxelPoolInputs buildVoxelPoolInputs(GeometryConfig const& cfg, CameraCalibration const& calibration)
{
    validateCalibration(calibration);
    int64_t const numCameras = calibration.numCameras();

    std::vector<float> const uAxis = arangeF32(cfg.frustumRange[0], cfg.frustumRange[3], cfg.frustumSize[0]);
    std::vector<float> const vAxis = arangeF32(cfg.frustumRange[1], cfg.frustumRange[4], cfg.frustumSize[1]);
    std::vector<float> const dAxis = arangeF32(cfg.frustumRange[2], cfg.frustumRange[5], cfg.frustumSize[2]);
    int64_t const width = static_cast<int64_t>(uAxis.size());
    int64_t const height = static_cast<int64_t>(vAxis.size());
    int64_t const depth = static_cast<int64_t>(dAxis.size());
    int64_t const pointsPerCamera = depth * height * width;

    // The UVTR voxel grid matches the detection one in x/y but splits the pillar axis into occPillarH slabs.
    float const voxelSizeZ = (cfg.detPcRange[5] - cfg.detPcRange[2]) / static_cast<float>(cfg.occPillarH);
    int64_t const xSize = cfg.bevW;
    int64_t const ySize = cfg.bevH;
    int64_t const zSize = cfg.occPillarH;

    std::vector<Mat4> invMatrices(static_cast<size_t>(numCameras));
    for (int64_t c = 0; c < numCameras; ++c)
    {
        Mat4 m;
        std::memcpy(m.data(), &calibration.lidar2Img[static_cast<size_t>(c) * 16], sizeof(m));
        invMatrices[static_cast<size_t>(c)] = invertMat4(m);
    }
    Mat4 ego;
    std::memcpy(ego.data(), calibration.lidar2Ego.data(), sizeof(ego));

    VoxelPoolInputs out;
    std::vector<int32_t> ranks;
    auto const total = pointsPerCamera * numCameras;
    out.coords.reserve(static_cast<size_t>(total) * 4);
    ranks.reserve(static_cast<size_t>(total));

    for (int64_t c = 0; c < numCameras; ++c)
    {
        auto const& inv = invMatrices[static_cast<size_t>(c)];
        for (int64_t d = 0; d < depth; ++d)
        {
            for (int64_t h = 0; h < height; ++h)
            {
                for (int64_t w = 0; w < width; ++w)
                {
                    auto const ray = projectPoint(inv, uAxis[static_cast<size_t>(w)], vAxis[static_cast<size_t>(h)],
                        dAxis[static_cast<size_t>(d)]);
                    auto const egoPoint = multiplyVec4(ego, ray);
                    // Truncation toward zero is what the trained model saw, so points a little below the range
                    // still land on slab 0 and pass the bounds check.
                    int32_t const x
                        = static_cast<int32_t>(std::trunc((egoPoint[0] - cfg.detPcRange[0]) / cfg.detVoxelSize[0]));
                    int32_t const y
                        = static_cast<int32_t>(std::trunc((egoPoint[1] - cfg.detPcRange[1]) / cfg.detVoxelSize[1]));
                    int32_t const z = static_cast<int32_t>(std::trunc((egoPoint[2] - cfg.detPcRange[2]) / voxelSizeZ));
                    if (x < 0 || x >= xSize || y < 0 || y >= ySize || z < 0 || z >= zSize)
                    {
                        continue;
                    }
                    int64_t const flat = ((c * depth + d) * height + h) * width + w;
                    out.pointIndices.push_back(static_cast<int32_t>(flat));
                    out.coords.insert(out.coords.end(), {0, x, y, z});
                    ranks.push_back(
                        static_cast<int32_t>(c * xSize * ySize * zSize + x * ySize * zSize + y * zSize + z));
                }
            }
        }
    }

    std::vector<int32_t> order(ranks.size());
    std::iota(order.begin(), order.end(), 0);
    // Only the group boundaries matter, so any stable sort of the ranks reproduces the reference.
    std::stable_sort(order.begin(), order.end(),
        [&ranks](int32_t a, int32_t b) { return ranks[static_cast<size_t>(a)] < ranks[static_cast<size_t>(b)]; });
    out.sortIndices = order;

    int32_t previous = 0;
    for (size_t i = 0; i < order.size(); ++i)
    {
        int32_t const rank = ranks[static_cast<size_t>(order[i])];
        if (i == 0 || rank != previous)
        {
            out.intervalStarts.push_back(static_cast<int32_t>(i));
        }
        previous = rank;
    }
    for (size_t s = 0; s < out.intervalStarts.size(); ++s)
    {
        int32_t const next
            = (s + 1 < out.intervalStarts.size()) ? out.intervalStarts[s + 1] : static_cast<int32_t>(order.size());
        out.intervalLengths.push_back(next - out.intervalStarts[s]);
    }
    return out;
}

ReferencePoints buildReferencePoints(GeometryConfig const& cfg)
{
    int64_t const numBev = cfg.bevH * cfg.bevW;
    std::vector<float> const xs = bfLinspace(0.5, static_cast<double>(cfg.bevW) - 0.5, cfg.bevW);
    std::vector<float> const ys = bfLinspace(0.5, static_cast<double>(cfg.bevH) - 0.5, cfg.bevH);
    // The pillar lattice is divided by the window height in bfloat16, as in the reference.
    double const pillarHeight = static_cast<double>(cfg.detPcRange[5]) - static_cast<double>(cfg.detPcRange[2]);
    std::vector<float> const zs = bfLinspace(0.5, pillarHeight - 0.5, cfg.pointsInPillar);
    float const pillarDivisor = static_cast<float>(pillarHeight);
    float const bevDivX = static_cast<float>(cfg.bevW);
    float const bevDivY = static_cast<float>(cfg.bevH);

    ReferencePoints refs;
    refs.ref2D.resize(static_cast<size_t>(numBev * 2));
    for (int64_t y = 0; y < cfg.bevH; ++y)
    {
        for (int64_t x = 0; x < cfg.bevW; ++x)
        {
            size_t const i = static_cast<size_t>(y * cfg.bevW + x) * 2;
            refs.ref2D[i] = roundToBf16(xs[static_cast<size_t>(x)] / bevDivX);
            refs.ref2D[i + 1] = roundToBf16(ys[static_cast<size_t>(y)] / bevDivY);
        }
    }

    refs.ref3D.resize(static_cast<size_t>(cfg.pointsInPillar * numBev * 3));
    for (int64_t p = 0; p < cfg.pointsInPillar; ++p)
    {
        float const z = roundToBf16(zs[static_cast<size_t>(p)] / pillarDivisor);
        for (int64_t y = 0; y < cfg.bevH; ++y)
        {
            for (int64_t x = 0; x < cfg.bevW; ++x)
            {
                size_t const i = static_cast<size_t>((p * numBev + y * cfg.bevW + x)) * 3;
                refs.ref3D[i] = roundToBf16(xs[static_cast<size_t>(x)] / bevDivX);
                refs.ref3D[i + 1] = roundToBf16(ys[static_cast<size_t>(y)] / bevDivY);
                refs.ref3D[i + 2] = z;
            }
        }
    }
    return refs;
}

ProjectedReferences projectReferencePoints(
    GeometryConfig const& cfg, CameraCalibration const& calibration, std::vector<float> const& ref3D)
{
    validateCalibration(calibration);
    int64_t const numCameras = calibration.numCameras();
    int64_t const numBev = cfg.bevH * cfg.bevW;
    int64_t const numPillars = cfg.pointsInPillar;
    if (ref3D.size() != static_cast<size_t>(numPillars * numBev * 3))
    {
        throw std::runtime_error("BEV reference points do not match the geometry configuration");
    }

    // Ego-frame meters to normalized BEV window coordinates, quantized to bfloat16 because the reference builds
    // both the calibration and the rescale through its bfloat16 model tensor.
    std::vector<float> points(ref3D);
    for (int64_t axis = 0; axis < 3; ++axis)
    {
        float const span = static_cast<float>(
            static_cast<double>(cfg.detPcRange[axis + 3]) - static_cast<double>(cfg.detPcRange[axis]));
        float const origin = cfg.detPcRange[axis];
        for (size_t i = static_cast<size_t>(axis); i < points.size(); i += 3)
        {
            points[i] = roundToBf16(roundToBf16(points[i] * span) + origin);
        }
    }

    Mat4 ego;
    std::memcpy(ego.data(), calibration.lidar2Ego.data(), sizeof(ego));
    Mat4 const invEgo = invertMat4(roundMat4(ego));

    float const imgH = static_cast<float>(calibration.imageHeight);
    float const imgW = static_cast<float>(calibration.imageWidth);

    ProjectedReferences projected;
    projected.referencePointsCam.assign(static_cast<size_t>(numCameras * numBev * numPillars * 2), 0.0F);
    projected.bevMask.assign(static_cast<size_t>(numCameras * numBev * numPillars), 0U);

    for (int64_t c = 0; c < numCameras; ++c)
    {
        Mat4 m;
        std::memcpy(m.data(), &calibration.lidar2Img[static_cast<size_t>(c) * 16], sizeof(m));
        Mat4 const camera = multiplyMat4(roundMat4(m), invEgo);
        for (int64_t q = 0; q < numBev; ++q)
        {
            for (int64_t p = 0; p < numPillars; ++p)
            {
                size_t const src = static_cast<size_t>((p * numBev + q) * 3);
                auto const out = multiplyVec4(camera, {points[src], points[src + 1], points[src + 2], 1.0F});
                float const depth = std::max(out[2], 1.0e-5F);
                float u = nanToNum(out[0] / depth / imgW);
                float v = nanToNum(out[1] / depth / imgH);
                bool const valid = (out[2] > 1.0e-5F) && (v > 0.0F) && (v < 1.0F) && (u > 0.0F) && (u < 1.0F);
                size_t const dst = static_cast<size_t>((c * numBev + q) * numPillars + p);
                projected.referencePointsCam[dst * 2] = u;
                projected.referencePointsCam[dst * 2 + 1] = v;
                projected.bevMask[dst] = valid ? 1U : 0U;
            }
        }
    }
    return projected;
}

ScaTables buildScaRebatch(GeometryConfig const& cfg, ProjectedReferences const& projected)
{
    int64_t const numCameras
        = static_cast<int64_t>(projected.bevMask.size()) / (cfg.bevH * cfg.bevW * cfg.pointsInPillar);
    int64_t const numBev = cfg.bevH * cfg.bevW;
    int64_t const capacity = cfg.scaCapacity;

    std::vector<uint8_t> anyPillar(static_cast<size_t>(numCameras * numBev), 0U);
    for (int64_t c = 0; c < numCameras; ++c)
    {
        for (int64_t q = 0; q < numBev; ++q)
        {
            for (int64_t p = 0; p < cfg.pointsInPillar; ++p)
            {
                anyPillar[static_cast<size_t>(c * numBev + q)]
                    |= projected.bevMask[static_cast<size_t>((c * numBev + q) * cfg.pointsInPillar + p)];
            }
        }
    }

    ScaTables tables;
    tables.validCounts.assign(static_cast<size_t>(numCameras), 0);
    int64_t maxCount = 0;
    for (int64_t c = 0; c < numCameras; ++c)
    {
        int64_t count = 0;
        for (int64_t q = 0; q < numBev; ++q)
        {
            count += anyPillar[static_cast<size_t>(c * numBev + q)] != 0U;
        }
        tables.validCounts[static_cast<size_t>(c)] = static_cast<int32_t>(count);
        maxCount = std::max(maxCount, count);
    }
    if (maxCount > capacity)
    {
        throw std::runtime_error("SpatialCrossAttention needs " + std::to_string(maxCount)
            + " query slots, beyond the export capacity " + std::to_string(capacity));
    }

    tables.gatherIndices.assign(static_cast<size_t>(numCameras * capacity), 0);
    tables.gatherMask.assign(static_cast<size_t>(numCameras * capacity), 0.0F);
    // Unseen queries scatter into the reserved all-zero row at index capacity.
    tables.scatterIndices.assign(static_cast<size_t>(numCameras * numBev), capacity);
    for (int64_t c = 0; c < numCameras; ++c)
    {
        int64_t slot = 0;
        for (int64_t q = 0; q < numBev; ++q)
        {
            if (anyPillar[static_cast<size_t>(c * numBev + q)] == 0U)
            {
                continue;
            }
            tables.gatherIndices[static_cast<size_t>(c * capacity + slot)] = q;
            tables.gatherMask[static_cast<size_t>(c * capacity + slot)] = 1.0F;
            tables.scatterIndices[static_cast<size_t>(c * numBev + q)] = slot;
            ++slot;
        }
    }

    tables.normalize.assign(static_cast<size_t>(numBev), 0.0F);
    for (int64_t q = 0; q < numBev; ++q)
    {
        int64_t count = 0;
        for (int64_t c = 0; c < numCameras; ++c)
        {
            count += anyPillar[static_cast<size_t>(c * numBev + q)] != 0U;
        }
        tables.normalize[static_cast<size_t>(q)] = static_cast<float>(std::max<int64_t>(count, 1));
    }
    return tables;
}

OccGrid buildOccGrid(GeometryConfig const& cfg, OccTarget target)
{
    auto const& pcRange = (target == OccTarget::kNuPlan) ? cfg.nuplanOccPcRange : cfg.occPcRange;
    auto const& voxelSize = (target == OccTarget::kNuPlan) ? cfg.nuplanOccVoxelSize : cfg.occVoxelSize;

    double const sx0 = cfg.detPcRange[0], sy0 = cfg.detPcRange[1], sz0 = cfg.detPcRange[2];
    double const sx1 = cfg.detPcRange[3], sy1 = cfg.detPcRange[4], sz1 = cfg.detPcRange[5];
    double const tx0 = pcRange[0], ty0 = pcRange[1], tz0 = pcRange[2];
    double const tx1 = pcRange[3], ty1 = pcRange[4], tz1 = pcRange[5];

    OccGrid occ;
    occ.width = std::max<int64_t>(roundToEven((tx1 - tx0) / std::max(static_cast<double>(voxelSize[0]), 1e-6)), 1);
    occ.height = std::max<int64_t>(roundToEven((ty1 - ty0) / std::max(static_cast<double>(voxelSize[1]), 1e-6)), 1);

    std::vector<float> const xs = axisCenterCoords(tx0, tx1, sx0, sx1, cfg.bevW, occ.width);
    std::vector<float> const ys = axisCenterCoords(ty0, ty1, sy0, sy1, cfg.bevH, occ.height);
    std::vector<float> const zs = axisCenterCoords(tz0, tz1, sz0, sz1, cfg.occPillarH, cfg.occPillarH);

    occ.grid.resize(static_cast<size_t>(cfg.occPillarH * occ.height * occ.width * 3));
    for (int64_t z = 0; z < cfg.occPillarH; ++z)
    {
        for (int64_t y = 0; y < occ.height; ++y)
        {
            for (int64_t x = 0; x < occ.width; ++x)
            {
                size_t const i = static_cast<size_t>((z * occ.height + y) * occ.width + x) * 3;
                occ.grid[i] = xs[static_cast<size_t>(x)];
                occ.grid[i + 1] = ys[static_cast<size_t>(y)];
                occ.grid[i + 2] = zs[static_cast<size_t>(z)];
            }
        }
    }
    return occ;
}

std::vector<float> buildMapGrid(GeometryConfig const& cfg, int64_t& mapHeight, int64_t& mapWidth)
{
    double const dx = cfg.mapXbound[2];
    double const dy = cfg.mapYbound[2];
    // Normalized by the detection BEV half-extent rather than by the grid size, as the released weights were
    // trained with.
    double const scaleX = -static_cast<double>(cfg.detPcRange[0] + cfg.detVoxelSize[0] / 2.0F);
    double const scaleY = -static_cast<double>(cfg.detPcRange[1] + cfg.detVoxelSize[1] / 2.0F);

    std::vector<float> normX = arangeF32(
        static_cast<float>(cfg.mapXbound[0] + dx / 2.0), static_cast<float>(cfg.mapXbound[1]), static_cast<float>(dx));
    std::vector<float> normY = arangeF32(
        static_cast<float>(cfg.mapYbound[0] + dy / 2.0), static_cast<float>(cfg.mapYbound[1]), static_cast<float>(dy));
    float const scaleXf = static_cast<float>(scaleX);
    float const scaleYf = static_cast<float>(scaleY);
    for (float& value : normX)
    {
        value /= scaleXf;
    }
    for (float& value : normY)
    {
        value /= scaleYf;
    }

    mapWidth = static_cast<int64_t>(normX.size());
    mapHeight = static_cast<int64_t>(normY.size());
    std::vector<float> grid(static_cast<size_t>(mapHeight * mapWidth * 2));
    for (int64_t y = 0; y < mapHeight; ++y)
    {
        for (int64_t x = 0; x < mapWidth; ++x)
        {
            size_t const i = static_cast<size_t>(y * mapWidth + x) * 2;
            grid[i] = normX[static_cast<size_t>(x)];
            grid[i + 1] = normY[static_cast<size_t>(y)];
        }
    }
    return grid;
}

HeadsGeometry buildHeadsGeometry(GeometryConfig const& cfg, CameraCalibration const& calibration, OccTarget target)
{
    HeadsGeometry geometry;
    geometry.references = buildReferencePoints(cfg);
    geometry.projected = projectReferencePoints(cfg, calibration, geometry.references.ref3D);
    geometry.sca = buildScaRebatch(cfg, geometry.projected);
    geometry.occ = buildOccGrid(cfg, target);
    geometry.mapGrid = buildMapGrid(cfg, geometry.mapHeight, geometry.mapWidth);
    return geometry;
}

} // namespace perception
} // namespace rt
} // namespace trt_edgellm
