# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Structural contract of the Qwen-Drive BEV perception modeling tree.

The head is a from-scratch transcription, so the failures worth catching on a
laptop are the ones that stay silent at runtime: a checkpoint tensor name that no
longer matches the released namespace, the fixed-capacity rebatch computing
something other than the ``topk``/``scatter_add`` it replaces, a residual taken
from the wrong side of a norm, and a sampling layout that disagrees with the host
precompute. Agreement with the released model on real frames needs the reference
source tree, a GPU and the checkpoint, so it is checked outside the repo.
"""

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tensorrt_edgellm.config import PerceptionConfig
from tensorrt_edgellm.models.ops import voxel_pool
from tensorrt_edgellm.models.qwen_drive import perception_geometry as geo
from tensorrt_edgellm.models.qwen_drive.modeling_qwen_drive_perception import (
    GEOMETRY_FIELDS, HEADS_FEATURE_INPUT_NAMES, PERCEPTION_INPUT_NAMES,
    VIEW_INPUT_NAMES, BEVFormerLayer, PerceptionEngine,
    PerceptionGeometryInputs, PerceptionHeadsEngine,
    PerceptionViewTransformEngine, QwenDrivePerception, SpatialCrossAttention,
    _Fp32ConvTranspose2d, _Fp32Upsample, _GlobalMeanPool2d,
    build_geometry_inputs, build_qwen_drive_perception,
    build_voxel_index_inputs, dummy_geometry_inputs, ms_deformable_attn,
    offset_normalizer, sca_spatial_shapes)

# Tensor count of the released ``bev_modeling.*`` namespace: the strict load is only
# an audit while both sides keep reporting the same number.
CHECKPOINT_KEYS = 827

# A pinhole camera 10 m under the ego origin on the 896x512 input the head was
# trained with, so a third of the BEV lands inside its frustum.
_INTRINSIC = np.array([[500.0, 0.0, 448.0, 0.0], [0.0, 500.0, 256.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                      dtype=np.float32)
_EGO2CAM = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 10.0], [0.0, 0.0, 0.0, 1.0]],
                    dtype=np.float32)
LIDAR2IMG = np.stack([_INTRINSIC @ _EGO2CAM] * 2)
LIDAR2EGO = np.tile(np.eye(4, dtype=np.float32)[None], (2, 1, 1))
IMAGE_SHAPE = [(512, 896), (512, 896)]


@pytest.fixture(scope="module")
def perception() -> QwenDrivePerception:
    return QwenDrivePerception(PerceptionConfig())


def _small_cfg(**over):
    """A head small enough to build per test, with ranges that still tile the BEV."""
    cfg = PerceptionConfig(
        embed_dim=16,
        occ_pillar_h=4,
        ffn_channels=32,
        llm_dim=32,
        vit_dim=24,
        occ_dim=4,
        num_heads=4,
        bev_h=4,
        bev_w=4,
        num_query=3,
        max_num_boxes=2,
        det_pc_range=[-4.0, -4.0, -1.0, 4.0, 4.0, 3.0],
        det_voxel_size=[2.0, 2.0, 4.0],
        occ_pc_range=[-4.0, -4.0, -1.0, 4.0, 4.0, 3.0],
        occ_voxel_size=[2.0, 2.0, 4.0],
        nuplan_occ_pc_range=[-4.0, -4.0, -1.0, 4.0, 4.0, 3.0],
        nuplan_occ_voxel_size=[2.0, 2.0, 4.0],
        heads=["det"])
    return dataclasses.replace(cfg, **over)


def test_namespace_matches_the_released_checkpoint(perception):
    keys = sorted(perception.state_dict())
    assert len(keys) == CHECKPOINT_KEYS
    assert all(key.startswith("bev_modeling.") for key in keys)
    # Spellings the checkpoint carries from mmcv/mmdet rather than from torch: a
    # rename here loses the tensor at load time, it does not fail to build.
    for name in (
            "bev_modeling.head.transformer.encoder.layers.0.ffns.0.layers.0.0.weight",
            "bev_modeling.head.transformer.encoder.layers.0.attentions.1.deformable_attention.value_proj.weight",
            "bev_modeling.head.transformer.decoder.layers.0.attentions.1.sampling_offsets.weight",
            "bev_modeling.head.transformer.occ_decoder.bottleneck.blocks.0.conv1.weight",
            "bev_modeling.adaptor.stages.0.0.weight",
            "bev_modeling.view_trans.conv_layer.0.0.weight",
            "bev_modeling.depth_net.depth_conv.0.gn1.weight",
    ):
        assert name in keys, name


def test_builder_loads_strictly_and_audits_the_subset(perception):
    weights = perception.state_dict()
    assert isinstance(
        build_qwen_drive_perception(PerceptionConfig(), weights,
                                    torch.float32), QwenDrivePerception)

    with pytest.raises(RuntimeError):
        dropped = dict(weights)
        dropped.pop(
            "bev_modeling.head.transformer.encoder.layers.3.norms.1.weight")
        build_qwen_drive_perception(PerceptionConfig(), dropped, torch.float32)

    with pytest.raises(ValueError, match="contains no 'bev_modeling"):
        build_qwen_drive_perception(PerceptionConfig(),
                                    {"vlm.lm_head.weight": torch.zeros(1)},
                                    torch.float32)


def _dummy_geometry(num_cams: int = 2, num_query: int = 6, capacity: int = 4):
    """A geometry record whose values the replaced modules never read."""
    cfg = PerceptionConfig()
    return PerceptionGeometryInputs(
        ref_2d=torch.zeros(num_query, 2),
        reference_points_cam=torch.zeros(num_cams, num_query,
                                         cfg.points_in_pillar, 2),
        sca_gather_indices=torch.zeros(num_cams, capacity, dtype=torch.long),
        sca_gather_mask=torch.zeros(num_cams, capacity),
        sca_scatter_indices=torch.zeros(num_cams, num_query, dtype=torch.long),
        sca_normalize=torch.ones(num_query),
        occ_grid=torch.zeros(1, cfg.occ_pillar_h, 1, 1, 3),
        map_grid=torch.zeros(1, 1, 2),
    )


class _PassThrough(nn.Module):
    """Records the tensor each module is handed and returns it unchanged."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, query, *args, **kwargs):
        self.calls.append((query, args, kwargs))
        return query


def test_layer_hands_each_module_its_own_input():
    """Post-norm execution: the residual a module adds is its own input, never the
    pre-norm tensor. Threading ``identity`` across a norm makes the cross-attention
    and FFN residuals shift by the whole norm output."""
    layer = BEVFormerLayer(_small_cfg()).eval()
    attentions = [_PassThrough(), _PassThrough()]
    ffn = _PassThrough()
    layer.attentions = nn.ModuleList(attentions)
    layer.ffns = nn.ModuleList([ffn])

    query = torch.randn(1, 6, 16)
    out = layer(query,
                None,
                None,
                bev_pos=torch.randn(1, 6, 16),
                ref_2d=torch.rand(1, 6, 1, 2),
                geometry=_dummy_geometry(num_query=6))

    # The order argument is the mmcv pre-norm hook; it must stay unset here, and no
    # module may receive the layer input as a residual.
    for module in attentions + [ffn]:
        assert len(module.calls) == 1
        _, args, kwargs = module.calls[0]
        assert "identity" not in kwargs and "residual" not in kwargs
        assert all(value is None for value in args)

    after_first_norm = layer.norms[0](query)
    after_second_norm = layer.norms[1](after_first_norm)
    assert torch.equal(attentions[0].calls[0][0], query)
    assert torch.equal(attentions[1].calls[0][0], after_first_norm)
    assert torch.equal(ffn.calls[0][0], after_second_norm)
    assert torch.allclose(out, layer.norms[2](after_second_norm))


class _RowOnlyAttention(nn.Module):
    """Deformable attention whose output depends only on its own rebatched row.

    That makes the two rebatch orders directly comparable: any difference left in
    the sum over cameras is a rebatch bug, not a sampling one.
    """

    def forward(self,
                query=None,
                key=None,
                value=None,
                reference_points=None,
                spatial_shapes=None):
        return query * 0.25 + reference_points.sum(dim=(-1, -2))[..., None]


def test_static_capacity_rebatch_equals_the_reference_scatter_add():
    cfg = _small_cfg()
    num_cams, num_query, pillars, capacity = 2, 7, cfg.points_in_pillar, 6
    rng = np.random.RandomState(1)
    bev_mask = rng.rand(num_cams, num_query, pillars) > 0.4
    # One query invisible to each camera, so the padding paths are exercised.
    bev_mask[0, 0] = False
    bev_mask[1, -1] = False
    tables = geo.build_sca_rebatch(bev_mask, capacity=capacity)

    sca = SpatialCrossAttention(cfg).eval()
    sca.deformable_attention = _RowOnlyAttention()

    torch.manual_seed(0)
    query = torch.randn(1, num_query, cfg.embed_dim)
    value = torch.randn(num_cams, 4, 1, cfg.embed_dim)
    reference_points_cam = torch.rand(num_cams, num_query, pillars, 2)
    ours = sca(query,
               value,
               value,
               reference_points_cam=reference_points_cam,
               gather_indices=torch.as_tensor(tables["gather_indices"]).long(),
               gather_mask=torch.as_tensor(tables["gather_mask"]),
               scatter_indices=torch.as_tensor(
                   tables["scatter_indices"]).long(),
               normalize=torch.as_tensor(tables["normalize"]),
               spatial_shapes=((2, 2), ))

    # The reference rebatch: ``topk`` of the mask picks the rows, the answers are
    # scattered back by query index and averaged over the cameras that saw it.
    # Rows are taken in descending order here, which is a legal topk tie-break and
    # is deliberately not the host gather order.
    mask_any = torch.from_numpy(bev_mask).any(axis=-1)
    valid = [
        torch.from_numpy(np.flip(np.flatnonzero(mask_any[c].numpy())).copy())
        for c in range(num_cams)
    ]
    max_len = max(int(len(rows)) for rows in valid)
    rebatch_indices = torch.zeros(num_cams, max_len, dtype=torch.long)
    for camera, rows in enumerate(valid):
        rebatch_indices[camera, :len(rows)] = rows
    gathered = query[0].expand(num_cams, num_query, -1).gather(
        1, rebatch_indices[:, :, None].expand(num_cams, max_len,
                                              cfg.embed_dim))
    references = reference_points_cam.gather(
        1, rebatch_indices[:, :, None, None].expand(num_cams, max_len, pillars,
                                                    2))
    attended = _RowOnlyAttention()(query=gathered, reference_points=references)
    lengths = torch.tensor([len(rows) for rows in valid])[:, None, None]
    attended = attended * (torch.arange(max_len)[None, :, None] < lengths)
    slots = torch.zeros(num_query, cfg.embed_dim)
    slots.scatter_add_(
        0,
        rebatch_indices.reshape(-1, 1).expand(-1, cfg.embed_dim),
        attended.reshape(num_cams * max_len, -1))
    count = mask_any.sum(dim=0).clamp(min=1).to(slots.dtype)
    reference = sca.output_proj(slots / count[:, None])[None] + query

    assert torch.allclose(ours, reference, atol=1e-6)


def test_deformable_attention_samples_and_returns_the_value_dtype():
    value = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).view(1, 4, 1, 1)
    locations = torch.full((1, 1, 1, 1, 1, 2), 0.5)
    weights = torch.ones(1, 1, 1, 1, 1)
    out = ms_deformable_attn(value, ((2, 2), ), locations, weights)
    assert out.shape == (1, 1, 1)
    assert torch.allclose(out, value.mean().expand_as(out),
                          atol=1e-6), "the centre averages the level"

    bf16 = ms_deformable_attn(value.bfloat16(), ((2, 2), ),
                              locations.bfloat16(), weights.bfloat16())
    assert bf16.dtype == torch.bfloat16
    assert torch.allclose(
        bf16.float(), out,
        atol=0.02), "bfloat16 locations must still reach the fp32 sampler"


def test_offset_normalizer_is_the_integral_width_height_pair():
    normalizer = offset_normalizer(((64, 112), (32, 56)), "cpu")
    assert normalizer.dtype == torch.long
    assert normalizer.tolist() == [[112, 64], [56, 32]]


def test_sca_levels_agree_with_the_host_geometry():
    assert [list(level) for level in sca_spatial_shapes(PerceptionConfig())
            ] == geo.SCA_SPATIAL_SHAPES.tolist()


def test_geometry_inputs_are_the_documented_contract():
    cfg = PerceptionConfig(num_cams=2)
    geometry = build_geometry_inputs(cfg, LIDAR2IMG, LIDAR2EGO, IMAGE_SHAPE,
                                     "nuplan")
    num_bev = cfg.bev_h * cfg.bev_w
    assert geometry.ref_2d.shape == (num_bev, 2)
    assert geometry.reference_points_cam.shape == (2, num_bev,
                                                   cfg.points_in_pillar, 2)
    assert geometry.sca_gather_indices.shape == (2, cfg.sca_capacity)
    assert geometry.sca_gather_mask.shape == (2, cfg.sca_capacity)
    assert geometry.sca_scatter_indices.shape == (2, num_bev)
    assert geometry.sca_normalize.shape == (num_bev, )
    assert geometry.occ_grid.shape == (1, cfg.occ_pillar_h, cfg.bev_h,
                                       cfg.bev_w, 3)
    assert geometry.map_grid.shape[-1] == 2

    assert geometry.sca_gather_indices.dtype == torch.int64
    assert geometry.sca_scatter_indices.dtype == torch.int64
    assert all(tensor.dtype == torch.float32
               for tensor in (geometry.ref_2d, geometry.reference_points_cam,
                              geometry.sca_gather_mask, geometry.sca_normalize,
                              geometry.occ_grid, geometry.map_grid))

    # The scatter table reads the gathered rows back out, and its absent entries all
    # point at the reserved zero row appended after the capacity.
    gather, scatter = np.asarray(geometry.sca_gather_indices), np.asarray(
        geometry.sca_scatter_indices)
    for camera in range(2):
        rows = np.flatnonzero(scatter[camera] != cfg.sca_capacity)
        assert np.array_equal(gather[camera, :len(rows)], rows)
        assert np.array_equal(scatter[camera, rows], np.arange(len(rows)))
    assert np.array_equal(
        geometry.sca_normalize.numpy(),
        np.clip((scatter != cfg.sca_capacity).sum(axis=0), 1,
                None).astype(np.float32))

    # A near-camera rig leaves thousands of BEV queries visible, which is what the
    # static capacity bounds; past it the gather list would silently truncate.
    with pytest.raises(ValueError, match="beyond the export capacity"):
        build_geometry_inputs(PerceptionConfig(num_cams=2, sca_capacity=8),
                              LIDAR2IMG, LIDAR2EGO, IMAGE_SHAPE, "nuplan")


def test_voxel_index_inputs_pad_to_the_export_capacity():
    """The pooling engine is a static graph, so every array is padded to the
    frustum ceiling and the interval table alone marks the real rows."""
    cfg = PerceptionConfig(num_cams=2)
    arrays = build_voxel_index_inputs(cfg, LIDAR2IMG, LIDAR2EGO)
    coords, point_indices, sort_indices, interval_starts, interval_lengths = arrays
    assert all(tensor.dtype == torch.int32 for tensor in arrays)
    assert coords.ndim == 2 and coords.shape[1] == 4
    assert coords.shape[0] == cfg.max_voxel_points
    for tensor in (point_indices, sort_indices, interval_starts,
                   interval_lengths):
        assert tensor.shape == (cfg.max_voxel_points, )

    real_points = int(interval_lengths.sum())
    assert 0 < real_points < coords.shape[
        0], "the rig leaves padding at the tail"
    assert coords[real_points:].eq(0).all()
    assert point_indices[real_points:].eq(0).all()
    real_intervals = int((interval_lengths > 0).sum())
    assert interval_starts[real_intervals:].eq(0).all()
    assert coords[:real_points, 0].eq(0).all(), \
        "one sweep keeps the batch slot at zero"


def test_voxel_pool_accumulates_cameras_into_one_volume():
    """Pin the eager pooling the plugin gets measured against: the flat
    (batch, camera, depth, pixel) index layout and the cross-camera sum."""
    cams, channels, bins, height, width = 2, 3, 2, 1, 2
    plane = height * width
    slab = bins * plane
    feats = torch.arange(cams * channels * plane, dtype=torch.float32)
    feats = feats.reshape(cams, channels, height, width)
    depth = torch.full((cams, bins, height, width), 0.5)

    # Two camera points share voxel (0, 0, 1, 0); one owns (0, 0, 0, 0) alone,
    # and voxel (0, 0, 2, 0) receives nothing.
    points = [
        0 * slab + 1 * plane + 1, 1 * slab + 0 * plane + 1,
        1 * slab + 0 * plane + 0
    ]
    point_indices = torch.tensor(points, dtype=torch.int32)
    coords = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
                          dtype=torch.int32)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    lengths = torch.tensor([2, 1], dtype=torch.int32)

    volume = voxel_pool(feats, depth, coords, point_indices, point_indices,
                        starts, lengths, cams, 1, 3, 1)
    assert volume.shape == (1, channels, 1, 3, 1)
    assert volume.dtype == torch.float32
    shared = 0.5 * (feats[0, :, 0, 1] + feats[1, :, 0, 1])
    assert torch.allclose(volume[0, :, 0, 1, 0], shared)
    assert torch.allclose(volume[0, :, 0, 0, 0], 0.5 * feats[1, :, 0, 0])
    assert volume[0, :, 0, 2, 0].eq(0).all(), "an untouched voxel stays zero"


def test_voxel_pool_ignores_padded_rows():
    """The engine graph is static, so the host pads the index arrays and only the
    interval table says where the real points stop."""
    cams, channels, bins, height, width = 2, 3, 2, 1, 2
    plane = height * width
    slab = bins * plane
    feats = torch.arange(cams * channels * plane, dtype=torch.float32)
    feats = feats.reshape(cams, channels, height, width)
    depth = torch.full((cams, bins, height, width), 0.5)

    capacity = 8
    real = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
                        dtype=torch.int32)
    coords = torch.cat([real, torch.zeros(capacity - 3, 4, dtype=torch.int32)])
    # The padding rows point at image 0, and the two real intervals stop before
    # them: 2 points in voxel (0, 0, 1, 0) and 1 in (0, 0, 0, 0).
    points = [
        0 * slab + 1 * plane + 1, 1 * slab + 0 * plane + 1,
        1 * slab + 0 * plane + 0
    ]
    indices = torch.tensor(points + [0] * (capacity - 3), dtype=torch.int32)
    starts = torch.tensor([0, 2] + [0] * (capacity - 2), dtype=torch.int32)
    lengths = torch.tensor([2, 1] + [0] * (capacity - 2), dtype=torch.int32)

    volume = voxel_pool(feats, depth, coords, indices, indices, starts,
                        lengths, cams, 1, 3, 1)
    assert coords.shape[0] == capacity and int(lengths.sum()) == 3
    assert volume.shape == (1, channels, 1, 3, 1)
    assert torch.allclose(volume[0, :, 0, 1, 0],
                          0.5 * (feats[0, :, 0, 1] + feats[1, :, 0, 1]))
    assert torch.allclose(volume[0, :, 0, 0, 0], 0.5 * feats[1, :, 0, 0])
    assert volume[0, :, 0, 2, 0].eq(0).all()


def test_engines_export_flat_static_bindings(perception):
    """The engine entry points take flat tensors -- the calibration dataclass is
    unpacked -- and every binding is static, which is what lets the TRT builder
    skip optimization profiles."""
    cfg = PerceptionConfig()
    model = perception.bev_modeling

    heads = PerceptionHeadsEngine(model)
    args, names, outputs, dynamic = heads.get_onnx_export_args(
        dummy_geometry_inputs(cfg), "cpu", torch.float32)
    assert names == list(HEADS_FEATURE_INPUT_NAMES) + list(GEOMETRY_FIELDS)
    # One ``*inputs`` slot, so the per-argument specs nest inside it.
    (per_argument, ) = dynamic
    assert len(args) == len(names) == len(per_argument)
    assert all(entry is None for entry in per_argument)
    assert outputs == [
        "bev_embed", "all_cls_scores", "all_bbox_preds", "occ_pred",
        "seg_preds"
    ]
    levels = sca_spatial_shapes(cfg)
    assert [tuple(tensor.shape[3:])
            for tensor in args[:4]] == [tuple(shape) for shape in levels]

    view = PerceptionViewTransformEngine(model)
    args, names, outputs, dynamic = view.get_onnx_export_args(
        "cpu", torch.float32)
    assert names == list(VIEW_INPUT_NAMES)
    assert all(entry is None for entry in dynamic)
    assert outputs == [
        f"feat_level{i}" for i in range(cfg.num_feature_levels)
    ] + ["uvtr_occ_feat", "uvtr_bev_feat"]
    assert args[2].shape == (cfg.max_voxel_points, 4)
    assert args[2].dtype == torch.int32

    fused = PerceptionEngine(model)
    args, names, outputs, dynamic = fused.get_onnx_export_args(
        dummy_geometry_inputs(cfg), "cpu", torch.float32)
    assert names == list(PERCEPTION_INPUT_NAMES)
    (per_argument, ) = dynamic
    assert len(args) == len(names) == len(per_argument)
    assert all(entry is None for entry in per_argument)
    # The inter-engine feature tensors are internal to the fused graph.
    assert outputs == [
        "bev_embed", "all_cls_scores", "all_bbox_preds", "occ_pred",
        "seg_preds"
    ]


def test_dummy_geometry_matches_a_real_rig():
    """The export traces with zero-filled calibration, so its shapes have to be
    the ones a real frame produces or the engine bindings would be wrong."""
    cfg = PerceptionConfig(num_cams=2)
    real = build_geometry_inputs(cfg, LIDAR2IMG, LIDAR2EGO, IMAGE_SHAPE,
                                 "nuplan")
    dummy = dummy_geometry_inputs(cfg)
    assert [t.shape for t in dummy] == [t.shape for t in real]
    assert [t.dtype for t in dummy] == [t.dtype for t in real]


def test_trt_dtype_workarounds_compute_in_fp32_and_return_bf16():
    """The three TRT-avoidance layers keep the graph dtype on both ends.

    TensorRT 10.14 has no bf16 resize or deconvolution kernel and rejects a
    strongly typed mixed Conv, so these layers widen to fp32 internally. The
    export only stays honest if the output dtype is still the tap dtype.
    """
    x = torch.randn(2, 3, 4, 4).to(torch.bfloat16)

    up = _Fp32Upsample(scale_factor=2.0, align_corners=False)
    out = up(x)
    assert out.dtype == torch.bfloat16 and out.shape == (2, 3, 8, 8)
    assert torch.equal(
        out,
        F.interpolate(x.float(),
                      scale_factor=2.0,
                      mode="bilinear",
                      align_corners=False).to(torch.bfloat16))

    deconv = _Fp32ConvTranspose2d(3, 6, kernel_size=2, stride=2)
    deconv.load_state_dict(
        nn.ConvTranspose2d(3, 6, kernel_size=2, stride=2).state_dict())
    deconv.weight.data = deconv.weight.data.to(torch.bfloat16)
    deconv.bias.data = deconv.bias.data.to(torch.bfloat16)
    out = deconv(x)
    assert out.dtype == torch.bfloat16 and out.shape == (2, 6, 8, 8)
    expected = F.conv_transpose2d(x.float(),
                                  deconv.weight.float(),
                                  deconv.bias.float(),
                                  stride=2)
    assert torch.equal(out, expected.to(torch.bfloat16))

    pooled = _GlobalMeanPool2d()(x)
    assert pooled.shape == (2, 3, 1, 1)
    assert torch.allclose(pooled.float(),
                          F.adaptive_avg_pool2d(x.float(), (1, 1)).float(),
                          rtol=1e-2,
                          atol=1e-2)
