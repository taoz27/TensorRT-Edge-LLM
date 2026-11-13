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
"""From-scratch Qwen-Drive BEV perception for dynamo ONNX export.

The module tree is a 1:1 reproduction of the released ``bev_modeling.*``
namespace, including the mmcv attribute spellings (``attentions``/``ffns``/
``norms``, ``layers.0.0``, ``bn1`` for a GroupNorm), so the 827 checkpoint keys
load strictly with no remapping.

Three parts of the official stack cannot be exported and are rewritten here;
everything else is transcribed as-is.

* Calibration geometry (frustum unprojection, BEV pillar projection, rebatch
  permutations, resampling grids) depends on neither weights nor activations, so
  it is precomputed on the host by ``perception_geometry`` and enters the graph
  as plain inputs. ``torch.inverse`` / ``arange`` / ``meshgrid`` / ``linspace``,
  the ``img_metas`` python lists and the data-dependent ``.item()`` all disappear
  with it.
* ``SpatialCrossAttention`` replaces the reference's dynamic ``topk`` rebatch and
  ``scatter_add_`` with a fixed-capacity ``Gather`` pair: per-camera
  ``[N_cam, capacity]`` query gather, forward attention, then an inverse
  ``Gather`` out of a buffer whose last row is reserved zero, summed over
  cameras. That is per-query identical to scatter-add and keeps every shape
  static.
* ``ms_deform_attn`` uses the pure-torch ``grid_sample`` equivalent of the CUDA
  kernel, with the level geometry as build-time Python constants. Only
  ``trt::voxel_pool`` stays a custom op, because cross-camera scatter-add into a
  voxel grid has no TRT-native form.

One graph entry point comes out of this file: :class:`PerceptionEngine`, the
whole stack in a single graph, so the multi-camera voxel volume stays inside the
engine instead of being materialized as an inter-engine binding.

The two halves are still separate modules, because the fused entry point builds
its bindings from their argument specs:

* :class:`PerceptionViewTransformEngine` — feature adaptors, depth net, pooling.
* :class:`PerceptionHeadsEngine` — BEVFormer encoder/decoder and the three heads.

Batch size is 1 throughout: the rig geometry, the occupancy grid and the BEV
queue are per-scene constants, and the released model runs single-frame. Index
graph inputs are int64, which is what ``torch.gather`` requires; the voxel-pool
index inputs are int32, which is what the plugin consumes.
"""

from __future__ import annotations

import copy
import logging
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...config import PerceptionConfig
from ..ops import voxel_pool
from . import perception_geometry as geo

logger = logging.getLogger(__name__)

__all__ = [
    "PerceptionEngine",
    "PerceptionGeometryInputs",
    "PerceptionHeadsEngine",
    "PerceptionViewTransformEngine",
    "QwenDrivePerception",
    "build_geometry_inputs",
    "build_qwen_drive_perception",
    "build_voxel_index_inputs",
    "dummy_geometry_inputs",
]

_NORM_ABBR = {
    "GN": "gn",
    "LN": "ln",
    "BN": "bn",
    "BN1d": "bn",
    "BN2d": "bn",
    "BN3d": "bn",
    "SyncBN": "bn",
}

OPERATION_ORDER = ("self_attn", "norm", "cross_attn", "norm", "ffn", "norm")

# ---------------------------------------------------------------------------
# mmcv / mmdet replacements
# ---------------------------------------------------------------------------


def build_norm_layer(cfg: Dict,
                     num_features: int,
                     postfix="") -> Tuple[str, nn.Module]:
    """Return ``(name, layer)`` with the mmcv abbreviation, e.g. ``('gn1', GroupNorm)``."""
    kind = cfg["type"]
    abbr = _NORM_ABBR[kind]
    if kind == "GN":
        layer = nn.GroupNorm(cfg["num_groups"],
                             num_features,
                             eps=cfg.get("eps", 1e-5))
    elif kind == "LN":
        layer = nn.LayerNorm(num_features, eps=cfg.get("eps", 1e-5))
    elif kind == "BN3d":
        layer = nn.BatchNorm3d(num_features, eps=cfg.get("eps", 1e-5))
    else:
        layer = nn.BatchNorm2d(num_features, eps=cfg.get("eps", 1e-5))
    return abbr + str(postfix), layer


class ConvModule(nn.Module):
    """Conv -> Norm -> Act with mmcv attribute names.

    Only what the perception head uses is supported: ``Conv2d`` or ``Conv3d``
    (``conv_cfg=dict(type='Conv3d')``) then a norm then a ReLU.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size,
                 stride=1,
                 padding=0,
                 bias=True,
                 conv_cfg: Optional[Dict] = None,
                 norm_cfg: Optional[Dict] = None,
                 act_cfg: Optional[Dict] = None):
        super().__init__()
        is_3d = conv_cfg is not None and conv_cfg.get("type") == "Conv3d"
        conv_cls = nn.Conv3d if is_3d else nn.Conv2d
        self.conv = conv_cls(in_channels,
                             out_channels,
                             kernel_size,
                             stride=stride,
                             padding=padding,
                             bias=bias)
        # mmcv registers the norm under its bare abbreviation, so a BatchNorm3d
        # lands at ``bn`` and a GroupNorm at ``gn``.
        self.norm_name = None
        if norm_cfg is not None:
            self.norm_name, norm = build_norm_layer(norm_cfg, out_channels)
            self.add_module(self.norm_name, norm)
        self.activate = nn.ReLU(inplace=act_cfg.get(
            "inplace", False)) if act_cfg is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm_name is not None:
            x = getattr(self, self.norm_name)(x)
        return self.activate(x)


class BasicBlock(nn.Module):
    """mmdet resnet BasicBlock with configurable norm (GroupNorm in the depth net)."""

    expansion = 1

    def __init__(self,
                 inplanes: int,
                 planes: int,
                 stride=1,
                 downsample: Optional[nn.Module] = None,
                 norm_cfg: Optional[Dict] = None):
        super().__init__()
        norm_cfg = norm_cfg if norm_cfg is not None else dict(type="BN")
        self.conv1 = nn.Conv2d(inplanes,
                               planes,
                               3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.add_module(self.norm1_name, norm1)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)
        self.add_module(self.norm2_name, norm2)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    @property
    def norm1(self) -> nn.Module:
        return getattr(self, self.norm1_name)

    @property
    def norm2(self) -> nn.Module:
        return getattr(self, self.norm2_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class FFN(nn.Module):
    """mmcv FFN: two linear layers under the names ``layers.0.0`` and ``layers.1``."""

    def __init__(self,
                 embed_dims: int,
                 feedforward_channels: int,
                 ffn_drop: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(embed_dims, feedforward_channels),
                          nn.ReLU(inplace=True), nn.Dropout(ffn_drop)),
            nn.Linear(feedforward_channels, embed_dims),
            nn.Dropout(ffn_drop),
        )

    def forward(self,
                x: torch.Tensor,
                identity: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.layers(x)
        return (x if identity is None else identity) + out


class MultiheadAttention(nn.Module):
    """mmcv MultiheadAttention wrapper around ``torch.nn.MultiheadAttention``."""

    def __init__(self,
                 embed_dims: int,
                 num_heads: int,
                 dropout: float = 0.0,
                 batch_first: bool = False):
        super().__init__()
        self.embed_dims = embed_dims
        self.batch_first = batch_first
        self.attn = nn.MultiheadAttention(embed_dims,
                                          num_heads,
                                          dropout=dropout,
                                          batch_first=batch_first)

    def forward(self,
                query: torch.Tensor,
                key: Optional[torch.Tensor] = None,
                value: Optional[torch.Tensor] = None,
                identity: Optional[torch.Tensor] = None,
                query_pos: Optional[torch.Tensor] = None,
                key_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        key = query if key is None else key
        value = key if value is None else value
        identity = query if identity is None else identity
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos
        if self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(
                0, 1), value.transpose(0, 1)
        out = self.attn(query=query, key=key, value=value)[0]
        if self.batch_first:
            out = out.transpose(0, 1)
        return identity + out


class LearnedPositionalEncoding(nn.Module):
    """mmcv learned positional encoding for the BEV grid."""

    def __init__(self, num_feats: int, row_num_embed: int, col_num_embed: int):
        super().__init__()
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)
        self.num_feats = num_feats

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        """``mask`` fixes the grid shape; returns ``[mask.size(0), 2*num_feats, h, w]``."""
        h, w = mask.shape[-2:]
        indices = torch.arange(max(h, w), device=mask.device, dtype=torch.long)
        x_embed = self.col_embed(indices[:w])
        y_embed = self.row_embed(indices[:h])
        pos = torch.cat(
            (x_embed.unsqueeze(0).repeat(h, 1, 1), y_embed.unsqueeze(1).repeat(
                1, w, 1)),
            dim=-1).permute(2, 0,
                            1).unsqueeze(0).repeat(mask.size(0), 1, 1, 1)
        return pos


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def ms_deformable_attn(value: torch.Tensor,
                       spatial_shapes: Sequence[Tuple[int, int]],
                       sampling_locations: torch.Tensor,
                       attention_weights: torch.Tensor) -> torch.Tensor:
    """Deformable attention as one ``grid_sample`` per level — the export form.

    ``value`` is ``[bs, num_value, heads, dims_per_head]`` with the levels
    concatenated along ``num_value``; ``sampling_locations`` is
    ``[bs, num_query, heads, levels, points, 2]`` in normalized pixels and
    ``attention_weights`` is ``[bs, num_query, heads, levels, points]``.

    ``spatial_shapes`` is a Python sequence of ``(height, width)`` because the
    level split must be known while the graph is built: the shapes feeding
    ``grid_sample`` depend on it.

    Sampling runs in float32 — the host geometry is float32 and the reference
    kernel likewise interpolates and accumulates in float32 — and only the
    result returns to the value dtype.
    """
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, _, _, num_points, _ = sampling_locations.shape
    # Camera-head-level major in one pass instead of a strided transpose per level:
    # every per-level slice is then a contiguous (queries, points, 2) block, so the
    # sampler reads whole sectors instead of one coordinate pair at a time.
    sampling_grids = (2 * sampling_locations.to(torch.float32) -
                      1).permute(0, 2, 3, 1, 4, 5)
    # Same for the feature bank: token-major -> head/dim major, then each level
    # is a contiguous (dims, height, width) block.
    value_hd = value.permute(0, 2, 3, 1)
    value_list = torch.split(value_hd, [H_ * W_ for H_, W_ in spatial_shapes],
                             dim=3)
    sampling_value_list = []
    for level, (height, width) in enumerate(spatial_shapes):
        value_l = value_list[level].reshape(bs * num_heads, embed_dims, height,
                                            width)
        sampling_grid_l = sampling_grids[:, :, level].reshape(
            bs * num_heads, num_queries, num_points, 2)
        sampling_value_list.append(
            F.grid_sample(value_l.to(torch.float32),
                          sampling_grid_l,
                          mode="bilinear",
                          padding_mode="zeros",
                          align_corners=False))
    attention_weights = attention_weights.to(torch.float32).permute(
        0, 2, 3, 1, 4)
    # Reduce each level before adding them: the levels then never meet in a
    # concatenated tensor, so the compiler only has to reduce `num_points`
    # contiguous terms at a time instead of materialising the stack. The
    # weighted sum stays float32 like the interpolation it consumes.
    output = None
    for level, sampled in enumerate(sampling_value_list):
        weight_l = attention_weights[:, :, level].reshape(
            bs * num_heads, 1, num_queries, num_points)
        term = (sampled * weight_l).sum(-1)
        output = term if output is None else output + term
    output = output.view(bs, num_heads * embed_dims, num_queries)
    return output.transpose(1, 2).contiguous().to(value.dtype)


def offset_normalizer(spatial_shapes: Sequence[Tuple[int, int]],
                      device) -> torch.Tensor:
    """The ``(width, height)`` per level that scales sampling offsets.

    Integer-valued like the reference's long tensor: a float normalizer would
    promote the offsets out of the model dtype in the division below.
    """
    heights = torch.tensor([H_ for H_, _ in spatial_shapes], dtype=torch.long)
    widths = torch.tensor([W_ for _, W_ in spatial_shapes], dtype=torch.long)
    return torch.stack((widths, heights), dim=-1).to(device=device)


# ---------------------------------------------------------------------------
# Deformable attention modules
# ---------------------------------------------------------------------------


class TemporalSelfAttention(nn.Module):
    """BEV self-attention over a two-slot BEV queue.

    ``prev_bev`` never exists in single-frame mode, so the queue is the current
    BEV feature twice. ``num_bev_queue=2`` sizes the offset and weight
    projections, so it must stay 2 even though both slots are the same tensor.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.num_heads = cfg.num_heads
        self.num_levels = 1
        self.num_points = cfg.tsa_num_points
        self.num_bev_queue = 2
        self.batch_first = True
        self.sampling_offsets = nn.Linear(
            cfg.embed_dim * self.num_bev_queue, self.num_bev_queue *
            self.num_heads * self.num_levels * self.num_points * 2)
        self.attention_weights = nn.Linear(
            cfg.embed_dim * self.num_bev_queue, self.num_bev_queue *
            self.num_heads * self.num_levels * self.num_points)
        self.value_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.output_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        identity: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
        reference_points: Optional[torch.Tensor] = None,
        spatial_shapes: Sequence[Tuple[int, int]] = ()
    ) -> torch.Tensor:
        bs, len_bev, channels = query.shape
        value = torch.stack([query, query], 1).reshape(bs * self.num_bev_queue,
                                                       len_bev, channels)
        identity = query if identity is None else identity
        if query_pos is not None:
            query = query + query_pos
        num_query, embed_dims = query.shape[1], query.shape[2]
        num_value = value.shape[1]

        query = torch.cat([value[:bs], query], -1)
        value = self.value_proj(value).reshape(bs * self.num_bev_queue,
                                               num_value, self.num_heads, -1)

        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_bev_queue, self.num_levels,
            self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_bev_queue,
            self.num_levels * self.num_points).softmax(-1)
        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_bev_queue,
                                                   self.num_levels,
                                                   self.num_points)
        attention_weights = attention_weights.permute(
            0, 3, 1, 2, 4, 5).reshape(bs * self.num_bev_queue, num_query,
                                      self.num_heads, self.num_levels,
                                      self.num_points).contiguous()
        sampling_offsets = sampling_offsets.permute(
            0, 3, 1, 2, 4, 5, 6).reshape(bs * self.num_bev_queue, num_query,
                                         self.num_heads, self.num_levels,
                                         self.num_points, 2)

        normalizer = offset_normalizer(spatial_shapes, query.device)
        sampling_locations = (
            reference_points[:, :, None, :, None, :] +
            sampling_offsets / normalizer[None, None, None, :, None, :])

        output = ms_deformable_attn(value, spatial_shapes, sampling_locations,
                                    attention_weights)
        # (bs*queue, num_query, embed_dims) -> mean over the queue -> (bs, num_query, embed_dims)
        output = output.permute(1, 2, 0).view(num_query, embed_dims, bs,
                                              self.num_bev_queue).mean(-1)
        output = self.output_proj(output.permute(2, 0, 1))
        return self.dropout(output) + identity


class MSDeformableAttention3D(nn.Module):
    """Multi-scale multi-camera deformable attention, without output projection.

    Each query carries ``points_in_pillar`` reference points per camera, and the
    sampling offsets fold that anchor axis into the per-level points axis, so
    ``num_points`` is a multiple of the pillar count.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.num_levels = cfg.num_feature_levels
        self.num_heads = cfg.num_heads
        self.num_points = cfg.sca_num_points
        self.batch_first = True
        self.sampling_offsets = nn.Linear(
            cfg.embed_dim,
            self.num_heads * self.num_levels * self.num_points * 2)
        self.attention_weights = nn.Linear(
            cfg.embed_dim, self.num_heads * self.num_levels * self.num_points)
        self.value_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.output_proj = None

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        reference_points: Optional[torch.Tensor] = None,
        spatial_shapes: Sequence[Tuple[int, int]] = ()
    ) -> torch.Tensor:
        bs, num_query, _ = query.shape
        num_value = value.shape[1]

        value = self.value_proj(value).view(bs, num_value, self.num_heads, -1)
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points)

        normalizer = offset_normalizer(spatial_shapes, query.device)
        num_z_anchors = reference_points.shape[2]
        reference_points = reference_points[:, :, None, None, None, :, :]
        sampling_offsets = sampling_offsets / normalizer[None, None, None, :,
                                                         None, :]
        num_all_points, xy = sampling_offsets.shape[4], sampling_offsets.shape[
            5]
        sampling_offsets = sampling_offsets.view(
            bs, num_query, self.num_heads, self.num_levels,
            num_all_points // num_z_anchors, num_z_anchors, xy)
        sampling_locations = (reference_points + sampling_offsets).view(
            bs, num_query, self.num_heads, self.num_levels, num_all_points, xy)
        return ms_deformable_attn(value, spatial_shapes, sampling_locations,
                                  attention_weights)


class SpatialCrossAttention(nn.Module):
    """Camera-aware cross-attention with a fixed-capacity rebatch.

    The reference selects each camera's visible queries with ``topk`` of a
    data-dependent count and scatters the answers back into the BEV grid with
    ``scatter_add_``. Neither the dynamic shape nor the scatter reduction is
    available in TRT, so the host precompute supplies the permutation pair:
    ``gather_indices`` selects ``capacity`` padded query rows, and
    ``scatter_indices`` reads them back out of a buffer whose final row is a
    reserved zero row. Summing that gather over the camera axis is exactly the
    scatter-add, per query.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.capacity = cfg.sca_capacity
        self.dropout = nn.Dropout(0.1)
        self.deformable_attention = MSDeformableAttention3D(cfg)
        self.output_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        identity: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
        reference_points_cam: Optional[torch.Tensor] = None,
        gather_indices: Optional[torch.Tensor] = None,
        gather_mask: Optional[torch.Tensor] = None,
        scatter_indices: Optional[torch.Tensor] = None,
        normalize: Optional[torch.Tensor] = None,
        spatial_shapes: Sequence[Tuple[int, int]] = ()
    ) -> torch.Tensor:
        identity = query if identity is None else identity
        if query_pos is not None:
            query = query + query_pos
        _, num_query, channels = query.shape
        num_cams, capacity = gather_indices.shape
        num_pillars = reference_points_cam.shape[2]

        queries = torch.gather(
            query.expand(num_cams, num_query, channels), 1,
            gather_indices[:, :, None].expand(num_cams, capacity, channels))
        references = torch.gather(
            reference_points_cam, 1,
            gather_indices[:, :, None, None].expand(num_cams, capacity,
                                                    num_pillars, 2))

        # The feature bank is (num_cams, level_total, bs, C); rebatch it into one
        # batch element per camera. Single-frame inference keeps bs == 1, so the
        # camera axis is already the batch axis and dropping the unit axis needs
        # no transpose.
        cams, length, key_bs, _ = value.shape
        if key_bs == 1:
            value = value.reshape(cams, length, self.embed_dims)
        else:
            value = value.permute(2, 0, 1, 3).reshape(key_bs * cams, length,
                                                      self.embed_dims)

        attention = self.deformable_attention(query=queries,
                                              value=value,
                                              reference_points=references,
                                              spatial_shapes=spatial_shapes)
        attention = attention * gather_mask[:, :, None].to(attention.dtype)

        padded = torch.cat(
            [attention, attention.new_zeros(num_cams, 1, channels)], dim=1)
        slots = torch.gather(
            padded, 1,
            scatter_indices[:, :, None].expand(num_cams, num_query, channels))
        slots = slots.sum(0) / normalize[:, None].to(slots.dtype)
        slots = self.output_proj(slots).unsqueeze(0)
        return self.dropout(slots) + identity


class CustomMSDeformableAttention(nn.Module):
    """Deformable cross-attention used by the detection decoder."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.num_levels = 1
        self.num_heads = cfg.num_heads
        self.num_points = cfg.decoder_num_points
        self.batch_first = False
        self.sampling_offsets = nn.Linear(
            cfg.embed_dim,
            self.num_heads * self.num_levels * self.num_points * 2)
        self.attention_weights = nn.Linear(
            cfg.embed_dim, self.num_heads * self.num_levels * self.num_points)
        self.value_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.output_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        identity: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
        reference_points: Optional[torch.Tensor] = None,
        spatial_shapes: Sequence[Tuple[int, int]] = ()
    ) -> torch.Tensor:
        identity = query if identity is None else identity
        if query_pos is not None:
            query = query + query_pos
        query = query.permute(1, 0, 2)
        value = value.permute(1, 0, 2)
        bs, num_query, _ = query.shape
        num_value = value.shape[1]

        value = self.value_proj(value).view(bs, num_value, self.num_heads, -1)
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points)

        normalizer = offset_normalizer(spatial_shapes, query.device)
        sampling_locations = (
            reference_points[:, :, None, :, None, :] +
            sampling_offsets / normalizer[None, None, None, :, None, :])
        output = self.output_proj(
            ms_deformable_attn(value, spatial_shapes, sampling_locations,
                               attention_weights))
        return self.dropout(output.permute(1, 0, 2)) + identity


# ---------------------------------------------------------------------------
# Transformer stacks
# ---------------------------------------------------------------------------


class BaseTransformerLayer(nn.Module):
    """Shared mmcv attribute layout (``attentions`` / ``ffns`` / ``norms``).

    Post-norm execution order is written out in each concrete layer's forward,
    because the two stacks feed their attentions different keyword arguments.
    """

    def __init__(self, attn_modules: List[nn.Module], ffn: FFN):
        super().__init__()
        self.operation_order = OPERATION_ORDER
        self.num_attn = len(attn_modules)
        self.batch_first = True
        self.pre_norm = False
        self.attentions = nn.ModuleList(attn_modules)
        self.embed_dims = attn_modules[0].embed_dims
        self.ffns = nn.ModuleList([ffn])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(self.embed_dims) for _ in range(3)])


class BEVFormerLayer(BaseTransformerLayer):
    """Encoder layer: temporal self-attention over BEV + spatial cross-attention."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__(
            attn_modules=[
                TemporalSelfAttention(cfg),
                SpatialCrossAttention(cfg)
            ],
            ffn=FFN(cfg.embed_dim, cfg.ffn_channels, ffn_drop=0.1),
        )
        self.bev_spatial_shapes = ((cfg.bev_h, cfg.bev_w), )
        self.sca_spatial_shapes = tuple(sca_spatial_shapes(cfg))

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, bev_pos: torch.Tensor,
                ref_2d: torch.Tensor,
                geometry: "PerceptionGeometryInputs") -> torch.Tensor:
        norm_index = attn_index = ffn_index = 0
        for layer in self.operation_order:
            if layer == "self_attn":
                query = self.attentions[attn_index](
                    query,
                    None,
                    None,
                    query_pos=bev_pos,
                    reference_points=ref_2d,
                    spatial_shapes=self.bev_spatial_shapes)
                attn_index += 1
            elif layer == "norm":
                query = self.norms[norm_index](query)
                norm_index += 1
            elif layer == "cross_attn":
                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    reference_points_cam=geometry.reference_points_cam,
                    gather_indices=geometry.sca_gather_indices,
                    gather_mask=geometry.sca_gather_mask,
                    scatter_indices=geometry.sca_scatter_indices,
                    normalize=geometry.sca_normalize,
                    spatial_shapes=self.sca_spatial_shapes)
                attn_index += 1
            else:
                query = self.ffns[ffn_index](query)
                ffn_index += 1
        return query


class DetrTransformerDecoderLayer(BaseTransformerLayer):
    """Decoder layer: standard self-attention + deformable cross-attention into BEV."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__(
            attn_modules=[
                MultiheadAttention(embed_dims=cfg.embed_dim,
                                   num_heads=cfg.num_heads,
                                   dropout=0.1,
                                   batch_first=False),
                CustomMSDeformableAttention(cfg),
            ],
            ffn=FFN(cfg.embed_dim, cfg.ffn_channels, ffn_drop=0.1),
        )
        self.batch_first = False
        self.bev_spatial_shapes = ((cfg.bev_h, cfg.bev_w), )

    def forward(self, query: torch.Tensor, value: torch.Tensor,
                query_pos: torch.Tensor,
                reference_points: torch.Tensor) -> torch.Tensor:
        norm_index = attn_index = ffn_index = 0
        for layer in self.operation_order:
            if layer == "self_attn":
                query = self.attentions[attn_index](query,
                                                    query,
                                                    query,
                                                    query_pos=query_pos,
                                                    key_pos=query_pos)
                attn_index += 1
            elif layer == "norm":
                query = self.norms[norm_index](query)
                norm_index += 1
            elif layer == "cross_attn":
                query = self.attentions[attn_index](
                    query,
                    None,
                    value,
                    query_pos=query_pos,
                    reference_points=reference_points,
                    spatial_shapes=self.bev_spatial_shapes)
                attn_index += 1
            else:
                query = self.ffns[ffn_index](query)
                ffn_index += 1
        return query


def llm_tap_grid(cfg: PerceptionConfig) -> Tuple[int, int]:
    """``(H, W)`` of the merged image-token tap: one token covers 32x32 pixels."""
    return cfg.image_size[1] // 32, cfg.image_size[0] // 32


def vit_tap_grid(cfg: PerceptionConfig) -> Tuple[int, int]:
    """``(H, W)`` of the pre-merge ViT tap: 2x finer than the LLM token grid."""
    height, width = llm_tap_grid(cfg)
    return 2 * height, 2 * width


def sca_spatial_shapes(cfg: PerceptionConfig) -> List[Tuple[int, int]]:
    """The four adaptor levels the spatial cross-attention samples, in order.

    The adaptor scale factors ``(4.0, 2.0, 1.0, 0.5)`` build the pyramid on top
    of the LLM token grid.
    """
    height, width = llm_tap_grid(cfg)
    return [(4 * height, 4 * width), (2 * height, 2 * width), (height, width),
            (height // 2, width // 2)]


class BEVFormerEncoder(nn.Module):
    """Six BEVFormer layers over ego-anchored BEV queries."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.num_bev = cfg.bev_h * cfg.bev_w
        self.layers = nn.ModuleList(
            BEVFormerLayer(cfg) for _ in range(cfg.num_encoder_layers))

    def forward(self, bev_query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, bev_pos: torch.Tensor,
                geometry: "PerceptionGeometryInputs") -> torch.Tensor:
        """``bev_query``/``bev_pos`` are ``(num_bev, bs, embed_dims)``; returns them batch-major.

        The deformable attentions are batch-first, so the query axis moves back
        only at the end: the decoder and the occupancy branch both want the
        ``(bs, num_bev, embed_dims)`` form produced here.
        """
        bs = bev_query.shape[1]
        # Both BEV queue slots see the same reference points, so the queue axis is
        # a repeat of the (num_bev, levels, xy) grid.
        ref_2d = geometry.ref_2d[None, :, None, :].repeat(2 * bs, 1, 1, 1)
        bev_query = bev_query.permute(1, 0, 2)
        bev_pos = bev_pos.permute(1, 0, 2)
        for layer in self.layers:
            bev_query = layer(bev_query,
                              key,
                              value,
                              bev_pos=bev_pos,
                              ref_2d=ref_2d,
                              geometry=geometry)
        return bev_query


class DetectionTransformerDecoder(nn.Module):
    """Six query-refining decoder layers with iterative reference-point updates."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            DetrTransformerDecoderLayer(cfg)
            for _ in range(cfg.num_decoder_layers))
        self.return_intermediate = True

    def forward(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        query_pos: torch.Tensor,
        reference_points: torch.Tensor,
        reg_branches: Optional[nn.ModuleList] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output = query
        intermediate = []
        intermediate_reference_points = []
        for lid, layer in enumerate(self.layers):
            output = layer(output, value, query_pos,
                           reference_points[..., :2].unsqueeze(2))
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)
                # Only the x, y and z channels of the reference are ever read
                # back, so the box channels the reference leaves zero are dropped.
                reference_points = torch.cat([
                    tmp[..., :2] + inverse_sigmoid(reference_points[..., :2]),
                    tmp[..., 4:5] +
                    inverse_sigmoid(reference_points[..., 2:3]),
                ],
                                             dim=-1).sigmoid()

            output = output.permute(1, 0, 2)
            intermediate.append(output)
            intermediate_reference_points.append(reference_points)

        return torch.stack(intermediate), torch.stack(
            intermediate_reference_points)


# ---------------------------------------------------------------------------
# Adaptors, depth net and view transform
# ---------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over NCHW, as in the ViTDet implementation."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _Fp32ConvTranspose2d(nn.ConvTranspose2d):
    """Deconvolution that runs in fp32 and returns to the graph dtype.

    TensorRT has no bf16 deconvolution kernel and the exported graphs are
    strongly typed, so the upsampling stages would not build at the checkpoint
    dtype.  bf16 taps convert into fp32 without loss and the result is rounded
    back once, which is the rounding a bf16 kernel would have applied.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.conv_transpose2d(
            x.float(), self.weight.float(),
            None if self.bias is None else self.bias.float(), self.stride,
            self.padding, self.output_padding, self.groups, self.dilation)
        return out.to(x.dtype)


class SimpleFPN(nn.Module):
    """ViTDet-style single-input feature pyramid.

    ``scale_factors=(4.0, 2.0, 1.0, 0.5)`` builds the four levels the spatial
    cross-attention samples; ``(1.0,)`` is the ViT neck feeding the depth net.
    """

    def __init__(self,
                 dim: int,
                 out_channels: int = 256,
                 scale_factors: Sequence[float] = (4.0, 2.0, 1.0, 0.5)):
        super().__init__()
        self.scale_factors = tuple(scale_factors)
        self.stages = nn.ModuleList()
        for scale in self.scale_factors:
            layers: List[nn.Module] = []
            out_dim = dim
            if scale == 4.0:
                layers += [
                    _Fp32ConvTranspose2d(dim,
                                         dim // 2,
                                         kernel_size=2,
                                         stride=2),
                    LayerNorm2d(dim // 2),
                    nn.GELU(),
                    _Fp32ConvTranspose2d(dim // 2,
                                         dim // 4,
                                         kernel_size=2,
                                         stride=2),
                ]
                out_dim = dim // 4
            elif scale == 2.0:
                layers.append(
                    _Fp32ConvTranspose2d(dim,
                                         dim // 2,
                                         kernel_size=2,
                                         stride=2))
                out_dim = dim // 2
            elif scale == 1.0:
                pass
            elif scale == 0.5:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                raise NotImplementedError(
                    f"scale_factor={scale} is not supported")
            layers += [
                nn.Conv2d(out_dim, out_channels, kernel_size=1, bias=False),
                LayerNorm2d(out_channels),
                nn.Conv2d(out_channels,
                          out_channels,
                          kernel_size=3,
                          padding=1,
                          bias=False),
                LayerNorm2d(out_channels),
            ]
            self.stages.append(nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """``x`` is ``[B, C, H, W]``; returns one feature map per scale."""
        return tuple(stage(x) for stage in self.stages)


class _GlobalMeanPool2d(nn.Module):
    """Parameter-free global average pooling.

    ``nn.AdaptiveAvgPool2d`` holds the same value on this fixed grid, but the
    ONNX exporter lowers it through sequence nodes that the TRT parser rejects.
    Staying a module keeps the checkpoint indices of the conv/norm that follow
    it in the ASPP branch.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(-2, -1), keepdim=True)


class _ASPPModule(nn.Module):

    def __init__(self, inplanes: int, planes: int, kernel_size: int,
                 padding: int, dilation: int):
        super().__init__()
        self.atrous_conv = nn.Conv2d(inplanes,
                                     planes,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=padding,
                                     dilation=dilation,
                                     bias=False)
        self.bn = nn.GroupNorm(32, planes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.atrous_conv(x)))


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling with 32-group GroupNorm."""

    def __init__(self, inplanes: int, mid_channels: int):
        super().__init__()
        dilations = [1, 6, 12, 18]
        self.aspp1 = _ASPPModule(inplanes,
                                 mid_channels,
                                 1,
                                 padding=0,
                                 dilation=dilations[0])
        self.aspp2 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[1],
                                 dilation=dilations[1])
        self.aspp3 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[2],
                                 dilation=dilations[2])
        self.aspp4 = _ASPPModule(inplanes,
                                 mid_channels,
                                 3,
                                 padding=dilations[3],
                                 dilation=dilations[3])
        self.global_avg_pool = nn.Sequential(
            _GlobalMeanPool2d(),
            nn.Conv2d(inplanes, mid_channels, 1, stride=1, bias=False),
            nn.GroupNorm(32, mid_channels),
            nn.ReLU(),
        )
        self.conv1 = nn.Conv2d(mid_channels * 5, inplanes, 1, bias=False)
        self.bn1 = nn.GroupNorm(32, inplanes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        # Bilinear upsampling of a constant 1x1 map is a broadcast. Both the
        # interpolate and the expand form lower to graph nodes the TRT parser
        # rejects, so tile the constant map over the static feature grid.
        pooled = self.global_avg_pool(x)
        x5 = pooled.repeat(1, 1, x4.shape[2], x4.shape[3])
        x = self.relu(
            self.bn1(self.conv1(torch.cat((x1, x2, x3, x4, x5), dim=1))))
        return self.dropout(x)


class DepthNet(nn.Module):
    """Depth distribution over the frustum for every image feature cell."""

    def __init__(self, in_channels: int, mid_channels: int,
                 depth_channels: int, aspp_mid_channels: int):
        super().__init__()
        norm_cfg = dict(type="GN", num_groups=32)
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels,
                      mid_channels,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            build_norm_layer(norm_cfg, mid_channels)[1],
            nn.ReLU(inplace=True),
        )
        self.depth_conv = nn.Sequential(
            BasicBlock(mid_channels, mid_channels, norm_cfg=norm_cfg),
            BasicBlock(mid_channels, mid_channels, norm_cfg=norm_cfg),
            BasicBlock(mid_channels, mid_channels, norm_cfg=norm_cfg),
            ASPP(mid_channels, aspp_mid_channels),
            nn.Conv2d(mid_channels,
                      depth_channels,
                      kernel_size=1,
                      stride=1,
                      padding=0),
        )
        self.depth_channels = depth_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.depth_conv(self.reduce_conv(x))


class Uni3DVoxelPoolDepth(nn.Module):
    """Frustum unprojection + voxel pooling + the 3D conv stack.

    ``coord_preparing`` moved to the host precompute, and the pooling kernel's
    per-camera volume is replaced by ``trt::voxel_pool`` accumulating across
    cameras straight into the pooled grid: the reference materializes
    ``num_cams`` full fp32 volumes only to sum them, which is the single largest
    allocation in the perception stack.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.num_cams = cfg.num_cams
        self.voxel_shape = tuple(cfg.voxel_shape)
        self.conv_layer = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(cfg.embed_dim,
                          cfg.embed_dim,
                          kernel_size=(3, 3, 3),
                          stride=1,
                          padding=(1, 1, 1)),
                nn.BatchNorm3d(cfg.embed_dim),
                nn.ReLU(inplace=True),
            ) for _ in range(3))

    def forward(self, img_feats: torch.Tensor, img_depth: torch.Tensor,
                voxel_coords: torch.Tensor, point_indices: torch.Tensor,
                sort_indices: torch.Tensor, interval_starts: torch.Tensor,
                interval_lengths: torch.Tensor) -> torch.Tensor:
        """``img_feats`` is ``(num_cams, C, H, W)``, ``img_depth`` the softmax depth.

        Returns the pooled and convolved ego volume ``(1, C, Z, Y, X)``.
        """
        x_size, y_size, z_size = self.voxel_shape
        voxel_space = voxel_pool(img_feats, img_depth, voxel_coords,
                                 point_indices, sort_indices, interval_starts,
                                 interval_lengths, self.num_cams, x_size,
                                 y_size, z_size)
        for layer in self.conv_layer:
            voxel_space = layer(voxel_space)
        return voxel_space


# ---------------------------------------------------------------------------
# Occupancy refiner and map decoder
# ---------------------------------------------------------------------------


class BasicBlock3D(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, stride=(1, 1, 1)):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels,
                               out_channels,
                               kernel_size=3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.norm1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels,
                               out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               bias=False)
        self.norm2 = nn.BatchNorm3d(out_channels)
        if tuple(stride) != (1, 1, 1) or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels,
                          out_channels,
                          kernel_size=1,
                          stride=stride,
                          bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out)) + identity
        return self.relu(out)


class ResidualStage3D(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 stride=(1, 1, 1),
                 num_blocks: int = 2):
        super().__init__()
        blocks = [BasicBlock3D(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(
                BasicBlock3D(out_channels, out_channels, stride=(1, 1, 1)))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _Fp32Upsample(nn.Module):
    """Bilinear upsampling in fp32, with the graph dtype restored on the output.

    TensorRT 10.14 has no resize kernel at all in bf16, strongly typed graphs
    therefore cannot upsample at the checkpoint dtype, and this converts to fp32
    and rounds back once. Parameter free, so it keeps the checkpoint indices of
    the blocks that follow it in a sequential container.
    """

    def __init__(self, scale_factor: float, align_corners: bool = True):
        super().__init__()
        self.scale_factor = scale_factor
        self.align_corners = align_corners

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x.float(),
                             scale_factor=self.scale_factor,
                             mode="bilinear",
                             align_corners=self.align_corners).to(x.dtype)


class OccVoxelUNetRefiner(nn.Module):
    """Residual 3D U-Net that refines the occupancy volume, downsampling only in XY."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        c0 = max(64, out_channels * 2)
        c1, c2, c3 = c0 * 2, c0 * 4, c0 * 6

        self.input_proj = ResidualStage3D(in_channels, c0)
        self.enc1 = ResidualStage3D(c0, c1, stride=(1, 2, 2))
        self.enc2 = ResidualStage3D(c1, c2, stride=(1, 2, 2))
        self.enc3 = ResidualStage3D(c2, c3, stride=(1, 2, 2))
        self.bottleneck = ResidualStage3D(c3, c3)
        self.dec2 = ResidualStage3D(c3 + c2, c2)
        self.dec1 = ResidualStage3D(c2 + c1, c1)
        self.dec0 = ResidualStage3D(c1 + c0, c0)
        self.out_block = ResidualStage3D(c0, c0)
        self.upsample = _Fp32Upsample(scale_factor=2.0, align_corners=False)
        self.out_proj = nn.Sequential(
            nn.Conv3d(c0,
                      out_channels,
                      kernel_size=3,
                      stride=1,
                      padding=1,
                      bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def _upsample_to(self, x: torch.Tensor) -> torch.Tensor:
        """Bilinear upsampling of every depth slice, with the pillar axis intact.

        Each stage of this U-Net strides ``(1, 2, 2)``, so the pillar length never
        changes and trilinear collapses onto bilinear per slice: on an axis whose
        size is unchanged the half-pixel coordinates land exactly on the input
        taps.
        """
        num, channels, depth = x.shape[:3]
        flat = self.upsample(
            x.reshape(num, channels * depth, x.shape[3], x.shape[4]))
        return flat.reshape(num, channels, depth, 2 * x.shape[3],
                            2 * x.shape[4])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip0 = self.input_proj(x)
        skip1 = self.enc1(skip0)
        skip2 = self.enc2(skip1)
        x = self.bottleneck(self.enc3(skip2))

        x = self.dec2(torch.cat([self._upsample_to(x), skip2], dim=1))
        x = self.dec1(torch.cat([self._upsample_to(x), skip1], dim=1))
        x = self.dec0(torch.cat([self._upsample_to(x), skip0], dim=1))
        return self.out_proj(self.out_block(x))


def _gn(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, channels), channels)


class _GNBasicBlock(nn.Module):
    """resnet18 BasicBlock with GroupNorm under the original ``bn*`` names."""

    expansion = 1

    def __init__(self,
                 inplanes: int,
                 planes: int,
                 stride: int = 1,
                 downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes,
                               planes,
                               3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.bn1 = _gn(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = _gn(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _Up(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 scale_factor: int = 2):
        super().__init__()
        self.up = _Fp32Upsample(scale_factor=float(scale_factor))
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels,
                      out_channels,
                      kernel_size=3,
                      padding=1,
                      bias=False),
            _gn(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels,
                      kernel_size=3,
                      padding=1,
                      bias=False),
            _gn(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([x2, self.up(x1)], dim=1))


class MapSegEncode(nn.Module):
    """Decode the cropped ego-BEV feature into joint map logits at full map size."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels,
                               64,
                               kernel_size=7,
                               stride=2,
                               padding=3,
                               bias=False)
        self.bn1 = _gn(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(64, 64, blocks=2)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.up1 = _Up(64 + 256, 256, scale_factor=4)
        self.up2 = nn.Sequential(
            _Fp32Upsample(scale_factor=2.0),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            _gn(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, kernel_size=1, padding=0),
        )

    @staticmethod
    def _make_layer(inplanes: int,
                    planes: int,
                    blocks: int,
                    stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes,
                          planes,
                          kernel_size=1,
                          stride=stride,
                          bias=False), _gn(planes))
        layers = [
            _GNBasicBlock(inplanes,
                          planes,
                          stride=stride,
                          downsample=downsample)
        ]
        layers += [_GNBasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer3(self.layer2(x1))
        return self.up2(self.up1(x2, x1))


# ---------------------------------------------------------------------------
# Volume resampling (export form of a 5D grid_sample)
# ---------------------------------------------------------------------------


def grid_sample_volume(volume: torch.Tensor,
                       grid: torch.Tensor) -> torch.Tensor:
    """Trilinear resample of a ``(B, C, Z, Y, X)`` volume without a 5D grid_sample.

    ``grid`` is ``(1, Z_t, Y_t, X_t, 3)`` of ``(x, y, z)`` coordinates normalized
    to ``[-1, 1]`` with ``align_corners=True`` semantics. TRT's ``GridSample``
    only accepts 4D input, so this splits along the source Z axis: every target
    slice is a weighted pair of 2D samples on the two neighbouring source planes.
    Trilinear sampling is separable, so the function value is unchanged, and the
    host precompute already clamps coordinates into range.
    """
    bs, channels, src_z = volume.shape[:3]
    _, tgt_z, tgt_y, tgt_x, _ = grid.shape
    grid = grid.to(volume.dtype)

    # (align_corners=True) normalized coordinate -> source index. The z
    # coordinate is constant along each slice, by construction of the grid.
    depth = (grid[0, :, 0, 0, 2] + 1.0) * (src_z - 1) / 2.0
    lower = torch.floor(depth).to(torch.long).clamp(0, src_z - 1)
    upper = (lower + 1).clamp(0, src_z - 1)
    weight = (depth - lower.to(depth.dtype)).view(1, 1, tgt_z, 1, 1)

    xy = grid[..., :2].expand(bs, -1, -1, -1,
                              -1).reshape(bs * tgt_z, tgt_y, tgt_x, 2)
    slices = []
    for planes in (lower, upper):
        picked = volume.index_select(2, planes).permute(0, 2, 1, 3, 4)
        picked = picked.reshape(bs * tgt_z, channels, volume.shape[3],
                                volume.shape[4])
        slices.append(
            F.grid_sample(picked,
                          xy,
                          mode="bilinear",
                          padding_mode="zeros",
                          align_corners=True).view(bs, tgt_z, channels, tgt_y,
                                                   tgt_x).permute(
                                                       0, 2, 1, 3, 4))
    return slices[0] + weight * (slices[1] - slices[0])


# ---------------------------------------------------------------------------
# Graph inputs
# ---------------------------------------------------------------------------


class PerceptionGeometryInputs(NamedTuple):
    """Per-scene calibration tensors consumed by the heads engine.

    Every entry comes from ``perception_geometry`` and changes only when the
    camera rig or the scene changes. ``sca_*`` encodes the visible-query
    permutation at a fixed capacity, ``ref_2d`` is the normalized BEV grid the
    temporal self-attention samples, and the last two are the occupancy and map
    resampling windows.
    """

    ref_2d: torch.Tensor  # (num_bev, 2) float32
    reference_points_cam: torch.Tensor  # (num_cams, num_bev, points_in_pillar, 2) float32
    sca_gather_indices: torch.Tensor  # (num_cams, capacity) int64
    sca_gather_mask: torch.Tensor  # (num_cams, capacity) float32
    sca_scatter_indices: torch.Tensor  # (num_cams, num_bev) int64
    sca_normalize: torch.Tensor  # (num_bev,) float32
    occ_grid: torch.Tensor  # (1, occ_pillar_h, occ_h, occ_w, 3) float32
    map_grid: torch.Tensor  # (map_h, map_w, 2) float32


GEOMETRY_FIELDS = PerceptionGeometryInputs._fields

# Exported binding names, in forward order.  ``uvtr_occ_feat`` / ``uvtr_bev_feat``
# are produced by the view-transform engine and consumed by the heads engine, so
# the two engines share those names.
VIEW_INPUT_NAMES = (
    "img_vit_feats",
    "img_llm_feats",
    "voxel_coords",
    "point_indices",
    "sort_indices",
    "interval_starts",
    "interval_lengths",
)

HEADS_FEATURE_INPUT_NAMES = tuple(
    f"feat_level{level}"
    for level in range(4)) + ("uvtr_bev_feat", "uvtr_occ_feat")

# The fused graph takes the view-transform inputs followed by the calibration.
PERCEPTION_INPUT_NAMES = VIEW_INPUT_NAMES + GEOMETRY_FIELDS


def build_geometry_inputs(
        cfg: PerceptionConfig,
        lidar2img: np.ndarray,
        lidar2ego: np.ndarray,
        image_shape: Sequence[Sequence[float]],
        dataset_type: str,
        device: torch.device = "cpu") -> PerceptionGeometryInputs:
    """The heads-engine calibration inputs for one frame.

    ``image_shape`` is the per-camera ``(height, width)`` list, of which only the
    first entry is used, as the reference does. ``dataset_type`` picks the
    occupancy window the checkpoint was trained on. Raises when a camera sees more
    BEV queries than ``sca_capacity`` rather than truncating the gather list.
    """
    pc_range = np.asarray(cfg.det_pc_range, dtype=np.float32)
    ref_2d, ref_3d = geo.build_reference_points(
        cfg.bev_h,
        cfg.bev_w,
        cfg.points_in_pillar,
        pillar_height=float(pc_range[5]) - float(pc_range[2]))
    reference_points_cam, bev_mask = geo.project_reference_points(
        ref_3d, lidar2img, lidar2ego, pc_range, tuple(image_shape[0]))
    rebatch = geo.build_sca_rebatch(bev_mask, cfg.sca_capacity)

    occ_pc_range, occ_voxel_size = cfg.occ_target_spec(dataset_type)
    occ_grid, _, _ = geo.build_occ_grid(
        np.asarray(occ_pc_range, dtype=np.float32),
        np.asarray(occ_voxel_size, dtype=np.float32), pc_range, cfg.bev_h,
        cfg.bev_w, cfg.occ_pillar_h)
    map_grid = geo.build_map_grid(
        pc_range, np.asarray(cfg.det_voxel_size, dtype=np.float32),
        cfg.map_xbound, cfg.map_ybound)

    def as_tensor(values, dtype):
        return torch.as_tensor(values).to(device=device, dtype=dtype)

    return PerceptionGeometryInputs(
        ref_2d=as_tensor(ref_2d, torch.float32),
        reference_points_cam=as_tensor(reference_points_cam, torch.float32),
        sca_gather_indices=as_tensor(rebatch["gather_indices"], torch.int64),
        sca_gather_mask=as_tensor(rebatch["gather_mask"], torch.float32),
        sca_scatter_indices=as_tensor(rebatch["scatter_indices"], torch.int64),
        sca_normalize=as_tensor(rebatch["normalize"], torch.float32),
        occ_grid=as_tensor(occ_grid, torch.float32),
        map_grid=as_tensor(map_grid, torch.float32),
    )


def dummy_geometry_inputs(cfg: PerceptionConfig,
                          device: str = "cpu") -> PerceptionGeometryInputs:
    """Calibration inputs of the right shapes and nothing else, for export.

    Graph shapes never depend on the scene, so the four camera-coupled arrays are
    zero-filled while the two resampling windows -- which are fixed functions of
    the config, not of a scene -- come from their real builders. ``sca_normalize``
    is one because it is a divisor.
    """
    num_bev = cfg.bev_h * cfg.bev_w

    def zeros(shape: Sequence[int],
              dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(shape, device=device, dtype=dtype)

    occ_pc_range, occ_voxel_size = cfg.occ_target_spec(None)
    pc_range = np.asarray(cfg.det_pc_range, dtype=np.float32)
    occ_grid, _, _ = geo.build_occ_grid(
        np.asarray(occ_pc_range, dtype=np.float32),
        np.asarray(occ_voxel_size, dtype=np.float32), pc_range, cfg.bev_h,
        cfg.bev_w, cfg.occ_pillar_h)
    map_grid = geo.build_map_grid(
        pc_range, np.asarray(cfg.det_voxel_size, dtype=np.float32),
        cfg.map_xbound, cfg.map_ybound)

    return PerceptionGeometryInputs(
        ref_2d=zeros((num_bev, 2)),
        reference_points_cam=zeros(
            (cfg.num_cams, num_bev, cfg.points_in_pillar, 2)),
        sca_gather_indices=zeros((cfg.num_cams, cfg.sca_capacity),
                                 torch.int64),
        sca_gather_mask=zeros((cfg.num_cams, cfg.sca_capacity)),
        sca_scatter_indices=zeros((cfg.num_cams, num_bev), torch.int64),
        sca_normalize=torch.ones(num_bev, device=device, dtype=torch.float32),
        occ_grid=torch.as_tensor(occ_grid).to(device=device),
        map_grid=torch.as_tensor(map_grid).to(device=device),
    )


def build_voxel_index_inputs(
        cfg: PerceptionConfig,
        lidar2img: np.ndarray,
        lidar2ego: np.ndarray,
        device: torch.device = "cpu") -> Tuple[torch.Tensor, ...]:
    """The voxel-pool index tuple the view-transform engine consumes, in call order.

    Every array is padded to :attr:`PerceptionConfig.max_voxel_points` rows: the
    interval table covers only the real points, so the engine graph is static and
    the padding is never read.
    """
    num_cams = int(np.asarray(lidar2img).shape[0])
    coords, mask = geo.build_voxel_coords(
        lidar2img, lidar2ego,
        geo.build_frustum(cfg.frustum_range, cfg.frustum_size),
        np.asarray(cfg.det_pc_range, dtype=np.float32))
    scatter = geo.voxel_scatter(coords, mask, num_cams)
    capacity = cfg.max_voxel_points
    tensors = []
    for key in ("coords", "point_indices", "sort_indices", "interval_starts",
                "interval_lengths"):
        values = np.asarray(scatter[key])
        pad_rows = capacity - values.shape[0]
        if pad_rows < 0:
            raise ValueError(
                f"{values.shape[0]} voxel pool {key} rows exceed the export "
                f"capacity {capacity}")
        padding = np.zeros((pad_rows, ) + values.shape[1:], dtype=values.dtype)
        tensors.append(
            torch.as_tensor(np.concatenate([values, padding],
                                           axis=0)).to(device=device,
                                                       dtype=torch.int32))
    return tuple(tensors)


# ---------------------------------------------------------------------------
# Perception transformer and heads
# ---------------------------------------------------------------------------


class PerceptionTransformer(nn.Module):
    """BEVFormer transformer with the occupancy and UVTR fusion branches."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.occ_pillar_h = cfg.occ_pillar_h
        self.bev_h, self.bev_w = cfg.bev_h, cfg.bev_w
        self.num_feature_levels = cfg.num_feature_levels

        self.encoder = BEVFormerEncoder(cfg)
        self.level_embeds = nn.Parameter(
            torch.empty(self.num_feature_levels, self.embed_dims))
        self.decoder = DetectionTransformerDecoder(cfg)
        self.reference_points = nn.Linear(self.embed_dims, 3)

        self.middle_dims = self.embed_dims // self.occ_pillar_h
        self.occ_decoder = OccVoxelUNetRefiner(self.middle_dims, cfg.occ_dim)
        self.occ_pred_head = nn.Sequential(
            nn.Linear(cfg.occ_dim, cfg.occ_dim * 2),
            nn.Softplus(),
            nn.Linear(cfg.occ_dim * 2, cfg.occ_num_classes),
        )
        self.uvtr_occ_proj = nn.Conv3d(self.embed_dims,
                                       self.middle_dims,
                                       kernel_size=1,
                                       stride=1,
                                       padding=0)
        self.uvtr_occ_fuse = ConvModule(self.middle_dims * 2,
                                        self.middle_dims,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0,
                                        bias=False,
                                        conv_cfg=dict(type="Conv3d"),
                                        norm_cfg=dict(type="BN3d"),
                                        act_cfg=dict(type="ReLU",
                                                     inplace=True))

    def get_bev_features(self, mlvl_feats: Sequence[torch.Tensor],
                         bev_queries: torch.Tensor, bev_pos: torch.Tensor,
                         geometry: PerceptionGeometryInputs) -> torch.Tensor:
        """Run the BEV encoder; returns ``(1, num_bev, embed_dims)``."""
        feat_flatten = []
        for lvl, feat in enumerate(mlvl_feats):
            # (B, N, C, H, W) -> (N, B, H*W, C): one flat token sequence per camera
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            feat_flatten.append(feat + self.level_embeds[None, None, lvl:lvl +
                                                         1, :].to(feat.dtype))
        feat_flatten = torch.cat(feat_flatten, 2).permute(0, 2, 1, 3)

        return self.encoder(bev_queries.unsqueeze(1),
                            feat_flatten,
                            feat_flatten,
                            bev_pos=bev_pos.flatten(2).permute(2, 0, 1),
                            geometry=geometry)

    def forward(
        self,
        mlvl_feats: Sequence[torch.Tensor],
        bev_queries: torch.Tensor,
        object_query_embed: torch.Tensor,
        bev_pos: torch.Tensor,
        reg_branches: nn.ModuleList,
        geometry: PerceptionGeometryInputs,
        uvtr_occ_feat: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, ...]:
        bev_embed = self.get_bev_features(mlvl_feats, bev_queries, bev_pos,
                                          geometry)
        bev_feat_ego = bev_embed.reshape(1, self.bev_h, self.bev_w,
                                         -1).permute(0, 3, 1, 2).contiguous()

        query_pos, query = torch.split(object_query_embed,
                                       self.embed_dims,
                                       dim=1)
        reference_points = self.reference_points(
            query_pos.unsqueeze(0)).sigmoid()

        inter_states, inter_references = self.decoder(
            query=query.unsqueeze(0).permute(1, 0, 2),
            value=bev_embed.permute(1, 0, 2),
            query_pos=query_pos.unsqueeze(0).permute(1, 0, 2),
            reference_points=reference_points,
            reg_branches=reg_branches)

        # The BEV channel axis holds (pillar, feature) pairs; reinterpret it as depth.
        bev_occ = bev_feat_ego.reshape(1, self.middle_dims, self.occ_pillar_h,
                                       self.bev_h, self.bev_w)
        bev_feat = grid_sample_volume(bev_occ, geometry.occ_grid)
        if uvtr_occ_feat is not None:
            uvtr_occ_feat = grid_sample_volume(
                uvtr_occ_feat.to(bev_feat.dtype), geometry.occ_grid)
            proj = self.uvtr_occ_proj(uvtr_occ_feat)
            bev_feat = bev_feat + self.uvtr_occ_fuse(
                torch.cat([bev_feat, proj], dim=1))

        occ_feat = self.occ_decoder(bev_feat).permute(0, 4, 3, 2, 1)
        return (bev_embed, inter_states, reference_points, inter_references,
                self.occ_pred_head(occ_feat), bev_feat_ego)


class BevFeatureSlicer(nn.Module):
    """Crop the detection BEV (ego frame) to the map-segmentation window.

    The sampling grid is calibration-only and enters as a graph input, so the
    only state left is the ``bev_start_position`` buffer the checkpoint ships —
    kept so the strict load remains an exact key audit.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        det_voxel = cfg.det_voxel_size
        self.register_buffer(
            "bev_start_position",
            torch.tensor([
                cfg.det_pc_range[0] + det_voxel[0] / 2.0,
                cfg.det_pc_range[1] + det_voxel[1] / 2.0,
                cfg.det_pc_range[2] + det_voxel[2] / 2.0,
            ]))

    def forward(self, x: torch.Tensor, map_grid: torch.Tensor) -> torch.Tensor:
        grid = map_grid[None].to(x.dtype).repeat(x.shape[0], 1, 1, 1)
        return F.grid_sample(x, grid=grid, mode="bilinear", align_corners=True)


class BEVFormerHead(nn.Module):
    """Detection queries + occupancy + map segmentation over the BEV embedding."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.cfg = cfg
        self.pc_range = list(cfg.det_pc_range)

        self.transformer = PerceptionTransformer(cfg)
        self.positional_encoding = LearnedPositionalEncoding(
            num_feats=cfg.embed_dim // 2,
            row_num_embed=cfg.bev_h,
            col_num_embed=cfg.bev_w)

        cls_branch: List[nn.Module] = []
        for _ in range(cfg.num_reg_fcs):
            cls_branch += [
                nn.Linear(cfg.embed_dim, cfg.embed_dim),
                nn.LayerNorm(cfg.embed_dim),
                nn.ReLU(inplace=True)
            ]
        cls_branch.append(nn.Linear(cfg.embed_dim, cfg.det_num_classes))
        reg_branch: List[nn.Module] = []
        for _ in range(cfg.num_reg_fcs):
            reg_branch += [nn.Linear(cfg.embed_dim, cfg.embed_dim), nn.ReLU()]
        reg_branch.append(nn.Linear(cfg.embed_dim, cfg.code_size))

        fc_cls = nn.Sequential(*cls_branch)
        fc_reg = nn.Sequential(*reg_branch)
        self.cls_branches = nn.ModuleList(
            copy.deepcopy(fc_cls) for _ in range(cfg.num_decoder_layers))
        self.reg_branches = nn.ModuleList(
            copy.deepcopy(fc_reg) for _ in range(cfg.num_decoder_layers))

        self.bev_embedding = nn.Embedding(cfg.bev_h * cfg.bev_w, cfg.embed_dim)
        self.query_embedding = nn.Embedding(cfg.num_query, cfg.embed_dim * 2)

        self.feat_cropper = BevFeatureSlicer(cfg)
        self.seg_decoder = MapSegEncode(cfg.embed_dim, cfg.map_num_classes)

    def forward(
        self,
        mlvl_feats: Sequence[torch.Tensor],
        geometry: PerceptionGeometryInputs,
        uvtr_bev_feat: Optional[torch.Tensor] = None,
        uvtr_occ_feat: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        dtype = mlvl_feats[0].dtype
        bev_queries = self.bev_embedding.weight.to(dtype)
        if uvtr_bev_feat is not None:
            bev_queries = bev_queries + uvtr_bev_feat.to(dtype)

        bev_pos = self.positional_encoding(
            torch.zeros((1, self.cfg.bev_h, self.cfg.bev_w),
                        device=bev_queries.device,
                        dtype=dtype))

        bev_embed, hs, init_reference, inter_references, occ_pred, bev_ego_feat_2d = self.transformer(
            mlvl_feats,
            bev_queries,
            self.query_embedding.weight.to(dtype),
            bev_pos,
            self.reg_branches,
            geometry,
            uvtr_occ_feat=uvtr_occ_feat)

        hs = hs.permute(0, 2, 1, 3)
        pc = self.pc_range
        outputs_classes = []
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            reference = inverse_sigmoid(init_reference if lvl ==
                                        0 else inter_references[lvl - 1])
            tmp = self.reg_branches[lvl](hs[lvl])
            # Center channels are the reference-point residual, sigmoid then
            # denormalized to metres; every other channel passes through.
            center_xy = (tmp[..., 0:2] + reference[..., 0:2]).sigmoid()
            center_z = (tmp[..., 4:5] + reference[..., 2:3]).sigmoid()
            outputs_coords.append(
                torch.cat([
                    center_xy[..., :1] * (pc[3] - pc[0]) + pc[0],
                    center_xy[..., 1:2] * (pc[4] - pc[1]) + pc[1],
                    tmp[..., 2:4],
                    center_z * (pc[5] - pc[2]) + pc[2],
                    tmp[..., 5:],
                ],
                          dim=-1))
            outputs_classes.append(self.cls_branches[lvl](hs[lvl]))

        return {
            "bev_embed":
            bev_embed,
            "all_cls_scores":
            torch.stack(outputs_classes),
            "all_bbox_preds":
            torch.stack(outputs_coords),
            "occ_pred":
            occ_pred,
            "seg_preds":
            self.seg_decoder(
                self.feat_cropper(bev_ego_feat_2d, geometry.map_grid)),
        }


# ---------------------------------------------------------------------------
# Full model and graph entry points
# ---------------------------------------------------------------------------


class BEVFormerModelV2(nn.Module):
    """LLM-feature adaptor + UVTR view transform + perception heads.

    Attribute names and shapes match the released ``bev_modeling`` root, so
    ``load_state_dict`` needs no key mapping at all.
    """

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.cfg = cfg
        self.adaptor = SimpleFPN(dim=cfg.llm_dim,
                                 out_channels=cfg.embed_dim,
                                 scale_factors=(4.0, 2.0, 1.0, 0.5))
        self.vit_neck = SimpleFPN(dim=cfg.vit_dim,
                                  out_channels=cfg.embed_dim,
                                  scale_factors=(1.0, ))
        self.view_trans = Uni3DVoxelPoolDepth(cfg)
        self.uvtr_query_proj = nn.Conv2d(cfg.embed_dim * cfg.occ_pillar_h,
                                         cfg.embed_dim,
                                         kernel_size=1)
        self.depth_net = DepthNet(cfg.embed_dim,
                                  cfg.embed_dim,
                                  cfg.depth_channels,
                                  aspp_mid_channels=96)
        self.head = BEVFormerHead(cfg)

    def run_view_transform(
            self, img_vit_feats: torch.Tensor, img_llm_feats: torch.Tensor,
            voxel_indices: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        """Image taps to (four adaptor levels, ego voxel volume, UVTR BEV tokens).

        ``img_vit_feats`` is ``(N_cam, H, W, vit_dim)`` and ``img_llm_feats`` the
        merged ``(N_cam, H/2, W/2, llm_dim)`` image tokens, both channel-last.
        """
        mlvl_feats = self.adaptor(img_llm_feats.permute(0, 3, 1, 2))
        vit_feats = self.vit_neck(img_vit_feats.permute(0, 3, 1, 2))[0]
        depth = self.depth_net(vit_feats).softmax(dim=1)
        voxel_space = self.view_trans(vit_feats, depth, *voxel_indices)
        _, channels, depth_n, height, width = voxel_space.shape
        proj = self.uvtr_query_proj(
            voxel_space.reshape(1, channels * depth_n, height, width))
        uvtr_bev = proj.squeeze(0).permute(1, 2, 0).reshape(-1, channels)
        return (*(feat[None] for feat in mlvl_feats), voxel_space, uvtr_bev)

    def run_heads(
            self, mlvl_feats: Sequence[torch.Tensor],
            uvtr_bev_feat: torch.Tensor, uvtr_occ_feat: torch.Tensor,
            geometry: PerceptionGeometryInputs) -> Dict[str, torch.Tensor]:
        return self.head(mlvl_feats,
                         geometry,
                         uvtr_bev_feat=uvtr_bev_feat,
                         uvtr_occ_feat=uvtr_occ_feat)


class QwenDrivePerception(nn.Module):
    """The ``bev_modeling`` tree under its checkpoint namespace root."""

    def __init__(self, cfg: PerceptionConfig):
        super().__init__()
        self.bev_modeling = BEVFormerModelV2(cfg)

    def forward(self, img_vit_feats: torch.Tensor, img_llm_feats: torch.Tensor,
                voxel_indices: Sequence[torch.Tensor],
                geometry: PerceptionGeometryInputs) -> Dict[str, torch.Tensor]:
        *mlvl_feats, voxel_space, uvtr_bev = self.bev_modeling.run_view_transform(
            img_vit_feats, img_llm_feats, voxel_indices)
        return self.bev_modeling.run_heads(mlvl_feats, uvtr_bev, voxel_space,
                                           geometry)


class PerceptionViewTransformEngine(nn.Module):
    """Graph entry for the adaptor + depth + voxel-pooling engine."""

    def __init__(self, model: BEVFormerModelV2):
        super().__init__()
        self.model = model

    def forward(self, img_vit_feats: torch.Tensor, img_llm_feats: torch.Tensor,
                voxel_coords: torch.Tensor, point_indices: torch.Tensor,
                sort_indices: torch.Tensor, interval_starts: torch.Tensor,
                interval_lengths: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.model.run_view_transform(
            img_vit_feats, img_llm_feats,
            (voxel_coords, point_indices, sort_indices, interval_starts,
             interval_lengths))

    def get_onnx_export_args(
        self,
        device: str,
        dtype: torch.dtype,
    ) -> Tuple[tuple, List[str], List[str], tuple]:
        """Dummy inputs, names and (all-static) dynamic-shape descriptors.

        The index arrays are padded to :attr:`PerceptionConfig.max_voxel_points`
        rows, which is the frustum ceiling, so no dimension is dynamic and the
        interval table alone decides how many rows are real.
        """
        cfg = self.model.cfg
        num_points = cfg.max_voxel_points
        height, width = vit_tap_grid(cfg)
        llm_height, llm_width = llm_tap_grid(cfg)

        def zeros(*shape, dtype=dtype):
            return torch.zeros(shape, device=device, dtype=dtype)

        args = (
            zeros(cfg.num_cams, height, width, cfg.vit_dim),
            zeros(cfg.num_cams, llm_height, llm_width, cfg.llm_dim),
            zeros(num_points, 4, dtype=torch.int32),
            zeros(num_points, dtype=torch.int32),
            zeros(num_points, dtype=torch.int32),
            zeros(num_points, dtype=torch.int32),
            zeros(num_points, dtype=torch.int32),
        )
        output_names = [
            f"feat_level{level}" for level in range(cfg.num_feature_levels)
        ] + ["uvtr_occ_feat", "uvtr_bev_feat"]
        return (args, list(VIEW_INPUT_NAMES), output_names,
                tuple(None for _ in args))


class PerceptionHeadsEngine(nn.Module):
    """Graph entry for the BEV encoder, decoder and the three heads."""

    def __init__(self, model: BEVFormerModelV2):
        super().__init__()
        self.model = model

    def forward(self, *inputs: torch.Tensor) -> Dict[str, torch.Tensor]:
        levels = self.model.cfg.num_feature_levels
        return self.model.run_heads(
            inputs[:levels], inputs[levels], inputs[levels + 1],
            PerceptionGeometryInputs(*inputs[levels + 2:]))

    def get_onnx_export_args(
        self,
        geometry: PerceptionGeometryInputs,
        device: str,
        dtype: torch.dtype,
    ) -> Tuple[tuple, List[str], List[str], tuple]:
        """Dummy inputs for the four adaptor levels, the UVTR feeds and calibration.

        Only shapes are read here: the calibration inputs arrive as the flat
        ``PerceptionGeometryInputs`` field order, so a synthetic-rig geometry is
        as good as a real one for the export.
        """
        cfg = self.model.cfg
        levels = sca_spatial_shapes(cfg)
        num_bev = cfg.bev_h * cfg.bev_w
        args = tuple(
            torch.zeros((1, cfg.num_cams, cfg.embed_dim, height, width),
                        device=device,
                        dtype=dtype)
            for height, width in levels) + (
                torch.zeros(
                    (num_bev, cfg.embed_dim), device=device, dtype=dtype),
                torch.zeros(
                    (1, cfg.embed_dim, cfg.occ_pillar_h, cfg.bev_h, cfg.bev_w),
                    device=device,
                    dtype=dtype),
            ) + tuple(geometry)
        output_names = [
            "bev_embed", "all_cls_scores", "all_bbox_preds", "occ_pred",
            "seg_preds"
        ]
        input_names = list(HEADS_FEATURE_INPUT_NAMES) + list(GEOMETRY_FIELDS)
        # ``forward`` takes one ``*inputs`` slot, so torch.export wants the
        # per-argument specs nested inside it.
        return (args, input_names, output_names, (tuple(None for _ in args), ))


class PerceptionEngine(nn.Module):
    """Graph entry for the whole perception stack in one engine.

    The fused graph is the concatenation of the view-transform and heads
    graphs: the four adaptor levels and the UVTR volume stay internal, so only
    the calibration and the image taps come in and only the head outputs leave.
    """

    def __init__(self, model: BEVFormerModelV2):
        super().__init__()
        self.model = model

    def forward(self, *inputs: torch.Tensor) -> Dict[str, torch.Tensor]:
        view_inputs = inputs[:len(VIEW_INPUT_NAMES)]
        geometry = PerceptionGeometryInputs(*inputs[len(VIEW_INPUT_NAMES):])
        *mlvl_feats, voxel_space, uvtr_bev = (self.model.run_view_transform(
            view_inputs[0], view_inputs[1], view_inputs[2:]))
        return self.model.run_heads(mlvl_feats, uvtr_bev, voxel_space,
                                    geometry)

    def get_onnx_export_args(
        self,
        geometry: PerceptionGeometryInputs,
        device: str,
        dtype: torch.dtype,
    ) -> Tuple[tuple, List[str], List[str], tuple]:
        """Dummy inputs, names and (all-static) dynamic-shape descriptors.

        The view half contributes the image taps and the pooling index tables,
        the heads half contributes the calibration; the feature tensors that
        used to be the inter-engine bindings are dropped here because they are
        produced and consumed inside the fused graph.
        """
        view_args, view_names, _, _ = PerceptionViewTransformEngine(
            self.model).get_onnx_export_args(device, dtype)
        head_args, head_names, output_names, _ = PerceptionHeadsEngine(
            self.model).get_onnx_export_args(geometry, device, dtype)
        geometry_args = head_args[len(HEADS_FEATURE_INPUT_NAMES):]
        args = tuple(view_args) + tuple(geometry_args)
        input_names = list(view_names) + list(
            head_names[len(HEADS_FEATURE_INPUT_NAMES):])
        # ``forward`` takes one ``*inputs`` slot, so torch.export wants the
        # per-argument specs nested inside it.
        return (args, input_names, list(output_names),
                (tuple(None for _ in args), ))


# ---------------------------------------------------------------------------
# Weight loading + factory
# ---------------------------------------------------------------------------

_PERCEPTION_PREFIX = "bev_modeling."


def build_qwen_drive_perception(cfg: PerceptionConfig,
                                weights: Dict[str, torch.Tensor],
                                dtype: torch.dtype) -> QwenDrivePerception:
    """Construct the perception tree and strict-load the ``bev_modeling.*`` weights.

    Strict load is the audit gate: any missing or unexpected checkpoint key
    raises, so the module tree and the released tensor names cannot drift apart.
    """
    state = {
        key[len(_PERCEPTION_PREFIX):]: tensor.to(dtype)
        for key, tensor in weights.items()
        if key.startswith(_PERCEPTION_PREFIX)
    }
    if not state:
        raise ValueError(
            "perception checkpoint contains no 'bev_modeling.*' tensors")
    model = QwenDrivePerception(cfg)
    model = model.to(dtype)
    model.bev_modeling.load_state_dict(state, strict=True)
    logger.info("Loaded %d perception tensors", len(state))
    model.eval()
    return model
