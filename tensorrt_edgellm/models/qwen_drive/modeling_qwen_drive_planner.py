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
"""From-scratch Qwen-Drive planning expert for dynamo ONNX export.

Wraps one clean-endpoint flow-matching denoising step: the network predicts the
clean trajectory x-hat and the step update is
``x <- x + (x-hat - x) / max(1 - t0, min_one_minus_t) * (t1 - t0)``.

Joint attention concatenates the VLM's cached scene K/V (read-only graph
inputs, one pair per ``layers_per_kv`` expert layers) with the waypoint tokens'
own K/V, so no KV-cache update op is needed and the graph has a single output.

TRT native ops: ``trt::rope_onnx`` (partial rotary over the leading rotary_dim
channels of each head) and ``trt::attention_onnx`` (non-causal, additive mask,
GQA). Module and parameter names mirror the official ``planning_expert`` so
checkpoint keys load strictly after stripping the ``planning_expert.`` prefix.
"""

from __future__ import annotations

import logging
import math
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ...config import PlannerConfig

logger = logging.getLogger(__name__)


def _wrap_heading(trajectory: torch.Tensor) -> torch.Tensor:
    """Wrap the heading channel of a ``(..., 3)`` trajectory into ``[-pi, pi)``."""
    heading = torch.remainder(trajectory[..., 2:3] + math.pi,
                              2 * math.pi) - math.pi
    return torch.cat([trajectory[..., :2], heading], dim=-1)


def _one_hot(index: torch.Tensor, num_classes: int,
             dtype: torch.dtype) -> torch.Tensor:
    """One-hot encode, mapping out-of-range indices to an all-zero row."""
    valid = (index >= 0) & (index < num_classes)
    onehot = F.one_hot(index.clamp(0, num_classes - 1).long(),
                       num_classes).to(dtype)
    return onehot * valid.to(dtype).unsqueeze(-1)


def _mlp(in_features: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden))


class RMSNorm(nn.Module):

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, dim: int, scale: float) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        decay = math.log(10000) / (half - 1)
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * -decay)
        angles = self.scale * t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class FourierFeatureEncoder(nn.Module):
    """Per-channel Fourier features of a waypoint, then an MLP.

    The frequency table is rebuilt in the module's compute dtype on every call:
    training stored it in bfloat16, so its rounding is part of the features the
    weights expect.
    """

    def __init__(self, point_dim: int, hidden: int, num_features: int,
                 max_frequency: float) -> None:
        super().__init__()
        self.num_features = num_features
        self.max_frequency = max_frequency
        self.net = _mlp(point_dim * num_features * 2, hidden)

    def forward(self, waypoints: torch.Tensor) -> torch.Tensor:
        weight = self.net[0].weight
        freqs = torch.logspace(
            0,
            math.log10(self.max_frequency),
            steps=self.num_features,
            device=weight.device,
            dtype=weight.dtype,
        )
        angles = waypoints.float().unsqueeze(-1) * freqs * (2 * math.pi)
        features = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        return self.net(features.to(waypoints.dtype))


def _apply_partial_rope(
    x: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Rotate the leading ``rotary_dim`` channels of ``(B, heads, L, head_dim)``.

    ``trt::RotaryEmbedding`` rotates a whole head, so channels beyond
    ``rotary_dim`` are sliced off and concatenated back unchanged, mirroring the
    official ``_apply_rotary`` partial-rotary semantics.
    """
    from ..ops import rope_onnx

    rotated = rope_onnx(x[..., :rotary_dim], rope_cos, rope_sin, position_ids)
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


class PlannerLayer(nn.Module):
    """One joint-attention diffusion-transformer layer (adaLN-gated, SwiGLU)."""

    def __init__(self, cfg: PlannerConfig) -> None:
        super().__init__()
        hidden = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.heads_per_group = self.num_heads // self.num_kv_heads
        self.rotary_dim = cfg.rotary_dim
        self.attention_scale = cfg.head_dim**-0.5

        # Fused projection in the VLM's layout: per key/value group, the query
        # heads and their output gates come first, then one key and one value head.
        qkv_out = self.num_kv_heads * (self.heads_per_group * 2 +
                                       2) * self.head_dim
        self.input_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(hidden, qkv_out, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim,
                                hidden,
                                bias=False)

        self.post_attention_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.gate_up_proj = nn.Linear(hidden,
                                      cfg.intermediate_size * 2,
                                      bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, hidden, bias=False)

        self.adaln_modulation = nn.Sequential(nn.SiLU(),
                                              nn.Linear(hidden, 6 * hidden))

    def _split_qkv(self, fused: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch, length, _ = fused.shape
        head_dim, groups, per_group = self.head_dim, self.num_kv_heads, self.heads_per_group
        fused = fused.view(batch, length, groups,
                           (per_group * 2 + 2) * head_dim)
        gated_query, key, value = torch.split(
            fused, [per_group * 2 * head_dim, head_dim, head_dim], dim=3)
        query, gate = torch.chunk(gated_query, 2, dim=-1)
        return (
            query.reshape(batch, length, self.num_heads, head_dim),
            gate.reshape(batch, length, self.num_heads, head_dim),
            key.reshape(batch, length, groups, head_dim),
            value.reshape(batch, length, groups, head_dim),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        scene_key: torch.Tensor,
        scene_value: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        from ..ops import attention_onnx

        bsz, length, _ = hidden_states.shape
        modulation = self.adaln_modulation(condition).chunk(6, dim=-1)
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (
            m.unsqueeze(1) for m in modulation)

        residual = hidden_states
        x = self.input_layernorm(hidden_states) * (1 + scale_attn) + shift_attn
        query, gate, key, value = self._split_qkv(self.qkv_proj(x))
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)
        query = _apply_partial_rope(query, rope_cos, rope_sin, position_ids,
                                    self.rotary_dim)
        key = _apply_partial_rope(key, rope_cos, rope_sin, position_ids,
                                  self.rotary_dim)

        attn = attention_onnx(
            query,
            torch.cat([scene_key, key], dim=2),
            torch.cat([scene_value, value], dim=2),
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.attention_scale,
        )
        attn = attn.transpose(1, 2).reshape(bsz, length, -1)
        attn = attn * torch.sigmoid(gate.reshape(bsz, length, -1))
        # (1+gate)*proj reaches ~4e5 and gate*up ~1e8; the gated-residual
        # accumulations run in fp32 to bound bf16 rounding on the ~1e10
        # residual outlier this checkpoint carries
        hidden_states = (
            residual.float() +
            (1 + gate_attn.float()) * self.o_proj(attn).float()).to(
                residual.dtype)

        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states) * (
            1 + scale_ffn) + shift_ffn
        swiglu_gate, swiglu_up = self.gate_up_proj(x).chunk(2, dim=-1)
        # FFN GEMM path in bf16 (matches the official expert's pure-bf16 FFN);
        # only the gated-residual accumulation above stays fp32 for the 1e10
        # residual outlier.
        swiglu = F.silu(swiglu_gate) * swiglu_up
        out = self.down_proj(swiglu)
        return (residual.float() + (1 + gate_ffn.float()) * out.float()).to(
            residual.dtype)


class QwenDrivePlanner(nn.Module):
    """One clean-endpoint flow-matching denoising step, for ONNX export.

    The C++ runtime feeds the VLM's snapshot scene K/V, a per-batch MRoPE table
    and the raw (unnormalized) history; normalization, query fusion, joint
    attention and the Euler update all live inside the graph. The 10-step
    sampling loop lives outside, re-feeding ``denoised_trajectory`` as the next
    step's ``noise_trajectory``.
    """

    def __init__(self, cfg: PlannerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_waypoints = cfg.n_waypoints
        self.num_kv_sources = cfg.num_hidden_layers // cfg.layers_per_kv
        self.layers_per_kv = cfg.layers_per_kv
        self.rotary_dim = cfg.rotary_dim
        self.min_one_minus_t = cfg.min_one_minus_t
        self.nav_command_classes = cfg.nav_command_classes
        hidden = cfg.hidden_size

        self.trajectory_proj = nn.Linear(cfg.action_dim, hidden)
        self.fourier_encoder = FourierFeatureEncoder(cfg.action_dim, hidden,
                                                     cfg.fourier_num_features,
                                                     cfg.fourier_max_frequency)
        self.waypoint_embed = nn.Embedding(cfg.n_waypoints, hidden)
        self.time_embed = SinusoidalTimeEmbedding(cfg.time_embed_dim,
                                                  cfg.time_embed_scale)
        self.time_mlp = _mlp(cfg.time_embed_dim, hidden)
        self.nav_mlp = _mlp(cfg.nav_command_classes, hidden)
        self.ego_mlp = _mlp(cfg.ego_status_dim, hidden)

        history_dim = (cfg.num_history_points -
                       1) * cfg.action_dim + cfg.nav_command_classes
        dynamics_dim = cfg.num_history_points * cfg.history_dynamics_dim
        self.history_encoder = _mlp(history_dim, hidden)
        self.history_velocity_encoder = _mlp(dynamics_dim, hidden)
        self.history_acceleration_encoder = _mlp(dynamics_dim, hidden)
        # Waypoint queries fuse: noisy waypoint, its Fourier features, flow time,
        # history poses, waypoint index, history velocity and history acceleration.
        self.query_fusion = _mlp(hidden * 7, hidden)

        self.layers = nn.ModuleList(
            PlannerLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.final_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(hidden, cfg.action_dim)

        # Plain fp32 constant, not a parameter: stays out of state_dict (strict
        # load) and survives .to(dtype) so history is normalized in fp32.
        self._trajectory_scale = torch.tensor(tuple(cfg.trajectory_scale),
                                              dtype=torch.float32)

    @property
    def dtype(self) -> torch.dtype:
        return self.out_proj.weight.dtype

    def forward(
        self,
        noise_trajectory: torch.Tensor,
        time_steps_t0: torch.Tensor,
        time_steps_t1: torch.Tensor,
        scene_lengths: torch.Tensor,
        rope_rotary_cos_sin: torch.Tensor,
        attention_pos_id: torch.Tensor,
        history: torch.Tensor,
        history_velocity: torch.Tensor,
        history_acceleration: torch.Tensor,
        ego_status: torch.Tensor,
        nav_command: torch.Tensor,
        *scene_caches: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.dtype
        scene_k_caches = scene_caches[:self.num_kv_sources]
        scene_v_caches = scene_caches[self.num_kv_sources:]
        # Scene caches arrive in the deployment's kv_cache_dtype (fp16);
        # promote them here so the joint-attention concat and GEMMs stay in
        # the compute dtype instead of type-promoting to fp32.
        scene_k_caches = [cache.to(dtype) for cache in scene_k_caches]
        scene_v_caches = [cache.to(dtype) for cache in scene_v_caches]
        bsz = noise_trajectory.shape[0]
        q_len = self.n_waypoints

        time_condition = self.time_mlp(
            self.time_embed(time_steps_t0).to(dtype))
        nav_onehot = _one_hot(nav_command, self.nav_command_classes, dtype)
        condition = (time_condition + self.nav_mlp(nav_onehot) +
                     self.ego_mlp(ego_status.to(dtype)))

        # In-graph normalize_history: re-reference to the oldest pose, wrap
        # heading, drop the origin row, scale to network units.
        history_norm = _wrap_heading(
            history - history[:, 0:1, :])[:, 1:, :] / self._trajectory_scale
        pose_query = self.history_encoder(
            torch.cat([history_norm.to(dtype).reshape(bsz, -1), nav_onehot],
                      dim=-1))
        velocity_query = self.history_velocity_encoder(
            history_velocity.to(dtype).reshape(bsz, -1))
        acceleration_query = self.history_acceleration_encoder(
            history_acceleration.to(dtype).reshape(bsz, -1))

        waypoints = noise_trajectory.to(dtype)
        waypoint_index = torch.arange(q_len, device=noise_trajectory.device)
        broadcast = [
            self.trajectory_proj(waypoints),
            self.fourier_encoder(waypoints),
            time_condition.unsqueeze(1).expand(-1, q_len, -1),
            pose_query.unsqueeze(1).expand(-1, q_len, -1),
            self.waypoint_embed(waypoint_index).unsqueeze(0).expand(
                bsz, -1, -1).to(dtype),
            velocity_query.unsqueeze(1).expand(-1, q_len, -1),
            acceleration_query.unsqueeze(1).expand(-1, q_len, -1),
        ]
        hidden_states = self.query_fusion(torch.cat(broadcast, dim=-1))

        # Per-batch flattened rope table: row (b, w) lives at index b * q_len + w,
        # the value attention_pos_id carries. Each request has its own anchor, so
        # unlike a shared row-0 table every batch row needs its own rows.
        table = rope_rotary_cos_sin.reshape(bsz * q_len, -1)
        half = self.rotary_dim // 2
        rope_cos = table[:, :half].to(dtype)
        rope_sin = table[:, half:].to(dtype)

        # Additive joint-attention mask: scene columns beyond scene_lengths are
        # zero padding; the experts' own waypoint columns always attend.
        max_cap = scene_k_caches[0].shape[2]
        scene_pos = torch.arange(max_cap,
                                 device=noise_trajectory.device,
                                 dtype=torch.int32).view(1, 1, 1, -1)
        scene_mask = torch.zeros(bsz,
                                 1,
                                 q_len,
                                 max_cap,
                                 dtype=dtype,
                                 device=noise_trajectory.device)
        scene_mask = scene_mask.masked_fill(
            scene_pos >= scene_lengths.view(-1, 1, 1, 1), float("-inf"))
        expert_mask = torch.zeros(bsz,
                                  1,
                                  q_len,
                                  q_len,
                                  dtype=dtype,
                                  device=noise_trajectory.device)
        attn_mask = torch.cat([scene_mask, expert_mask], dim=-1)

        for index, layer in enumerate(self.layers):
            scene_k = scene_k_caches[index // self.layers_per_kv]
            scene_v = scene_v_caches[index // self.layers_per_kv]
            hidden_states = layer(
                hidden_states,
                scene_k,
                scene_v,
                rope_cos,
                rope_sin,
                attention_pos_id,
                attn_mask,
                condition,
            )

        endpoint = self.out_proj(self.final_layernorm(hidden_states)).float()

        dt = (time_steps_t1 - time_steps_t0).view(-1, 1, 1)
        remaining = torch.clamp((1.0 - time_steps_t0).view(-1, 1, 1),
                                min=self.min_one_minus_t)
        return noise_trajectory + (endpoint -
                                   noise_trajectory) / remaining * dt

    def get_onnx_export_args(
        self,
        max_kv_cache_capacity: int,
        device: str,
    ) -> Tuple[tuple, list, list, tuple]:
        """Build dummy inputs, names, and dynamic shapes for ONNX export."""
        cfg = self.cfg
        n_kv_sources = self.num_kv_sources
        B = 1
        L = cfg.n_waypoints

        noise_trajectory = torch.randn(B,
                                       L,
                                       cfg.action_dim,
                                       device=device,
                                       dtype=torch.float32)
        t0 = torch.zeros(B, device=device, dtype=torch.float32)
        t1 = torch.full((B, ),
                        1.0 / cfg.num_denoise_steps,
                        device=device,
                        dtype=torch.float32)
        scene_lengths = torch.full((B, ),
                                   3027,
                                   device=device,
                                   dtype=torch.int32)
        rope_cos_sin = torch.randn(B,
                                   L,
                                   cfg.rotary_dim,
                                   device=device,
                                   dtype=torch.float32)
        pos_ids = torch.arange(L, device=device,
                               dtype=torch.int32).unsqueeze(0)
        history = torch.randn(B,
                              cfg.num_history_points,
                              cfg.action_dim,
                              device=device,
                              dtype=torch.float32)
        history_velocity = torch.randn(B,
                                       cfg.num_history_points,
                                       cfg.history_dynamics_dim,
                                       device=device,
                                       dtype=torch.float32)
        history_acceleration = torch.randn(B,
                                           cfg.num_history_points,
                                           cfg.history_dynamics_dim,
                                           device=device,
                                           dtype=torch.float32)
        ego_status = torch.randn(B,
                                 cfg.ego_status_dim,
                                 device=device,
                                 dtype=torch.float32)
        nav_command = torch.zeros(B, device=device, dtype=torch.int32)

        cache_shape = (B, cfg.num_key_value_heads, max_kv_cache_capacity,
                       cfg.head_dim)
        # The runtime gathers scene K/V straight out of the LLM's paged KV
        # pool, so the graph inputs carry the deployment's kv_cache_dtype
        # (fp16), not the planner's compute dtype. forward() casts them to
        # the compute dtype at entry; declaring them fp16 here keeps the
        # binding contract aligned with the fp16 buffer the runner feeds.
        scene_caches = [
            torch.randn(cache_shape, device=device, dtype=torch.float16)
            for _ in range(2 * n_kv_sources)
        ]

        args = tuple([
            noise_trajectory,
            t0,
            t1,
            scene_lengths,
            rope_cos_sin,
            pos_ids,
            history,
            history_velocity,
            history_acceleration,
            ego_status,
            nav_command,
        ] + scene_caches)

        input_names = ([
            "noise_trajectory",
            "time_steps_t0",
            "time_steps_t1",
            "scene_lengths",
            "rope_rotary_cos_sin",
            "attention_pos_id",
            "history",
            "history_velocity",
            "history_acceleration",
            "ego_status",
            "nav_command",
        ] + [f"scene_k_cache_{j}" for j in range(n_kv_sources)] +
                       [f"scene_v_cache_{j}" for j in range(n_kv_sources)])

        output_names = ["denoised_trajectory"]

        batch = torch.export.Dim("batch_size")
        # 12 entries matching forward() signature: 11 named args + *scene_caches.
        dynamic_shapes: tuple = (
            {
                0: batch
            },  # noise_trajectory
            {
                0: batch
            },  # time_steps_t0
            {
                0: batch
            },  # time_steps_t1
            {
                0: batch
            },  # scene_lengths
            {
                0: batch
            },  # rope_rotary_cos_sin
            {
                0: batch
            },  # attention_pos_id
            {
                0: batch
            },  # history
            {
                0: batch
            },  # history_velocity
            {
                0: batch
            },  # history_acceleration
            {
                0: batch
            },  # ego_status
            {
                0: batch
            },  # nav_command
            tuple({0: batch}
                  for _ in range(2 * n_kv_sources)),  # *scene_caches
        )

        return args, input_names, output_names, dynamic_shapes


# ---------------------------------------------------------------------------
# Weight loading + factory
# ---------------------------------------------------------------------------

_PLANNER_PREFIX = "planning_expert."


def build_qwen_drive_planner(cfg: PlannerConfig, weights: dict,
                             dtype: torch.dtype) -> QwenDrivePlanner:
    """Construct the planner and strict-load ``planning_expert.*`` weights.

    Checkpoint keys map 1:1 onto the module tree after stripping the prefix;
    strict load is the audit gate (V-B0): any missing or unexpected key raises.
    """
    model = QwenDrivePlanner(cfg)
    model = model.to(dtype)
    state = {
        key[len(_PLANNER_PREFIX):]: tensor.to(dtype)
        for key, tensor in weights.items() if key.startswith(_PLANNER_PREFIX)
    }
    if not state:
        raise ValueError(
            "planner checkpoint contains no 'planning_expert.*' tensors")
    model.load_state_dict(state, strict=True)
    logger.info("Loaded %d planning expert tensors", len(state))
    model.eval()
    return model
