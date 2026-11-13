# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
ONNX export for from-scratch visual and audio encoders.

Replaces the former ``export_visual.py`` / ``export_audio.py`` pair with a
single unified module.  Both encoder types share the same dynamo export path;
the only difference is how the model is built and how its I/O spec is provided.

Visual encoders — I/O spec via ``model.get_onnx_export_args(config, device)``:
    - Qwen3-VL         (model_type ``qwen3_vl``, ``qwen3_omni``)
    - Qwen3.5          (model_type ``qwen3_5``, ``qwen3_5_moe``)
    - Qwen2.5-VL       (model_type ``qwen2_5_vl``)
    - InternVL3        (model_type ``internvl_chat``)
    - InternVL3 HF     (model_type ``internvl``)
    - Phi-4 Multimodal (model_type ``phi4mm``, ``phi4_multimodal``)
    - Gemma4            (model_type ``gemma4``)
    - Gemma4 Unified    (model_type ``gemma4_unified``)
    - Nemotron-Omni    (model_type ``NemotronH_Nano_VL_V2`` or
      ``NemotronH_Nano_Omni_Reasoning_V3``)

Audio encoders — I/O spec defined internally or via ``model.get_onnx_export_args``:
    - Qwen3-ASR    (model_type ``qwen3_asr``)
    - Qwen3-Omni   (model_type ``qwen3_omni``, ``qwen3_omni_thinker``)
    - Gemma4 Unified (model_type ``gemma4_unified``)
    - Nemotron-Omni (model_type ``NemotronH_Nano_VL_V2`` or
      ``NemotronH_Nano_Omni_Reasoning_V3``)

Note: Qwen3-TTS has NO audio encoder.  Its Talker/CodePredictor are LLM
decoders exported via the standard LLM pipeline.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import torch
import torch.nn as nn

from .dynamo_translations import build_custom_translation_table
from .export import (_OPSET_VERSION, _cast_fp32_conv_kernels,
                     _fix_initializer_dtypes, _fix_nvfp4_weight_dtype,
                     _permissive_inline_opset,
                     _strip_onnxscript_internal_attrs,
                     setup_fp8_qkv_scales_for_export)

if TYPE_CHECKING:
    from ..config import ModelConfig

logger = logging.getLogger(__name__)

__all__ = [
    "export_visual_onnx",
    "export_audio_onnx",
    "export_action_onnx",
    "export_qwen_drive_planner_onnx",
]

# ---------------------------------------------------------------------------
# Visual encoder registry
# ---------------------------------------------------------------------------

_NEMOTRON_OMNI_MODEL_TYPES: frozenset[str] = frozenset([
    "NemotronH_Nano_VL_V2",
    "NemotronH_Nano_Omni_Reasoning_V3",
])

# Maps model_type → internal family name
_VISUAL_REGISTRY: dict[str, str] = {
    "qwen3_vl": "qwen3_vl",
    # Qwen3-Omni (dense and MoE) reuses Qwen3-VL's computation graph but
    # uses HF Qwen3-Omni parameter naming (``thinker.visual.merger.ln_q``,
    # ``mlp.0/2``, ``merger_list``).  Dispatch to a dedicated family that
    # translates ckpt keys before delegating to build_qwen3_vl_visual.
    "qwen3_omni": "qwen3_omni",
    "qwen3_omni_moe": "qwen3_omni",
    "qwen3_omni_next": "qwen3_omni_next",
    "qwen3_5": "qwen3_5",
    "qwen3_5_moe": "qwen3_5",
    # Qwen-Drive: byte-identical Qwen3.5 visual tower nested under vlm_config;
    # the export path pre-remaps ``vlm.model.visual.*`` weights and lifts the
    # nested sub-configs, so the plain qwen3_5 family builds it as-is.
    "qwen_drive": "qwen3_5",
    "qwen2_5_vl": "qwen2_5_vl",
    "internvl_chat": "internvl3",
    "internvl": "internvl3_5",
    "phi4mm": "phi4mm",
    "phi4_multimodal": "phi4mm",
    "gemma4": "gemma4",
    "gemma4_unified": "gemma4_unified",
    "NemotronH_Nano_VL_V2": "nemotron_omni",
    "NemotronH_Nano_Omni_Reasoning_V3": "nemotron_omni",
    # Cosmos3-Edge reasoner: SigLIP2 packed-patch ViT + Qwen3-VL-style
    # PatchMerger, exported on the qwen3_vl visual ONNX I/O contract.
    "cosmos3_edge": "cosmos3_reasoner",
    # Muse-Glimmer: Linear patch embed + learned
    # interpolated position table, alternating window/full attention with 2D
    # interleaved RoPE, pixel_shuffle merge + adapter/projection.
    "muse_glimmer": "muse_glimmer",
    "muse_glimmer_vision": "muse_glimmer",
}

# Maps family → dotted module path inside tensorrt_edgellm
_VISUAL_FAMILY_MODULE: dict[str, str] = {
    "qwen3_vl":
    "tensorrt_edgellm.models.qwen3_vl.modeling_qwen3_vl_visual",
    "qwen3_omni":
    "tensorrt_edgellm.models.qwen3_omni.modeling_qwen3_omni_visual",
    "qwen3_omni_next":
    "tensorrt_edgellm.models.qwen3_omni_next.modeling_qwen3_omni_next_visual",
    "qwen3_5":
    "tensorrt_edgellm.models.qwen3_5.modeling_qwen3_5_visual",
    "qwen2_5_vl":
    "tensorrt_edgellm.models.qwen2_5_vl.modeling_qwen2_5_vl_visual",
    "internvl3":
    "tensorrt_edgellm.models.internvl3.modeling_internvl3_visual",
    "internvl3_5":
    "tensorrt_edgellm.models.internvl3_5.modeling_internvl3_5_visual",
    "phi4mm":
    "tensorrt_edgellm.models.phi4mm.modeling_phi4mm_visual",
    "gemma4":
    "tensorrt_edgellm.models.gemma4.modeling_gemma4_visual",
    "gemma4_unified":
    "tensorrt_edgellm.models.gemma4.modeling_gemma4_unified_visual",
    "nemotron_omni":
    "tensorrt_edgellm.models.nemotron_omni.modeling_nemotron_omni_visual",
    "cosmos3_reasoner":
    "tensorrt_edgellm.models.cosmos3_reasoner.modeling_cosmos3_reasoner_visual",
    "muse_glimmer":
    "tensorrt_edgellm.models.muse_glimmer.modeling_muse_glimmer_visual",
}

# Maps family → build function name in that module
_VISUAL_FAMILY_BUILD_FN: dict[str, str] = {
    "qwen3_vl": "build_qwen3_vl_visual",
    "qwen3_omni": "build_qwen3_omni_visual",
    "qwen3_omni_next": "build_qwen3_omni_next_visual",
    "qwen3_5": "build_qwen3_5_visual",
    "qwen2_5_vl": "build_qwen25_vl_visual",
    "internvl3": "build_internvl_visual",
    "internvl3_5": "build_internvl3_5_visual",
    "phi4mm": "build_phi4mm_visual",
    "gemma4": "build_gemma4_visual",
    "gemma4_unified": "build_gemma4_unified_visual",
    "nemotron_omni": "build_nemotron_omni_visual",
    "cosmos3_reasoner": "build_cosmos3_reasoner_visual",
    "muse_glimmer": "build_muse_glimmer_visual",
}

# ---------------------------------------------------------------------------
# Audio encoder registry
# ---------------------------------------------------------------------------

_AUDIO_MODEL_TYPES: frozenset[str] = frozenset([
    "nemotron3_5_asr",
    "qwen3_asr",
    "qwen3_omni",
    "qwen3_omni_thinker",
    "qwen3_omni_moe",
    "qwen3_omni_moe_thinker",
    "gemma4",
    "qwen3_omni_next",
    "qwen3_omni_next_thinker",
    "gemma4_unified",
    *_NEMOTRON_OMNI_MODEL_TYPES,
    # qwen3_tts intentionally excluded: Qwen3-TTS has NO audio encoder.
])

# Safetensors key prefix per audio model type.
# Qwen3-ASR checkpoints (including 0.6B) embed the audio tower under
# ``thinker.audio_tower.*``, matching the Qwen3-Omni layout.
_AUDIO_KEY_PREFIX: dict[str, str] = {
    "qwen3_asr": "thinker.audio_tower.",
    "qwen3_omni": "thinker.audio_tower.",
    "qwen3_omni_thinker": "thinker.audio_tower.",
    "qwen3_omni_moe": "thinker.audio_tower.",
    "qwen3_omni_moe_thinker": "thinker.audio_tower.",
    "gemma4": "model.audio_tower.",
    "qwen3_omni_next": "thinker.audio_tower.",
    "qwen3_omni_next_thinker": "thinker.audio_tower.",
}

# ---------------------------------------------------------------------------
# Visual config extraction
# ---------------------------------------------------------------------------


def _get_visual_config(model_type: str, config: dict) -> dict:
    """Extract visual encoder sub-config from the full model config."""
    if model_type in ("qwen3_vl", "qwen3_omni", "qwen3_omni_moe",
                      "qwen3_omni_next", "qwen3_5", "qwen3_5_moe",
                      "qwen2_5_vl", "qwen_drive"):
        # Qwen3-Omni (dense + MoE) / Qwen3-Next Omni store vision_config nested under
        # thinker_config; other Qwen VL variants keep it at the root.
        return (config.get("vision_config")
                or config.get("thinker_config", {}).get("vision_config")
                or config)
    if (model_type in ("internvl", "internvl_chat", "gemma4", "gemma4_unified",
                       "cosmos3_edge", "muse_glimmer", "muse_glimmer_vision")
            or model_type in _NEMOTRON_OMNI_MODEL_TYPES):
        # InternVL / Gemma4 / Nemotron-Omni / Cosmos3-Edge / Muse-Glimmer need
        # the full config (vision + text + projection/runtime fields).
        return config
    if model_type in ("phi4mm", "phi4_multimodal"):
        # Phi-4mm visual config is hardcoded (not in config.json).
        # Values match vision_siglip_navit.py::get_siglip_vision_model().
        vcfg: dict = {
            "hidden_size": 1152,
            "image_size": 448,
            "intermediate_size": 4304,
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "patch_size": 14,
            "feature_layer": -2,
        }
        vcfg["proj_hidden_size"] = config["hidden_size"]
        return vcfg
    return config


# ---------------------------------------------------------------------------
# Shared dynamo export helper
# ---------------------------------------------------------------------------


def _run_dynamo_export(
    model: nn.Module,
    dynamo_inputs: tuple | dict[str, torch.Tensor],
    output_path: str,
    onnx_input_names: list[str],
    output_names: list[str],
    dynamic_shapes: dict,
) -> None:
    model.eval()
    translation_table = build_custom_translation_table()

    def _count_export_leaves(value, *, root: bool = False) -> int:
        if root and isinstance(value, dict):
            return len(value)
        if isinstance(value, (tuple, list)):
            return sum(_count_export_leaves(v) for v in value)
        return 1

    num_dynamo_inputs = _count_export_leaves(dynamo_inputs, root=True)
    num_dynamic_shapes = _count_export_leaves(dynamic_shapes, root=True)
    assert num_dynamo_inputs == len(onnx_input_names) and \
        num_dynamo_inputs == num_dynamic_shapes, \
        f"dynamo_inputs: {num_dynamo_inputs}, onnx_input_names: {len(onnx_input_names)}, dynamic_shapes: {num_dynamic_shapes}"

    if isinstance(dynamo_inputs, dict):
        args = ()
        kwargs = dynamo_inputs
    else:
        assert isinstance(dynamo_inputs, tuple)
        args = dynamo_inputs
        kwargs = {}

    logger.info("Exporting ONNX to %s (opset %d) ...", output_path,
                _OPSET_VERSION)
    with _permissive_inline_opset():
        prog = torch.onnx.export(
            model,
            args,
            kwargs=kwargs,
            dynamo=True,
            input_names=onnx_input_names,
            output_names=output_names,
            dynamic_shapes=dynamic_shapes,
            opset_version=_OPSET_VERSION,
            custom_translation_table=translation_table,
            external_data=True,
            optimize=True,
        )
    prog.save(output_path, external_data=True)
    with open(output_path, "rb") as _f:
        os.fsync(_f.fileno())
    logger.info("Export complete: %s", output_path)


# ---------------------------------------------------------------------------
# Visual encoder export
# ---------------------------------------------------------------------------


def export_visual_onnx(
    model_dir: str,
    output_path: str,
    weights: dict,
    config: dict,
    model_type: str,
    model_config: "ModelConfig",
    dtype: torch.dtype = torch.float16,
    emit_patch_features: bool = False,
) -> None:
    """Export a from-scratch visual encoder to ONNX.

    Args:
        model_dir:    Source checkpoint directory (for reference; weights
                      already loaded by the caller).
        output_path:  Destination ``.onnx`` file path.
        weights:      Flat ``{key: tensor}`` dict loaded from safetensors.
        config:       Full model ``config.json`` dict.
        model_type:   Value of ``config.json["model_type"]``.
        model_config: Top-level ``ModelConfig``.  All family ``build_fn``s
                      accept it and dispatch their linear layers through
                      ``make_linear``; an FP16 checkpoint produces
                      ``FP16Linear`` everywhere.
        dtype:        Weight dtype (default ``float16``).
        emit_patch_features:
                      Expose the pre-merge ViT patch grid (``merger.norm``
                      output) as a second graph output for stages that cannot
                      use the merged embedding.
    """
    device = "cpu"
    if model_type not in _VISUAL_REGISTRY:
        raise ValueError(f"Unsupported visual model_type {model_type!r}. "
                         f"Supported: {sorted(_VISUAL_REGISTRY)}")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    family = _VISUAL_REGISTRY[model_type]
    vcfg = _get_visual_config(model_type, config)

    # Build the from-scratch model using a package-relative import so source
    # checkouts and installed wheels resolve the same implementation.
    _PKG_ROOT = "tensorrt_edgellm"
    _rel = "." + _VISUAL_FAMILY_MODULE[family][len(_PKG_ROOT):]
    mod = importlib.import_module(_rel, package=__package__)
    build_fn = getattr(mod, _VISUAL_FAMILY_BUILD_FN[family])
    logger.info("Building %s visual model ...", family)
    visual_model: nn.Module = build_fn(vcfg,
                                       weights,
                                       model_config=model_config,
                                       dtype=dtype)
    visual_model = visual_model.to(device)
    visual_model.eval()
    if emit_patch_features:
        if not hasattr(visual_model, "emit_patch_features"):
            raise ValueError(
                f"visual family {family!r} has no pre-merge patch output")
        visual_model.emit_patch_features = True

    # Surface FP8 MHA scales onto attention modules so dynamo sees them as
    # Python-float constants. No-op when FP8 MHA is not enabled.
    setup_fp8_qkv_scales_for_export(visual_model)

    # I/O spec is provided by the model class
    dynamo_inputs, onnx_input_names, output_names, dynamic_shapes = (
        visual_model.get_onnx_export_args(vcfg, device))

    _run_dynamo_export(visual_model, dynamo_inputs, output_path,
                       onnx_input_names, output_names, dynamic_shapes)

    # TRT-compat post-processing for quantized weights — same passes the LLM
    # path runs in ``export.py``.  Without these, NVFP4 weights stay as INT8
    # initializers and TRT's DequantizeLinear can't expand the packed dim.
    if model_config is not None:
        nvfp4 = model_config.quant.uses_nvfp4_weights
        mxfp8 = model_config.quant.uses_mxfp8_weights
        if nvfp4:
            _fix_nvfp4_weight_dtype(output_path)
        if mxfp8:
            _strip_onnxscript_internal_attrs(output_path)
        if nvfp4 or mxfp8:
            # Visual graphs legitimately keep FP32 constants from in-body
            # ``.float()`` casts (RMSNorm computes in FP32); skip the FP32→FP16
            # downgrade that the LLM path uses for tied-lm_head BF16 fixup.
            _fix_initializer_dtypes(output_path,
                                    dedup_dql_scales=True,
                                    cast_fp32_weights_to_fp16=False)

    # Phi-4mm sidecar tensors (GN projection weights)
    if family == "phi4mm":
        sidecar_path = visual_model.save_onnx_sidecar(
            os.path.dirname(os.path.abspath(output_path)))
        logger.info("Saved Phi-4mm GN projection sidecar: %s", sidecar_path)

    # Nemotron-Omni sidecar tensors (runtime-executed patch embedder GEMM
    # weights + raw pos_embed; see modeling_nemotron_omni_visual docstring).
    if family == "nemotron_omni":
        sidecar_path = visual_model.save_onnx_sidecar(
            os.path.dirname(os.path.abspath(output_path)))
        logger.info("Saved Nemotron-Omni embedder sidecar: %s", sidecar_path)


# ---------------------------------------------------------------------------
# Audio encoder export
# ---------------------------------------------------------------------------


def export_audio_onnx(
    model_dir: str,
    output_path: str,
    weights: dict,
    config: dict,
    model_type: str,
    model_config: "ModelConfig | None" = None,
    dtype: torch.dtype = torch.float16,
) -> None:
    """Export a from-scratch audio encoder to ONNX.

    Args:
        model_dir:   Source checkpoint directory (for reference).
        output_path: Destination ``.onnx`` file path.
        weights:     Flat ``{key: tensor}`` dict from safetensors.
        config:      Full ``config.json`` dict.
        model_type:  Value of ``config.json["model_type"]``.
        model_config: Top-level :class:`ModelConfig` for ``make_linear``
            dispatch in :class:`QwenAudioEncoder` Linears (``None`` =
            FP16-only).
        dtype:       Weight dtype (default ``float16``).
    """
    device = "cpu"
    if model_type not in _AUDIO_MODEL_TYPES:
        raise ValueError(f"Unsupported audio model_type {model_type!r}. "
                         f"Supported: {sorted(_AUDIO_MODEL_TYPES)}")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Gemma4 Unified is encoder-free: it builds its own module and export
    # arguments, so it bypasses the build_fn registry below entirely.
    if model_type == "gemma4_unified":
        from ..models.gemma4.modeling_gemma4_unified_audio import \
            build_gemma4_unified_audio
        if model_config is None:
            from ..model import load_model_config
            model_config = load_model_config(model_dir)
        logger.info("Building Gemma4 Unified encoder-free audio model ...")
        audio_model = build_gemma4_unified_audio(config,
                                                 weights,
                                                 model_config=model_config,
                                                 dtype=dtype)
        audio_model = audio_model.to(device).eval()
        args, input_names, output_names, dynamic_shapes = (
            audio_model.get_onnx_export_args(config, device))
        _run_dynamo_export(audio_model, args, output_path, input_names,
                           output_names, dynamic_shapes)
        return

    build_fn = None
    extra_kwargs = {}
    if model_type == "nemotron3_5_asr":
        # FastConformer encoder for the RNN-T ASR model. Output frames feed
        # the RNN-T joint network (see modeling_nemotron3_5_asr_decoder.py),
        # not LLM prompt embeddings.
        from ..models.nemotron3_5_asr.modeling_nemotron3_5_asr_audio import \
            build_nemotron3_5_asr_audio
        logger.info("Building Nemotron-3.5-ASR FastConformer encoder ...")
        build_fn = build_nemotron3_5_asr_audio
    elif model_type in _NEMOTRON_OMNI_MODEL_TYPES:
        from ..models.nemotron_omni.modeling_nemotron_omni_audio import \
            build_nemotron_omni_audio
        logger.info("Building Nemotron-Omni audio encoder ...")
        build_fn = build_nemotron_omni_audio
    elif model_type == "gemma4":
        from ..models.gemma4.modeling_gemma4_audio import build_gemma4_audio
        if model_config is None:
            from ..model import load_model_config
            model_config = load_model_config(model_dir)
        key_prefix = _AUDIO_KEY_PREFIX.get(model_type)
        logger.info("Building Gemma4 audio encoder (prefix=%r) ...",
                    key_prefix)
        build_fn = build_gemma4_audio
        extra_kwargs = {
            "prefix": key_prefix,
            "model_config": model_config,
        }
    elif model_type in ("qwen3_omni_next", "qwen3_omni_next_thinker"):
        # Qwen3-Next audio encoder adds a 4th stride-2 Conv2d (16x downsample
        # instead of Qwen3-ASR/Qwen3-Omni's 8x); the builder + subclass
        # ``get_onnx_export_args`` override handle the shape difference.
        from ..models.qwen3_omni_next.modeling_qwen3_omni_next_audio import \
            build_qwen3_omni_next_audio
        config = config.get("thinker_config",
                            {}).get("audio_config",
                                    config.get("audio_config", config))
        key_prefix = _AUDIO_KEY_PREFIX.get(model_type)
        logger.info("Building %s audio encoder (prefix=%r) ...", model_type,
                    key_prefix)
        build_fn = build_qwen3_omni_next_audio
        extra_kwargs = {
            "prefix": key_prefix,
            "model_config": model_config,
        }
    else:
        from ..models.qwen3_asr.modeling_qwen3_asr_audio import \
            build_qwen_audio
        config = config.get("thinker_config",
                            {}).get("audio_config",
                                    config.get("audio_config", config))
        key_prefix = _AUDIO_KEY_PREFIX.get(model_type)
        logger.info("Building %s audio encoder (prefix=%r) ...", model_type,
                    key_prefix)
        build_fn = build_qwen_audio
        extra_kwargs = {
            "prefix": key_prefix,
            "model_config": model_config,
        }

    audio_model = build_fn(config, weights, dtype, **extra_kwargs)
    audio_model = audio_model.to(device).eval()
    args, input_names, output_names, dynamic_shapes = (
        audio_model.get_onnx_export_args(config, device))

    _run_dynamo_export(audio_model, args, output_path, input_names,
                       output_names, dynamic_shapes)


# ---------------------------------------------------------------------------
# Action expert export (Alpamayo)
# ---------------------------------------------------------------------------


def export_action_onnx(
    output_path: str,
    weights: dict,
    config: "ActionConfig",
    max_kv_cache_capacity: int,
    dtype: torch.dtype = torch.float16,
) -> None:
    """Export Alpamayo action expert (one flow-matching step) to ONNX.

    Args:
        output_path: Destination ``.onnx`` file path.
        weights:     Flat ``{key: tensor}`` dict from safetensors (must include
                     ``expert.*``, ``action_in_proj.*``, ``action_out_proj.*``).
        config:      :class:`~config.ActionConfig` with expert hyperparameters.
        max_kv_cache_capacity: Fixed KV cache capacity (must match LLM engine).
        dtype:       Weight dtype (default ``float16``).
    """
    device = "cpu"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    from ..models.alpamayo.modeling_alpamayo_action import \
        build_alpamayo_1_action
    logger.info("Building Alpamayo action expert ...")
    model = build_alpamayo_1_action(config, weights, dtype)
    model = model.to(device)
    model.eval()

    dynamo_inputs, onnx_input_names, output_names, dynamic_shapes = (
        model.get_onnx_export_args(max_kv_cache_capacity, device))

    _run_dynamo_export(model, dynamo_inputs, output_path, onnx_input_names,
                       output_names, dynamic_shapes)


def write_action_config(config: "ActionConfig", max_kv_cache_capacity: int,
                        out_dir: str) -> None:
    """Write the action config.json for the C++ runtime."""
    import json
    os.makedirs(out_dir, exist_ok=True)
    rope_scaling = {
        "mrope_section": config.mrope_section,
        "mrope_interleaved": config.mrope_interleaved,
        "rope_type": "mrope",
        "type": "mrope",
    }
    cfg_out = {
        "model_type": "alpamayo_r1",
        "rope_theta": config.rope_theta,
        "rope_scaling": rope_scaling,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "rms_norm_eps": config.rms_norm_eps,
        "num_traj_tokens": config.num_traj_tokens,
        "traj_token_start": config.traj_token_start,
        "n_diffusion_tokens": config.n_diffusion_tokens,
        "builder_config": {
            "max_kv_cache_capacity": max_kv_cache_capacity,
        },
    }
    path = os.path.join(out_dir, "config.json")
    with open(path, "w") as f:
        json.dump(cfg_out, f, indent=2)
    logger.info("Wrote action config.json: %s", path)


# ---------------------------------------------------------------------------
# Planning expert export (Qwen-Drive)
# ---------------------------------------------------------------------------


def _gs_add_node(graph):

    def add(op, name, inputs=(), outputs=(), attrs=None):
        node = gs.Node(op,
                       name,
                       inputs=list(inputs),
                       outputs=list(outputs),
                       attrs=attrs or {})
        graph.nodes.append(node)
        return node

    return add


def _gs_onnx_dtype(dtype):
    """Normalize a graphsurgeon tensor dtype to the onnx.TensorProto enum.

    gs stores numpy-convertible dtypes as ``np.dtype`` but keeps bfloat16 as
    the raw TensorProto enum (numpy has no bf16), so neither a plain enum
    comparison nor a numpy comparison covers both forms.
    """
    if dtype is None:
        return None
    if isinstance(dtype, int):
        return dtype
    if isinstance(dtype, str):
        return {
            "float": onnx.TensorProto.FLOAT,
            "float32": onnx.TensorProto.FLOAT,
            "float16": onnx.TensorProto.FLOAT16
        }.get(dtype, getattr(onnx.TensorProto, dtype.upper(), None))
    return {
        np.dtype(np.float32): onnx.TensorProto.FLOAT,
        np.dtype(np.float16): onnx.TensorProto.FLOAT16,
        np.dtype(np.float64): onnx.TensorProto.DOUBLE,
        np.dtype(np.int32): onnx.TensorProto.INT32,
        np.dtype(np.int64): onnx.TensorProto.INT64
    }[np.dtype(dtype)]


def _decompose_rotary_embedding(graph, node):
    """trt::RotaryEmbedding(x, cos, sin, pos_ids) -> gather + half-split."""
    add = _gs_add_node(graph)
    x, cos, sin, pos_ids = node.inputs
    out = node.outputs[0]

    seq = iter(range(100))

    def var():
        return gs.Variable(f"{node.name}_v{next(seq)}")

    def const(value, dtype=np.int64):
        return gs.Constant(node.name + f"_c{next(seq)}",
                           values=np.asarray(value, dtype=dtype))

    cos_g = add("Gather", node.name + "_gather_cos", [cos, pos_ids], [var()],
                {"axis": 0})
    sin_g = add("Gather", node.name + "_gather_sin", [sin, pos_ids], [var()],
                {"axis": 0})
    cos_e = add("Unsqueeze", node.name + "_cos_b",
                [cos_g.outputs[0], const([1])], [var()])
    sin_e = add("Unsqueeze", node.name + "_sin_b",
                [sin_g.outputs[0], const([1])], [var()])

    rotary_dim = x.shape[-1]
    assert isinstance(rotary_dim, int), "rotary channels must be static"
    half = rotary_dim // 2
    first = add("Slice", node.name + "_first",
                [x, const([0]), const([half]),
                 const([-1])], [var()])
    second = add(
        "Slice", node.name + "_second",
        [x, const([half]), const([2 * half]),
         const([-1])], [var()])

    a = add("Mul", node.name + "_mc", [first.outputs[0], cos_e.outputs[0]],
            [var()])
    b = add("Mul", node.name + "_ms", [second.outputs[0], sin_e.outputs[0]],
            [var()])
    lo = add("Sub", node.name + "_lo", [a.outputs[0], b.outputs[0]], [var()])

    d = add("Mul", node.name + "_sc", [second.outputs[0], cos_e.outputs[0]],
            [var()])
    e = add("Mul", node.name + "_ss", [first.outputs[0], sin_e.outputs[0]],
            [var()])
    hi = add("Add", node.name + "_hi", [d.outputs[0], e.outputs[0]], [var()])

    add("Concat", node.name + "_out", [lo.outputs[0], hi.outputs[0]], [out],
        {"axis": -1})


def _decompose_joint_attention(graph, node):
    """trt::Attention(q, k, v, mask) + attrs(is_causal, scale) -> GQA matmul path.

    The matmul path runs in the query's dtype instead of a fixed fp32: the
    deployed bf16 graph then keeps bf16 tensor-core throughput (2x the TF32
    rate on Thor) and matches the SDPA numerics the planner was trained with,
    while an fp32 export stays fp32 unchanged. Strongly-typed TRT demands
    uniform MatMul/ElementWise input dtypes, so each input is cast only when
    its own dtype differs, and the result is cast back to the node's original
    output dtype. In an all-bf16 graph this adds no casts at all.
    """
    add = _gs_add_node(graph)
    q, k, v, mask = node.inputs
    out = node.outputs[0]
    scale = node.attrs.get("scale")
    is_causal = node.attrs.get("is_causal")
    assert is_causal == 0, "planner attention replacement expects non-causal mask"
    assert scale is not None
    seq = iter(range(100))

    def var():
        return gs.Variable(f"{node.name}_v{next(seq)}")

    def const(value, dtype=np.int64):
        return gs.Constant(node.name + f"_c{next(seq)}",
                           values=np.asarray(value, dtype=dtype))

    out_enum = _gs_onnx_dtype(out.dtype if out.dtype is not None else q.dtype)

    compute_enum = _gs_onnx_dtype(q.dtype)
    if compute_enum is None:
        compute_enum = out_enum if out_enum is not None else onnx.TensorProto.FLOAT

    def as_compute(t, tag):
        if _gs_onnx_dtype(t.dtype) == compute_enum:
            return t
        promoted = add("Cast", f"{node.name}_{tag}c", [t], [var()],
                       {"to": compute_enum})
        return promoted.outputs[0]

    q_c = as_compute(q, "q")
    mask_c = as_compute(mask, "m")
    k_in = as_compute(k, "k")
    v_in = as_compute(v, "v")

    assert isinstance(q.shape[1], int) and isinstance(k.shape[1], int), \
        "attention head counts must be static"
    kv_heads = k.shape[1]
    num_heads = q.shape[1]
    heads_per_group = num_heads // kv_heads
    head_dim = q.shape[-1]
    query_len = q.shape[-2]
    assert isinstance(head_dim, int), "attention head dim must be static"
    assert isinstance(query_len, int), "attention query length must be static"

    # GQA with the group axis broadcast instead of materialised. q is squeezed
    # to (B, H_kv, H_rep, S_q, D) and k/v are unsqueezed to (B, H_kv, 1, S, D),
    # so MatMul broadcasts over the group axis and every KV head is read once.
    # Reshape's leading 0 copies the runtime batch dim, keeping B dynamic.
    def tvar(tag):
        return gs.Variable(f"{node.name}_{tag}_v{next(seq)}")

    q5 = add("Reshape", f"{node.name}_q5",
             [q_c,
              const([0, kv_heads, heads_per_group, query_len, head_dim])],
             [tvar("q5")])
    k5 = add("Unsqueeze", f"{node.name}_k5", [k_in, const([2])],
             [tvar("k5")])
    v5 = add("Unsqueeze", f"{node.name}_v5", [v_in, const([2])],
             [tvar("v5")])
    mask5 = add("Unsqueeze", f"{node.name}_m5", [mask_c, const([2])],
                [tvar("m5")])

    k_t = add("Transpose", f"{node.name}_kt", [k5.outputs[0]], [var()],
              {"perm": [0, 1, 2, 4, 3]})
    scores = add("MatMul", f"{node.name}_scores",
                 [q5.outputs[0], k_t.outputs[0]], [var()])
    scale_dtype = {
        onnx.TensorProto.FLOAT: np.float32,
        onnx.TensorProto.FLOAT16: np.float16,
    }.get(compute_enum)
    if scale_dtype is not None:
        scale_const = const([scale], scale_dtype)
    else:
        # numpy has no bfloat16; onnx serializes it through ml_dtypes.
        import ml_dtypes
        scale_const = gs.Constant(node.name + "_scale",
                                  values=np.asarray([scale],
                                                    dtype=ml_dtypes.bfloat16))
    scaled = add("Mul", f"{node.name}_scale",
                 [scores.outputs[0], scale_const], [var()])
    masked = add("Add", f"{node.name}_mask",
                 [scaled.outputs[0], mask5.outputs[0]], [var()])
    probs = add("Softmax", f"{node.name}_softmax", [masked.outputs[0]],
                [var()], {"axis": -1})
    ctx = add("MatMul", f"{node.name}_ctx",
              [probs.outputs[0], v5.outputs[0]], [var()])
    result = add("Reshape", f"{node.name}_out5",
                 [ctx.outputs[0],
                  const([0, num_heads, query_len, head_dim])], [var()])
    if out_enum is not None and out_enum != compute_enum:
        add("Cast", f"{node.name}_outcast", [result.outputs[0]], [out],
            {"to": out_enum})
    else:
        # gs Tensor.inputs is the consumer list, so the producer link requires
        # binding ``out`` as the node output, not aliasing via tensor.inputs.
        add("Identity", f"{node.name}_out", [result.outputs[0]], [out])


def _decompose_qwen_drive_trt_native_ops(model_path: str,
                                         num_hidden_layers: int) -> None:
    """Rewrite the planner's trt-domain ops into core ONNX ops, in place.

    TRT 10.x cannot build the graph as exported: the parser has no importer
    for ``trt::RotaryEmbedding`` (it falls back to plugin lookup and fails).
    The planner emits 2*L RotaryEmbedding nodes, so they are decomposed with
    core ops. Attention itself is already the split-KV ``PlannerAttentionPlugin``
    node, so only a graph exported by an older exporter still carries the native
    ``trt::Attention`` nodes (which the native importer rejects beyond one node)
    and those are decomposed too. The decomposed attention keeps the query's
    dtype (bf16 in the deployed graph), so the GQA matmuls run on bf16 tensor
    cores instead of TF32.
    """
    model = onnx.load(model_path, load_external_data=False)
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()

    n_rope = n_attn = 0
    for node in list(graph.nodes):
        if node.domain == "trt" and node.op == "RotaryEmbedding":
            _decompose_rotary_embedding(graph, node)
            n_rope += 1
        elif node.domain == "trt" and node.op == "Attention":
            _decompose_joint_attention(graph, node)
            n_attn += 1
        else:
            continue
        # gs keeps producer/consumer bookkeeping on the tensors themselves
        # (SynchronizedList); cleanup() walks those lists, so a node dropped
        # from graph.nodes without detaching aborts with "node not in the
        # graph".
        node.inputs.clear()
        node.outputs.clear()
        graph.nodes.remove(node)

    assert n_rope == 2 * num_hidden_layers and n_attn in (0, num_hidden_layers), \
        f"planner graph carried {n_rope} RotaryEmbedding + {n_attn} " \
        f"Attention nodes, expected {2 * num_hidden_layers} + 0 or " \
        f"{num_hidden_layers}"

    onnx.save(gs.export_onnx(graph), model_path)
    logger.info("Decomposed %d RotaryEmbedding + %d Attention nodes: %s",
                n_rope, n_attn, model_path)


def export_qwen_drive_planner_onnx(
    output_path: str,
    weights: dict,
    config: "PlannerConfig",
    max_kv_cache_capacity: int,
    dtype: torch.dtype = torch.float16,
    num_attention_splits: int = 8,
) -> None:
    """Export Qwen-Drive planning expert (one denoising step) to ONNX.

    Args:
        output_path: Destination ``.onnx`` file path.
        weights:     Flat ``{key: tensor}`` dict from the planner safetensors
                     (must include ``planning_expert.*`` keys).
        config:      :class:`~config.PlannerConfig` with expert hyperparameters.
        max_kv_cache_capacity: Fixed scene KV cache capacity (must match LLM engine).
        dtype:       Weight dtype (default ``float16``).
        num_attention_splits: Scene-range partitions the joint-attention plugin
                     scans in parallel; baked into the plugin node.
    """
    device = "cpu"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    from ..models.qwen_drive.modeling_qwen_drive_planner import \
        build_qwen_drive_planner
    logger.info("Building Qwen-Drive planning expert ...")
    model = build_qwen_drive_planner(config, weights, dtype, num_attention_splits)
    model = model.to(device)
    model.eval()

    dynamo_inputs, onnx_input_names, output_names, dynamic_shapes = (
        model.get_onnx_export_args(max_kv_cache_capacity, device))

    _run_dynamo_export(model, dynamo_inputs, output_path, onnx_input_names,
                       output_names, dynamic_shapes)
    _decompose_qwen_drive_trt_native_ops(output_path, config.num_hidden_layers)

    plugin_nodes = _count_onnx_ops(output_path, "PlannerAttentionPlugin")
    assert plugin_nodes == config.num_hidden_layers, \
        f"planner graph carries {plugin_nodes} PlannerAttentionPlugin nodes, " \
        f"expected {config.num_hidden_layers}"


def write_planner_action_config(config: "PlannerConfig",
                                max_kv_cache_capacity: int,
                                out_dir: str) -> None:
    """Write the planner action config.json for the C++ runtime."""
    import json
    os.makedirs(out_dir, exist_ok=True)
    rope_scaling = {
        "mrope_section": config.mrope_section,
        "mrope_interleaved": True,
        "rope_type": "mrope",
        "type": "mrope",
    }
    cfg_out = {
        "model_type": config.model_type,
        "rope_theta": config.rope_theta,
        "rope_scaling": rope_scaling,
        "rotary_dim": config.rotary_dim,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "hidden_size": config.hidden_size,
        "layers_per_kv": config.layers_per_kv,
        "full_attention_layers": config.full_attention_layers,
        "n_waypoints": config.n_waypoints,
        "action_dim": config.action_dim,
        "num_history_points": config.num_history_points,
        "num_denoise_steps": config.num_denoise_steps,
        "min_one_minus_t": config.min_one_minus_t,
        "noise_init_std": config.noise_init_std,
        "trajectory_scale": config.trajectory_scale,
        "nav_command_classes": config.nav_command_classes,
        "ego_status_dim": config.ego_status_dim,
        "history_dynamics_dim": config.history_dynamics_dim,
        "builder_config": {
            "max_kv_cache_capacity": max_kv_cache_capacity,
        },
    }
    path = os.path.join(out_dir, "config.json")
    with open(path, "w") as f:
        json.dump(cfg_out, f, indent=2)
    logger.info("Wrote planner action config.json: %s", path)


# ---------------------------------------------------------------------------
# Qwen-Drive BEV perception export
# ---------------------------------------------------------------------------


def _input_spec(input_names: list, inputs: tuple) -> list:
    """Name, shape and dtype of each export input, for the sidecar config."""
    return [{
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    } for name, tensor in zip(input_names, inputs)]


def _count_onnx_ops(model_path: str, op_type: str) -> int:
    import onnx
    model = onnx.load(model_path, load_external_data=False)
    return sum(1 for node in model.graph.node if node.op_type == op_type)


def export_qwen_drive_perception_onnx(
    output_dir: str,
    weights: dict,
    config: "PerceptionConfig",
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Export Qwen-Drive BEV perception as one fused engine.

    The view transform and the heads were separate engines when the multi-camera
    voxel volume had to be materialized between them; keeping it inside a single
    graph removes that round trip and the inter-engine bindings.

    Args:
        output_dir: Destination directory; gets ``perception/model.onnx`` and
                    the sidecar ``config.json``.
        weights:    Flat ``{key: tensor}`` dict of the perception checkpoint
                    (must include ``bev_modeling.*`` keys).
        config:     :class:`~config.PerceptionConfig` with the head geometry.
        dtype:      Weight dtype (default ``bfloat16``, the tuned one).
    """
    device = "cpu"
    os.makedirs(output_dir, exist_ok=True)

    from ..models.qwen_drive.modeling_qwen_drive_perception import (
        PerceptionEngine, build_qwen_drive_perception, dummy_geometry_inputs)

    logger.info("Building Qwen-Drive perception model ...")
    model = build_qwen_drive_perception(config, weights, dtype).to(device)

    component = "perception"
    engine = PerceptionEngine(model.bev_modeling)
    output_path = os.path.join(output_dir, component, "model.onnx")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    args, input_names, output_names, dynamic_shapes = engine.get_onnx_export_args(
        dummy_geometry_inputs(config, device), device, dtype)
    logger.info("Exporting %s engine to %s ...", component, output_path)
    _run_dynamo_export(engine, args, output_path, input_names, output_names,
                       dynamic_shapes)
    _cast_fp32_conv_kernels(output_path)
    export_spec = {
        component: {
            "inputs": _input_spec(input_names, args),
            "outputs": list(output_names),
        }
    }

    voxel_nodes = _count_onnx_ops(output_path, "VoxelPoolPlugin")
    assert voxel_nodes == 1, \
        f"perception graph carries {voxel_nodes} VoxelPoolPlugin nodes, " \
        "expected exactly 1"

    write_perception_config(config, output_dir, export_spec, dtype)


def write_perception_config(config: "PerceptionConfig", out_dir: str,
                            engines: dict, dtype: torch.dtype) -> None:
    """Write the perception config.json for the runtime and the validation runner.

    ``engines`` is the per-component binding contract produced by the export, so
    the shapes recorded here are the ones the graphs were actually traced with.
    The head sections carry the de-normalization constants the host-side decode
    needs; the engine keeps no scene-dependent state of its own.
    """
    import json

    from .._version import __version__
    os.makedirs(out_dir, exist_ok=True)
    cfg_out = {
        "model_type": config.model_type,
        "edgellm_version": __version__,
        "dtype": str(dtype).removeprefix("torch."),
        "heads": list(config.heads),
        "num_cams": config.num_cams,
        "image_size": list(config.image_size),
        "embed_dim": config.embed_dim,
        "bev_size": [config.bev_h, config.bev_w],
        "occ_pillar_h": config.occ_pillar_h,
        "sca_capacity": config.sca_capacity,
        "max_voxel_points": config.max_voxel_points,
        "voxel_shape": list(config.voxel_shape),
        # The C++ host geometry precompute rebuilds the frustum grid and the voxel
        # lattice from these; they are graph-shaping constants, not per-frame data.
        "frustum_range": list(config.frustum_range),
        "frustum_size": list(config.frustum_size),
        "points_in_pillar": config.points_in_pillar,
        "det": {
            "num_classes": config.det_num_classes,
            "num_query": config.num_query,
            "code_size": config.code_size,
            "max_num_boxes": config.max_num_boxes,
            "pc_range": list(config.det_pc_range),
            "voxel_size": list(config.det_voxel_size),
            "post_center_range": list(config.post_center_range),
        },
        "occ": {
            "num_classes": config.occ_num_classes,
            "pc_range": list(config.occ_pc_range),
            "voxel_size": list(config.occ_voxel_size),
            "nuplan_pc_range": list(config.nuplan_occ_pc_range),
            "nuplan_voxel_size": list(config.nuplan_occ_voxel_size),
        },
        "map": {
            "num_classes": config.map_num_classes,
            "xbound": list(config.map_xbound),
            "ybound": list(config.map_ybound),
        },
        "engines": engines,
    }
    path = os.path.join(out_dir, "config.json")
    with open(path, "w") as f:
        json.dump(cfg_out, f, indent=2)
    logger.info("Wrote perception config.json: %s", path)
