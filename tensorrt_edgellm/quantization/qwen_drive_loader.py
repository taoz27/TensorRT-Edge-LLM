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
"""Qwen-Drive quantization helpers.

The Qwen-Drive root checkpoint declares ``model_type="qwen_drive"`` and ships
no HF modeling code, so the vanilla ``AutoModel`` factories in
:func:`tensorrt_edgellm.quantize._load_model` raise ``ValueError``. The whole
VLM lives under ``vlm_config`` with every tensor prefixed ``vlm.``.

Calibration therefore loads the embedded Qwen3.5 VLM into a stock
``Qwen3_5ForConditionalGeneration`` view (config = ``vlm_config``, keys
de-prefixed) and the quantized export is re-prefixed back to the qwen_drive
layout afterwards (mirror of the Qwen3-ASR round-trip), so
``tensorrt-edgellm-export`` keeps routing on the original root layout. The same
unregistered ``model_type`` also blocks ``AutoProcessor``;
:func:`load_qwen_drive_processor` assembles the nested VLM's processor from the
root's own preprocessor and chat-template files. The planner
(``expert_config`` + planner-sft/rl sidecars) and the BEV perception head are
not quantized and stay untouched.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import Qwen3_5Config

from tensorrt_edgellm._safetensors_io import save_file

logger = logging.getLogger(__name__)

__all__ = [
    "is_qwen_drive_model",
    "qd_to_hf_key",
    "hf_to_qd_key",
    "load_qwen_drive_calibration_model",
    "load_qwen_drive_processor",
    "postprocess_qwen_drive_checkpoint",
]

# qwen_drive checkpoint namespace <-> HF Qwen3_5ForConditionalGeneration
# namespace. The rules are exact inverses and stay consistent with the
# export-side remaps: checkpoint/loader.py (vlm.model.language_model.* ->
# model.*), scripts/export.py _export_qwen_drive_visual (vlm.model.visual.* ->
# model.visual.*) and the lm_head remap (vlm.lm_head.* -> lm_head.*).
_VLM_LLM_PREFIX = "vlm.model.language_model."
_VLM_VIS_PREFIX = "vlm.model.visual."
_VLM_LM_HEAD_PREFIX = "vlm.lm_head."


def is_qwen_drive_model(model_dir: str) -> bool:
    """Return True if *model_dir* holds a qwen_drive root checkpoint."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path) as f:
            return json.load(f).get("model_type") == "qwen_drive"
    except (OSError, ValueError):
        return False


def _is_optional_buffer(name: str) -> bool:
    """State-dict entries the ckpt may legitimately omit: MTP draft heads (the
    root declares the head but ships no weights) and non-persistent rotary
    ``inv_freq`` buffers the Qwen3.5 vision tower rebuilds at runtime."""
    return ".mtp." in name or name.startswith("mtp.") or name.endswith(
        "rotary_pos_emb.inv_freq")


def qd_to_hf_key(key: str) -> str:
    """Map a qwen_drive checkpoint key to the HF view-model key."""
    if key.startswith(_VLM_LLM_PREFIX):
        return "model." + key[len("vlm.model."):]
    if key.startswith(_VLM_VIS_PREFIX):
        return key[len("vlm."):]
    if key.startswith(_VLM_LM_HEAD_PREFIX):
        return key[len("vlm."):]
    raise ValueError(f"unexpected qwen_drive checkpoint key {key!r}")


def hf_to_qd_key(key: str) -> str:
    """Inverse of :func:`qd_to_hf_key`."""
    if key.startswith("model.language_model."):
        return "vlm." + key
    if key.startswith("model.visual."):
        return "vlm." + key
    if key.startswith("lm_head."):
        return "vlm." + key
    raise ValueError(f"unexpected view-model key {key!r}; the calibration "
                     "model must not carry tensors outside the VLM namespace")


def _iter_root_weights(model_dir: str):
    """Yield ``(key, tensor)`` from the root checkpoint, one tensor at a time.

    Streaming through ``safe_open`` keeps peak host RSS at the destination
    state_dict; ``load_file`` would materialize the whole checkpoint first and
    double it while we re-key and cast.
    """
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(single):
        shards = [single]
    else:
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.isfile(index):
            raise FileNotFoundError(
                f"No model.safetensors or shard index found in {model_dir}")
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shards = [
            os.path.join(model_dir, shard)
            for shard in sorted(set(weight_map.values()))
        ]
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def load_qwen_drive_calibration_model(model_dir: str,
                                      dtype: str = "fp16",
                                      device: str = "cuda"):
    """Build the Qwen3.5 VLM calibration view with qwen_drive weights loaded.

    The caller in ``_load_model`` keeps the tokenizer/processor it already
    created for the root directory -- this returns only the model.
    Weights are remapped into the HF namespace in memory (no on-disk copy);
    anything left uninitialised beyond benign buffers is a hard error, since
    random weights would silently poison calibration amax.
    """
    from transformers import AutoModelForImageTextToText

    torch_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        root_cfg = json.load(f)
    vlm_cfg = root_cfg.get("vlm_config")
    if not isinstance(vlm_cfg, dict) or not vlm_cfg.get("text_config"):
        raise ValueError(
            "qwen_drive config.json must nest the Qwen3.5 VLM under "
            "'vlm_config' with 'text_config'")

    config = Qwen3_5Config(**vlm_cfg)
    config.architectures = ["Qwen3_5ForConditionalGeneration"]

    # Instantiate directly in the calibration dtype, on the CPU target:
    # from_pretrained would random-initialize on the GPU before our
    # load_state_dict overwrite, and an fp32 instance would hold the weights
    # twice (fp32 module + fp16/bf16 state_dict) before the final cast.
    model = AutoModelForImageTextToText.from_config(config, dtype=torch_dtype)

    remapped = {}
    # The checkpoint is bf16 while calibration runs in fp16/bf16 per --dtype;
    # cast during load so the state_dict dtype matches the module dtype.
    for key, tensor in _iter_root_weights(model_dir):
        remapped[qd_to_hf_key(key)] = tensor.to(torch_dtype)
    n_checkpoint_tensors = len(remapped)
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    del remapped
    missing = [k for k in missing if not _is_optional_buffer(k)]
    # A tied checkpoint omits lm_head.weight; tie_weights() re-shares the
    # embedding storage (from_config does not pre-tie nested VLM heads).
    if "lm_head.weight" in missing:
        model.tie_weights()
        missing.remove("lm_head.weight")
    if missing:
        raise RuntimeError(
            f"qwen_drive checkpoint does not cover {len(missing)} model "
            f"parameter(s), e.g. {missing[:5]}")
    if unexpected:
        raise RuntimeError(
            f"qwen_drive checkpoint carries {len(unexpected)} key(s) the HF "
            f"Qwen3.5 view does not have, e.g. {unexpected[:5]}")

    if getattr(config.text_config, "tie_word_embeddings", False):
        emb = model.model.language_model.embed_tokens.weight
        head = model.lm_head.weight
        if head.data_ptr() != emb.data_ptr():
            raise RuntimeError(
                "tied lm_head did not materialize in the calibration view; "
                "lm_head logits would be random")
        model.config.tie_word_embeddings = True

    # Return the checkpoint copy to the allocator before the GPU transfer so
    # the host does not hold the weights twice at peak.
    gc.collect()
    model.to(device)
    logger.info(
        "Loaded Qwen-Drive calibration view (%s params, %d checkpoint tensor(s))",
        type(model).__name__, n_checkpoint_tensors)
    return model


# The root preprocessor_config.json keys that name a processor class must not
# reach a sub-processor constructor as keyword arguments.
_PREPROC_CLASS_KEYS = ("processor_class", "image_processor_type",
                       "video_processor_type")


def load_qwen_drive_processor(model_dir: str, **kwargs):
    """Build the nested Qwen3.5 processor for a qwen_drive root checkpoint.

    ``AutoProcessor`` dispatches on the root ``model_type="qwen_drive"``, which
    no released transformers registers, and the root ships no
    ``video_preprocessor_config.json``, so the video sub-processor lookup that
    ``Qwen3VLProcessor.from_pretrained`` performs raises. Assemble the
    sub-processors from the files the root does carry instead. Calibration
    never feeds video, but the processor requires a real video-processor
    instance; the image preprocessor describes the same patch/merge geometry,
    so it is built from the same config.
    """
    from transformers import (AutoImageProcessor, AutoTokenizer,
                              Qwen3VLProcessor)
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import \
        Qwen3VLVideoProcessor

    with open(os.path.join(model_dir, "preprocessor_config.json"),
              encoding="utf-8") as f:
        preproc = json.load(f)
    for class_key in _PREPROC_CLASS_KEYS:
        preproc.pop(class_key, None)
    # Bypassing from_pretrained also skips template discovery, and the
    # multimodal chat_template.jinja is what inserts the image placeholders the
    # calibration prompts depend on -- tokenizer_config.json carries a
    # text-only template that would silently drop every image.
    template_path = os.path.join(model_dir, "chat_template.jinja")
    if not os.path.isfile(template_path):
        raise FileNotFoundError(
            f"{model_dir} has no chat_template.jinja; image tokens cannot be "
            "expanded without the multimodal template")
    with open(template_path, encoding="utf-8") as f:
        chat_template = f.read()
    return Qwen3VLProcessor(
        image_processor=AutoImageProcessor.from_pretrained(
            model_dir, **kwargs),
        tokenizer=AutoTokenizer.from_pretrained(model_dir),
        # Image-only calibration: the pixel-budget kwargs above do not apply,
        # so the video geometry comes straight from the root preprocessor.
        video_processor=Qwen3VLVideoProcessor(**preproc),
        chat_template=chat_template)


def _read_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def postprocess_qwen_drive_checkpoint(model_dir: str, output_dir: str) -> None:
    """Convert the vanilla-Qwen3.5-shaped export back to qwen_drive layout.

    Mutates *output_dir* in place:

      * ``model.safetensors`` -- re-prefixes every key into the ``vlm.``
        namespace so ``checkpoint/loader.py`` and ``_export_qwen_drive_visual``
        keep hitting their existing remaps (quant ``weight_scale``/
        ``input_scale`` buffers ride the same key rename).
      * ``config.json`` -- the original root config (``model_type=qwen_drive``,
        ``vlm_config``/``expert_config`` and planning fields preserved) with
        the export's ``quantization_config`` merged at the top level;
        ``ModelConfig.from_pretrained`` falls back to the root block when the
        promoted ``vlm_config.text_config`` has none.

    ``hf_quant_config.json`` (when written) is left untouched: it uses the
    short module-name space, which matches the calibration view the export was
    produced from.
    """
    saved_path = os.path.join(output_dir, "model.safetensors")
    if not os.path.exists(saved_path):
        raise FileNotFoundError(
            f"Expected quantizer export at {saved_path}; nothing to "
            "post-process.")

    saved_weights = load_file(saved_path, device="cpu")
    merged = {hf_to_qd_key(k): v for k, v in saved_weights.items()}
    if not any(k.startswith(_VLM_LLM_PREFIX) for k in merged):
        raise RuntimeError(
            f"No {os.path.basename(_VLM_LLM_PREFIX)}* keys in {saved_path} "
            "after export_hf_checkpoint -- the calibration view lost its "
            "language-model weights upstream.")
    save_file(merged, saved_path)
    logger.info("Re-prefixed %d tensor(s) into the vlm. namespace in %s",
                len(merged), saved_path)

    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        for shard in sorted(set(weight_map.values())):
            shard_path = os.path.join(output_dir, shard)
            shard_weights = load_file(shard_path, device="cpu")
            shard_merged = {
                hf_to_qd_key(k): v
                for k, v in shard_weights.items()
            }
            save_file(shard_merged, shard_path)
            logger.info("Re-prefixed %d tensor(s) in %s", len(shard_merged),
                        shard_path)
    exported_cfg = _read_json(os.path.join(output_dir, "config.json")) or {}
    root_cfg = _read_json(os.path.join(model_dir, "config.json"))
    if root_cfg is None:
        raise FileNotFoundError(
            f"Original qwen_drive config.json not found in {model_dir}")
    quant_block: Optional[dict] = exported_cfg.get("quantization_config")
    if quant_block is None:
        exported_text = (exported_cfg.get("text_config")
                         or exported_cfg.get("vlm_config") or {})
        quant_block = exported_text.get("quantization_config")
    if quant_block is not None:
        root_cfg["quantization_config"] = quant_block
    with open(os.path.join(output_dir, "config.json"), "w",
              encoding="utf-8") as f:
        json.dump(root_cfg, f, indent=2)
    logger.info(
        "Restored qwen_drive root config.json with merged "
        "quantization_config (%s)", "present" if quant_block else "absent")
