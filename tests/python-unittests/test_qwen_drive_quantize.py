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
"""Qwen-Drive quantize round-trip: key remap bijection + checkpoint postprocess."""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensorrt_edgellm.quantization.qwen_drive_loader import (
    hf_to_qd_key, is_qwen_drive_model, postprocess_qwen_drive_checkpoint,
    qd_to_hf_key)

# Same layout the export-side consumers remap with (checkpoint/loader.py,
# scripts/export.py): any rule drift breaks the quantized export chain.
_QD_KEYS = [
    "vlm.model.language_model.embed_tokens.weight",
    "vlm.model.language_model.layers.3.self_attn.q_proj.weight",
    "vlm.model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "vlm.model.visual.blocks.0.attn.qkv.weight",
    "vlm.model.visual.patch_embed.proj.weight",
    "vlm.lm_head.weight",
]

_HF_KEYS = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.visual.blocks.0.attn.qkv.weight",
    "model.visual.patch_embed.proj.weight",
    "lm_head.weight",
]

_ROOT_CONFIG = {
    "model_type": "qwen_drive",
    "vlm_config": {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 32,
            "hidden_size": 8,
        },
    },
    "expert_config": {
        "model_type": "qwen_drive_planning_expert"
    },
    "num_future_points": 50,
}


def test_remap_round_trip_is_identity():
    for qd, hf in zip(_QD_KEYS, _HF_KEYS):
        assert qd_to_hf_key(qd) == hf
        assert hf_to_qd_key(hf) == qd


def test_remap_covers_quant_scale_buffers():
    # ModelOpt adds buffer suffixes under the same module path; the rules are
    # suffix-agnostic by construction.
    for suffix in ("weight_scale", "input_scale", "weight_scale_2"):
        qd = f"vlm.model.language_model.layers.7.mlp.gate_proj.{suffix}"
        assert hf_to_qd_key(qd_to_hf_key(qd)) == qd


def test_remap_rejects_foreign_namespaces():
    with pytest.raises(ValueError):
        qd_to_hf_key("planning_expert.layers.0.qkv_proj.weight")
    with pytest.raises(ValueError):
        hf_to_qd_key("mtp.layers.0.hidden_blocks.weight")


@pytest.mark.parametrize("key", [
    "vlm.model.language_model.layers.5.self_attn.o_proj.weight",
    "vlm.model.language_model.layers.1.linear_attn.out_proj.weight",
    "vlm.model.visual.merger.linear_fc1.weight",
])
def test_remap_agrees_with_export_side_prefixes(key):
    # Mirror the literal string rules of the export-side remaps so the two
    # directions cannot drift apart silently.
    hf = qd_to_hf_key(key)
    if key.startswith("vlm.model.language_model."):
        assert hf == key.replace("vlm.model.language_model.",
                                 "model.language_model.", 1)
    elif key.startswith("vlm.model.visual."):
        assert hf == key.replace("vlm.model.visual.", "model.visual.", 1)
    elif key.startswith("vlm.lm_head."):
        assert hf == key[len("vlm."):]


def test_is_qwen_drive_model(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_ROOT_CONFIG))
    assert is_qwen_drive_model(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type":
                                                      "qwen3_5"}))
    assert not is_qwen_drive_model(str(tmp_path))
    assert not is_qwen_drive_model(str(tmp_path / "missing"))


def _make_export_dir(tmp_path):
    root = tmp_path / "root"
    out = tmp_path / "out"
    root.mkdir()
    out.mkdir()
    (root / "config.json").write_text(json.dumps(_ROOT_CONFIG))
    weights = {
        "model.language_model.embed_tokens.weight":
        torch.zeros(4, dtype=torch.float32),
        "model.language_model.layers.0.mlp.gate_proj.weight":
        torch.ones(4, dtype=torch.float32),
        "model.language_model.layers.0.mlp.gate_proj.weight_scale":
        torch.full((1, ), 0.5),
        "model.visual.blocks.0.norm1.weight":
        torch.zeros(4, dtype=torch.float32),
        "lm_head.weight":
        torch.ones(4, dtype=torch.float32),
    }
    save_file(weights, str(out / "model.safetensors"))
    # What ModelOpt's export writes: the flattened Qwen3.5 config with the
    # embedded quantization block.
    exported_cfg = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": dict(_ROOT_CONFIG["vlm_config"]["text_config"]),
        "quantization_config": {
            "quant_algo": "FP8",
            "kv_cache_scheme": None,
        },
    }
    (out / "config.json").write_text(json.dumps(exported_cfg))
    return str(root), str(out)


def test_postprocess_restores_layout_and_merges_quant_config(tmp_path):
    root, out = _make_export_dir(tmp_path)
    postprocess_qwen_drive_checkpoint(root, out)

    saved = load_file(os.path.join(out, "model.safetensors"))
    assert set(saved) == {
        "vlm.model.language_model.embed_tokens.weight",
        "vlm.model.language_model.layers.0.mlp.gate_proj.weight",
        "vlm.model.language_model.layers.0.mlp.gate_proj.weight_scale",
        "vlm.model.visual.blocks.0.norm1.weight",
        "vlm.lm_head.weight",
    }
    assert torch.equal(saved["vlm.lm_head.weight"], torch.ones(4))

    cfg = json.loads(open(os.path.join(out, "config.json")).read())
    assert cfg["model_type"] == "qwen_drive"
    assert cfg["vlm_config"] == _ROOT_CONFIG["vlm_config"]
    assert cfg["expert_config"] == _ROOT_CONFIG["expert_config"]
    assert cfg["num_future_points"] == 50
    assert cfg["quantization_config"]["quant_algo"] == "FP8"


def test_postprocess_rejects_lost_language_weights(tmp_path):
    root, out = _make_export_dir(tmp_path)
    save_file(
        {
            "model.visual.blocks.0.norm1.weight":
            torch.zeros(4, dtype=torch.float32)
        }, os.path.join(out, "model.safetensors"))
    with pytest.raises(RuntimeError, match="language-model weights"):
        postprocess_qwen_drive_checkpoint(root, out)


def test_postprocess_fails_on_missing_export(tmp_path):
    root = tmp_path / "root"
    out = tmp_path / "out"
    root.mkdir()
    out.mkdir()
    (root / "config.json").write_text(json.dumps(_ROOT_CONFIG))
    with pytest.raises(FileNotFoundError):
        postprocess_qwen_drive_checkpoint(str(root), str(out))
