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
"""Semantic contract of the Qwen-Drive visual ``patch_features`` output.

The BEV perception stage consumes the ViT patch grid before the spatial merge,
which cannot be recovered from the merged embedding.  The tap is only the right
one if it equals ``merger.norm`` of the last block output, keeps the per-patch
width, and leaves the merged embedding bit-identical when switched on — all
three stay silent at runtime, so they are asserted on a toy tower here.
"""

import pytest
import torch

from tensorrt_edgellm.config import ModelConfig
from tensorrt_edgellm.models.qwen3_5.modeling_qwen3_5_visual import \
    Qwen3_5VLVisualModel

NUM_PATCHES = 16
SPATIAL_MERGE_SIZE = 2

_VISION_CONFIG = {
    "hidden_size": 64,
    "num_heads": 4,
    "patch_size": 2,
    "in_channels": 3,
    "temporal_patch_size": 2,
    "spatial_merge_size": SPATIAL_MERGE_SIZE,
    "out_hidden_size": 128,
    "num_position_embeddings": 64,
    "depth": 2,
    "intermediate_size": 128,
    "rope_theta": 10000.0,
    # Qwen3.5 clears this in its constructor; kept here to prove it stays cleared.
    "deepstack_visual_indexes": [1],
}


def _model_config() -> ModelConfig:
    return ModelConfig(model_type="qwen3_5_text",
                       hidden_size=16,
                       num_hidden_layers=1,
                       num_attention_heads=2,
                       num_key_value_heads=1,
                       intermediate_size=32,
                       head_dim=8,
                       rms_norm_eps=1e-6,
                       vocab_size=32,
                       rope_theta=10000.0,
                       max_position_embeddings=128,
                       default_attention_scale=8.0**-0.5)


def _visual() -> Qwen3_5VLVisualModel:
    """A fp16 tower with every parameter filled in deterministically.

    The builders allocate linear weights empty for checkpoint loading, so an
    unseeded run would compare garbage memory instead of a graph.
    """
    model = Qwen3_5VLVisualModel(dict(_VISION_CONFIG),
                                 model_config=_model_config())
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.zero_()
            elif param.dim() >= 2:
                param.copy_(
                    torch.randn(param.shape, generator=generator) * 0.02)
            else:
                param.fill_(1.0)
    return model.to(torch.float16).eval()


def _inputs(model: Qwen3_5VLVisualModel) -> dict:
    dtype = model.patch_embed.proj.weight.dtype
    generator = torch.Generator().manual_seed(1)
    in_dim = (_VISION_CONFIG["in_channels"] *
              _VISION_CONFIG["temporal_patch_size"] *
              _VISION_CONFIG["patch_size"]**2)
    return {
        "hidden_states":
        torch.randn(NUM_PATCHES, in_dim, generator=generator, dtype=dtype) *
        0.1,
        # rotary angles stay fp32: the model builds cos/sin from them.
        "rotary_pos_emb":
        torch.randn(NUM_PATCHES, model.head_dim // 2, generator=generator),
        "cu_seqlens":
        torch.tensor([0, NUM_PATCHES], dtype=torch.int32),
        "fast_pos_embed_idx":
        torch.randint(_VISION_CONFIG["num_position_embeddings"],
                      (4, NUM_PATCHES),
                      generator=generator,
                      dtype=torch.int64),
        "fast_pos_embed_weight":
        torch.rand(4, NUM_PATCHES, generator=generator, dtype=dtype),
    }


@pytest.fixture(scope="module")
def taps() -> dict:
    """Run one tower twice, with and without the extra output."""
    model = _visual()
    kwargs = _inputs(model)
    captured = {}
    model.blocks[-1].register_forward_hook(
        lambda _mod, _inp, out: captured.__setitem__("last_block", out))
    model.emit_patch_features = False
    merged = model(**kwargs)
    model.emit_patch_features = True
    merged_with_tap, patch_features = model(**kwargs)
    return {
        "model": model,
        "merged": merged,
        "merged_with_tap": merged_with_tap,
        "patch_features": patch_features,
        "last_block": captured["last_block"],
    }


def test_deepstack_stays_disabled_and_returns_single_output(taps):
    assert taps["model"].deepstack_visual_indexes == []
    assert taps["merged"].dim() == 2


def test_patch_features_is_the_merger_norm_of_the_last_block(taps):
    expected = taps["model"].merger.norm(taps["last_block"])
    assert torch.isfinite(taps["patch_features"]).all()
    assert torch.equal(taps["patch_features"], expected)


def test_patch_features_keeps_the_pre_merge_grid(taps):
    assert taps["patch_features"].shape == (NUM_PATCHES,
                                            _VISION_CONFIG["hidden_size"])
    assert taps["merged"].shape[0] == NUM_PATCHES // SPATIAL_MERGE_SIZE**2
    assert taps["merged"].shape[1] == _VISION_CONFIG["out_hidden_size"]


def test_emitting_does_not_change_the_merged_embedding(taps):
    assert torch.equal(taps["merged"], taps["merged_with_tap"])


@pytest.mark.parametrize("emit,expected",
                         ((False, ["output"]),
                          (True, ["output", "patch_features"])))
def test_export_names_advertise_the_extra_output(emit, expected):
    model = _visual()
    model.emit_patch_features = emit
    _args, _input_names, output_names, _shapes = (model.get_onnx_export_args(
        dict(_VISION_CONFIG), "cpu"))
    assert output_names == expected
