# SPDX-License-Identifier: Apache-2.0
"""Metadata-only adapter for the unready GPT-OSS-120B monokernel port.

The generic AMD binding already owns registration, admission and graph-key
dispatch. This module exposes loaded layer objects and pins the model methods
whose residual, FP8, KV and tail behavior the future forward must reproduce.
It neither patches the model nor imports a GPU backend.
"""

import ast
import hashlib
from dataclasses import dataclass
from typing import Any

# Updated only after reviewing a change to these methods with the port.
FORWARD_METHODS = (
    "GptOssAttention._o_proj_input",
    "GptOssAttention._forward_prepare_pre",
    "GptOssAttention._pre_fallback",
    "GptOssAttention._pre_unit_scale",
    "GptOssAttention.forward_prepare",
    "GptOssAttention.forward_core",
    "GptOssDecoderLayer.forward",
    "GptOssModel.forward",
    "GptOssSparseMoeBlock.forward_normal",
    "GptOssSparseMoeBlock._forward_experts",
    "GptOssForCausalLM.forward",
)
FORWARD_CONTRACT_SHA256 = "41d205951f76022810e46c7f64cd9ec7a87caefe836e3f25e0314ba06c024310"


def forward_contract_digest(source: str):
    methods = {}
    for cls in ast.parse(source).body:
        if isinstance(cls, ast.ClassDef):
            for node in cls.body:
                name = f"{cls.name}.{getattr(node, 'name', '')}"
                if name in FORWARD_METHODS:
                    methods[name] = ast.dump(node, include_attributes=False)
    if methods.keys() != set(FORWARD_METHODS):
        raise ValueError("a GPT-OSS forward contract method is missing")
    body = "\n".join(f"{name}\0{methods[name]}" for name in FORWARD_METHODS)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class LayerModules:
    layer_id: int
    qkv: Any
    attention: Any
    o_proj: Any
    router: Any
    experts: Any
    input_norm: Any
    post_attention_norm: Any


def layer_modules(model):
    """Return references to SGLang's loaded objects; never copy their weights.

    The port must honor FP8 weight_scale, static w13_input_scale/w2_input_scale,
    expert scale swizzle and loader-declared zero tails. This function proves
    only the module and attention dimensions; it does not qualify those layouts.
    """
    backbone = model.model
    if (backbone.start_layer, backbone.end_layer, len(backbone.layers)) != (0, 36, 36):
        raise ValueError("GPT-OSS port requires all 36 layers on each TP rank")
    out = []
    for lid, layer in enumerate(backbone.layers):
        attn = layer.self_attn
        if (attn.num_heads, attn.num_kv_heads, attn.head_dim) != (32, 4, 64):
            raise ValueError(f"layer {lid}: attention shard is not GPT-OSS-120B TP2")
        out.append(LayerModules(
            lid, attn.qkv_proj, attn.attn, attn.o_proj, layer.mlp.router,
            layer.mlp.experts, layer.input_layernorm, layer.post_attention_layernorm
        ))
    return tuple(out)
