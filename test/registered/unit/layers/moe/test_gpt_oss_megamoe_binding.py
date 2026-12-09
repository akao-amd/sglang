# SPDX-License-Identifier: Apache-2.0
"""Checks of weight aliasing, prepared graph buffers and launch failure handling."""

import builtins
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[5] / "python/sglang/srt/layers/moe/fused_moe_triton/gpt_oss_megamoe.py"
SPEC = importlib.util.spec_from_file_location("gpt_oss_megamoe_binding_test_module", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class Engine:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.enable_overlap = kwargs.get("enable_overlap", False)
        self.prepared = False
        self.calls = []
        self.fail = False

    def prepare(self, output_buffer=None):
        self.prepared = True
        self.prepared_output = output_buffer

    def supports(self, rows):
        return self.prepared and rows in (17, 168)

    def forward(self, x, weights, ids, valid_rows, out):
        self.calls.append((x, weights, ids, valid_rows, out))
        if self.fail:
            raise RuntimeError("device launch failed")
        out.copy_(x)
        return out


@pytest.fixture
def binding():
    weights = SimpleNamespace(**{
        name: torch.empty((2, 32, 16), dtype=torch.uint8, device="cpu")
        for name in ("w13", "w13_scale", "w13_bias", "w2", "w2_scale", "w2_bias")
    })
    weights.w13_scale = weights.w13_scale.view(2, 4, 128)
    weights.w2_scale = weights.w2_scale.view(2, 4, 128)
    a13 = torch.tensor(0.25, dtype=torch.float32, device="cpu")
    a2 = torch.tensor(0.5, dtype=torch.float32, device="cpu")
    bound = MODULE.make_binding(weights, a13, a2, 1, (17, 168, 256), Engine)
    return bound, weights, a13, a2


def inputs(rows):
    x = torch.zeros((rows, 2880), dtype=torch.bfloat16, device="cpu")
    gates = torch.full((rows, 4), 0.25, dtype=torch.float32, device="cpu")
    ids = torch.arange(4, dtype=torch.int32, device="cpu").expand(rows, -1).contiguous()
    return x, gates, ids


def test_binding_keeps_weight_storage_and_device_scales(binding):
    bound, weights, a13, a2 = binding
    for name in vars(weights):
        assert bound.engine.kwargs[name].data_ptr() == getattr(weights, name).data_ptr()
    assert bound.engine.kwargs["a13_scale"] is a13
    assert bound.engine.kwargs["a2_scale"] is a2
    assert bound.engine.kwargs["rank"] == 1
    assert bound.engine.prepared_output is bound.output_storage
    assert not bound.supports(256)


def test_bucket_switch_reuses_prepared_outputs_and_bounds(binding):
    bound = binding[0]
    for rows in (17, 168, 17):
        x, gates, ids = inputs(rows)
        out = bound.forward(x, gates, ids)
        assert out is bound.outputs[rows]
        assert out.shape == (rows, 2880) and out.is_contiguous()
        assert bound.engine.calls[-1][3] is bound.full_valid_rows[rows]
    live_rows = torch.tensor([0], dtype=torch.int32, device="cpu")
    x, gates, ids = inputs(17)
    bound.forward(x, gates, ids, live_rows)
    assert bound.engine.calls[-1][3] is live_rows
    live_rows.fill_(9)
    bound.forward(x, gates, ids, live_rows)
    assert bound.engine.calls[-1][3] is live_rows


def test_unsupported_input_falls_back_before_launch(binding):
    bound = binding[0]
    x, gates, ids = inputs(256)
    assert bound.forward(x, gates, ids) is None
    x, gates, ids = inputs(17)
    assert bound.forward(x, gates, ids.long()) is None
    strided = torch.zeros((17, 3072), dtype=torch.bfloat16, device="cpu")[:, :2880]
    assert bound.forward(strided, gates, ids) is None
    assert bound.forward(x, gates, ids, torch.tensor([17], device="cpu")) is None
    assert not bound.engine.calls


def test_launch_failure_propagates(binding):
    bound = binding[0]
    bound.engine.fail = True
    with pytest.raises(RuntimeError, match="device launch failed"):
        bound.forward(*inputs(17))
    assert len(bound.engine.calls) == 1


def test_optional_router_import_is_resolved_before_capture(monkeypatch):
    real_import = builtins.__import__
    envs = SimpleNamespace(
        SGLANG_GPT_OSS_MEGAMOE=SimpleNamespace(get=lambda: True),
    )

    def imported(name, *args, **kwargs):
        if name == "sglang.srt.environ":
            return SimpleNamespace(envs=envs)
        if name.startswith("aiter.ops.triton."):
            raise ImportError("operator is absent")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", imported)
    block = SimpleNamespace()
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=block)]))
    MODULE.prepare_gpt_oss_router(model)
    assert block.gpt_oss_router_topk is None


def test_repeated_preparation_reuses_storage_and_agrees_after_failure(monkeypatch, binding):
    weights, a13, a2 = binding[1:]
    weights.intermediate_size = 1440
    blocks = []
    for index in range(2):
        scheme = SimpleNamespace(flydsl_weights=weights)
        experts = SimpleNamespace(
            scheme=scheme, w13_input_scale=a13, w2_input_scale=a2,
            num_experts=128, reduce_results=False,
        )
        blocks.append(SimpleNamespace(
            experts=experts, hidden_size=2880, top_k=4, layer_id=index,
            router=SimpleNamespace(weight=torch.empty((128, 2880), device="cpu")),
        ))
    model_type = type("GptOssForCausalLM", (), {})
    model = model_type()
    model.model = SimpleNamespace(layers=[SimpleNamespace(mlp=b) for b in blocks])
    overlap = SimpleNamespace(enabled=False)
    rows_config = SimpleNamespace(value="17,168")
    envs = SimpleNamespace(
        SGLANG_GPT_OSS_MEGAMOE=SimpleNamespace(get=lambda: True),
        SGLANG_GPT_OSS_MEGAMOE_OVERLAP=SimpleNamespace(get=lambda: overlap.enabled),
        SGLANG_GPT_OSS_MEGAMOE_ROWS=SimpleNamespace(get=lambda: rows_config.value),
        SGLANG_GPT_OSS_MEGAMOE_CTA_PER_CU=SimpleNamespace(get=lambda: 1),
    )
    parallel = SimpleNamespace(
        tp_size=2, tp_rank=0, moe_ep_size=1, moe_tp_size=2, moe_dp_size=1,
        attn_dp_size=1, attn_cp_size=1, dwdp_size=1,
        tp_group=SimpleNamespace(device_group=object()),
    )
    execution = SimpleNamespace(
        offload=SimpleNamespace(cpu_offload_gb=0),
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
    )
    imports = {
        "sglang.srt.environ": SimpleNamespace(envs=envs),
        "sglang.srt.layers.moe.utils": SimpleNamespace(
            get_moe_a2a_backend=lambda: SimpleNamespace(is_none=lambda: True)
        ),
        "sglang.srt.runtime_context": SimpleNamespace(
            get_parallel=lambda: parallel, get_exec=lambda: execution
        ),
        "sglang.srt.utils": SimpleNamespace(is_hip=lambda: True, is_gfx1250_supported=lambda: True),
        "aiter.ops.flydsl.gpt_oss_mega_moe": SimpleNamespace(GptOssMegaMoEEngine=Engine),
    }
    real_import = builtins.__import__

    def imported(name, *args, **kwargs):
        if name in imports:
            return imports[name]
        if name.startswith("aiter.ops.triton."):
            raise ImportError("optional router is absent")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", imported)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    MODULE.prepare_gpt_oss_megamoe(model, (17, 168))
    old = [b.experts.scheme.gpt_oss_megamoe for b in blocks]
    assert old[0].outputs[168].data_ptr() == old[1].outputs[168].data_ptr()
    assert old[0].outputs[17].data_ptr() == old[0].outputs[168].data_ptr()
    MODULE.prepare_gpt_oss_megamoe(model, (168, 17))
    assert all(b.experts.scheme.gpt_oss_megamoe is ref for b, ref in zip(blocks, old))
    overlap.enabled = True
    MODULE.prepare_gpt_oss_megamoe(model, (17, 168))
    assert all(block.experts.scheme.gpt_oss_megamoe is not ref for block, ref in zip(blocks, old))
    assert all(block.experts.scheme.gpt_oss_megamoe.engine.enable_overlap for block in blocks)
    assert all(block.experts.scheme.gpt_oss_megamoe.output_storage is ref.output_storage for block, ref in zip(blocks, old))
    rows_config.value = "168"
    MODULE.prepare_gpt_oss_megamoe(model, (17, 168))
    for block in blocks:
        bound = block.experts.scheme.gpt_oss_megamoe
        assert bound.forward(*inputs(17)) is None
        assert bound.forward(*inputs(168)) is bound.outputs[168]
    for block in blocks:
        block.experts.scheme.gpt_oss_megamoe = None

    def failed_prepare(self, output_buffer=None):
        raise RuntimeError("compiler admission failed")

    agreements = []
    monkeypatch.setattr(Engine, "prepare", failed_prepare)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: agreements.append(args[0]))
    MODULE.prepare_gpt_oss_megamoe(model, (17, 168))
    assert len(agreements) == len(blocks)
    assert all(not flags.any() for flags in agreements)
    assert all(block.experts.scheme.gpt_oss_megamoe is None for block in blocks)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip,
    reason="requires a gfx1250 GPU and the optional FlyDSL engine",
)
def test_native_gpu_preparation_keeps_weight_storage():
    """Audit real prepare allocations without launching a persistent candidate."""
    engine_module = pytest.importorskip("aiter.ops.flydsl.gpt_oss_mega_moe")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        pytest.skip("requires gfx1250")
    weights = SimpleNamespace(
        w13=torch.empty((128, 3072, 1536), dtype=torch.uint8, device="cuda"),
        w13_scale=torch.empty((128, 96, 3072), dtype=torch.uint8, device="cuda"),
        w13_bias=torch.empty((128, 3072), dtype=torch.float32, device="cuda"),
        w2=torch.empty((128, 3072, 768), dtype=torch.uint8, device="cuda"),
        w2_scale=torch.empty((128, 96, 1536), dtype=torch.uint8, device="cuda"),
        w2_bias=torch.empty((128, 3072), dtype=torch.float32, device="cuda"),
    )
    a13 = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    output = torch.empty((168, 2880), dtype=torch.bfloat16, device="cuda")
    before_signature = MODULE._weight_signature(weights, a13, a2)
    engine = engine_module.GptOssMegaMoEEngine(
        w13=weights.w13, w13_scale=weights.w13_scale.view(128, 3072, 96),
        w13_bias=weights.w13_bias, w2=weights.w2,
        w2_scale=weights.w2_scale.view(128, 3072, 48), w2_bias=weights.w2_bias,
        a13_scale=a13, a2_scale=a2, rank=0, row_buckets=(168,),
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    failure = None
    try:
        admitted = engine.prepare(output_buffer=output)
    except Exception as exc:
        admitted = False
        failure = exc
    torch.cuda.synchronize()
    delta = torch.cuda.memory_allocated() - before
    manifest = engine.workspace_manifest()
    print(json.dumps({
        "admitted": admitted, "memory_delta": delta, "workspace_manifest": manifest,
        "refusal_reasons": engine.refusal_reasons,
        "prepare_exception": repr(failure) if failure is not None else None,
    }))
    assert MODULE._weight_signature(weights, a13, a2) == before_signature
    assert delta <= sum(manifest.values())
    if failure is not None:
        raise failure
    if not admitted:
        pytest.skip(f"native resource admission refused: {engine.refusal_reasons}")
    assert engine._output_buffer is output


def test_binding_forwards_resident_grid_factor():
    weights = SimpleNamespace(
        w13=torch.empty((2, 4, 8), dtype=torch.uint8),
        w13_scale=torch.empty((2, 4, 1), dtype=torch.uint8),
        w13_bias=torch.empty((2, 4), dtype=torch.float32),
        w2=torch.empty((2, 4, 8), dtype=torch.uint8),
        w2_scale=torch.empty((2, 4, 1), dtype=torch.uint8),
        w2_bias=torch.empty((2, 4), dtype=torch.float32),
    )
    a13 = torch.tensor(0.25, dtype=torch.float32)
    a2 = torch.tensor(0.5, dtype=torch.float32)
    default = MODULE.make_binding(weights, a13, a2, 0, (168,), Engine)
    tuned = MODULE.make_binding(weights, a13, a2, 0, (168,), Engine, cta_per_cu=3)
    assert default.engine.kwargs["cta_per_cu"] == 1
    assert tuned.engine.kwargs["cta_per_cu"] == 3
