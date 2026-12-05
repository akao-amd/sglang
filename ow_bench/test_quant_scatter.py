# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""GPU bitwise sorted-input checks for one-quantization-per-token scattering."""

import importlib

import pytest
import torch

from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front


@pytest.fixture(autouse=True)
def gfx1250():
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx1250":
        pytest.skip("gfx1250 GPU gate")


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def permutation(batch, dtype, gen):
    gather = torch.randperm(batch * 4, device="cuda", generator=gen)
    scatter = torch.empty_like(gather)
    scatter[gather] = torch.arange(batch * 4, device="cuda")
    return gather.to(dtype), scatter.to(dtype)


@pytest.mark.parametrize("seed", [51, 52])
@pytest.mark.parametrize("batch", [8, 44, 168])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize("width", [2880, 2944])
def test_quant_scatter_permutation_graph(seed, batch, dtype, width):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn((batch, 2880), device="cuda", generator=gen) * 0.1).bfloat16()
    gather, scatter = permutation(batch, dtype, gen)
    scale = torch.tensor(0.03125, device="cuda")
    expected = front._gather_pad_static_fp8(hidden, gather, 4, scale, width)
    actual = front._quant_scatter_pad_static_fp8(hidden, scatter, 4, scale, width)
    exact(actual, expected)
    # Independent finite reference, quantizing the original source before
    # copying its bytes through the original gather map.
    q = torch.nn.functional.pad(hidden.float(), (0, width - 2880)) * scale.reciprocal()
    reference = q.to(torch.float8_e4m3fn).view(torch.uint8)[gather.long() // 4]
    assert torch.equal(actual.view(torch.uint8), reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = front._quant_scatter_pad_static_fp8(hidden, scatter, 4, scale, width)
    for changed in (False, True):
        if changed:
            hidden.mul_(0.5)
            scale.mul_(1.25)
            g, s = permutation(batch, dtype, gen)
            gather.copy_(g)
            scatter.copy_(s)
        expected = front._gather_pad_static_fp8(hidden, gather, 4, scale, width)
        replay.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        exact(replay, expected)
    graph.reset()


@pytest.mark.parametrize("scale_value", [1.0, 0.03125, 0.125])
def test_quant_scatter_all_bf16_encodings(scale_value):
    # Include every BF16 encoding, with infinities and all NaN payloads.
    # Compare bytes to the actual reference kernel; these raw checks are
    # separate from finite served-shape numerical gates.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    values = bits.view(torch.bfloat16)
    hidden = values.repeat(8)[: 168 * 2880].reshape(168, 2880).contiguous()
    gen = torch.Generator(device="cuda").manual_seed(229)
    gather, scatter = permutation(168, torch.uint16, gen)
    scale = torch.tensor(scale_value, device="cuda")
    expected = front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)
    actual = front._quant_scatter_pad_static_fp8(hidden, scatter, 4, scale, 2944)
    exact(actual, expected)


def logits(pattern, gen):
    router = torch.randn((168, 128), device="cuda", generator=gen)
    if pattern == "uniform":
        ids = torch.arange(672, device="cuda").reshape(168, 4).remainder(128).long()
        router.fill_(-100)
        router.scatter_(1, ids, 1)
    elif pattern == "tied":
        router.zero_()
    elif pattern == "skewed":
        router[:, :16] += 4
    elif pattern == "concentrated":
        router[:, :4] += 100
    else:
        assert pattern == "random"
    return router


@pytest.mark.parametrize("seed", [51, 52])
@pytest.mark.parametrize("fused_routing", [False, True])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
def test_quant_scatter_actual_routing_graph(monkeypatch, seed, fused_routing, pattern):
    routing = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(routing, "_USE_HERD", False)
    monkeypatch.setattr(routing, "_GPT_OSS_FUSED_ROUTING", fused_routing)
    monkeypatch.setattr(routing, "is_tdm_avail", lambda: False)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn((168, 2880), device="cuda", generator=gen) * 0.1).bfloat16()
    router = logits(pattern, gen)
    scale = torch.tensor(0.03125, device="cuda")

    def reference():
        _, gather, scatter = routing.routing(router, 4, sm_first=False)
        gates = torch.arange(672, device="cuda")
        assert torch.equal(gather.long()[scatter.long().flatten()], gates)
        return front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)

    expected = reference()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, _, scatter = routing.routing(router, 4, sm_first=False)
        replay = front._quant_scatter_pad_static_fp8(hidden, scatter, 4, scale, 2944)
    for changed in (False, True):
        if changed:
            hidden.mul_(0.5)
            router.copy_(logits("random" if pattern != "random" else "skewed", gen))
        expected = reference()
        replay.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        exact(replay, expected)
    graph.reset()
