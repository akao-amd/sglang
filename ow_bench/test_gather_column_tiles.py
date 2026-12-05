# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Bitwise gather column-tile checks, fallback widths and poisoned graphs."""

import importlib
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front


@pytest.fixture(autouse=True)
def gfx1250():
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    assert get_arch() == "gfx1250", "gfx1250 GPU gate"


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


class Count:
    def __init__(self, fn, counts, role):
        self.fn, self.counts, self.role = fn, counts, role

    def __getitem__(self, grid):
        launch = self.fn[grid]

        def checked(*args, **kwargs):
            self.counts.append(self.role)
            return launch(*args, **kwargs)

        return checked


def reference(hidden, gather, scale, width):
    with patch.object(front, "_GATHER_COLUMN_TILES", False):
        return front._gather_pad_static_fp8(hidden, gather, 4, scale, width)


@pytest.mark.parametrize("seed", [51, 52])
@pytest.mark.parametrize("batch", [8, 44, 168])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize("width", [2880, 2944, 3072, 3073, 4160])
def test_gather_columns_graph_and_fallback(monkeypatch, seed, batch, dtype, width):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn((batch, 2880), device="cuda", generator=gen) * 0.1).bfloat16()
    gather = torch.randperm(batch * 4, device="cuda", generator=gen).to(dtype)
    scale = torch.tensor(0.03125, device="cuda")
    expected = reference(hidden, gather, scale, width)
    counts = []
    monkeypatch.setattr(front, "_GATHER_COLUMN_TILES", True)
    monkeypatch.setattr(
        front,
        "_gather_pad_static_fp8_kernel",
        Count(front._gather_pad_static_fp8_kernel, counts, "generic"),
    )
    monkeypatch.setattr(
        front,
        "_gather_pad_static_fp8_columns_kernel",
        Count(front._gather_pad_static_fp8_columns_kernel, counts, "columns"),
    )
    actual = front._gather_pad_static_fp8(hidden, gather, 4, scale, width)
    assert counts == ["columns" if batch == 168 and width == 2944 else "generic"]
    exact(actual, expected)
    q = torch.nn.functional.pad(hidden.float(), (0, width - 2880)) * scale.reciprocal()
    independent = q.to(torch.float8_e4m3fn).view(torch.uint8)[gather.long() // 4]
    assert torch.equal(actual.view(torch.uint8), independent)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = front._gather_pad_static_fp8(hidden, gather, 4, scale, width)
    for changed in (False, True):
        if changed:
            hidden.mul_(0.5)
            scale.mul_(1.25)
            gather.copy_(
                torch.randperm(batch * 4, device="cuda", generator=gen).to(dtype)
            )
        expected = reference(hidden, gather, scale, width)
        replay.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        exact(replay, expected)
    graph.reset()


@pytest.mark.parametrize("scale_value", [1.0, 0.03125, 0.125])
def test_gather_columns_all_bf16_encodings(monkeypatch, scale_value):
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    hidden = bits.view(torch.bfloat16).repeat(8)[: 168 * 2880].reshape(168, 2880)
    gather = torch.randperm(672, device="cuda").to(torch.uint16)
    scale = torch.tensor(scale_value, device="cuda")
    expected = reference(hidden, gather, scale, 2944)
    monkeypatch.setattr(front, "_GATHER_COLUMN_TILES", True)
    actual = front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)
    exact(actual, expected)


@pytest.mark.parametrize("dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize("extra_stride", [0, 128])
def test_gather_columns_sentinel_clamp(monkeypatch, dtype, extra_stride):
    gen = torch.Generator(device="cuda").manual_seed(531)
    storage = (
        torch.randn((168, 2880 + extra_stride), device="cuda", generator=gen) * 0.1
    ).bfloat16()
    hidden = storage[:, :2880]
    gather = torch.randperm(672, device="cuda", generator=gen).to(dtype)
    sentinels = (
        [0, 671, 672, 65535]
        if dtype == torch.uint16
        else [0, 671, -1, -2147483648, 2147483647]
    )
    gather[: len(sentinels)].copy_(torch.tensor(sentinels, device="cuda", dtype=dtype))
    scale = torch.tensor(0.03125, device="cuda")
    expected = reference(hidden, gather, scale, 2944)
    monkeypatch.setattr(front, "_GATHER_COLUMN_TILES", True)
    actual = front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)
    exact(actual, expected)
    src = (gather.long() // 4).clamp(0, 167)
    q = torch.nn.functional.pad(hidden.float(), (0, 64)) * scale.reciprocal()
    independent = q.to(torch.float8_e4m3fn).view(torch.uint8)[src]
    assert torch.equal(actual.view(torch.uint8), independent)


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
def test_gather_columns_actual_routing_graph(monkeypatch, seed, fused_routing, pattern):
    routing = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(routing, "_USE_HERD", False)
    monkeypatch.setattr(routing, "_GPT_OSS_FUSED_ROUTING", fused_routing)
    monkeypatch.setattr(routing, "is_tdm_avail", lambda: False)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn((168, 2880), device="cuda", generator=gen) * 0.1).bfloat16()
    router = logits(pattern, gen)
    scale = torch.tensor(0.03125, device="cuda")

    def expected():
        _, gather, _ = routing.routing(router, 4, sm_first=False)
        return reference(hidden, gather, scale, 2944)

    monkeypatch.setattr(front, "_GATHER_COLUMN_TILES", True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, gather, _ = routing.routing(router, 4, sm_first=False)
        replay = front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)
    for changed in (False, True):
        if changed:
            hidden.mul_(0.5)
            scale.mul_(1.25)
            router.copy_(logits("random" if pattern != "random" else "skewed", gen))
        baseline = expected()
        replay.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        exact(replay, baseline)
    graph.reset()
