# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""B12 loader and numerical fixtures shared by the source-FP8 gather screen."""

from types import SimpleNamespace
import torch
from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
    QuarkW4A8MXFp4MoE,
)


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual.float()).all())
    assert bool(torch.isfinite(expected.float()).all())
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def weights(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def fp4(*shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    def scale(*shape):
        return torch.randint(
            120, 125, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    def bias(*shape):
        return (
            torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen) * 0.01
        )

    prepared = front.prepare_w4a8_gfx1250_flydsl_weights(
        fp4(128, 2880, 1440),
        scale(128, 2880, 90),
        bias(128, 2880),
        fp4(128, 2880, 720),
        scale(128, 2880, 45),
        bias(128, 2880),
    )
    assert prepared.intermediate_size == 1440
    kwargs = QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(
        SimpleNamespace(flydsl_weights=prepared), None
    )
    assert kwargs["intermediate_size"] == 1440
    assert kwargs["w13_weight"].data_ptr() == prepared.gluon_w13.data_ptr()
    return (prepared, kwargs)


def logits(pattern, gen):
    result = torch.randn((168, 128), dtype=torch.float32, device="cuda", generator=gen)
    if pattern == "tied":
        result.zero_()
    elif pattern == "uniform":
        ids = torch.arange(672, device="cuda").view(168, 4).remainder(128).long()
        result.fill_(-100)
        result.scatter_(1, ids, 1)
    elif pattern == "skewed":
        result[:, :16] += 4
    elif pattern == "concentrated":
        result[:, :4] += 100
    else:
        assert pattern == "random"
    return result
