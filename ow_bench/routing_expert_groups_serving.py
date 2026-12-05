# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF.md v1 + Amendment 1
"""Exact B12 served-stage checks for shared routing histograms."""

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ow_bench.b8_audit import audit_flags
from ow_bench.routing_expert_groups_audit import RoutingAudit
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import tensors


def weights(seed):
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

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


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual.float()).all())
    assert bool(torch.isfinite(expected.float()).all())
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", type=int, default=[2, 4, 8])
    args = parser.parse_args()
    assert (
        args.groups
        and len(set(args.groups)) == len(args.groups)
        and all(g in (2, 4, 8) for g in args.groups)
    )
    if args.output.exists():
        raise FileExistsError("Preserve prior evidence; use a new output path")
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front

    assert get_arch() == "gfx1250", "Actual GPU gates require gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod, original, quant = front._import_aiter_w4a8()
    kernel = mod._moe_gemm_a8w4_decode_gluon
    stages = []
    raw_fc2 = []
    routed = []
    original_routing = routing_mod.routing
    routing_kernel = routing_mod._combined_routing_decode
    routing_witnesses = []

    def collect_routing(*pos, **kwargs):
        result = original_routing(*pos, **kwargs)
        routed.append(result)
        return result

    state = dict(
        expected=False,
        expected_zero_weight_k=False,
        launches=0,
        enabled_launches=0,
        fc2_launches=0,
        weight_limit_launches=0,
        observed_features=[],
    )

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                features = audit_flags(bound)
                features.update(
                    {
                        key: bound[key]
                        for key in (
                            "N",
                            "K",
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                            "WEIGHT_K_LIMIT",
                        )
                    }
                )
                if features not in state["observed_features"]:
                    state["observed_features"].append(features)
                if bound["APPLY_SWIGLU"]:
                    assert bound["WEIGHT_K_LIMIT"] == 0
                    assert bound["ZERO_PAD_N"] == state["expected"]
                    assert bound["N"] == 3072 and bound["K"] == 2944
                    assert bound["BLOCK_M"] == 32 and bound["BLOCK_N"] == 128
                    assert bound["ROW_TILE_FACTOR"] == 2 and bound["num_warps"] == 4
                    expected_n = 23 if bound["ZERO_PAD_N"] else 24
                    assert bound["grid_n"] == expected_n
                    assert grid == (bound["grid_m"] * expected_n,)
                    state["launches"] += 1
                    state["enabled_launches"] += int(bound["ZERO_PAD_N"])
                else:
                    raw_fc2.append(bound["Y"])
                    assert not bound["ZERO_PAD_N"]
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    expected_tiles = (16, 256, 256, 2, 4)
                    assert bound["WEIGHT_K_LIMIT"] == (
                        1440 if state["expected_zero_weight_k"] else 0
                    )
                    assert (
                        tuple(
                            bound[key]
                            for key in (
                                "BLOCK_M",
                                "BLOCK_N",
                                "BLOCK_K",
                                "NUM_BUFFERS",
                                "num_warps",
                            )
                        )
                        == expected_tiles
                    )
                    assert bound["ROW_TILE_FACTOR"] == 1 and bound["grid_n"] == 12
                    assert grid == (bound["grid_m"] * 12,)
                    state["fc2_launches"] += 1
                    state["weight_limit_launches"] += int(
                        state["expected_zero_weight_k"]
                    )
                return launch(*pos, **kwargs)

            return checked

    def collect(*pos, **kwargs):
        if kwargs.get("apply_swiglu"):
            assert (kwargs.get("zero_padded_N") == 2880) == state["expected"]
        else:
            assert "zero_padded_N" not in kwargs
            assert kwargs.get("zero_padded_K") == (
                1440 if state["expected_zero_weight_k"] else None
            )
        result = original(*pos, **kwargs)
        stages.append(result)
        return result

    records = []
    with patch.object(mod, "_32K_MOE_UP_ROW_TILES", True), patch.object(
        mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit()
    ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True), patch.object(
        mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
    ), patch.object(
        front, "_ZERO_PAD_FC2_K", False
    ), patch.object(
        front, "_import_aiter_w4a8", lambda: (routing_mod, collect, quant)
    ), patch.object(
        routing_mod, "_GPT_OSS_FUSED_ROUTING", True
    ), patch.object(
        routing_mod, "_USE_HERD", False
    ), patch.object(
        routing_mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", "1"
    ), patch.object(
        routing_mod, "routing", collect_routing
    ):
        for seed in (51, 52):
            prepared, gemm_kwargs = weights(seed)
            gen = torch.Generator(device="cuda").manual_seed(13000 + seed)
            a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
            a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
            for fused in (False, True):
                with patch.object(front, "_FUSED_GATHER_QUANT", fused), patch.object(
                    front, "_KERNEL_GATHER", False
                ):
                    for group in args.groups:
                        for pattern in (
                            "random",
                            "uniform",
                            "tied",
                            "skewed",
                            "concentrated",
                        ):
                            hidden = (
                                torch.randn(
                                    (168, 2880),
                                    dtype=torch.float32,
                                    device="cuda",
                                    generator=gen,
                                )
                                * 0.1
                            ).bfloat16()
                            router = logits(pattern, gen)

                            def forward(enabled):
                                state["expected"] = True
                                front._ZERO_PAD_FC1 = state["expected"]
                                state["expected_zero_weight_k"] = True
                                front._ZERO_PAD_FC2_K = state["expected_zero_weight_k"]
                                stages.clear()
                                raw_fc2.clear()
                                routed.clear()
                                chosen = group if enabled else 1
                                routing_mod._GPT_OSS_ROUTING_EXPERT_GROUPS = str(chosen)
                                witness = RoutingAudit(routing_kernel, chosen)
                                with patch.object(
                                    routing_mod, "_combined_routing_decode", witness
                                ):
                                    output = front.aiter_w4a8_gfx1250_forward(
                                        hidden_states=hidden,
                                        router_logits=router,
                                        topk=4,
                                        a13_scale=a13,
                                        a2_scale=a2,
                                        gemm1_alpha=1.702,
                                        gemm1_limit=7.0,
                                        **gemm_kwargs,
                                    )
                                assert (
                                    len(stages) == 2
                                    and len(raw_fc2) == 1
                                    and len(routed) == 1
                                )
                                routing_witnesses.append(witness.summary())
                                return (
                                    *tensors(routed[0]),
                                    stages[0],
                                    raw_fc2[0],
                                    output,
                                )

                            expected = forward(False)
                            actual = forward(True)
                            for a, b in zip(actual, expected):
                                exact(a, b)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                replay = forward(True)
                            for change in (False, True):
                                if change:
                                    hidden.mul_(0.5)
                                    router.copy_(
                                        logits(
                                            (
                                                "skewed"
                                                if pattern == "random"
                                                else "random"
                                            ),
                                            gen,
                                        )
                                    )
                                expected = forward(False)
                                for tensor in replay:
                                    tensor.view(torch.uint8).fill_(0x7F)
                                graph.replay()
                                torch.cuda.synchronize()
                                for a, b in zip(replay, expected):
                                    exact(a, b)
                            graph.reset()
                            records.append(
                                dict(
                                    seed=seed,
                                    group=group,
                                    routing_exact=True,
                                    raw_fc2_exact=True,
                                    fused_gather=fused,
                                    pattern=pattern,
                                    status="pass",
                                    eager_exact=True,
                                    poisoned_graph_exact=True,
                                    changed_source_and_routing_exact=True,
                                )
                            )
            del prepared
    assert len(records) == 20 * len(args.groups) and state[
        "enabled_launches"
    ] == 100 * len(args.groups)
    assert (
        state["fc2_launches"]
        == state["weight_limit_launches"]
        == 100 * len(args.groups)
    )
    assert len(routing_witnesses) == 100 * len(args.groups)
    result = dict(
        brief="v1 + Amendment 1",
        status="pass",
        cases=records,
        launch_audit=state,
        groups=args.groups,
        routing_witnesses=routing_witnesses,
        source="actual SGLang loader + Quark metadata + full frontend; both gather paths; routing bytes, FP8 FC1, raw BF16 FC2 and final BF16",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
