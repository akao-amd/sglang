# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Exact grouped top-k/count/routing/full MoE and live graph gates against B12 stockW8."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib
import json
import itertools
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench.fc1_source_fp8_gather_inputs import exact, logits, weights
from ow_bench.routing_group_counts_audit import (
    RoutingGroupCountsAudit,
    TopLaunch,
    SortLaunch,
    MoEAudit,
)
from ow_bench.routing_group_counts_reference import expected_counts, poison


@contextmanager
def b12_config(front, moe, route):
    with ExitStack() as stack:
        for obj, name, value in (
            (moe, "_32K_MOE_UP_ROW_TILES", True),
            (moe, "_GPT_OSS_SPARSE_FC1_WMMA", True),
            (moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True),
            (front, "_ZERO_PAD_FC1", True),
            (front, "_ZERO_PAD_FC2_K", True),
            (front, "_FUSED_GATHER_QUANT", True),
            (front, "_KERNEL_GATHER", False),
            (route, "is_tdm_avail", lambda: False),
            (route, "_GPT_OSS_FUSED_ROUTING", True),
            (route, "_USE_HERD", False),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield


def compare(actual, expected):
    assert len(actual) == len(expected) == 17
    for a, b in zip(actual, expected, strict=True):
        exact(a.contiguous(), b.contiguous())


def router_dtype_witness():
    # The real unquantized router method at the served BF16 shape; no model is loaded.
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    gen = torch.Generator(device="cuda").manual_seed(13058)
    x = (
        torch.randn((168, 2880), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.1
    )
    weight = (
        torch.randn((128, 2880), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.01
    )
    bias = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
    result = UnquantizedLinearMethod().apply(SimpleNamespace(weight=weight), x, bias)
    assert result.shape == (168, 128) and result.dtype == torch.bfloat16
    assert result.stride() == (128, 1) and bool(torch.isfinite(result).all())
    return dict(
        status="pass",
        method="UnquantizedLinearMethod.apply",
        input_shape=[168, 2880],
        weight_shape=[128, 2880],
        input_dtype=str(x.dtype),
        logits_dtype=str(result.dtype),
        logits_strides=list(result.stride()),
        scope="Actual served-shape router method with synthetic BF16 weights; no full model runtime claim",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bitmap-counts", action="store_true")
    parser.add_argument("--group8-reductions", action="store_true")
    args = parser.parse_args()
    assert not args.group8_reductions or args.bitmap_counts
    assert not args.output.exists(), "Preserve prior evidence"
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe

    assert get_arch() == "gfx1250"
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    top = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    actual_route, original_gemm, quant = front._import_aiter_w4a8()
    assert actual_route is route
    original_top = top.topk
    original_routing = route.routing
    original_preprocess = front._gather_pad_static_fp8
    top_kernel, gemm_kernel = top._topk, moe._moe_gemm_a8w4_decode_gluon
    grouped_sort = importlib.import_module(
        "aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_routing.routing"
    )
    stock_sort_kernel = route._combined_routing_decode
    grouped_sort_kernel = grouped_sort._combined_routing_decode_group_counts
    dtype_witness = router_dtype_witness()
    records, witnesses = [], []
    with b12_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = weights(seed)
            replacement, changed_kwargs = weights(seed + 100)
            initial = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13056 + seed)
            for dtype, stride, group, pattern in itertools.product(
                (torch.float32, torch.bfloat16),
                (128, 256),
                (8, 32),
                ("random", "uniform", "tied", "skewed", "concentrated"),
            ):
                for key, value in initial.items():
                    kwargs[key].copy_(value)
                hidden = (
                    torch.randn(
                        (168, 2880),
                        dtype=torch.float32,
                        device="cuda",
                        generator=gen,
                    )
                    * 0.1
                ).bfloat16()
                hidden[0, 0] = -0.0
                router = torch.empty_strided(
                    (168, 128), (stride, 1), dtype=dtype, device="cuda"
                )
                router.copy_(logits(pattern, gen).to(dtype))
                a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
                a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")

                def call(enabled):
                    top_stages, route_stages, stages, preprocess, sources = (
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    mode = group if enabled else 0
                    ra = RoutingGroupCountsAudit(
                        top_kernel,
                        stock_sort_kernel,
                        grouped_sort_kernel,
                        mode,
                        bitmap=args.bitmap_counts,
                        reductions=args.group8_reductions,
                    )
                    ga = MoEAudit(gemm_kernel)

                    def collect_top(*pos, **kw):
                        vals, ids, bitmap = original_top(*pos, **kw)
                        if enabled:
                            counts, selected_group = kw["group_counts"]
                            assert (
                                selected_group == group and len(ra.count_buffers) == 1
                            )
                            assert counts is ra.count_buffers[0]
                            sources.append(counts)
                        else:
                            assert "group_counts" not in kw
                            sources.append(expected_counts(ids, group))
                        top_stages.extend(
                            (
                                vals,
                                ids,
                                bitmap.data,
                                bitmap.scratchpad,
                                bitmap.scratchpad_partials,
                            )
                        )
                        return vals, ids, bitmap

                    def collect_route(*pos, **kw):
                        result = original_routing(*pos, **kw)
                        rd, gather, scatter = result
                        route_stages.extend(
                            (
                                rd.gate_scal,
                                rd.expt_hist,
                                rd.expt_data.token_offs_raw,
                                rd.expt_data.token_offs_pad,
                                rd.expt_data.block_pid_map,
                                gather,
                                scatter,
                            )
                        )
                        return result

                    def collect_gemm(*pos, **kw):
                        if kw.get("apply_swiglu"):
                            assert kw["zero_padded_N"] == 2880
                        else:
                            assert kw["zero_padded_K"] == 1440
                        result = original_gemm(*pos, **kw)
                        stages.append(result)
                        return result

                    def collect_preprocess(*pos, **kw):
                        assert kw.get("prequantized", False) is False
                        assert pos[0] is hidden and pos[0].shape == (168, 2880)
                        result = original_preprocess(*pos, **kw)
                        preprocess.append(result)
                        return result

                    with ExitStack() as stack:
                        stack.enter_context(
                            patch.object(
                                top, "_BITMAP_GROUP_COUNTS", args.bitmap_counts
                            )
                        )
                        stack.enter_context(
                            patch.object(front, "_ROUTING_GROUP_COUNTS", mode)
                        )
                        stack.enter_context(
                            patch.object(
                                top, "_GROUPED_TOP4_REDUCTIONS", args.group8_reductions
                            )
                        )
                        for obj, name, value in (
                            (
                                front,
                                "_import_aiter_w4a8",
                                lambda: (route, collect_gemm, quant),
                            ),
                            (moe, "_moe_gemm_a8w4_decode_gluon", ga),
                            (top, "_topk", TopLaunch(ra)),
                            (route, "_combined_routing_decode", SortLaunch(ra, False)),
                            (
                                grouped_sort,
                                "_combined_routing_decode_group_counts",
                                SortLaunch(ra, True),
                            ),
                            (top, "topk", collect_top),
                            (route, "routing", collect_route),
                            (front, "_gather_pad_static_fp8", collect_preprocess),
                        ):
                            stack.enter_context(patch.object(obj, name, value))
                        output = front.aiter_w4a8_gfx1250_forward(
                            hidden,
                            router,
                            4,
                            a13_scale=a13,
                            a2_scale=a2,
                            gemm1_alpha=1.702,
                            gemm1_limit=7.0,
                            **kwargs
                        )
                    assert len(top_stages) == 5 and len(route_stages) == 7
                    assert (
                        len(stages) == 2
                        and len(ga.raw_fc2)
                        == len(ga.fc1_inputs)
                        == len(preprocess)
                        == 1
                    )
                    assert preprocess[0] is ga.fc1_inputs[0] and len(sources) == 1
                    witnesses.append(
                        dict(
                            enabled=enabled,
                            routing=ra.summary(),
                            gemm=ga.summary(),
                            preprocess_calls=len(preprocess),
                            group_rows=mode,
                            bitmap_group_counts=bool(mode) and args.bitmap_counts,
                            group8_reductions=args.group8_reductions and mode == 8,
                            reference_group=group,
                            count_shape=list(sources[0].shape),
                            reference_fused_gather_quant=True,
                            reference_kernel_gather=False,
                        )
                    )
                    return (
                        *top_stages,
                        *route_stages,
                        sources[0],
                        ga.fc1_inputs[0],
                        stages[0],
                        ga.raw_fc2[0],
                        output,
                    )

                expected = call(False)
                actual = call(True)
                compare(actual, expected)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = call(True)
                for changed in (False, True):
                    if changed:
                        hidden.mul_(0.5)
                        router.copy_(
                            logits(
                                "random" if pattern != "random" else "skewed", gen
                            ).to(dtype)
                        )
                        a13.fill_(0.0137)
                        a2.fill_(0.3)
                        for key, value in changed_kwargs.items():
                            if isinstance(value, torch.Tensor):
                                kwargs[key].copy_(value)
                    expected = call(False)
                    poison(replay)
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                    compare(replay, expected)
                graph.reset()
                records.append(
                    dict(
                        seed=seed,
                        logits_dtype=str(dtype),
                        pattern=pattern,
                        rowstride=stride,
                        group_rows=group,
                        bitmap_group_counts=args.bitmap_counts,
                        group8_reductions=args.group8_reductions and group == 8,
                        status="pass",
                        exact_stages=17,
                        topk_counts_routing_fp8_fc1_raw_fc2_final_bitwise_exact=True,
                        live_input_routing_weight_scale_poisoned_graph_exact=True,
                        reference_fused_gather_quant=True,
                        reference_kernel_gather=False,
                    )
                )
            del prepared, replacement, initial
    assert len(records) == 80 and len(witnesses) == 400
    assert sum(w["enabled"] for w in witnesses) == 160
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        bitmap_group_counts=args.bitmap_counts,
        group8_reductions=args.group8_reductions,
        witnesses=witnesses,
        router_dtype_witness=dtype_witness,
        source="Actual B12 loader/Quark/frontend with exact 17-stage count/routing/MoE comparisons and live poisoned graph replay",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                brief=result["brief"],
                status="pass",
                cases=len(records),
                witnesses=len(witnesses),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
