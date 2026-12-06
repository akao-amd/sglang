# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Exact top-k/source-copy/routing/full MoE and live graph gates against B12 stockW8."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench.fc1_source_fp8_gather_inputs import exact, logits, weights
from ow_bench.topk_fp8_gather_audit import TopkFP8GatherAudit, MoEAudit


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


def poison(tensors):
    for tensor in tensors:
        temporary = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        temporary.view(torch.uint8).fill_(0xA5)
        tensor.copy_(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
    records, witnesses = [], []
    with b12_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = weights(seed)
            replacement, changed_kwargs = weights(seed + 100)
            initial = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13056 + seed)
            for dtype in (torch.float32, torch.bfloat16):
                for pattern in ("random", "uniform", "tied", "skewed", "concentrated"):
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
                    router = logits(pattern, gen).to(dtype)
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
                        if not enabled:
                            identity = (
                                torch.arange(168, dtype=torch.int32, device="cuda") * 4
                            )
                            sources.append(
                                original_preprocess(hidden, identity, 4, a13, 2944)
                            )
                        ta, ga = TopkFP8GatherAudit(top_kernel, enabled), MoEAudit(
                            gemm_kernel
                        )

                        def collect_top(*pos, **kw):
                            vals, ids, bitmap = original_top(*pos, **kw)
                            if enabled:
                                assert len(kw["source_quant"]) == 3
                                sources.append(kw["source_quant"][2])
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
                            assert kw.get("prequantized", False) is enabled
                            assert pos[0].shape == (
                                (168, 2944) if enabled else (168, 2880)
                            )
                            if enabled:
                                assert pos[0] is sources[0]
                            result = original_preprocess(*pos, **kw)
                            preprocess.append(result)
                            return result

                        with ExitStack() as stack:
                            stack.enter_context(
                                patch.object(front, "_TOPK_FP8_GATHER", enabled)
                            )
                            for obj, name, value in (
                                (
                                    front,
                                    "_import_aiter_w4a8",
                                    lambda: (route, collect_gemm, quant),
                                ),
                                (moe, "_moe_gemm_a8w4_decode_gluon", ga),
                                (top, "_topk", ta),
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
                                topk=ta.summary(),
                                gemm=ga.summary(),
                                preprocess_calls=len(preprocess),
                                copy_fp8=enabled,
                                source_shape=list(sources[0].shape),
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
                            status="pass",
                            exact_stages=17,
                            topk_source_routing_fp8_fc1_raw_fc2_final_bitwise_exact=True,
                            live_input_routing_weight_scale_poisoned_graph_exact=True,
                            reference_fused_gather_quant=True,
                            reference_kernel_gather=False,
                        )
                    )
            del prepared, replacement, initial
    assert len(records) == 20 and len(witnesses) == 100
    assert sum(w["enabled"] for w in witnesses) == 40
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        witnesses=witnesses,
        source="Actual B12 loader/Quark/frontend with exact 17-stage comparisons and live poisoned graph replay",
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
