#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: GPU gate for top-k/source FP8 quantization fusion.

Run only on the controller's pinned stack. Compare actual routing metadata,
source quantization, FC1, raw BF16 FC2 and final output with fused-gather B12.
"""

import argparse
from contextlib import ExitStack
import importlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch


class TopkQuantAudit:
    def __init__(self, kernel, enabled):
        self.kernel, self.enabled = kernel, bool(enabled)
        self.calls = 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            assert grid == (168,)
            assert pos[0].shape == (168, 128)
            assert pos[0].dtype in (torch.float32, torch.bfloat16)
            assert pos[0].stride(-1) == 1
            assert kw.get("SOURCE_FP8_QUANT", False) is self.enabled
            assert (
                kw["BLOCK_M"],
                kw["N_EXPTS_PAD"],
                kw["N_EXPTS_ACT"],
                kw["num_warps"],
            ) == (1, 128, 4, 8)
            if self.enabled:
                source, scale, out = (
                    kw[k] for k in ("QuantSource", "QuantScale", "QuantOut")
                )
                assert source.shape == (168, 2880) and source.dtype == torch.bfloat16
                assert out.shape == (168, 2944) and out.dtype == torch.float8_e4m3fn
                assert scale.numel() == 1 and scale.dtype == torch.float32
                assert source.device == scale.device == out.device == pos[0].device
                assert source.is_contiguous() and out.is_contiguous()
                assert tuple(
                    kw[k]
                    for k in (
                        "stride_quant_source",
                        "stride_quant_out",
                        "quant_rows",
                        "quant_cols",
                        "quant_width",
                        "QUANT_BLOCK_N",
                    )
                ) == (2880, 2944, 168, 2880, 2944, 4096)
            else:
                assert "QuantSource" not in kw and "QuantOut" not in kw
            self.calls += 1
            return launch(*pos, **kw)

        return checked

    def summary(self):
        assert self.calls == 1
        return dict(topk_source_quant=self.enabled, topk_calls=self.calls, warps=8)


def compare(actual, expected, exact):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        exact(a.contiguous(), b.contiguous())


def poison(tensors):
    for tensor in tensors:
        if tensor.dtype.is_floating_point:
            tensor.view(torch.uint8).fill_(0x7F)
        else:
            tensor.fill_(0xFFFFFFFF if tensor.dtype == torch.uint32 else -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve prior evidence"
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from ow_bench.fc1_source_fp8_gather_inputs import exact, logits, weights
    from ow_bench.fc1_source_fp8_gather_serving import b12_config

    assert get_arch() == "gfx1250"
    assert hasattr(
        front, "_SOURCE_FP8_TOPK_QUANT"
    ), "Fusion frontend missing from pinned stack"
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    top = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    audit_path = (
        Path(moe.__file__).resolve().parents[4]
        / "ow_bench/fc1_source_fp8_gather_audit.py"
    )
    spec = importlib.util.spec_from_file_location("source_quant_gemm_audit", audit_path)
    audit_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_module)
    original_gemm = moe.moe_gemm_a8w4
    original_topk, original_route = top.topk, route.routing
    original_preprocess = front._gather_pad_static_fp8
    top_kernel, gemm_kernel = top._topk, moe._moe_gemm_a8w4_decode_gluon
    imported_route, _, quant = front._import_aiter_w4a8()
    assert imported_route is route
    records, witnesses = [], []
    with b12_config(front, moe, route), patch.object(
        front, "_FUSED_GATHER_QUANT", True
    ):
        for seed in (51, 52):
            prepared, kwargs = weights(seed)
            replacement, changed_kwargs = weights(seed + 100)
            initial = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13054 + seed)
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

                    def call(source, fusion):
                        stages, inputs, top_stages, route_stages = [], [], [], []
                        provided_outputs, preprocess_calls = [], []
                        ga = audit_module.SourceGatherAudit(gemm_kernel, source)
                        ta = TopkQuantAudit(top_kernel, source and fusion)

                        def collect_top(*pos, **kw):
                            supplied = kw.get("source_quant")
                            assert (supplied is not None) == (source and fusion)
                            if supplied is not None:
                                assert supplied[0] is hidden and supplied[1] is a13
                                provided_outputs.append(supplied[2])
                            result = original_topk(*pos, **kw)
                            vals, ids, bits = result
                            top_stages.extend(
                                (
                                    vals,
                                    ids,
                                    bits.data,
                                    bits.scratchpad,
                                    bits.scratchpad_partials,
                                )
                            )
                            return result

                        def collect_route(*pos, **kw):
                            result = original_route(*pos, **kw)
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
                                assert kw.get("source_fp8_gather", False) == source
                                assert kw["zero_padded_N"] == 2880
                                inputs.append((pos[0], kw["gather_indx"]))
                                if source and fusion:
                                    assert len(provided_outputs) == 1
                                    assert pos[0] is provided_outputs[0]
                            else:
                                assert kw["zero_padded_K"] == 1440
                            result = original_gemm(*pos, **kw)
                            stages.append(result)
                            return result

                        def collect_preprocess(*pos, **kw):
                            preprocess_calls.append(pos[1] is None)
                            return original_preprocess(*pos, **kw)

                        with ExitStack() as stack:
                            for obj, name, value in (
                                (front, "_SOURCE_FP8_GATHER", source),
                                (front, "_SOURCE_FP8_TOPK_QUANT", fusion),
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
                            assert (
                                front._FUSED_GATHER_QUANT is True
                                and front._KERNEL_GATHER is False
                            )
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
                        assert len(stages) == 2 and len(inputs) == len(ga.raw_fc2) == 1
                        assert len(top_stages) == 5 and len(route_stages) == 7
                        assert len(preprocess_calls) == int(not (source and fusion))
                        witnesses.append(
                            dict(
                                source=source,
                                fusion=fusion,
                                gemm=ga.summary(),
                                topk=ta.summary(),
                                preprocess_calls=len(preprocess_calls),
                                reference_fused_gather_quant=True,
                                reference_kernel_gather=False,
                            )
                        )
                        return (
                            *top_stages,
                            *route_stages,
                            stages[0],
                            ga.raw_fc2[0],
                            output,
                        ), inputs[0]

                    expected, x_a = call(False, False)
                    control, x_c = call(True, False)
                    actual, x_b = call(True, True)
                    compare(actual, expected, exact)
                    compare(actual, control, exact)
                    exact(x_b[0], x_c[0])
                    exact(x_b[0][x_b[1].long() // 4], x_a[0])
                    assert (
                        torch.count_nonzero(x_b[0][:, 2880:].view(torch.uint8)).item()
                        == 0
                    )
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replay, replay_x = call(True, True)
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
                        expected, x_a = call(False, False)
                        poison((*replay, replay_x[0]))
                        for _ in range(3):
                            graph.replay()
                        torch.cuda.synchronize()
                        compare(replay, expected, exact)
                        exact(replay_x[0][replay_x[1].long() // 4], x_a[0])
                    graph.reset()
                    records.append(
                        dict(
                            seed=seed,
                            logits_dtype=str(dtype),
                            pattern=pattern,
                            status="pass",
                            topk_and_routing_metadata_exact=True,
                            fp8_preprocess_exact=True,
                            fc1_raw_fc2_final_exact=True,
                            poisoned_graph_exact=True,
                            live_source_routing_weights_scales_exact=True,
                            reference_fused_gather_quant=True,
                            reference_kernel_gather=False,
                        )
                    )
            del prepared, replacement, initial
    assert len(records) == 20 and len(witnesses) == 120
    assert sum(w["source"] for w in witnesses) == 60
    assert sum(w["topk"]["topk_source_quant"] for w in witnesses) == 40
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        witnesses=witnesses,
        source="Actual loader/Quark/full frontend; exact top-k, routing, FP8 preprocessing, FC1/raw FC2/final output and live poisoned graph replay.",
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
