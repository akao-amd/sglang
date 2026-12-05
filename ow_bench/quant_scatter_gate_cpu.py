#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BRIEF v1 + Amendment1: execute actual served collect/forward/audit closures.

CPU routing, quantization launches and GEMMs substitute for GPU work. Checks
the actual frontend and audit contexts, including exceptions and legacy modes.
This is not numerical GPU evidence.
"""

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ow_bench.b8_audit import audit_flags
from ow_bench.quant_scatter_dispatch_cpu import FakeKernel, namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous evidence")
    torch.set_num_threads(1)
    front = ModuleType("actual_frontend_cpu")
    front.__dict__.update(namespace())
    tree = ast.parse(
        (
            ROOT
            / "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
        ).read_text()
    )
    funcs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "aiter_w4a8_gfx1250_forward",
            "_gather_pad_static_fp8",
            "_quant_scatter_pad_static_fp8",
            "_can_quant_scatter",
        )
    ]
    exec(
        compile(ast.Module(body=funcs, type_ignores=[]), str(ROOT / "python"), "exec"),
        front.__dict__,
    )
    raw, calls = [], []

    class InputKernel(FakeKernel):
        def __init__(self, kind):
            super().__init__(kind, raw)
            name = (
                "_quant_scatter_pad_static_fp8_kernel"
                if kind == "scatter"
                else "_gather_pad_static_fp8_kernel"
            )
            fn = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == name
            )
            self.arg_names = [a.arg for a in fn.args.args]

    class Kernel:
        arg_names = ["X"]

        def __getitem__(self, grid):
            return lambda *pos, **kw: calls.append(dict(kw))

    kernel = Kernel()
    mod = NS(
        _moe_gemm_a8w4_decode_gluon=kernel,
        _32K_MOE_UP_ROW_TILES=False,
        _GPT_OSS_SPARSE_FC1_WMMA=False,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=False,
    )
    front._gather_pad_static_fp8_kernel = InputKernel("gather")
    front._quant_scatter_pad_static_fp8_kernel = InputKernel("scatter")
    gen = torch.Generator().manual_seed(120529)
    gather = torch.randperm(672, generator=gen)
    scatter = torch.empty_like(gather)
    scatter[gather] = torch.arange(672)
    gather, scatter = gather.to(torch.uint16), scatter.to(torch.uint16)
    routing = NS(
        routing=lambda *a, **k: (NS(gate_scal=torch.ones(672)), gather, scatter)
    )

    def quant(x, s):
        return (x.float() * s.reciprocal()).to(torch.float8_e4m3fn)

    def original(x, *pos, **kw):
        fc1 = bool(kw.get("apply_swiglu"))
        bound = dict(
            APPLY_SWIGLU=fc1,
            N=3072 if fc1 else 2880,
            K=2944 if fc1 else 1536,
            BLOCK_M=32 if fc1 else 16,
            BLOCK_N=128 if fc1 else 256,
            BLOCK_K=128 if fc1 else 256,
            NUM_BUFFERS=3 if fc1 else 2,
            num_warps=4,
            ROW_TILE_FACTOR=2 if fc1 else 1,
            ZERO_PAD_N=fc1 and kw.get("zero_padded_N") == 2880,
            WEIGHT_K_LIMIT=(kw.get("zero_padded_K") or 0),
            SPARSE_ROW_WMMA=fc1,
            SPARSE_ROW_EPILOGUE=fc1,
            PACKED_EPILOGUE_STORE=fc1,
            grid_m=162,
            grid_n=23 if fc1 and kw.get("zero_padded_N") else 24 if fc1 else 12,
        )
        mod._moe_gemm_a8w4_decode_gluon[(bound["grid_m"] * bound["grid_n"],)](
            x, **bound
        )
        return (
            torch.zeros((672, 1536), dtype=torch.float8_e4m3fn)
            if fc1
            else torch.zeros((168, 2880), dtype=torch.bfloat16)
        )

    harness = ast.parse((ROOT / "ow_bench/fc1_zero_padding_serving.py").read_text())
    wanted = {"collect", "forward", "InputAudit", "KernelAudit"}
    nodes = [
        deepcopy(n)
        for n in ast.walk(harness)
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted
    ]
    ns = dict(
        front=front,
        mod=mod,
        torch=torch,
        kernel=kernel,
        original=original,
        stages=[],
        sorted_inputs=[],
        state=dict(
            expected=False,
            expected_zero_weight_k=False,
            launches=0,
            enabled_launches=0,
            fc2_launches=0,
            weight_limit_launches=0,
            expected_quant_scatter=False,
            quant_scatter_launches=0,
            gather_launches=0,
            observed_features=[],
        ),
        hidden=(torch.randn((168, 2880), generator=gen) * 0.1).bfloat16(),
        router=torch.zeros((168, 128)),
        a13=torch.tensor(0.03125),
        a2=torch.tensor(0.125),
        audit_flags=audit_flags,
        patch=patch,
        gemm_kwargs=dict(
            w13_weight=None,
            w13_weight_scale=None,
            w13_weight_bias=None,
            w2_weight=None,
            w2_weight_scale=None,
            w2_weight_bias=None,
            intermediate_size=1440,
            pad_hidden_to=2944,
            backend="gluon",
            preshuffled=True,
            swizzle_mx_scale="GFX1250_SCALE",
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(ROOT / "ow_bench/fc1_zero_padding_serving.py"),
            "exec",
        ),
        ns,
    )
    front._import_aiter_w4a8 = lambda: (routing, ns["collect"], quant)
    outer = next(
        n for n in harness.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    context = deepcopy(next(n for n in outer.body if isinstance(n, ast.With)))
    context.body = ast.parse("inspect_context()").body
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[context], type_ignores=[])),
        "actual_gate_context",
        "exec",
    )
    ns.update(routing_mod=routing, quant=quant)
    modes = 0

    def inspect_context():
        nonlocal modes
        assert isinstance(mod._moe_gemm_a8w4_decode_gluon, ns["KernelAudit"])
        assert (
            mod._32K_MOE_UP_ROW_TILES
            and mod._GPT_OSS_SPARSE_FC1_WMMA
            and mod._GPT_OSS_SPARSE_FC1_EPILOGUE
        )
        for fused in (False, True):
            ns["fused"] = fused
            front._FUSED_GATHER_QUANT = fused
            values = []
            for enabled in (False, True):
                result = ns["forward"](enabled)
                assert len(result) == (3 if ns["args"].quant_scatter else 2)
                if ns["args"].quant_scatter:
                    values.append(result[0].view(torch.uint8).clone())
                    assert (
                        calls[-2]["ZERO_PAD_N"] and calls[-1]["WEIGHT_K_LIMIT"] == 1440
                    )
                    assert not calls[-1]["ZERO_PAD_N"]
                modes += 1
            if values:
                assert torch.equal(*values)
        if forced:
            raise RuntimeError("forced context failure")

    ns["inspect_context"] = inspect_context
    for mode in ("legacy-fc1", "legacy-fc2", "quant-scatter"):
        ns["args"] = NS(
            fc2_zero_weight_k=mode == "legacy-fc2",
            quant_scatter=mode == "quant-scatter",
        )
        for forced in (False, True):
            before_front = {
                k: getattr(front, k)
                for k in (
                    "_ZERO_PAD_FC1",
                    "_ZERO_PAD_FC2_K",
                    "_QUANT_SCATTER",
                    "_import_aiter_w4a8",
                    "_quant_scatter_pad_static_fp8_kernel",
                    "_gather_pad_static_fp8_kernel",
                )
            }
            before_mod = dict(mod.__dict__)
            try:
                exec(code, ns)
            except RuntimeError as e:
                assert forced and str(e) == "forced context failure"
            assert mod.__dict__ == before_mod
            assert {k: getattr(front, k) for k in before_front} == before_front
    state = ns["state"]
    assert modes == 24 and state["launches"] == state["fc2_launches"] == 24
    assert state["quant_scatter_launches"] == 2 and state["gather_launches"] == 2
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        actual_frontend_and_audit_cases=modes,
        normal_and_exception_context_restored=True,
        legacy_modes_preserved=True,
        scatter_audit_engagements=state["quant_scatter_launches"],
        FC1_sparse_zero_tail_retained=True,
        FC2_bound1440_retained=True,
        caveat="CPU substitutes; no GPU or energy result",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
