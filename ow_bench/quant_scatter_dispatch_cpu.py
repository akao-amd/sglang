#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: execute actual quant-scatter frontend dispatch on CPU.

GPU launches are replaced with byte-exact CPU formulas. This proves selection,
metadata and permutation use, not GPU numerical correctness or performance.
"""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional

import torch
import triton


FRONT = (
    Path(__file__).resolve().parents[1]
    / "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
)


def quant_bytes(x, scale, width):
    q = (
        torch.nn.functional.pad(x.float(), (0, width - x.shape[-1]))
        * scale.reciprocal()
    )
    return q.to(torch.float8_e4m3fn).view(torch.uint8)


def namespace():
    tree = ast.parse(FRONT.read_text())
    wanted = {
        "_gather_pad_static_fp8",
        "_quant_scatter_pad_static_fp8",
        "_can_quant_scatter",
        "aiter_w4a8_gfx1250_forward",
    }
    funcs = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    ns = dict(
        torch=torch,
        triton=triton,
        Optional=Optional,
        _BACKEND=None,
        _FUSED_GATHER_QUANT=True,
        _QUANT_SCATTER=True,
        _KERNEL_GATHER=False,
        _ZERO_PAD_FC1=True,
        _ZERO_PAD_FC2_K=True,
    )
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(FRONT), "exec"), ns)
    return ns


class FakeKernel:
    def __init__(self, kind, records):
        self.kind, self.records = kind, records

    def __getitem__(self, grid):
        def launch(out, x, indices, scale, *pos, **kw):
            if self.kind == "scatter":
                cols, width, stride_x, stride_out = pos
                assert kw == dict(
                    TOPK=4, BLOCK_N=triton.next_power_of_2(width), num_warps=4
                )
                assert grid == (x.shape[0],)
                src = quant_bytes(x, scale, width).repeat_interleave(4, dim=0)
                out.view(torch.uint8).index_copy_(0, indices.long().flatten(), src)
            else:
                topk, rows, cols, width, stride_x, stride_out = pos
                assert topk == 4 and rows == x.shape[0]
                assert kw == dict(BLOCK_N=triton.next_power_of_2(width))
                assert grid == (indices.numel(),)
                src = quant_bytes(x, scale, width)
                out.view(torch.uint8).copy_(src[indices.long().flatten() // 4])
            assert cols == x.shape[-1] and stride_x == x.stride(0)
            assert stride_out == out.stride(0)
            self.records.append(
                dict(
                    kind=self.kind,
                    grid=list(grid),
                    width=width,
                    indices_dtype=str(indices.dtype),
                )
            )

        return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous preflight evidence")
    ns = namespace()
    launches, stages, records = [], [], []
    ns["_gather_pad_static_fp8_kernel"] = FakeKernel("gather", launches)
    ns["_quant_scatter_pad_static_fp8_kernel"] = FakeKernel("scatter", launches)
    scale = torch.tensor(0.03125)
    gen = torch.Generator().manual_seed(129)
    for batch in (8, 44, 168):
        for dtype in (torch.uint16, torch.int32):
            gates = batch * 4
            gather_long = torch.randperm(gates, generator=gen)
            scatter_long = torch.empty_like(gather_long)
            scatter_long[gather_long] = torch.arange(gates)
            gather, scatter = gather_long.to(dtype), scatter_long.to(dtype)
            rd = NS(gate_scal=torch.ones(gates), n_expts_tot=128, n_expts_act=4)
            routing = NS(routing=lambda *a, **k: (rd, gather, scatter))

            def gemm(*pos, **kw):
                if kw.get("apply_swiglu"):
                    assert kw.get("zero_padded_N") == (2880 if batch == 168 else None)
                    stages.append(pos[0].view(torch.uint8).clone())
                    return torch.empty(
                        (gates, 1536), device="meta", dtype=torch.float8_e4m3fn
                    )
                assert kw.get("zero_padded_K") == (1440 if batch == 168 else None)
                assert kw["scatter_indx"] is scatter
                return torch.empty((batch, 2880), dtype=torch.bfloat16)

            ns["_import_aiter_w4a8"] = lambda: (
                routing,
                gemm,
                lambda x, s: (x.float() * s.reciprocal()).to(torch.float8_e4m3fn),
            )
            hidden = (torch.randn((batch, 2880), generator=gen) * 0.1).bfloat16()
            logits = torch.randn((batch, 128), generator=gen)
            expected = quant_bytes(hidden, scale, 2944)[gather_long // 4]
            for fused in (False, True):
                for enabled in (False, True):
                    ns["_FUSED_GATHER_QUANT"], ns["_QUANT_SCATTER"] = fused, enabled
                    launches.clear()
                    stages.clear()
                    out = ns["aiter_w4a8_gfx1250_forward"](
                        hidden,
                        logits,
                        4,
                        None,
                        None,
                        None,
                        scale,
                        None,
                        None,
                        None,
                        scale,
                        1.702,
                        7.0,
                        preshuffled=True,
                        backend="gluon",
                        swizzle_mx_scale="GFX1250_SCALE",
                        pad_hidden_to=2944,
                        intermediate_size=1440,
                    )
                    assert tuple(out.shape) == (batch, 2880)
                    assert len(stages) == 1 and torch.equal(stages[0], expected)
                    want = (
                        "scatter"
                        if fused and enabled and batch == 168
                        else "gather" if fused else None
                    )
                    assert len(launches) == int(fused)
                    assert not fused or launches[0]["kind"] == want
                    records.append(
                        dict(
                            batch=batch,
                            dtype=str(dtype),
                            fused=fused,
                            enabled=enabled,
                            selected=want,
                            sorted_input_bytes_exact=True,
                            status="pass",
                        )
                    )
    ns["_QUANT_SCATTER"] = True
    hidden = torch.empty((168, 2880), dtype=torch.bfloat16)
    scatter = torch.empty(672, dtype=torch.uint16)
    baseline = dict(
        hidden_states=hidden,
        scatter_idx=scatter,
        router_logits=torch.empty((168, 128)),
        topk=4,
        width=2944,
        intermediate_size=1440,
        preshuffled=True,
        backend="gluon",
        expert_map=None,
        dispatched=None,
    )
    assert ns["_can_quant_scatter"](**baseline)
    rejected = []
    for key, value in (
        ("expert_map", object()),
        ("dispatched", object()),
        ("preshuffled", False),
        ("backend", "triton"),
        ("intermediate_size", 2880),
        ("topk", 2),
        ("width", 3072),
        ("hidden_states", torch.empty((44, 2880), dtype=torch.bfloat16)),
        ("hidden_states", torch.empty((168, 2944), dtype=torch.bfloat16)),
        ("hidden_states", torch.empty((168, 2880), dtype=torch.float16)),
        ("hidden_states", torch.empty((2880, 168), dtype=torch.bfloat16).t()),
        ("router_logits", torch.empty((168, 64))),
        ("scatter_idx", torch.empty(671, dtype=torch.uint16)),
        ("scatter_idx", torch.empty(672, dtype=torch.int64)),
        ("scatter_idx", torch.empty((4, 168), dtype=torch.uint16).t()),
    ):
        assert not ns["_can_quant_scatter"](**(baseline | {key: value}))
        rejected.append(key)
    ns["_QUANT_SCATTER"] = False
    assert not ns["_can_quant_scatter"](**baseline)
    rejected.append("flag_off")
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        frontend_cases=len(records),
        guard_exclusions=len(rejected),
        scatter_engagements=sum(r["selected"] == "scatter" for r in records),
        records=records,
        exclusions=rejected,
        actual_frontend_executed=True,
        caveat="CPU launch substitutes verify selection/permutation/metadata only; remote GPU gates are required.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("records", "exclusions")}
        )
    )


if __name__ == "__main__":
    main()
