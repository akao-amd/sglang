#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: actual gather selection and frontend CPU preflight.

GPU boundaries use CPU byte formulas; this is not GPU numerical evidence.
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


def namespace():
    tree = ast.parse(FRONT.read_text())
    wanted = {
        "_gather_pad_static_fp8",
        "_can_gather_column_tiles",
        "aiter_w4a8_gfx1250_forward",
    }
    ns = dict(
        torch=torch,
        triton=triton,
        Optional=Optional,
        _BACKEND=None,
        _FUSED_GATHER_QUANT=True,
        _GATHER_COLUMN_TILES=True,
        _KERNEL_GATHER=False,
        _ZERO_PAD_FC1=True,
        _ZERO_PAD_FC2_K=True,
    )
    funcs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(funcs) == len(wanted)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(FRONT), "exec"), ns)
    return ns


def quant_bytes(x, scale, width):
    q = (
        torch.nn.functional.pad(x.float(), (0, width - x.shape[-1]))
        * scale.reciprocal()
    )
    return q.to(torch.float8_e4m3fn).view(torch.uint8)


class FakeKernel:
    def __init__(self, kind, records):
        self.kind, self.records = kind, records

    def __getitem__(self, grid):
        def launch(
            out,
            x,
            indices,
            scale,
            topk,
            rows,
            cols,
            width,
            stride_x,
            stride_out,
            **kwargs
        ):
            assert grid == (out.shape[0],) and kwargs == dict(
                BLOCK_N=triton.next_power_of_2(width)
            )
            assert rows == x.shape[0] and cols == x.shape[-1]
            assert stride_x == x.stride(0) and stride_out == out.stride(0)
            src = (indices.long().flatten() // topk).clamp(0, rows - 1)
            out.view(torch.uint8).copy_(quant_bytes(x, scale, width)[src])
            self.records.append(dict(kind=self.kind, grid=list(grid), width=width))

        return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous preflight evidence")
    torch.set_num_threads(1)
    ns = namespace()
    launches, stages, records = [], [], []
    ns["_gather_pad_static_fp8_kernel"] = FakeKernel("generic", launches)
    ns["_gather_pad_static_fp8_columns_kernel"] = FakeKernel("columns", launches)
    scale = torch.tensor(0.03125)
    gen = torch.Generator().manual_seed(120530)
    for batch in (8, 44, 168):
        for dtype in (torch.uint16, torch.int32):
            gather = torch.randperm(batch * 4, generator=gen).to(dtype)
            scatter = torch.empty(batch * 4, dtype=torch.int64)
            scatter[gather.long()] = torch.arange(batch * 4)
            rd = NS(gate_scal=torch.ones(batch * 4), n_expts_tot=128, n_expts_act=4)
            routing = NS(routing=lambda *a, **k: (rd, gather, scatter))
            hidden = (torch.randn((batch, 2880), generator=gen) * 0.1).bfloat16()
            logits = torch.randn((batch, 128), generator=gen)
            expected = quant_bytes(hidden, scale, 2944)[gather.long() // 4]

            def gemm(*pos, **kwargs):
                if kwargs.get("apply_swiglu"):
                    assert kwargs.get("zero_padded_N") == (
                        2880 if batch == 168 else None
                    )
                    stages.append(pos[0].view(torch.uint8).clone())
                    return torch.empty(
                        (batch * 4, 1536), device="meta", dtype=torch.float8_e4m3fn
                    )
                assert kwargs.get("zero_padded_K") == (1440 if batch == 168 else None)
                assert kwargs["scatter_indx"] is scatter
                return torch.empty((batch, 2880), dtype=torch.bfloat16)

            ns["_import_aiter_w4a8"] = lambda: (
                routing,
                gemm,
                lambda x, s: (x.float() * s.reciprocal()).to(torch.float8_e4m3fn),
            )
            for fused in (False, True):
                for enabled in (False, True):
                    ns["_FUSED_GATHER_QUANT"], ns["_GATHER_COLUMN_TILES"] = (
                        fused,
                        enabled,
                    )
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
                    want = "columns" if enabled and batch == 168 else "generic"
                    assert len(launches) == int(fused)
                    assert not fused or launches[0]["kind"] == want
                    records.append(
                        dict(
                            batch=batch,
                            dtype=str(dtype),
                            fused=fused,
                            enabled=enabled,
                            selected=want if fused else "unfused",
                        )
                    )
    ns["_GATHER_COLUMN_TILES"] = True
    baseline = dict(
        x=torch.empty((168, 2880), dtype=torch.bfloat16, device="meta"),
        gather_idx=torch.empty(672, dtype=torch.uint16, device="meta"),
        topk=4,
        width=2944,
    )
    assert ns["_can_gather_column_tiles"](**baseline)
    exclusions = dict(
        width2880=("width", 2880),
        width3072=("width", 3072),
        width3073=("width", 3073),
        width4160=("width", 4160),
        topk=("topk", 2),
        rows44=("x", torch.empty((44, 2880), device="meta", dtype=torch.bfloat16)),
        cols3072=("x", torch.empty((168, 3072), device="meta", dtype=torch.bfloat16)),
        fp32=("x", torch.empty((168, 2880), device="meta", dtype=torch.float32)),
        noncontiguousx=(
            "x",
            torch.empty((168, 5760), device="meta", dtype=torch.bfloat16)[:, ::2],
        ),
        badcount=("gather_idx", torch.empty(671, device="meta", dtype=torch.uint16)),
        badrank=(
            "gather_idx",
            torch.empty((168, 4), device="meta", dtype=torch.uint16),
        ),
        baddtype=("gather_idx", torch.empty(672, device="meta", dtype=torch.int64)),
        noncontiguousindex=(
            "gather_idx",
            torch.empty(1344, device="meta", dtype=torch.uint16)[::2],
        ),
    )
    for name, (key, value) in exclusions.items():
        assert not ns["_can_gather_column_tiles"](**(baseline | {key: value})), name
    ns["_GATHER_COLUMN_TILES"] = False
    assert not ns["_can_gather_column_tiles"](**baseline)
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        guard_exclusions=len(exclusions) + 1,
        actual_frontend_and_helper=True,
        sorted_cpu_bytes_exact=True,
        caveat="CPU substitution for GPU kernels and GEMMs; no GPU numerical or performance claim",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))


if __name__ == "__main__":
    main()
