#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BRIEF v1 + Amendment 1: run the actual frontend and audit closures on CPU.

Routing, quantization, weights and GEMM outputs are substitutes. The actual
frontend padding and declaration guards, plus collect/forward audits, run.
This is a dispatch check, not GPU or numerical evidence.
"""

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace as NS

import torch


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend-pin")
    parser.add_argument("--expect-original-failure", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = (
        subprocess.check_output(
            ["git", "show", f"{args.frontend_pin}:{FRONTEND}"], cwd=ROOT, text=True
        )
        if args.frontend_pin
        else (ROOT / FRONTEND).read_text()
    )
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "aiter_w4a8_gfx1250_forward"
    )
    front = ModuleType("cpu_frontend")
    front.__dict__.update(
        torch=torch,
        _BACKEND="gluon",
        _KERNEL_GATHER=False,
        _FUSED_GATHER_QUANT=False,
        _ZERO_PAD_FC1=False,
        _ZERO_PAD_FC1_K=False,
        _ZERO_PAD_FC2_K=False,
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[future, deepcopy(function)], type_ignores=[])
            ),
            str(ROOT / FRONTEND),
            "exec",
        ),
        front.__dict__,
    )
    harness = ast.parse((ROOT / "ow_bench/fc1_zero_padding_serving.py").read_text())
    collect = next(
        node
        for node in ast.walk(harness)
        if isinstance(node, ast.FunctionDef) and node.name == "collect"
    )
    forward = next(
        node
        for node in ast.walk(harness)
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    calls, stages = [], []

    def routing(logits, topk, **kwargs):
        index = torch.arange(168 * 4, dtype=torch.int32, device="cpu")
        return NS(gate_scal=None), index, index

    def quantize(x, scale):
        return torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device="cpu")

    def gather_quantize(x, index, topk, scale, width):
        return torch.zeros(
            (index.numel(), width), dtype=torch.float8_e4m3fn, device="cpu"
        )

    def original(x, *pos, **kwargs):
        calls.append(
            dict(
                role="fc1" if kwargs.get("apply_swiglu") else "fc2",
                input_shape=list(x.shape),
                declaration=kwargs.get("zero_padded_K"),
                zero_tail=kwargs.get("zero_padded_N"),
            )
        )
        return (
            torch.zeros((672, 1536), dtype=torch.float8_e4m3fn, device="cpu")
            if kwargs.get("apply_swiglu")
            else torch.zeros((168, 2880), dtype=torch.bfloat16, device="cpu")
        )

    scale = torch.ones((), dtype=torch.float32, device="cpu")
    ns = dict(
        original=original,
        stages=stages,
        front=front,
        state={},
        hidden=torch.zeros((168, 2880), dtype=torch.bfloat16, device="cpu"),
        router=torch.zeros((168, 128), dtype=torch.float32, device="cpu"),
        a13=scale,
        a2=scale,
        gemm_kwargs=dict(
            w13_weight=object(),
            w13_weight_scale=object(),
            w13_weight_bias=object(),
            w2_weight=object(),
            w2_weight_scale=object(),
            w2_weight_bias=object(),
            intermediate_size=1440,
            zero_padded_hidden_size=2880,
            pad_hidden_to=2944,
            backend="gluon",
            preshuffled=True,
            swizzle_mx_scale="GFX1250_SCALE",
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[deepcopy(collect), deepcopy(forward)], type_ignores=[])
            ),
            "actual_frontend_audit_closures",
            "exec",
        ),
        ns,
    )
    front._import_aiter_w4a8 = lambda: (NS(routing=routing), ns["collect"], quantize)
    front._gather_pad_static_fp8 = gather_quantize
    records = []
    for mode in ("fc1-zero-tail", "fc2-zero-weight-k", "fc1-zero-weight-k"):
        ns["args"] = NS(
            fc1_zero_weight_k=mode == "fc1-zero-weight-k",
            fc2_zero_weight_k=mode == "fc2-zero-weight-k",
        )
        for fused in (False, True):
            front._FUSED_GATHER_QUANT = fused
            for enabled in (False, True):
                calls.clear()
                record = dict(mode=mode, fused_gather=fused, enabled=enabled)
                try:
                    output = ns["forward"](enabled)
                    assert len(output) == 2 and len(calls) == 2
                    assert calls[0]["input_shape"] == [672, 2944]
                    assert calls[1]["input_shape"] == [672, 1536]
                    assert calls[0]["declaration"] == (
                        2880 if mode == "fc1-zero-weight-k" and enabled else None
                    )
                    assert calls[1]["declaration"] == (
                        1440
                        if mode == "fc1-zero-weight-k"
                        or (mode == "fc2-zero-weight-k" and enabled)
                        else None
                    )
                    record.update(status="pass", calls=list(calls))
                except AssertionError:
                    record.update(status="fail", calls=list(calls))
                records.append(record)
    failures = [record for record in records if record["status"] == "fail"]
    if args.expect_original_failure:
        assert [
            (record["mode"], record["fused_gather"], record["enabled"])
            for record in failures
        ] == [("fc1-zero-weight-k", False, True)], failures
    else:
        assert not failures, failures
    result = dict(
        brief="v1 + Amendment 1",
        status="pass",
        frontend_pin=args.frontend_pin or "working-tree",
        cases=len(records),
        expected_original_failure=args.expect_original_failure,
        failed_cases=len(failures),
        records=records,
        caveat="Actual frontend padding/guards and collect/forward closures; CPU routing/quantization/GEMM substitutes; no numerical or GPU result",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}))


if __name__ == "__main__":
    main()
