# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF.md v1
"""Exact serving-wrapper parity and graph replay checks for BF16 FC1 gather/quant.

Requires the matching AITER ow/codexB/fc1-gather-quant branch. No timing is
reported here; ow_bench/fc1_gather_quant.py in AITER measures the operation.
"""

import argparse
import importlib
import itertools
import json
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    batches = (8, 44, 168)
    patterns = ("random", "uniform", "tied", "skewed", "concentrated")
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1",
                    batches=batches,
                    patterns=patterns,
                    paired=[False, True],
                    cases=30,
                    gates="exact eager + poisoned graph replay + changed source",
                )
            )
        )
        return
    if args.output.exists():
        raise FileExistsError("Use a new output path to preserve previous results")

    import aiter
    import torch

    sys.path.insert(0, str(Path(aiter.__file__).resolve().parents[1]))
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
        assert_exact,
        make_weights,
    )

    serving = importlib.import_module(
        "sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe"
    )
    moe = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    weights = make_weights(51)
    w13, ws13, bias13, layout = weights[0]
    w2, ws2, bias2, layout2 = weights[1]
    assert layout == layout2 == "GFX1250_SCALE"
    scale = torch.full((), 0.0273, dtype=torch.float32, device="cuda")
    cases = []

    def run(x, logits):
        return serving.aiter_w4a8_gfx1250_forward(
            hidden_states=x,
            router_logits=logits,
            topk=4,
            w13_weight=w13,
            w13_weight_scale=ws13,
            w13_weight_bias=bias13,
            a13_scale=scale,
            w2_weight=w2,
            w2_weight_scale=ws2,
            w2_weight_bias=bias2,
            a2_scale=scale,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            backend="gluon",
            preshuffled=True,
            swizzle_mx_scale=layout,
            pad_hidden_to=2944,
        )

    for batch, pattern, paired in itertools.product(batches, patterns, (False, True)):
        record = dict(batch=batch, pattern=pattern, paired=paired)
        try:
            gen = torch.Generator(device="cuda").manual_seed(3000 + batch)
            logits = torch.randn((batch, 128), device="cuda", generator=gen)
            if pattern == "tied":
                logits.zero_()
            elif pattern == "concentrated":
                logits[:, :4] += 100
            elif pattern == "skewed":
                logits[:, :16] += 4
            elif pattern == "uniform":
                ids = (
                    torch.arange(batch * 4, device="cuda").view(batch, 4) % 128
                ).long()
                logits.fill_(-100)
                logits.scatter_(1, ids, 1)
            x = (
                torch.randn(
                    (batch, 2880), dtype=torch.bfloat16, device="cuda", generator=gen
                )
                * 0.1
            )
            with patch.object(moe, "_32K_MOE_UP_ROW_TILES", paired), patch.object(
                serving, "_KERNEL_GATHER", False
            ), patch.object(serving, "_FUSED_GATHER_QUANT", True):
                with patch.object(serving, "_FC1_GATHER_QUANT", False):
                    expected = run(x, logits)
                with patch.object(serving, "_FC1_GATHER_QUANT", True):
                    rd, _, _ = serving._import_aiter_w4a8()[0].routing(
                        logits, 4, sm_first=False
                    )
                    assert serving._fc1_gather_quant_takes(
                        x,
                        w13,
                        scale,
                        rd,
                        4,
                        2944,
                        "gluon",
                        True,
                        layout,
                        None,
                        None,
                        False,
                    )
                    assert_exact(run(x, logits), expected)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_out = run(x, logits)
                    for change_source in (False, True):
                        if change_source:
                            x.mul_(-0.75)
                            with patch.object(serving, "_FC1_GATHER_QUANT", False):
                                expected = run(x, logits)
                        graph_out.fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize()
                        assert_exact(graph_out, expected)
            record["status"] = "pass"
        except Exception as exc:
            record.update(status="fail", error=str(exc))
        cases.append(record)
        print(json.dumps(dict(brief="v1", **record)), flush=True)
        args.output.write_text(
            json.dumps(dict(brief="v1", cases=cases), indent=2) + "\n"
        )
        if record["status"] != "pass":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
