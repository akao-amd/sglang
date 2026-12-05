# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF.md v1 + Amendment 1 (ow_opus, TASK_21). Structure follows codexB's
# ow_bench/fc1_zero_padding_serving.py (actual loader + Quark metadata + full frontend).
"""Actual-loader/Quark/frontend gate for AITER_GPT_OSS_MOE_GENERAL + SGLANG_GFX1250_W4A8_ZERO_PAD_GENERAL.

Per point (graph batch, intermediate): real prepare_w4a8_gfx1250_flydsl_weights + QuarkW4A8MXFp4MoE gemm kwargs +
aiter_w4a8_gfx1250_forward, both gather paths, five routing patterns, two weight seeds.
A = B11zk serving flags (ZERO_PAD_FC1/FC2_K on, general flags off); B = A + both general flags.
B must be bitwise equal to A (FC1 FP8 intermediate and final BF16), eagerly and in a poisoned CUDA-graph replay
after changing hidden states and routing; the declarations must reach aiter (zero_padded_N = 2I, zero_padded_K = I
at every batch in B, only at c168 TP2 in A); B's launches must engage exactly the features of
test_moe_a8w4_general.expected_features(point, "all"), A's those of "stock".
Run from the aiter root (imports op_tests.*).
"""

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

POINTS = {
    "tp2-32k": (168, 1440),
    "tp2-128k": (48, 1440),
    "tp2-128k-eager": (44, 1440),
    "tp1x2-32k": (88, 2880),
    "tp1x2-128k": (24, 2880),
}
PATTERNS = ("random", "uniform", "tied", "skewed", "concentrated")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--points", nargs="+", default=list(POINTS), choices=list(POINTS))
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("keep previous evidence; use a new output path")
    import sys

    sys.path.insert(0, str(Path.cwd()))
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from op_tests.triton_tests.moe import test_moe_a8w4_general as T
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod, original, quant = front._import_aiter_w4a8()
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(arm=None, point=None, launches=[], decls=[])

    class Audit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                bound = dict(zip(kernel.arg_names, pos)) | kw
                rec = {k: bound.get(k) for k in T.Audit.names}
                rec["role"] = "fc1" if bound["APPLY_SWIGLU"] else "fc2"
                rec = {k: (int(v) if isinstance(v, bool) else v) for k, v in rec.items()}
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                state["launches"].append(rec)
                return launch(*pos, **kw)

            return checked

    stages = []

    def collect(*pos, **kw):
        state["decls"].append(
            ("fc1", kw.get("zero_padded_N"))
            if kw.get("apply_swiglu")
            else ("fc2", kw.get("zero_padded_K"))
        )
        out = original(*pos, **kw)
        stages.append(out)
        return out

    def exact(x, y):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert bool(torch.isfinite(x.float()).all()) and bool(torch.isfinite(y.float()).all())
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    def weights(seed, inter):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        fp4 = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device="cuda", generator=gen)
        scale = lambda *s: torch.randint(120, 125, s, dtype=torch.uint8, device="cuda", generator=gen)
        bias = lambda *s: torch.randn(s, dtype=torch.float32, device="cuda", generator=gen) * 0.01
        prepared = front.prepare_w4a8_gfx1250_flydsl_weights(
            fp4(128, 2 * inter, 1440), scale(128, 2 * inter, 90), bias(128, 2 * inter),
            fp4(128, 2880, inter // 2), scale(128, 2880, inter // 32), bias(128, 2880),
        )
        assert prepared.intermediate_size == inter
        kw = QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(SimpleNamespace(flydsl_weights=prepared), None)
        assert kw["intermediate_size"] == inter
        return prepared, kw

    def logits(batch, pattern, gen):
        r = torch.randn((batch, 128), dtype=torch.float32, device="cuda", generator=gen)
        if pattern == "tied":
            r.zero_()
        elif pattern == "uniform":
            ids = torch.arange(4 * batch, device="cuda").view(batch, 4).remainder(128).long()
            r.fill_(-100)
            r.scatter_(1, ids, 1)
        elif pattern == "skewed":
            r[:, :16] += 4
        elif pattern == "concentrated":
            r[:, :4] += 100
        return r

    records = []
    test_point = {"tp2-128k-eager": "tp2-128k"}  # same weights/shapes; expected features keyed by test point
    with patch.object(mod, "_32K_MOE_UP_ROW_TILES", True), patch.object(
        mod, "_GPT_OSS_SPARSE_FC1_WMMA", True
    ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True), patch.object(
        mod, "_moe_gemm_a8w4_decode_gluon", Audit()
    ), patch.object(front, "_import_aiter_w4a8", lambda: (routing_mod, collect, quant)), patch.object(
        front, "_ZERO_PAD_FC1", True
    ), patch.object(front, "_ZERO_PAD_FC2_K", True), patch.object(front, "_KERNEL_GATHER", False):
        for pt in a.points:
            batch, inter = POINTS[pt]
            tpt = test_point.get(pt, pt)
            want = {arm: T.expected_features(tpt, arm) for arm in ("stock", "all")}
            primary = batch == 168 and inter == 1440
            for seed in (51, 52):
                prepared, gkw = weights(seed + inter, inter)
                gen = torch.Generator(device="cuda").manual_seed(17000 + seed + batch)
                a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
                a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
                for fused in (False, True):
                    with patch.object(front, "_FUSED_GATHER_QUANT", fused):
                        for pattern in PATTERNS:
                            hidden = (torch.randn((batch, 2880), dtype=torch.float32, device="cuda",
                                                  generator=gen) * 0.1).bfloat16()
                            router = logits(batch, pattern, gen)

                            def forward(general):
                                front._ZERO_PAD_GENERAL = general
                                mod._MOE_GENERAL_FC1 = mod._MOE_GENERAL_FC2 = general
                                stages.clear()
                                state["launches"].clear()
                                state["decls"].clear()
                                out = front.aiter_w4a8_gfx1250_forward(
                                    hidden_states=hidden, router_logits=router, topk=4, a13_scale=a13,
                                    a2_scale=a2, gemm1_alpha=1.702, gemm1_limit=7.0, **gkw)
                                assert len(stages) == 2
                                return stages[0], out

                            def check_launches(arm, general):
                                decl_on = general or primary
                                assert state["decls"] == [("fc1", 2 * inter if decl_on else None),
                                                          ("fc2", inter if decl_on else None)], state["decls"]
                                got = state["launches"]
                                assert len(got) == 2 and got[0]["role"] == "fc1" and got[1]["role"] == "fc2", got
                                for w, g in zip(want[arm], got):
                                    assert {k: g[k] for k in w} == w, (pt, arm, g, w)
                                assert got[0]["num_tokens"] == 4 * batch

                            ref = forward(False)
                            check_launches("stock", False)
                            cand = forward(True)
                            check_launches("all", True)
                            for x, y in zip(cand, ref):
                                exact(x, y)
                            seen = list(state["launches"])
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                replay = forward(True)
                            for change in (False, True):
                                if change:
                                    hidden.mul_(0.5)
                                    router.copy_(logits(batch, "skewed" if pattern == "random" else "random", gen))
                                expected = forward(False)
                                for t in replay:
                                    t.view(torch.uint8).fill_(0x7F)
                                graph.replay()
                                torch.cuda.synchronize()
                                for x, y in zip(replay, expected):
                                    exact(x, y)
                            graph.reset()
                            records.append(dict(point=pt, seed=seed, fused_gather=fused, pattern=pattern,
                                                status="pass", eager_exact=True, poisoned_graph_exact=True,
                                                changed_source_and_routing_exact=True, b_launches=seen))
                del prepared, gkw
                torch.cuda.empty_cache()
    n = len(a.points) * 2 * 2 * len(PATTERNS)
    assert len(records) == n, (len(records), n)
    result = dict(brief="v1 + Amendment 1", status="pass", cases=len(records), points=a.points, records=records,
                  source="actual SGLang loader + Quark metadata + full frontend; both gather paths")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}), flush=True)
    print("FRONTEND GATE PASSED", flush=True)


if __name__ == "__main__":
    main()
