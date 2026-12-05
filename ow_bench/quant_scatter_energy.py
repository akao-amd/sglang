# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1; controller lane v2.1, gpus:1x
"""Recovered gross-energy screen of quant-scatter in the actual B11zk frontend.

Includes routing, BF16 preprocessing, FC1, FC2 and combine. FC1 sparse/zero-tail
and FC2 weight bound1440 are retained. This is not a serving ITL result.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch

PATTERNS = ("random", "uniform", "tied", "skewed", "concentrated")


def work_proxy(enabled):
    copies = 1 if enabled else 4
    return dict(
        source_bf16_read_bytes=168 * 2880 * 2 * copies,
        logical_quant_values=168 * 2944 * copies,
        padded_quant_values=168 * 4096 * copies,
        sorted_fp8_output_bytes=672 * 2944,
        input_ctas=168 * copies,
        routed_rows=672,
        fc1_weight_k_limit=0,
        fc2_weight_k_limit=1440,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path, required=True)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--timing-patterns",
        choices=PATTERNS,
        nargs="+",
        default=["random", "skewed", "concentrated"],
    )
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if min(args.pool, args.calls, args.rounds) <= 0 or args.calls % args.pool:
        parser.error("Positive pool/calls/rounds, calls divisible by pool")
    if not math.isfinite(args.seconds) or not 3 <= args.seconds <= 30:
        parser.error("Phase duration must be finite and in [3,30] seconds")
    if len(set(args.timing_patterns)) != len(args.timing_patterns):
        parser.error("Timing patterns must be unique")
    if args.output.exists() or args.power_output.exists():
        parser.error("Preserve previous evidence; use new output paths")
    return args


class Audit:
    def __init__(self, kernel, kind, enabled, records):
        self.kernel, self.kind, self.enabled, self.records = (
            kernel,
            kind,
            enabled,
            records,
        )

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            bound = dict(zip(self.kernel.arg_names, pos)) | kw
            if self.kind == "moe":
                fc1 = bool(bound["APPLY_SWIGLU"])
                expected = dict(
                    num_tokens=672,
                    N=3072 if fc1 else 2880,
                    K=2944 if fc1 else 1536,
                    BLOCK_M=32 if fc1 else 16,
                    BLOCK_N=128 if fc1 else 256,
                    BLOCK_K=128 if fc1 else 256,
                    NUM_BUFFERS=3 if fc1 else 2,
                    num_warps=4,
                    ROW_TILE_FACTOR=2 if fc1 else 1,
                    ZERO_PAD_N=fc1,
                    WEIGHT_K_LIMIT=0 if fc1 else 1440,
                    SPARSE_ROW_WMMA=fc1,
                    SPARSE_ROW_EPILOGUE=fc1,
                    PACKED_EPILOGUE_STORE=fc1,
                    grid_n=23 if fc1 else 12,
                    grid_m=162,
                )
                assert all(bound.get(k) == v for k, v in expected.items()), bound
                assert grid == (bound["grid_m"] * expected["grid_n"],)
                assert str(bound["X"].dtype) == "torch.float8_e4m3fn"
                record = expected | dict(
                    role="fc1" if fc1 else "fc2", grid_m=bound["grid_m"]
                )
            else:
                scatter = self.kind == "scatter"
                assert scatter == self.enabled
                assert tuple(bound["x_ptr"].shape) == (168, 2880)
                assert str(bound["x_ptr"].dtype) == "torch.bfloat16"
                assert bound["cols"] == 2880 and bound["width"] == 2944
                assert bound["stride_x"] == 2880 and bound["stride_out"] == 2944
                assert bound["BLOCK_N"] == 4096
                assert kw.get("num_warps", 4) == 4
                assert grid == ((168 if scatter else 672),)
                if scatter:
                    assert bound["TOPK"] == 4 and kw["num_warps"] == 4
                else:
                    assert bound["topk"] == 4 and bound["rows"] == 168
                record = dict(
                    role=self.kind,
                    input_ctas=grid[0],
                    width=2944,
                    block_n=4096,
                    num_warps=4,
                )
            self.records.append(record)
            return launch(*pos, **kw)

        return checked


def summary(records, calls, enabled):
    counts = Counter(r["role"] for r in records)
    expected = dict(
        fc1=calls, fc2=calls, **{("scatter" if enabled else "gather"): calls}
    )
    assert dict(counts) == expected, (counts, expected)
    unique = []
    for row in records:
        if row not in unique:
            unique.append(row)
    assert len(unique) == 3
    return dict(counts=dict(counts), observed=unique)


def main():
    args = parse_args()
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1 + Amendment1",
                    correctness_records=2,
                    energy_rows=2 * args.rounds * len(args.timing_patterns),
                    energy_phases=6 * args.rounds * len(args.timing_patterns),
                    baseline_work_proxy=work_proxy(False),
                    candidate_work_proxy=work_proxy(True),
                )
            )
        )
        return
    import aiter
    import torch
    import triton

    sys.path.insert(0, str(Path(aiter.__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ow_bench.power_sample import PowerSampler
    from ow_bench.fc1_zero_padding_serving import prepared_logits, prepared_weights
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing, original, quant = front._import_aiter_w4a8()
    kernels = dict(
        moe=mod._moe_gemm_a8w4_decode_gluon,
        gather=front._gather_pad_static_fp8_kernel,
        scatter=front._quant_scatter_pad_static_fp8_kernel,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(record):
        record = dict(brief="v1 + Amendment1", **record)
        with args.output.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    stages = []

    def collect(*pos, **kw):
        result = original(*pos, **kw)
        if kw.get("apply_swiglu"):
            assert kw["zero_padded_N"] == 2880
            stages.extend((pos[0], result))
        else:
            assert kw["zero_padded_K"] == 1440
        return result

    @contextmanager
    def configured(enabled):
        records = []
        with patch.object(front, "_QUANT_SCATTER", enabled), patch.object(
            front,
            "_gather_pad_static_fp8_kernel",
            Audit(kernels["gather"], "gather", enabled, records),
        ), patch.object(
            front,
            "_quant_scatter_pad_static_fp8_kernel",
            Audit(kernels["scatter"], "scatter", enabled, records),
        ), patch.object(
            mod,
            "_moe_gemm_a8w4_decode_gluon",
            Audit(kernels["moe"], "moe", enabled, records),
        ):
            yield records

    def exact(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool(torch.isfinite(actual.float()).all()) and bool(
            torch.isfinite(expected.float()).all()
        )
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    banks = [
        prepared_weights(71 + i, front, QuarkW4A8MXFp4MoE) for i in range(args.pool)
    ]
    a13 = torch.tensor(0.03125, device="cuda")
    a2 = torch.tensor(0.125, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(120529)
    cases = {
        pattern: (
            (torch.randn((168, 2880), device="cuda", generator=gen) * 0.1).bfloat16(),
            prepared_logits(pattern, gen),
        )
        for pattern in PATTERNS
    }

    def call(pattern, bank):
        hidden, logits = cases[pattern]
        stages.clear()
        out = front.aiter_w4a8_gfx1250_forward(
            hidden_states=hidden,
            router_logits=logits,
            topk=4,
            a13_scale=a13,
            a2_scale=a2,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            **banks[bank][1],
        )
        assert len(stages) == 2
        return (*stages, out)

    with patch.object(mod, "_32K_MOE_UP_ROW_TILES", True), patch.object(
        mod, "_GPT_OSS_SPARSE_FC1_WMMA", True
    ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True), patch.object(
        front, "_ZERO_PAD_FC1", True
    ), patch.object(
        front, "_ZERO_PAD_FC2_K", True
    ), patch.object(
        front, "_FUSED_GATHER_QUANT", True
    ), patch.object(
        front, "_KERNEL_GATHER", False
    ), patch.object(
        routing, "_USE_HERD", False
    ), patch.object(
        routing, "_GPT_OSS_FUSED_ROUTING", True
    ), patch.object(
        front, "_import_aiter_w4a8", lambda: (routing, collect, quant)
    ):
        references = {}
        with configured(False):
            for pattern in PATTERNS:
                references[pattern] = [call(pattern, bank) for bank in range(args.pool)]
        for enabled in (False, True):
            with configured(enabled) as records:
                for pattern in PATTERNS:
                    for bank in range(args.pool):
                        actual = call(pattern, bank)
                        for a, b in zip(actual, references[pattern][bank]):
                            exact(a, b)
            save(
                dict(
                    kind="correctness",
                    status="pass",
                    candidate=dict(quant_scatter=enabled),
                    patterns=list(PATTERNS),
                    banks=args.pool,
                    sorted_intermediate_final_exact=True,
                    launch_audit=summary(records, len(PATTERNS) * args.pool, enabled),
                )
            )

        def capture(pattern):
            for bank in range(args.pool):
                call(pattern, bank)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [call(pattern, i % args.pool) for i in range(args.calls)]
            for tensors in outputs:
                for tensor in tensors:
                    tensor.view(torch.uint8).fill_(0x7F)
            graph.replay()
            torch.cuda.synchronize()
            for i, tensors in enumerate(outputs):
                for a, b in zip(tensors, references[pattern][i % args.pool]):
                    exact(a, b)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            return graph, outputs

        def measure(enabled, pattern, name):
            with configured(enabled) as records:
                graph, outputs = capture(pattern)
                try:
                    start = time.time()
                    save(
                        dict(
                            kind="phase_start",
                            phase=name,
                            epoch_s=start,
                            quant_scatter=enabled,
                        )
                    )
                    begin = time.monotonic()
                    samples, gpu_ms = [], 0.0
                    while time.monotonic() - begin < args.seconds:
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                            enable_timing=True
                        )
                        s.record()
                        for _ in range(8):
                            graph.replay()
                        e.record()
                        e.synchronize()
                        elapsed = s.elapsed_time(e)
                        samples.append(elapsed * 1000 / (8 * args.calls))
                        gpu_ms += elapsed
                    end = time.time()
                    save(
                        dict(
                            kind="phase_end",
                            phase=name,
                            epoch_s=end,
                            begin_epoch_s=start,
                        )
                    )
                    for i, tensors in enumerate(outputs):
                        for a, b in zip(tensors, references[pattern][i % args.pool]):
                            exact(a, b)
                    return dict(
                        median_us=statistics.median(samples),
                        samples_us=samples,
                        start_epoch_s=start,
                        end_epoch_s=end,
                        gpu_ms=gpu_ms,
                        calls=len(samples) * 8 * args.calls,
                        quant_scatter=enabled,
                        launch_audit=summary(records, args.pool + args.calls, enabled),
                    )
                finally:
                    graph.reset()

        schedule = [
            (pattern, enabled)
            for pattern in args.timing_patterns
            for enabled in (False, True)
        ]
        rng = random.Random(1205)
        with PowerSampler(args.power_output):
            for round_id in range(args.rounds):
                rng.shuffle(schedule)
                for pattern, enabled in schedule:
                    name = f"r{round_id}_{pattern}_qs{int(enabled)}"
                    a1 = measure(False, pattern, name + "_A1")
                    b = measure(enabled, pattern, name + "_B")
                    a2out = measure(False, pattern, name + "_A2")
                    save(
                        dict(
                            kind="energy_timing",
                            status="pass",
                            batch=168,
                            round=round_id,
                            pattern=pattern,
                            candidate=dict(quant_scatter=enabled),
                            candidate_set="quant_scatter_B11zk",
                            operation="actual_frontend_full_moe",
                            pool=args.pool,
                            calls_per_graph=args.calls,
                            baseline_work_proxy=work_proxy(False),
                            work_proxy=work_proxy(enabled),
                            a_before=a1,
                            b_fused=b,
                            a_after=a2out,
                            torch=torch.__version__,
                            triton=triton.__version__,
                            note="Gross card joules including idle; logical read/conversion proxies are not HBM counters",
                        )
                    )


if __name__ == "__main__":
    main()
