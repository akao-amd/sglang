# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Exact served-stage and live graph gates for primary source-FP8 FC1 gather."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench.fc1_source_fp8_gather_inputs import exact, logits, weights


@contextmanager
def b12_config(front, moe, route):
    with ExitStack() as stack:
        for obj, name, value in (
            (moe, "_32K_MOE_UP_ROW_TILES", True),
            (moe, "_GPT_OSS_SPARSE_FC1_WMMA", True),
            (moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True),
            (front, "_ZERO_PAD_FC1", True),
            (front, "_ZERO_PAD_FC2_K", True),
            (front, "_KERNEL_GATHER", False),
            (route, "is_tdm_avail", lambda: False),
            (route, "_GPT_OSS_FUSED_ROUTING", True),
            (route, "_USE_HERD", False),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve prior evidence"
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front

    # Use the aiter package path explicitly: both repos have ow_bench namespaces.
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe

    assert get_arch() == "gfx1250"
    audit_path = (
        Path(moe.__file__).resolve().parents[4]
        / "ow_bench/fc1_source_fp8_gather_audit.py"
    )
    spec = importlib.util.spec_from_file_location("source_fp8_audit", audit_path)
    audit_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_module)
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    kernel = moe._moe_gemm_a8w4_decode_gluon
    original = moe.moe_gemm_a8w4
    route_original, _, quant = front._import_aiter_w4a8()
    assert route_original is route
    records, witnesses = [], []
    with b12_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = weights(seed)
            replacement, changed_kwargs = weights(seed + 100)
            initial_weights = {
                key: value.clone()
                for key, value in kwargs.items()
                if isinstance(value, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13051 + seed)
            for fused in (False, True):
                for pattern in ("random", "uniform", "tied", "skewed", "concentrated"):
                    for key, value in initial_weights.items():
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
                    router = logits(pattern, gen)
                    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
                    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")

                    def call(enabled):
                        stages, inputs = [], []
                        audit = audit_module.SourceGatherAudit(kernel, enabled)

                        def collect(*pos, **kw):
                            if kw.get("apply_swiglu"):
                                assert kw.get("source_fp8_gather", False) == enabled
                                assert kw["zero_padded_N"] == 2880
                                inputs.append((pos[0], kw["gather_indx"]))
                            else:
                                assert "source_fp8_gather" not in kw
                                assert kw["zero_padded_K"] == 1440
                            result = original(*pos, **kw)
                            stages.append(result)
                            return result

                        with patch.object(
                            front, "_SOURCE_FP8_GATHER", enabled
                        ), patch.object(
                            front, "_FUSED_GATHER_QUANT", fused
                        ), patch.object(
                            front, "_import_aiter_w4a8", lambda: (route, collect, quant)
                        ), patch.object(
                            moe, "_moe_gemm_a8w4_decode_gluon", audit
                        ):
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
                        assert (
                            len(stages) == 2 and len(inputs) == len(audit.raw_fc2) == 1
                        )
                        witnesses.append(audit.summary())
                        return (stages[0], audit.raw_fc2[0], output), inputs[0]

                    expected, x_a = call(False)
                    actual, x_b = call(True)
                    for a, b in zip(actual, expected):
                        exact(a, b)
                    exact(x_b[0][x_b[1].long() // 4], x_a[0])
                    assert (
                        torch.count_nonzero(x_b[0][:, 2880:].view(torch.uint8)).item()
                        == 0
                    )
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replay, replay_x = call(True)
                    for changed in (False, True):
                        if changed:
                            assert not torch.equal(
                                kwargs["w13_weight"][:1, :32, :1],
                                changed_kwargs["w13_weight"][:1, :32, :1],
                            )
                            hidden.mul_(0.5)
                            router.copy_(
                                logits(
                                    "random" if pattern != "random" else "skewed", gen
                                )
                            )
                            a13.fill_(0.0137)
                            a2.fill_(0.3)
                            for key, value in changed_kwargs.items():
                                if isinstance(value, torch.Tensor):
                                    kwargs[key].copy_(value)
                        expected, x_a = call(False)
                        for tensor in (*replay, replay_x[0]):
                            tensor.view(torch.uint8).fill_(0x7F)
                        for _ in range(3):
                            graph.replay()
                        torch.cuda.synchronize()
                        for a, b in zip(replay, expected):
                            exact(a, b)
                        exact(replay_x[0][replay_x[1].long() // 4], x_a[0])
                    graph.reset()
                    records.append(
                        dict(
                            seed=seed,
                            fused=fused,
                            pattern=pattern,
                            status="pass",
                            eager_exact=True,
                            fp8_preprocess_exact=True,
                            raw_fc2_exact=True,
                            poisoned_graph_exact=True,
                            live_source_routing_weights_scales_exact=True,
                        )
                    )
            del prepared, replacement, initial_weights
    assert len(records) == 20 and len(witnesses) == 100
    assert sum(w["source_fp8_gather"] for w in witnesses) == 40
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        witnesses=witnesses,
        source="Actual SGLang loader/Quark metadata/full frontend. Compare exact FP8 preprocess, FC1, raw BF16 FC2 and final BF16 with B12.",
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
