# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Read existing B12 routing histograms in twenty complete eager decode passes.

The probe synchronizes device reads. Its run cannot qualify latency or energy.
No routing, weight, activation or output tensor is written by this module.
"""

import hashlib
import json
from pathlib import Path
import subprocess


SAMPLES = 20
LAYERS = 36
EXPERTS = 128
ROWS = 168
TOPK = 4
_collector = None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def host_context(batch, *, batch_size=None):
    """Require a scheduler-owned, complete primary decode batch."""
    if batch is None or not batch.forward_mode.is_decode():
        return None
    if getattr(batch, "spec_info", None) is not None:
        return None
    algorithm = getattr(batch, "spec_algorithm", None)
    if algorithm is not None and not algorithm.is_none():
        return None
    slots = getattr(batch, "req_pool_indices_cpu", None)
    lengths = getattr(batch, "seq_lens_cpu", None)
    if slots is None or lengths is None:
        return None
    assert slots.device.type == lengths.device.type == "cpu"
    if batch_size is None:
        batch_size = batch.batch_size
    if batch_size != ROWS:
        return None
    slots, lengths = slots.tolist(), lengths.tolist()
    assert len(slots) == len(lengths) == ROWS
    assert all(type(x) is int and x >= 0 for x in slots)
    assert len(set(slots)) == ROWS
    assert all(type(x) is int and x > 0 for x in lengths)
    if min(lengths) < 24000:
        return None
    return dict(
        batch_size=ROWS,
        forward_mode="decode",
        min_context=min(lengths),
        max_context=max(lengths),
        pass_key=digest(dict(request_slots=slots, seq_lens=lengths)),
    )


def histogram_metrics(counts, raw_offsets):
    """Check independent prefix accounting and describe live row-tile reuse."""
    assert len(counts) == EXPERTS
    assert all(type(x) is int and 0 <= x <= ROWS for x in counts)
    assert sum(counts) == ROWS * TOPK
    expected = [0]
    for value in counts:
        expected.append(expected[-1] + value)
    assert raw_offsets == expected
    active = sum(x > 0 for x in counts)
    tiles = [(x + 15) // 16 for x in counts]
    return dict(
        active_experts=active,
        row_tiles_16=sum(tiles),
        multiple_tile_experts=sum(x > 16 for x in counts),
        multiple_tile_route_share=sum(x for x in counts if x > 16) / (ROWS * TOPK),
        top16_route_share=sum(sorted(counts, reverse=True)[:16]) / (ROWS * TOPK),
        max_rows_per_expert=max(counts),
        mean_rows_per_active_expert=(ROWS * TOPK) / active,
    )


class Collector:
    """Keep bounded complete passes, with stable layer storage identities."""

    def __init__(self, output, rank, manifest):
        assert type(rank) is int and rank in (0, 1)
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / ("moe_routing_tp" + str(rank) + ".jsonl")
        self.path.open("x").close()
        self.rank, self.manifest = rank, manifest
        self.layer_ids, self.pending, self.completed = {}, {}, []
        self.current = None
        self.current_context = None
        self.finished = False
        self.write(dict(kind="manifest", **manifest))

    def write(self, row):
        row.update(brief="v1 + Amendment1", rank=self.rank)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def add(self, layer_address, context, counts, offsets):
        assert not self.finished
        assert type(layer_address) is int and layer_address > 0
        metrics = histogram_metrics(counts, offsets)
        key = context["pass_key"]
        assert key not in self.completed, "Duplicate complete decode pass"
        if self.current is None:
            self.current = key
            self.current_context = context
        assert self.current == key, "Incomplete previous layer pass"
        assert self.current_context == context
        if layer_address not in self.layer_ids:
            assert not self.completed and len(self.layer_ids) < LAYERS
            self.layer_ids[layer_address] = len(self.layer_ids)
        layer = self.layer_ids[layer_address]
        assert layer not in self.pending, "Duplicate layer in one decode pass"
        self.pending[layer] = dict(
            kind="histogram",
            sample=len(self.completed),
            layer=layer,
            weight_address=layer_address,
            context=context,
            counts=counts,
            raw_offsets=offsets,
            metrics=metrics,
        )
        if len(self.pending) == LAYERS:
            for index in range(LAYERS):
                self.write(self.pending[index])
            self.pending.clear()
            self.completed.append(key)
            self.current = None
            self.current_context = None
            if len(self.completed) == SAMPLES:
                self.finished = True
                self.write(
                    dict(
                        kind="complete",
                        samples=SAMPLES,
                        layers=LAYERS,
                        records=SAMPLES * LAYERS,
                        pass_keys=self.completed,
                    )
                )


def observe(
    output,
    routing_data,
    hidden,
    logits,
    weights,
    *,
    topk,
    expert_map,
    dispatched,
    preshuffled,
    backend,
    swizzle_mx_scale,
    intermediate_size,
    retained_flags
):
    """Skip warmup/capture; read only real primary eager routing metadata."""
    global _collector
    if _collector is not None and _collector.finished:
        return
    import torch
    from sglang.srt.model_executor.runner_utils import capture_mode
    from sglang.srt.model_executor.cuda_graph_config import check_cuda_graph_backend
    from sglang.srt.runtime_context import get_forward, get_parallel

    if capture_mode.is_capture_mode or torch.cuda.is_current_stream_capturing():
        return
    batch = get_forward().forward_batch
    if batch is None or not batch.forward_mode.is_decode():
        return
    context = getattr(batch, "moe_routing_probe_context", None)
    if context is None:
        return
    assert batch.batch_size == context["batch_size"] == ROWS
    assert check_cuda_graph_backend("decode", "disabled")
    assert check_cuda_graph_backend("prefill", "disabled")
    assert get_parallel().tp_size == 2 and get_parallel().moe_ep_size == 1
    assert hidden.shape == (ROWS, 2880) and hidden.dtype == torch.bfloat16
    assert logits.shape == (ROWS, EXPERTS) and logits.dtype in (
        torch.float32,
        torch.bfloat16,
    )
    assert topk == TOPK and expert_map is None and dispatched is None
    assert preshuffled is True and backend in (None, "gluon")
    assert swizzle_mx_scale == "GFX1250_SCALE" and intermediate_size == 1440
    assert retained_flags == (True, True, True, True, False)
    assert weights.shape[0] == EXPERTS and routing_data.block_m == 16
    assert routing_data.expt_hist.shape == (EXPERTS,)
    assert routing_data.expt_data.token_offs_raw.shape == (EXPERTS + 1,)
    assert routing_data.expt_hist.dtype == torch.int32
    assert routing_data.expt_data.token_offs_raw.dtype == torch.int32
    assert routing_data.expt_hist.device == hidden.device
    assert routing_data.expt_data.token_offs_raw.device == hidden.device
    if _collector is None:
        config_path = Path("/model/gpt-oss-120b-w-mxfp4-a-fp8/config.json")
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        assert config["num_hidden_layers"] == LAYERS and config["hidden_size"] == 2880
        assert (
            config["num_local_experts"] == EXPERTS
            and config["num_experts_per_tok"] == TOPK
        )
        assert config["intermediate_size"] == 2880
        arch = torch.cuda.get_device_properties(hidden.device).gcnArchName.split(":")[0]
        assert arch == "gfx1250"
        from aiter.ops.triton.moe import moe_op_gemm_a8w4

        def head(root):
            return subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        _collector = Collector(
            output,
            get_parallel().tp_rank,
            dict(
                status="collecting",
                config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                arch=arch,
                tp_size=2,
                ep_size=1,
                decode_backend="disabled",
                prefill_backend="disabled",
                source="existing_aiter_routing_histogram",
                provenance="maidas1204 benchmark routing; eager diagnostic only",
                samples=SAMPLES,
                layers=LAYERS,
                experts=EXPERTS,
                batch_size=ROWS,
                sglang_head=head(Path(__file__).resolve().parents[6]),
                aiter_head=head(Path(moe_op_gemm_a8w4.__file__).resolve().parents[4]),
                frontend_sha256=hashlib.sha256(
                    Path(__file__).with_name("aiter_mxfp4_w4a8_moe.py").read_bytes()
                ).hexdigest(),
            ),
        )
    assert _collector.root == Path(output)
    if _collector.finished:
        return
    counts = routing_data.expt_hist.cpu().tolist()
    offsets = routing_data.expt_data.token_offs_raw.cpu().tolist()
    _collector.add(weights.data_ptr(), context, counts, offsets)
