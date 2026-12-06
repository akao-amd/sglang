"""BRIEF v1 + Amendment1: collector guards and native read-only smoke tests."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "python/sglang/srt/layers/attention/aiter_zero_probability_probe.py"
spec = importlib.util.spec_from_file_location(
    "codexA_zero_probability_probe_tested", MODULE
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def config():
    return dict(
        num_hidden_layers=36,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        layer_types=[
            kind for _ in range(18) for kind in ("sliding_attention", "full_attention")
        ],
    )


def cpu_data():
    lengths = np.full(168, 32769, dtype=np.int64)
    lengths[:6] = (24000, 24001, 24063, 24064, 32768, 32769)
    requests = np.arange(168, dtype=np.int32)
    columns = (int(lengths.max()) + 63) // 64
    table = np.tile(np.arange(columns, dtype=np.int32), (168, 1))
    starts = table.astype(np.int64) * 64
    ends = starts + np.minimum(
        63, lengths[:, None] - np.arange(columns)[None, :] * 64 - 1
    )
    stats = np.zeros((168, 2, 2, 15), dtype=np.int32)
    for row, length in enumerate(lengths.tolist()):
        pages, span = (length + 63) // 64, (length + 127) // 128
        for segment in range(2):
            begin, end = segment * span, min((segment + 1) * span, pages)
            full = min(end, length // 64) - begin
            tail = end - begin - full
            live = (min(end * 64, length) - begin * 64) * 16
            stats[row, :, segment, :7] = (full, tail, 0, 0, 0, 0, live)
            stats[row, :, segment, 10] = full - 1
    return lengths, requests, table, starts, ends, stats


def test_cpu_valid_geometry_and_mapping():
    lengths, requests, table, starts, ends, stats = cpu_data()
    used = probe.validate_metadata(lengths, requests, table, 1024, 169, 65536)
    join = probe.validate_mapping(lengths, table, starts, ends)
    totals = probe.validate_stats(stats, lengths)
    assert join["endpoint_checks"] == int(used.sum()) * 2
    assert totals["full_pages"] == int((lengths // 64).sum()) * 2
    assert totals["tail_pages"] == int((lengths % 64 != 0).sum()) * 2
    assert totals["live_elements"] == int(lengths.sum()) * 32
    assert probe.model_layers(config()) == tuple(range(1, 36, 2))


def test_cpu_cache_byte_addresses_exceed_int32_without_wrap():
    lengths, requests, table, starts, ends, stats = cpu_data()
    table += 196000
    starts += 196000 * 64
    ends += 196000 * 64
    probe.validate_metadata(lengths, requests, table, 196608, 169, 65536)
    probe.validate_mapping(lengths, table, starts, ends)
    assert int(table.max()) * 16384 > 2**31
    assert int(starts.max()) * 256 > 2**31
    assert (
        probe.validate_stats(stats, lengths)["live_elements"] == int(lengths.sum()) * 32
    )


@pytest.mark.parametrize(
    "defect",
    (
        "short-context",
        "long-context",
        "negative-request",
        "high-request",
        "aliased-request",
        "table-short",
        "table-negative",
        "table-high",
        "request-width",
        "nonaligned-start",
        "wrong-start",
        "wrong-end",
        "missing-count",
        "pair-count",
        "excess-zero",
        "negative-count",
    ),
)
def test_cpu_rejects_metadata_and_counter_defects(defect):
    lengths, requests, table, starts, ends, stats = cpu_data()
    width = 65536
    if defect == "short-context":
        lengths[0] = 23999
    elif defect == "long-context":
        lengths[0] = 1048577
    elif defect == "negative-request":
        requests[0] = -1
    elif defect == "high-request":
        requests[0] = 169
    elif defect == "aliased-request":
        requests[1] = requests[0]
    elif defect == "table-short":
        table = table[:, :1]
    elif defect == "table-negative":
        table[0, 0] = -1
    elif defect == "table-high":
        table[0, 0] = 1024
    elif defect == "request-width":
        width = 32768
    elif defect == "nonaligned-start":
        starts[0, 0] += 1
    elif defect == "wrong-start":
        starts[0, 0] += 64
    elif defect == "wrong-end":
        ends[0, 0] += 1
    elif defect == "missing-count":
        stats[0, 0, 0, 6] -= 1
    elif defect == "pair-count":
        stats[0, 0, 0, 2] = 1
    elif defect == "excess-zero":
        stats[0, 0, 0, 5] = 2**30
    elif defect == "negative-count":
        stats[0, 0, 0, 5] = -1
    with pytest.raises(AssertionError):
        probe.validate_metadata(lengths, requests, table, 1024, 169, width)
        probe.validate_mapping(lengths, table, starts, ends)
        probe.validate_stats(stats, lengths)


@pytest.mark.parametrize(
    "warmup",
    (
        "extend",
        "spec",
        "swa",
        "capturing",
        "short-batch",
        "no-cpu-lengths",
        "short-context",
    ),
)
def test_cpu_warmup_never_initializes_or_reads_gpu(warmup):
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="DECODE"),
        spec_info=None,
        batch_size=168,
        seq_lens_cpu=torch.full((168,), 32768, dtype=torch.int64, device="cpu"),
    )
    layer = SimpleNamespace(sliding_window_size=-1, layer_id=1)
    capture = False
    if warmup == "extend":
        batch.forward_mode.name = "EXTEND"
    elif warmup == "spec":
        batch.spec_info = object()
    elif warmup == "swa":
        layer.sliding_window_size = 128
    elif warmup == "capturing":
        capture = True
    elif warmup == "short-batch":
        batch.batch_size = 167
    elif warmup == "no-cpu-lengths":
        batch.seq_lens_cpu = None
    elif warmup == "short-context":
        batch.seq_lens_cpu.fill_(1)
    with patch.object(
        probe,
        "ZeroProbabilityProbe",
        side_effect=AssertionError("initialized before live decode"),
    ), patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=capture
    ), patch.object(
        probe, "_PROBE", None
    ):
        probe.record_full_zero_probability(object(), layer, batch, {}, object())
        assert probe._PROBE is None


@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_cpu_resolved_graph_configuration_rejects_before_init(phase):
    graph = SimpleNamespace(
        decode=SimpleNamespace(backend="disabled"),
        prefill=SimpleNamespace(backend="disabled"),
    )
    getattr(graph, phase).backend = "full"
    context = SimpleNamespace(
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=graph)
        ),
        get_parallel=lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=0),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="DECODE"),
        spec_info=None,
        batch_size=168,
        seq_lens_cpu=torch.full((168,), 32768, dtype=torch.int64, device="cpu"),
    )
    layer = SimpleNamespace(sliding_window_size=-1, layer_id=1)
    with patch.dict(sys.modules, {"sglang.srt.runtime_context": context}), patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=False
    ), patch.object(
        probe,
        "ZeroProbabilityProbe",
        side_effect=AssertionError("initialized before graph gate"),
    ) as initialize, patch.object(
        probe, "_PROBE", None
    ):
        with pytest.raises(AssertionError):
            probe.record_full_zero_probability(object(), layer, batch, {}, object())
        assert probe._PROBE is None
        initialize.assert_not_called()


def test_cpu_live_hook_preserves_input_identity():
    graph = SimpleNamespace(
        decode=SimpleNamespace(backend="disabled"),
        prefill=SimpleNamespace(backend="disabled"),
    )
    context = SimpleNamespace(
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=graph)
        ),
        get_parallel=lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=1),
    )
    lengths = torch.full((168,), 32768, dtype=torch.int64, device="cpu")
    requests, request_map, kwargs, output = object(), object(), {}, object()
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="DECODE"),
        spec_info=None,
        batch_size=168,
        seq_lens_cpu=lengths,
        req_pool_indices=requests,
    )
    layer = SimpleNamespace(sliding_window_size=-1, layer_id=1)
    calls = []
    collector = SimpleNamespace(observe=lambda **arguments: calls.append(arguments))
    with patch.dict(sys.modules, {"sglang.srt.runtime_context": context}), patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=False
    ), patch.object(probe, "_PROBE", collector):
        probe.record_full_zero_probability(
            SimpleNamespace(req_to_token=request_map), layer, batch, kwargs, output
        )
    assert len(calls) == 1
    assert calls[0]["rank"] == 1 and calls[0]["layer_id"] == 1
    for name, value in (
        ("lengths", lengths),
        ("requests", requests),
        ("request_map", request_map),
        ("kwargs", kwargs),
        ("output", output),
    ):
        assert calls[0][name] is value


GPU = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="controller GPU required"
)


def native_fixture(tmp_path):
    from ow_bench.attention_zero_probability import make_fixture

    fixture = make_fixture(slots=168, context=32768)
    kwargs = dict(fixture["call"])
    # B12 serves FP8 attention output; the scratch calls still return FP32 partials.
    output = torch.empty_like(kwargs.pop("out"), dtype=torch.float8_e4m3fn)
    kwargs.pop("skip_reduce")
    device = kwargs["q"].device
    requests = torch.arange(168, dtype=torch.int64, device=device)
    request_map = torch.arange(32832, dtype=torch.int64, device=device)[None, :].expand(
        169, -1
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config()))
    collector = probe.ZeroProbabilityProbe(
        tmp_path / "collection", config_path, origin="synthetic_native_fixture"
    )
    return collector, fixture, kwargs, output, requests, request_map


@GPU
def test_gpu_bounded_live_map_and_two_samples(tmp_path):
    collector, _, kwargs, output, requests, request_map = native_fixture(tmp_path)
    q_saved = kwargs["q"].clone()
    k_saved = kwargs["k"].clone()
    v_saved = kwargs["v"].clone()
    output.fill_(1)
    out_saved = output.clone()
    lengths = torch.full((168,), 32768, dtype=torch.int64, device="cpu")
    collector.observe(
        rank=0,
        layer_id=1,
        lengths=lengths,
        requests=requests,
        request_map=request_map,
        kwargs=kwargs,
        output=output,
    )
    collector.observe(
        rank=0,
        layer_id=1,
        lengths=lengths,
        requests=requests,
        request_map=request_map,
        kwargs=kwargs,
        output=output,
    )
    assert collector.done[0, 1] == [32768]
    kwargs["block_table"][:, 512] = 512
    kwargs["seqused_k"].fill_(32832)
    lengths.fill_(32832)
    collector.observe(
        rank=0,
        layer_id=1,
        lengths=lengths,
        requests=requests,
        request_map=request_map,
        kwargs=kwargs,
        output=output,
    )
    assert collector.done[0, 1] == [32768, 32832]
    for key, saved in (("q", q_saved), ("k", k_saved), ("v", v_saved)):
        assert torch.equal(kwargs[key].view(torch.uint8), saved.view(torch.uint8))
    assert torch.equal(output.view(torch.uint8), out_saved.view(torch.uint8))
    rows = [
        json.loads(line)
        for line in (collector.root / "probability_tp0.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 and [row["sample"] for row in rows] == [0, 1]
    assert all(
        row["origin"] == "synthetic_native_fixture"
        and row["integration_allowed"] is False
        for row in rows
    )
    assert not collector.completed


@GPU
def test_gpu_nonfinite_live_value_rejects_collection(tmp_path):
    collector, _, kwargs, output, requests, request_map = native_fixture(tmp_path)
    kwargs["v"][0, 0, 0, 0] = float("nan")
    lengths = torch.full((168,), 32768, dtype=torch.int64, device="cpu")
    with pytest.raises(AssertionError):
        collector.observe(
            rank=0,
            layer_id=1,
            lengths=lengths,
            requests=requests,
            request_map=request_map,
            kwargs=kwargs,
            output=output,
        )
    assert (
        not collector.done and not (collector.root / "probability_tp0.jsonl").exists()
    )
