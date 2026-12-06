"""BRIEF v1 + Amendment1: fabricated reader receipts, never served data."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "ow_bench/attention_zero_probability_probe_result.py"
spec = importlib.util.spec_from_file_location(
    "codexA_zero_probability_reader_tested", MODULE
)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def payload():
    lengths = np.full(168, 32768, dtype=np.int64)
    stats = np.zeros((168, 2, 2, 15), dtype=np.int32)
    stats[..., 0] = 256
    stats[..., 6] = 256 * 64 * 16
    stats[..., 10] = 255
    layers = list(range(1, 36, 2))
    identity = dict(
        sglang_pin="a" * 40,
        probe_sha256="b" * 64,
        backend_sha256="c" * 64,
        config_sha256="d" * 64,
    )
    row = dict(
        brief="v1",
        amendment=1,
        kind="zero_probability_sample",
        baseline_aiter=reader.probe.BASE_AITER,
        baseline_sglang=reader.probe.BASE_SGLANG,
        diagnostic_only=True,
        nomination_allowed=False,
        integration_allowed=False,
        counter_schema=reader.probe.COUNTER_SCHEMA,
        finite_V_certificate_assumed_for_predictor_count=True,
        actual_V_skips_performed=False,
        origin="benchmark_random_id_kv",
        stage="decode_after_stock_attention",
        capturing=False,
        rank=0,
        layer_id=1,
        sample=0,
        full_layer_ids=layers,
        slots=168,
        split=2,
        min_context=24000,
        sample_gap=64,
        lengths=lengths.tolist(),
        request_ids=list(range(168)),
        request_map_shape=[169, 65536],
        page_table_shape=[168, 513],
        cache_pages=1024,
        cache_shape=[1024, 64, 4, 64],
        cache_strides=[16384, 256, 64, 1],
        page_size=64,
        head_dim=64,
        kv_heads=4,
        q_heads=32,
        q_dtype="torch.float8_e4m3fn",
        kv_dtype="torch.float8_e4m3fn",
        fields=list(reader.probe.FIELDS),
        stats=stats.tolist(),
        stats_sha256=reader.probe.array_hash(stats),
        totals=reader.probe.validate_stats(stats, lengths),
        mapping=dict(
            endpoint_checks=168 * 512 * 2,
            request_map_start_sha256="e" * 64,
            request_map_end_sha256="f" * 64,
            used_page_table_sha256="1" * 64,
        ),
        q_sha256="2" * 64,
        q_k_v_descales=dict(q_descale=1.0, k_descale=1.0, v_descale=0.125),
        softmax_scale=0.125,
        sink_dtype="torch.bfloat16",
        sinks=[0.0] * 32,
        sink_sha256=reader.probe.array_hash(np.zeros(32, dtype=np.float32)),
        partials=[
            dict(
                name=name,
                elements=count,
                exact=True,
                finite=True,
                stock_sha256="3" * 64,
                probe_sha256="3" * 64,
            )
            for name, count in (
                ("accumulator", 688128),
                ("maximum", 10752),
                ("denominator", 10752),
            )
        ],
        runtime=dict(
            aiter_pin=reader.probe.AITER_PIN,
            triton_version="3.9.0",
            torch_version="fake-receipt",
            aiter_wrapper_sha256="d917f5eef8e0bf1643139e70544f013e4a83d95fefe2c64b67c1959dd00ef0a5",
            aiter_kernel_sha256="b5470cf259f1d87fd6e1efe074eeb311f28c03b77df2287bc129c0e0db555c45",
        ),
        epoch_s=1000.0,
        **identity,
    )
    return row, layers, identity


def test_cpu_valid_fabricated_sample():
    row, layers, identity = payload()
    assert reader.validate_sample(row, layers, **identity) == row["totals"]


@pytest.mark.parametrize(
    "defect",
    (
        "origin",
        "integration",
        "nomination",
        "capture",
        "missing-partial",
        "partial-exact",
        "partial-finite",
        "partial-hash",
        "stats-hash",
        "totals",
        "field-order",
        "duplicate-request",
        "high-request",
        "short-table",
        "short-map",
        "endpoints",
        "q-scale",
        "softmax",
        "sink-hash",
        "aiter-pin",
        "triton",
        "source-hash",
        "wrong-layer",
        "bad-time",
        "bool-counter",
    ),
)
def test_cpu_reader_rejects_unsafe_fabricated_samples(defect):
    row, layers, identity = payload()
    if defect == "origin":
        row["origin"] = "synthetic_native_fixture"
    elif defect == "integration":
        row["integration_allowed"] = True
    elif defect == "nomination":
        row["nomination_allowed"] = True
    elif defect == "capture":
        row["capturing"] = True
    elif defect == "missing-partial":
        row["partials"].pop()
    elif defect == "partial-exact":
        row["partials"][0]["exact"] = False
    elif defect == "partial-finite":
        row["partials"][0]["finite"] = False
    elif defect == "partial-hash":
        row["partials"][0]["probe_sha256"] = "4" * 64
    elif defect == "stats-hash":
        row["stats_sha256"] = "4" * 64
    elif defect == "totals":
        row["totals"]["full_pages"] += 1
    elif defect == "field-order":
        row["fields"].reverse()
    elif defect == "duplicate-request":
        row["request_ids"][1] = 0
    elif defect == "high-request":
        row["request_ids"][0] = 169
    elif defect == "short-table":
        row["page_table_shape"][1] = 511
    elif defect == "short-map":
        row["request_map_shape"][1] = 32767
    elif defect == "endpoints":
        row["mapping"]["endpoint_checks"] -= 1
    elif defect == "q-scale":
        row["q_k_v_descales"]["q_descale"] = 0.0
    elif defect == "softmax":
        row["softmax_scale"] = 1.0
    elif defect == "sink-hash":
        row["sink_sha256"] = "4" * 64
    elif defect == "aiter-pin":
        row["runtime"]["aiter_pin"] = "4" * 40
    elif defect == "triton":
        row["runtime"]["triton_version"] = "3.8.0"
    elif defect == "source-hash":
        row["probe_sha256"] = "4" * 64
    elif defect == "wrong-layer":
        row["layer_id"] = 0
    elif defect == "bad-time":
        row["epoch_s"] = float("nan")
    elif defect == "bool-counter":
        row["stats"][0][0][0][0] = True
    with pytest.raises((ValueError, AssertionError)):
        reader.validate_sample(row, layers, **identity)


def collection(tmp_path):
    row, layers, identity = payload()
    config = json.dumps(
        dict(
            num_hidden_layers=36,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=64,
            layer_types=[
                kind
                for _ in range(18)
                for kind in ("sliding_attention", "full_attention")
            ],
        )
    ).encode()
    identity["config_sha256"] = hashlib.sha256(config).hexdigest()
    streams = {}
    for rank in (0, 1):
        (tmp_path / f"probability_config_tp{rank}.json").write_bytes(config)
        records = []
        for sample in (0, 1):
            for layer in layers:
                current = copy.deepcopy(row)
                current.update(
                    rank=rank,
                    layer_id=layer,
                    sample=sample,
                    epoch_s=1000.0 + sample,
                    **identity,
                )
                if sample:
                    lengths = np.full(168, 32832, dtype=np.int64)
                    stats = np.zeros((168, 2, 2, 15), dtype=np.int32)
                    stats[:, :, 0, 0] = 257
                    stats[:, :, 1, 0] = 256
                    stats[..., 6] = stats[..., 0] * 1024
                    stats[..., 10] = stats[..., 0] - 1
                    current.update(
                        lengths=lengths.tolist(),
                        stats=stats.tolist(),
                        stats_sha256=reader.probe.array_hash(stats),
                        totals=reader.probe.validate_stats(stats, lengths),
                    )
                    current["mapping"]["endpoint_checks"] = 168 * 513 * 2
                records.append(current)
        marker = {
            key: records[0][key]
            for key in (
                "brief",
                "amendment",
                "diagnostic_only",
                "nomination_allowed",
                "integration_allowed",
                "counter_schema",
                "finite_V_certificate_assumed_for_predictor_count",
                "actual_V_skips_performed",
                "origin",
                "full_layer_ids",
                "sglang_pin",
                "probe_sha256",
                "backend_sha256",
                "config_sha256",
                "runtime",
            )
        }
        marker.update(kind="zero_probability_complete", rank=rank, sample_records=36)
        streams[rank] = [*records, marker]
    return streams, identity


@pytest.mark.parametrize(
    "defect",
    (
        "none",
        "missing-record",
        "duplicate-record",
        "missing-marker",
        "bad-marker",
        "sample-gap",
        "rank-mismatch",
    ),
)
def test_cpu_full_fabricated_collection_and_terminal_rejections(tmp_path, defect):
    streams, identity = collection(tmp_path)
    if defect == "missing-record":
        streams[0].pop(0)
    elif defect == "duplicate-record":
        streams[0][1] = streams[0][0]
    elif defect == "missing-marker":
        streams[0].pop()
    elif defect == "bad-marker":
        streams[0][-1]["kind"] = "incomplete"
    elif defect == "sample-gap":
        streams[0][18]["epoch_s"] = streams[0][0]["epoch_s"]
    elif defect == "rank-mismatch":
        streams[1][0]["request_ids"][0:2] = [1, 0]
    for rank, records in streams.items():
        (tmp_path / f"probability_tp{rank}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in records) + "\n"
        )
    if defect == "none":
        result = reader.validate(tmp_path, **identity)
        assert result["completed"] and result["samples"] == 72
        assert (
            result["V_byte_upper_bound_pct"] == 0
            and result["integration_allowed"] is False
        )
    else:
        with pytest.raises((ValueError, AssertionError)):
            reader.validate(tmp_path, **identity)
