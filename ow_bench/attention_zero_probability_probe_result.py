"""BRIEF v1 + Amendment1: strict served random-ID P8 collection reader."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "python/sglang/srt/layers/attention/aiter_zero_probability_probe.py"
spec = importlib.util.spec_from_file_location(
    "codexA_zero_probability_reader_helpers", MODULE
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(value):
    require(
        type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "Invalid SHA256",
    )


def common(row, *, sglang_pin, probe_sha256, backend_sha256, config_sha256):
    require(row["brief"] == "v1" and row["amendment"] == 1, "Wrong brief")
    require(
        row["diagnostic_only"] is True
        and row["nomination_allowed"] is False
        and row["integration_allowed"] is False,
        "Wrong diagnostic-only flags",
    )
    require(
        row["origin"] == "benchmark_random_id_kv", "Not served benchmark random-ID KV"
    )
    require(row["counter_schema"] == probe.COUNTER_SCHEMA, "Wrong counter schema")
    require(
        row["finite_V_certificate_assumed_for_predictor_count"] is True
        and row["actual_V_skips_performed"] is False,
        "Wrong conditional predictor contract",
    )
    require(
        row["sglang_pin"] == sglang_pin
        and row["probe_sha256"] == probe_sha256
        and row["backend_sha256"] == backend_sha256
        and row["config_sha256"] == config_sha256,
        "Source/config identity mismatch",
    )
    runtime = row["runtime"]
    require(
        runtime["aiter_pin"] == probe.AITER_PIN
        and runtime["triton_version"] == "3.9.0",
        "Wrong native AITER stack",
    )
    require(
        runtime["aiter_wrapper_sha256"]
        == "d917f5eef8e0bf1643139e70544f013e4a83d95fefe2c64b67c1959dd00ef0a5",
        "Wrong diagnostic wrapper",
    )
    require(
        runtime["aiter_kernel_sha256"]
        == "b5470cf259f1d87fd6e1efe074eeb311f28c03b77df2287bc129c0e0db555c45",
        "Wrong diagnostic producer",
    )


def integer_array(value, shape):
    raw = np.asarray(value)
    require(raw.shape == shape, "Wrong integer array shape")
    require(
        all(type(x) is int for x in np.asarray(value, dtype=object).flat),
        "Non-integer array value",
    )
    require(raw.dtype in (np.int32, np.int64), "Wrong integer array dtype")
    return raw.astype(np.int64)


def validate_sample(row, expected_layers, **identity):
    common(row, **identity)
    require(row["kind"] == "zero_probability_sample", "Wrong sample kind")
    require(
        row["baseline_aiter"] == probe.BASE_AITER
        and row["baseline_sglang"] == probe.BASE_SGLANG,
        "Wrong B12 lineage",
    )
    require(row["full_layer_ids"] == list(expected_layers), "Wrong full layers")
    require(
        row["stage"] == "decode_after_stock_attention" and row["capturing"] is False,
        "Wrong decode stage",
    )
    require(type(row["rank"]) is int and row["rank"] in (0, 1), "Wrong rank")
    require(
        type(row["layer_id"]) is int and row["layer_id"] in expected_layers,
        "Wrong layer",
    )
    require(
        type(row["sample"]) is int and row["sample"] in (0, 1), "Wrong sample number"
    )
    require(
        (row["slots"], row["split"], row["min_context"], row["sample_gap"])
        == (168, 2, 24000, 64),
        "Wrong shape/sample schedule",
    )
    require(
        row["page_size"] == row["head_dim"] == 64
        and row["kv_heads"] == 4
        and row["q_heads"] == 32,
        "Wrong geometry",
    )
    require(row["cache_strides"] == [16384, 256, 64, 1], "Wrong cache strides")
    require(
        row["q_dtype"] == row["kv_dtype"] == "torch.float8_e4m3fn", "Wrong FP8 dtype"
    )
    require(row["fields"] == list(probe.FIELDS), "Wrong stats field inventory")
    require(
        type(row["cache_pages"]) is int and row["cache_pages"] > 0, "Wrong cache extent"
    )
    require(row["cache_shape"] == [row["cache_pages"], 64, 4, 64], "Wrong cache shape")
    lengths = integer_array(row["lengths"], (168,))
    requests = integer_array(row["request_ids"], (168,))
    require(np.all((lengths >= 24000) & (lengths <= 1048576)), "Invalid context")
    require(len(np.unique(requests)) == 168, "Aliased live requests")
    map_shape = row["request_map_shape"]
    require(
        len(map_shape) == 2 and all(type(x) is int and x > 0 for x in map_shape),
        "Invalid request map",
    )
    require(
        np.all((requests >= 0) & (requests < map_shape[0]))
        and lengths.max() <= map_shape[1],
        "Out-of-bounds requests",
    )
    table_shape = row["page_table_shape"]
    require(
        len(table_shape) == 2
        and table_shape[0] == 168
        and type(table_shape[1]) is int
        and table_shape[1] >= int(((lengths + 63) // 64).max()),
        "Short page table",
    )
    mapping = row["mapping"]
    require(
        type(mapping["endpoint_checks"]) is int
        and mapping["endpoint_checks"] == int(((lengths + 63) // 64).sum()) * 2,
        "Missing live endpoint checks",
    )
    for key in (
        "request_map_start_sha256",
        "request_map_end_sha256",
        "used_page_table_sha256",
    ):
        sha(mapping[key])
    raw = integer_array(row["stats"], (168, 2, 2, len(probe.FIELDS)))
    require(np.all((raw >= 0) & (raw <= 2**31 - 1)), "Invalid int32 stats")
    stats = raw.astype(np.int32)
    require(
        probe.array_hash(stats) == row["stats_sha256"], "Stats payload hash mismatch"
    )
    totals = probe.validate_stats(stats, lengths)
    require(
        set(row["totals"]) == set(probe.FIELDS)
        and all(type(x) is int for x in row["totals"].values()),
        "Invalid totals",
    )
    require(totals == row["totals"], "Stats totals mismatch")
    require(len(row["partials"]) == 3, "Missing stock parity")
    for partial, name, elements in zip(
        row["partials"],
        ("accumulator", "maximum", "denominator"),
        (688128, 10752, 10752),
    ):
        require(
            partial["name"] == name and partial["elements"] == elements,
            "Wrong partial footprint",
        )
        require(
            partial["exact"] is True and partial["finite"] is True,
            "Stock partials are not exact/finite",
        )
        sha(partial["stock_sha256"])
        sha(partial["probe_sha256"])
        require(
            partial["stock_sha256"] == partial["probe_sha256"],
            "Stock partial payload mismatch",
        )
    require(
        set(row["q_k_v_descales"]) == {"q_descale", "k_descale", "v_descale"},
        "Missing descales",
    )
    require(
        all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in row["q_k_v_descales"].values()
        ),
        "Invalid descales",
    )
    require(row["softmax_scale"] == 0.125, "Wrong model softmax scale")
    sinks = np.asarray(row["sinks"], dtype=np.float32)
    require(sinks.shape == (32,) and np.isfinite(sinks).all(), "Invalid live sinks")
    require(
        row["sink_dtype"] in ("torch.bfloat16", "torch.float32"), "Wrong sink dtype"
    )
    require(probe.array_hash(sinks) == row["sink_sha256"], "Sink payload mismatch")
    sha(row["q_sha256"])
    require(
        type(row["epoch_s"]) in (int, float)
        and math.isfinite(row["epoch_s"])
        and row["epoch_s"] > 0,
        "Invalid observation time",
    )
    return totals


def validate(root, **identity):
    root = Path(root)
    records = {}
    inputs = {}
    runtime = None
    aggregate = {name: 0 for name in probe.FIELDS}
    segment_aggregate = [{name: 0 for name in probe.FIELDS} for _ in range(2)]
    for rank in (0, 1):
        config_path = root / f"probability_config_tp{rank}.json"
        config = config_path.read_bytes()
        require(
            hashlib.sha256(config).hexdigest() == identity["config_sha256"],
            "Config file mismatch",
        )
        layers = probe.model_layers(json.loads(config))
        path = root / f"probability_tp{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require(len(rows) == 37, "Incomplete collection")
        marker = rows[-1]
        common(marker, **identity)
        require(
            marker["kind"] == "zero_probability_complete"
            and marker["rank"] == rank
            and marker["sample_records"] == 36
            and marker["full_layer_ids"] == list(layers),
            "Missing completion marker",
        )
        keys = set()
        for row in rows[:-1]:
            totals = validate_sample(row, layers, **identity)
            require(row["rank"] == rank, "Mixed rank stream")
            key = rank, row["layer_id"], row["sample"]
            require(key not in records, "Duplicate sample")
            records[key] = row
            keys.add((row["layer_id"], row["sample"]))
            if runtime is None:
                runtime = row["runtime"]
            require(
                row["runtime"] == runtime == marker["runtime"],
                "Runtime changed within collection",
            )
            for name, value in totals.items():
                aggregate[name] += value
            segment_totals = np.asarray(row["stats"], dtype=np.int32).sum(
                axis=(0, 1), dtype=np.int64
            )
            for segment in range(2):
                for name, value in zip(probe.FIELDS, segment_totals[segment]):
                    segment_aggregate[segment][name] += int(value)
        require(
            keys == {(layer, sample) for layer in layers for sample in (0, 1)},
            "Missing layer/sample",
        )
        for layer in layers:
            first, second = (records[rank, layer, sample] for sample in (0, 1))
            require(
                min(second["lengths"]) >= min(first["lengths"]) + 64
                and second["epoch_s"] > first["epoch_s"],
                "Missing second decode observation",
            )
        inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs[config_path.name] = hashlib.sha256(config).hexdigest()
    for layer in layers:
        for sample in (0, 1):
            left, right = records[0, layer, sample], records[1, layer, sample]
            require(
                left["lengths"] == right["lengths"]
                and left["request_ids"] == right["request_ids"],
                "TP ranks sampled different logical requests",
            )
    for sample in (0, 1):
        anchor = records[0, layers[0], sample]
        require(
            all(
                records[rank, layer, sample]["lengths"] == anchor["lengths"]
                and records[rank, layer, sample]["request_ids"] == anchor["request_ids"]
                for rank in (0, 1)
                for layer in layers
            ),
            "Layers sampled different logical decode passes",
        )
    pages = aggregate["full_pages"] + aggregate["tail_pages"]
    require(pages > 0, "Empty byte denominator")
    return dict(
        brief="v1",
        amendment=1,
        completed=True,
        diagnostic_only=True,
        nomination_allowed=False,
        integration_allowed=False,
        origin="benchmark_random_id_kv",
        samples=len(records),
        full_layer_ids=list(layers),
        runtime=runtime,
        totals=aggregate,
        rounded_zero_element_pct=100
        * aggregate["zero_elements"]
        / aggregate["live_elements"],
        zero_full_pair_page_pct=100
        * aggregate["zero_pair_pages"]
        / aggregate["full_pages"],
        eligible_V_requested_bytes=aggregate["zero_pair_pages"] * 8192,
        stock_KV_requested_bytes=pages * 16384,
        V_byte_upper_bound_pct=50 * aggregate["zero_pair_pages"] / pages,
        conditional_predictor_V_requested_bytes=aggregate["predictor_skipped_v_pages"]
        * 8192,
        conditional_predictor_V_requested_pct=50
        * aggregate["predictor_skipped_v_pages"]
        / pages,
        segments=[
            segment_summary(segment, counts)
            for segment, counts in enumerate(segment_aggregate)
        ],
        counter_schema=probe.COUNTER_SCHEMA,
        finite_V_certificate_assumed_for_predictor_count=True,
        actual_V_skips_performed=False,
        input_sha256=inputs,
        qualification="Observed benchmark random-ID P8 frequency and ordered full-page counts. Predictor V bytes assume valid finite-V certificates and describe requested bytes, not actual omissions or HBM transfers. K and FP32 L remain mandatory. Production finite-V ownership, native/served numerics and paired gross-J proof are still required; diagnostic kwarg must not enter integration.",
    )


def segment_summary(segment, counts):
    """Report predictor and ceiling V bytes for one ordered segment domain."""
    pages = counts["full_pages"] + counts["tail_pages"]
    require(segment in (0, 1) and pages > 0, "Invalid segment byte denominator")
    zero, runs = counts["zero_pair_pages"], counts["zero_runs"]
    skipped = counts["predictor_skipped_v_pages"]
    require(
        zero
        == counts["zero_to_zero"] + counts["nonzero_to_zero"] + counts["first_zero"],
        "Segment zero-page identity mismatch",
    )
    require(
        skipped == zero - runs + (counts["first_zero"] if segment == 0 else 0),
        "Segment predictor identity mismatch",
    )
    require((zero == 0) == (runs == 0), "Invalid zero-run denominator")
    require(0 <= skipped <= zero, "Predictor exceeds V ceiling")
    return dict(
        segment=segment,
        predictor_start_mode="demand" if segment == 0 else "eager",
        totals=counts,
        mean_zero_run_pages=zero / runs if runs else 0.0,
        ceiling_V_requested_bytes=zero * 8192,
        conditional_predictor_V_requested_bytes=skipped * 8192,
        predictor_missed_ceiling_V_requested_bytes=(zero - skipped) * 8192,
        stock_KV_requested_bytes=pages * 16384,
        ceiling_V_requested_pct=50 * zero / pages,
        conditional_predictor_V_requested_pct=50 * skipped / pages,
        predictor_fraction_of_ceiling=skipped / zero if zero else 0.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    for name in ("sglang-pin", "probe-sha256", "backend-sha256", "config-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = validate(
        args.results,
        sglang_pin=args.sglang_pin,
        probe_sha256=args.probe_sha256,
        backend_sha256=args.backend_sha256,
        config_sha256=args.config_sha256,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
