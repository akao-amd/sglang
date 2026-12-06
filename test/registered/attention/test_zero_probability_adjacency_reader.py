"""BRIEF v1 + Amendment1: ordered-counter and per-segment reader gates."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


TESTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "codexA_adjacency_existing_reader_fixtures",
    TESTS / "test_zero_probability_probe_reader.py",
)
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
reader = fixtures.reader


def ordered_counts(pattern, segment):
    transitions = [0] * 4
    for before, after in zip(pattern, pattern[1:]):
        transitions[(0 if before else 2) + (0 if after else 1)] += 1
    first, last = int(pattern[0]), int(pattern[-1])
    runs = first + transitions[2]
    zero = sum(pattern)
    return (
        len(pattern),
        0,
        zero,
        zero,
        zero,
        zero * 1024,
        len(pattern) * 1024,
        *transitions,
        first,
        last,
        runs,
        zero - runs + (first if segment == 0 else 0),
    )


@pytest.mark.parametrize("mode", ("all", "alternating", "runs", "last", "none"))
def test_cpu_per_segment_predictor_ceiling_and_mean_runs(mode):
    row, layers, identity = fixtures.payload()
    pattern = [
        (
            True
            if mode == "all"
            else (
                page % 2 == 0
                if mode == "alternating"
                else (
                    page % 16 < 12
                    if mode == "runs"
                    else page == 255 if mode == "last" else False
                )
            )
        )
        for page in range(256)
    ]
    raw = np.empty((168, 2, 2, 15), dtype=np.int32)
    for segment in (0, 1):
        raw[:, :, segment] = ordered_counts(pattern, segment)
    row.update(
        stats=raw.tolist(),
        stats_sha256=reader.probe.array_hash(raw),
        totals=reader.probe.validate_stats(
            raw, np.asarray(row["lengths"], dtype=np.int64)
        ),
    )
    reader.validate_sample(row, layers, **identity)
    totals = raw.sum(axis=(0, 1), dtype=np.int64)
    for segment in (0, 1):
        counts = dict(zip(reader.probe.FIELDS, map(int, totals[segment])))
        summary = reader.segment_summary(segment, counts)
        units = 168 * 2
        runs = counts["zero_runs"] // units
        zero = sum(pattern)
        predicted = zero - runs + (int(pattern[0]) if segment == 0 else 0)
        assert (
            summary["conditional_predictor_V_requested_bytes"]
            == predicted * units * 8192
        )
        assert summary["ceiling_V_requested_bytes"] == zero * units * 8192
        assert (
            summary["predictor_missed_ceiling_V_requested_bytes"]
            == (zero - predicted) * units * 8192
        )
        assert summary["mean_zero_run_pages"] == (zero / runs if runs else 0)


@pytest.mark.parametrize("field", tuple(range(7, 15)))
def test_cpu_rejects_rehashed_invalid_ordered_counter(field):
    row, layers, identity = fixtures.payload()
    raw = np.asarray(row["stats"], dtype=np.int32)
    raw[0, 0, 0, field] += 1
    row.update(
        stats=raw.tolist(),
        stats_sha256=reader.probe.array_hash(raw),
        totals=dict(
            zip(reader.probe.FIELDS, map(int, raw.sum(axis=(0, 1, 2), dtype=np.int64)))
        ),
    )
    with pytest.raises((ValueError, AssertionError)):
        reader.validate_sample(row, layers, **identity)


@pytest.mark.parametrize(
    "defect", ("legacy-width", "schema", "certificate", "V-omission")
)
def test_cpu_rejects_wrong_adjacency_schema_or_contract(defect):
    row, layers, identity = fixtures.payload()
    if defect == "legacy-width":
        row["stats"] = np.asarray(row["stats"], dtype=np.int32)[..., :7].tolist()
    elif defect == "schema":
        row["counter_schema"] = "unordered"
    elif defect == "certificate":
        row["finite_V_certificate_assumed_for_predictor_count"] = False
    else:
        row["actual_V_skips_performed"] = True
    with pytest.raises((ValueError, AssertionError)):
        reader.validate_sample(row, layers, **identity)


def test_cpu_rejects_symmetric_cross_layer_pass_mismatch(tmp_path):
    streams, identity = fixtures.collection(tmp_path)
    for rank in (0, 1):
        streams[rank][1]["request_ids"][0:2] = [1, 0]
        (tmp_path / f"probability_tp{rank}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in streams[rank]) + "\n"
        )
    with pytest.raises(
        ValueError, match="Layers sampled different logical decode passes"
    ):
        reader.validate(tmp_path, **identity)
