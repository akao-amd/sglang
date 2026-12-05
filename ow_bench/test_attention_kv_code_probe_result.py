"""BRIEF v1 + Amendment1: diagnostic completeness/provenance reject witnesses."""

from copy import deepcopy
import hashlib
import importlib.util
import json

import pytest

from test_attention_kv_code_probe import PROBE, ROOT, fixture


SPEC = importlib.util.spec_from_file_location(
    "codexA_kv_code_probe_result_test",
    ROOT / "ow_bench/attention_kv_code_probe_result.py",
)
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    root = tmp_path_factory.mktemp("kv_probe_reader")
    probe, args = fixture(root)
    original = PROBE.code_summary
    cache = {}

    def reused(head):
        digest = hashlib.sha256(head.tobytes()).hexdigest()
        if digest not in cache:
            cache[digest] = original(head)
        return cache[digest]

    PROBE.code_summary = reused
    try:
        for rank in (0, 1):
            for layer in probe.full_layers:
                probe.observe(**dict(args, rank=rank, layer_id=layer))
    finally:
        PROBE.code_summary = original
    options = dict(
        sglang_pin=probe.sglang_pin,
        probe_sha256=probe.source_sha256,
        backend_sha256=probe.backend_sha256,
    )
    files = {p.name: p.read_bytes() for p in probe.root.iterdir()}
    result = READER.validate(probe.root, native=False, **options)
    assert result["sample_records"] == 72 and result["head_streams"] == 576
    assert result["sampled_bytes"] == 144 * 1024 * 1024
    assert result["diagnostic_only"] and result["nomination_allowed"] is False
    return files, options


def write_fixture(tmp_path, files):
    for name, body in files.items():
        (tmp_path / name).write_bytes(body)


def test_complete_synthetic_fixture_and_native_device_gate(tmp_path, returned):
    files, options = returned
    write_fixture(tmp_path, files)
    assert (
        READER.validate(tmp_path, native=False, **options)["status"]
        == "diagnostic_complete"
    )
    with pytest.raises(ValueError, match="native GPU"):
        READER.validate(tmp_path, **options)


@pytest.mark.parametrize(
    "fault",
    (
        "missing_rank",
        "missing_config",
        "config_changed",
        "missing_terminal",
        "duplicate_sample",
        "wrong_pin",
        "wrong_source",
        "wrong_stage",
        "captured",
        "layer_bool",
        "short_context",
        "tail_counted",
        "page_duplicate",
        "page_oob",
        "wrong_scale",
        "missing_head",
        "wrong_hist_sum",
        "missing_index",
        "bad_padding",
        "raw_bool",
        "wrong_entropy",
        "wrong_nan_count",
        "promotion",
    ),
)
def test_malformed_return_rejects(tmp_path, returned, fault):
    files, options = returned
    files = deepcopy(files)
    rows = [
        json.loads(line) for line in files["kv_codes_tp0.jsonl"].decode().splitlines()
    ]
    row = rows[0]
    head = row["tensors"]["k"][0]
    if fault == "missing_rank":
        files.pop("kv_codes_tp1.jsonl")
    elif fault == "missing_config":
        files.pop("kv_config_tp1.json")
    elif fault == "config_changed":
        files["kv_config_tp1.json"] += b"\n"
    elif fault == "missing_terminal":
        rows.pop()
    elif fault == "duplicate_sample":
        rows[1] = deepcopy(row)
    elif fault == "wrong_pin":
        row["sglang_pin"] = "0" * 40
    elif fault == "wrong_source":
        row["probe_sha256"] = "0" * 64
    elif fault == "wrong_stage":
        row["stage"] = "warmup"
    elif fault == "captured":
        row["captured_graph"] = True
    elif fault == "layer_bool":
        row["layer_id"] = True
    elif fault == "short_context":
        row["selection"]["context"] = 1
    elif fault == "tail_counted":
        row["selection"]["token_end"] += 1
    elif fault == "page_duplicate":
        row["selection"]["physical_pages"][-1] = row["selection"]["physical_pages"][0]
    elif fault == "page_oob":
        row["selection"]["physical_pages"][-1] = row["cache_pages"]
    elif fault == "wrong_scale":
        row["k_v_descales"]["v"] = float("nan")
    elif fault == "missing_head":
        row["tensors"]["v"].pop()
    elif fault == "wrong_hist_sum":
        head["histogram"][0] += 1
    elif fault == "missing_index":
        head["geometries"][0]["offset_table_bytes"] -= 4
    elif fault == "bad_padding":
        head["geometries"][0]["independently_aligned_bytes"]["128"] -= 128
    elif fault == "raw_bool":
        head["geometries"][0]["raw_blocks"] = False
    elif fault == "wrong_entropy":
        head["marginal_byte_entropy_bits"] += 0.01
    elif fault == "wrong_nan_count":
        head["nan_codes"] += 1
    elif fault == "promotion":
        row["nomination_allowed"] = True
    files["kv_codes_tp0.jsonl"] = (
        "\n".join(json.dumps(r) for r in rows) + "\n"
    ).encode()
    write_fixture(tmp_path, files)
    with pytest.raises(
        (ValueError, FileNotFoundError, KeyError, TypeError, AssertionError)
    ):
        READER.validate(tmp_path, native=False, **options)
