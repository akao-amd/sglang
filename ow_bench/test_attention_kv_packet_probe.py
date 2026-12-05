"""BRIEF v1 + Amendment1: actual packet masks and strict reader witnesses."""

from copy import deepcopy
import importlib.util
import json

import numpy as np
import pytest

from test_attention_kv_code_probe import PROBE, ROOT
from test_attention_kv_code_probe_result import returned, write_fixture  # noqa: F401


SPEC = importlib.util.spec_from_file_location(
    "codexA_packet_result_test", ROOT / "ow_bench/attention_kv_packet_probe_result.py"
)
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


@pytest.mark.parametrize("size", PROBE.PACKET_VALUES)
def test_exact_joint_all16_head_masks(size):
    blocks = max(16, 4096 // size)
    heads = np.empty((4, blocks * size), dtype=np.uint8)
    masks = np.arange(blocks) % 16
    for head in range(4):
        for block, mask in enumerate(masks):
            data = heads[head, block * size : (block + 1) * size]
            if mask & (1 << head):
                data[:] = 64 if head % 2 else 0
            else:
                data[:] = 0
                data[-1] = 64
    joint = PROBE.constant_bit_joint_summary(heads)
    target = next(g for g in joint["geometries"] if g["block_values"] == size)
    assert target["blocks"] == blocks
    for bit in target["bits"]:
        expected = (
            np.bincount(masks, minlength=16).tolist()
            if bit["bit"] == 6
            else [0] * 15 + [blocks]
        )
        assert bit["head_mask_counts"] == expected
    for head in range(4):
        summary = PROBE.constant_bit_summary(heads[head])
        item = next(g for g in summary["geometries"] if g["block_values"] == size)[
            "bits"
        ][6]
        eligible = int(np.count_nonzero(masks & (1 << head)))
        assert item["one_packets"] == (eligible if head % 2 else 0)
        assert item["zero_packets"] == (0 if head % 2 else eligible)
        assert item["mixed_packets"] == blocks - eligible


@pytest.mark.parametrize("chosen_bit", range(8))
def test_independent_serial_all_bits(chosen_bit):
    rng = np.random.default_rng(12052500 + chosen_bit)
    heads = rng.integers(0, 256, (4, 4096), dtype=np.uint8)
    for head in range(4):
        for block in range(16):
            state = (head + block) % 3
            data = heads[head, block * 256 : (block + 1) * 256]
            if state == 1:
                data &= np.uint8(255 ^ (1 << chosen_bit))
            elif state == 2:
                data |= np.uint8(1 << chosen_bit)
            else:
                data[0], data[1] = 0, 255
    joint = PROBE.constant_bit_joint_summary(heads)
    for head in range(4):
        measured = PROBE.constant_bit_summary(heads[head])
        for geometry in measured["geometries"]:
            size = geometry["block_values"]
            for bit in geometry["bits"]:
                zero, one = 0, 0
                for start in range(0, 4096, size):
                    values = heads[head, start : start + size].tolist()
                    zero += int(all((v & (1 << bit["bit"])) == 0 for v in values))
                    one += int(all((v & (1 << bit["bit"])) != 0 for v in values))
                assert bit["zero_packets"] == zero and bit["one_packets"] == one
    for geometry in joint["geometries"]:
        size = geometry["block_values"]
        for bit in geometry["bits"]:
            expected = [0] * 16
            for start in range(0, 4096, size):
                mask = 0
                for head in range(4):
                    values = heads[head, start : start + size].tolist()
                    flags = {int(bool(v & (1 << bit["bit"]))) for v in values}
                    mask |= int(len(flags) == 1) << head
                expected[mask] += 1
            assert bit["head_mask_counts"] == expected


def test_extended_complete_fixture(tmp_path, returned):  # noqa: F811
    files, options = returned
    write_fixture(tmp_path, files)
    result = READER.validate(tmp_path, native=False, **options)
    assert result["status"] == "direct_packet_diagnostic_complete"
    assert result["direct_joint_records"] == 5760
    assert result["original_collection"]["sampled_bytes"] == 144 * 1024 * 1024
    assert result["nomination_allowed"] is False


@pytest.mark.parametrize(
    "fault",
    (
        "missing_head_summary",
        "wrong_packet_schedule",
        "wrong_head_total",
        "bit_bool",
        "one_bool",
        "missing_states",
        "histogram_conflict",
        "missing_joint",
        "mask_bool",
        "mask_total",
        "wrong_joint_schedule",
        "joint_marginal_conflict",
        "missing_bit",
    ),
)
def test_direct_accounting_malformed_rejects(tmp_path, returned, fault):  # noqa: F811
    files, options = returned
    files = deepcopy(files)
    rows = [
        json.loads(line) for line in files["kv_codes_tp0.jsonl"].decode().splitlines()
    ]
    row = rows[0]
    head = row["tensors"]["k"][0]
    summary = head["constant_bit_packets"]
    bit = summary["geometries"][0]["bits"][6]
    joint = row["tensor_constant_bit_joint"]["k"]
    counts = joint["geometries"][0]["bits"][6]["head_mask_counts"]
    if fault == "missing_head_summary":
        del head["constant_bit_packets"]
    elif fault == "wrong_packet_schedule":
        summary["geometries"][0]["block_values"] = 1
    elif fault == "wrong_head_total":
        summary["head_stream_values"] -= 1
    elif fault == "bit_bool":
        summary["geometries"][0]["bits"][0]["bit"] = False
    elif fault == "one_bool":
        bit["one_packets"] = False
    elif fault == "missing_states":
        bit["mixed_packets"] += 1
    elif fault == "histogram_conflict":
        bit["one_packets"] = summary["geometries"][0]["blocks"]
        bit["zero_packets"] = bit["mixed_packets"] = 0
    elif fault == "missing_joint":
        del row["tensor_constant_bit_joint"]["k"]
    elif fault == "mask_bool":
        counts[0] = False
    elif fault == "mask_total":
        counts[0] += 1
    elif fault == "wrong_joint_schedule":
        joint["geometries"][0]["block_values"] = 1
    elif fault == "joint_marginal_conflict":
        nonempty = next(i for i, n in enumerate(counts) if n)
        counts[nonempty] -= 1
        counts[nonempty ^ 1] += 1
    elif fault == "missing_bit":
        joint["geometries"][0]["bits"].pop()
    files["kv_codes_tp0.jsonl"] = (
        "\n".join(json.dumps(r) for r in rows) + "\n"
    ).encode()
    write_fixture(tmp_path, files)
    with pytest.raises((ValueError, KeyError, TypeError, AssertionError)):
        READER.validate(tmp_path, native=False, **options)
