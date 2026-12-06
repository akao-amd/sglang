"""BRIEF v1 + Amendment1: private writer source, bounds and stored-code gates."""

import ast
import copy
from dataclasses import replace
import hashlib
from pathlib import Path

import pytest
import torch

from . import spec


@pytest.mark.parametrize("case", spec.CASES, ids=lambda case: case.label)
def test_fixture_destinations_and_byte_bounds(case):
    case.validate()
    slots = spec.locations(case)
    strides, count = spec.layout(case.capacity, case.kv_heads, case.strided)
    assert all(
        0 <= i < count + 128
        for i in spec.allowed_cache_offsets(
            slots, case.kv_heads, strides, case.capacity
        )
    )
    assert (
        len(spec.allowed_cache_offsets(slots, case.kv_heads, strides, case.capacity))
        == (case.rows - 1) * case.kv_heads * 64
    )
    slots[2] = case.capacity - 65
    spec.validate_locations(slots, case.capacity)
    assert len(slots) == len(set(slots))


@pytest.mark.parametrize(
    "slots,capacity",
    (
        ([1, 1], 128),
        ([127, 127], 128),
        ([128], 128),
        ([255], 128),
        ([0], 0),
        ([0], 65),
        ([0], 128.0),
        ([True], 128),
        ([-(1 << 63) - 1], 128),
    ),
)
def test_prelaunch_rejects_bad_mappings(slots, capacity):
    with pytest.raises(AssertionError):
        spec.validate_locations(slots, capacity)


def test_sink_aliases_are_unknown_and_negative_slots_are_masked():
    spec.validate_locations([-(1 << 63), -1, 0, 0, 63, 127], 128)
    strides, size = spec.layout(128, 4, False)
    raw = bytes([23]) * (size + 128)
    before = [[-1] * 4 for _ in range(2)]
    result = spec.expected_words(
        before, raw, [-1, 0, 0, 63, 127], True, 4, strides, 128
    )
    assert result == [[-2] * 4, [-1] * 4]


@pytest.mark.parametrize("code", range(256))
def test_all_stored_e4m3_codes_against_torch(code):
    raw = torch.tensor([code], dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    assert bool(torch.isfinite(raw)) == (code not in (127, 255))


@pytest.mark.parametrize("head", range(8))
@pytest.mark.parametrize("bit", (0, 1, 31, 32, 62, 63))
def test_nonfinite_overwrite_invalidate_then_publish(head, bit):
    strides, size = spec.layout(128, 8, True)
    raw = bytearray([23]) * (size + 128)
    raw[spec.value_offset(64 + bit, head, 49, strides)] = 127
    before = [[-1] * 8 for _ in range(2)]
    result = spec.expected_words(before, raw, [64 + bit], True, 8, strides, 128)
    assert result[1][head] == spec.signed(spec.WORD_MASK & ~(1 << bit))
    for h in range(8):
        if h != head:
            assert result[1][h] == -1
    raw[spec.value_offset(64 + bit, head, 49, strides)] = 23
    assert spec.expected_words(result, raw, [64 + bit], True, 8, strides, 128) == before
    disabled = spec.expected_words(before, raw, [64 + bit], False, 8, strides, 128)
    assert disabled[1] == [spec.signed(spec.WORD_MASK & ~(1 << bit))] * 8


class StripCertificate(ast.NodeTransformer):
    def visit_If(self, node):
        return None if ast.unparse(node.test) == "CERTIFY" else self.generic_visit(node)


def test_complete_native_bodies_restore_pinned_B12():
    raw = spec.STOCK_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec.STOCK_SHA
    stock = {n.name: n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)}
    candidate = ast.parse(Path(__file__).with_name("kernels.py").read_bytes())
    functions = [n for n in candidate.body if isinstance(n, ast.FunctionDef)]
    assert len(functions) == 2
    for fn in functions:
        restored = StripCertificate().visit(copy.deepcopy(fn))
        restored.name = restored.name.removesuffix("_certificate")
        added = {
            "certificate_words_ptr",
            "certificate_enabled_ptr",
            "CERTIFY",
            "CERT_CAPACITY",
            "CERT_ORDERED",
        }
        assert len([a for a in restored.args.args if a.arg in added]) == 5
        restored.args.args = [a for a in restored.args.args if a.arg not in added]
        assert [ast.literal_eval(a) for a in restored.args.defaults[-3:]] == [
            False,
            0,
            True,
        ]
        restored.args.defaults = restored.args.defaults[:-3]
        assert ast.dump(restored) == ast.dump(stock[restored.name])


@pytest.mark.parametrize(
    "changes",
    (
        dict(tokens=0),
        dict(tokens=513),
        dict(heads=16),
        dict(heads=True),
        dict(strided=1),
        dict(fp8_q=1),
        dict(extra_kv=3),
        dict(extra_kv=1),
        dict(scale=0.0),
    ),
)
def test_private_fixture_shape_guard(changes):
    with pytest.raises(AssertionError):
        replace(spec.CASES[0], **changes).validate()
