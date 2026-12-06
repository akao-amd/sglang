"""BRIEF v1 + Amendment1: exact reload, partial-failure and slot/code guards."""

from types import SimpleNamespace as NS

import pytest
import torch

from . import bind, spec, unit


@pytest.mark.parametrize("case", spec.CASES, ids=lambda case: case.label)
def test_actual_cpu_raw_reload(case, tmp_path):
    result = unit.run_case(tmp_path, case, "cpu")
    assert result["case"] == case.record()
    assert len(result["states"]) == 3
    assert all(state["native"] == [] for state in result["states"])


def test_partial_copy_failure_invalidates_every_layer(tmp_path):
    result = unit.run_partial_failure(tmp_path, "cpu")
    assert result["publication_not_run"] and result["all_destinations_invalidated"]
    assert result["later_layer_unchanged"] and result["native"] == []


@pytest.mark.parametrize("slots", ((0, 1, 1), (-1,), (128,), (True,), (0.0,), ("1",)))
def test_prelaunch_rejects_invalid_reload_slots(slots):
    with pytest.raises(AssertionError):
        spec.validate_slots(slots)


@pytest.mark.parametrize("capacity", (0, 65, 128.0, True))
def test_prelaunch_rejects_invalid_capacity(capacity):
    with pytest.raises(AssertionError):
        spec.validate_slots((0,), capacity)


@pytest.mark.parametrize("code", range(256))
def test_all_stored_fp8_codes_against_torch(code):
    finite = bool(
        torch.isfinite(
            torch.tensor([code], dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        ).item()
    )
    assert finite == (code not in (127, 255))


def test_whole_method_restore_and_HND_gate():
    seen = []
    methods, source = bind.methods(
        NS(synchronize=lambda: seen.append("sync")),
        lambda *args: seen.append("invalidate"),
        lambda *args: seen.append("publish"),
    )
    with pytest.raises(AssertionError, match="HND KV cache"):
        methods["load_cpu_copy_certificate"](
            NS(use_hnd=True), [], torch.tensor([], dtype=torch.int64)
        )
    assert seen == []
    assert "load_cpu_copy_certificate" in source


def test_empty_reload_is_a_metadata_noop(tmp_path):
    pool = unit.Pool(spec.FIRST, "cpu", True)
    pool.root, pool.step = tmp_path, "empty"
    before, words = pool.cache_bytes(), pool.word_values()
    pool.load_cpu_copy([[], []], torch.tensor([], dtype=torch.int64))
    assert pool.cache_bytes() == before and pool.word_values() == words
    assert pool.native_records == []


def test_all_destination_clear_witness_catches_late_invalidation(tmp_path):
    pool = unit.Pool(spec.FIRST, "cpu", True)
    pool.root, pool.step = tmp_path, "late"
    pool.destinations = list(spec.NEW)
    slot = torch.tensor([spec.NEW[0]], dtype=torch.int64)
    with pytest.raises(AssertionError):
        pool.v_buffer[0][slot] = torch.zeros((1, 4, 64), dtype=torch.uint8)


def test_reload_mapping_guard_fires_before_writes(tmp_path):
    pool = unit.Pool(spec.FIRST, "cpu", True)
    pool.root, pool.step = tmp_path, "bad"
    snapshot = unit.snapshots(pool, 1)
    before, words = pool.cache_bytes(), pool.word_values()
    with pytest.raises(AssertionError):
        pool.load_cpu_copy(
            snapshot, torch.tensor([0, 1, 1, 96, 127], dtype=torch.int64)
        )
    assert pool.cache_bytes() == before and pool.word_values() == words
    assert not pool.events and not pool.native_records
