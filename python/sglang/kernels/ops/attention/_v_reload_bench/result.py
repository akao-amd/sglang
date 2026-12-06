"""BRIEF v1 + Amendment1: independent retained reload-byte/native reader."""

import argparse
import itertools
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

from . import artifact, bind, spec


def payload(root, entry, files):
    assert set(entry) == {"sha256", "size"}
    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
    assert type(entry["size"]) is int and entry["size"] >= 0
    path = root / "bytes" / (entry["sha256"] + ".bin")
    raw = path.read_bytes()
    assert artifact.sha(raw) == entry["sha256"] and len(raw) == entry["size"]
    files.add(entry["sha256"])
    return raw


def caches(root, entries, files):
    assert set(entries) == {"K", "V"}
    assert all(len(rows) == spec.LAYERS for rows in entries.values())
    return {
        role: [payload(root, entry, files) for entry in rows]
        for role, rows in entries.items()
    }


def host_chunks(root, entries, case, files, malformed=False):
    assert len(entries) == spec.LAYERS
    chunk_rows = [min(case.chunk, 5 - start) for start in range(0, 5, case.chunk)]
    result = []
    for layer, chunks in enumerate(entries):
        assert len(chunks) == len(chunk_rows)
        rows = []
        for index, pair in enumerate(chunks):
            assert len(pair) == 2
            raw = [payload(root, entry, files) for entry in pair]
            for role in range(2):
                count = chunk_rows[index] - int(
                    malformed and layer == 0 and index == 1 and role == 1
                )
                assert len(raw[role]) == count * case.heads * 64
            rows.append(raw)
        result.append(rows)
    return result


def expected_copy(before, host, case, partial=False):
    strides, size = spec.layout(case.heads, case.strided)
    expected = {role: [bytearray(raw) for raw in rows] for role, rows in before.items()}
    for layer in range(spec.LAYERS):
        for chunk, start in enumerate(range(0, 5, case.chunk)):
            if partial and (layer != 0 or chunk != 0):
                continue
            for role, data in zip(("K", "V"), host[layer][chunk], strict=True):
                for index, slot in enumerate(spec.NEW[start : start + case.chunk]):
                    for head, d in itertools.product(range(case.heads), range(64)):
                        expected[role][layer][spec.offset(slot, head, d, strides)] = (
                            data[(index * case.heads + head) * 64 + d]
                        )
    for rows in expected.values():
        for raw in rows:
            assert len(raw) == size + 128
            assert raw[:64] == raw[-64:] == bytes([spec.BYTE_GUARD]) * 64
    return {role: [bytes(raw) for raw in rows] for role, rows in expected.items()}


def check_native(root, entry, context, version, files):
    assert entry["context"] == context
    kind = context["kind"]
    name = (
        "invalidate_reload_tokens"
        if kind == "invalidate"
        else "publish_reloaded_tokens"
    )
    assert entry["name"] == name
    hashes = entry["payload_sha256"]
    assert set(hashes) == {"ttir", "ttgir", "llir", "amdgcn", "hsaco", "metadata.json"}
    assert entry["bundle"] == artifact.sha(json.dumps(hashes, sort_keys=True).encode())
    data = {}
    for key, digest in hashes.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        path = root / "native" / entry["bundle"] / (name + "." + key)
        data[key] = path.read_bytes()
        assert artifact.sha(data[key]) == digest
        files.add(str(path.relative_to(root)))
    metadata = json.loads(data["metadata.json"])
    assert metadata["name"] == name and metadata["triton_version"] == version
    assert metadata["arch"] == "gfx1250" and metadata["backend_name"] == "hip"
    assert metadata["warp_size"] == 32
    assert metadata["num_ctas"] == metadata["num_stages"] == metadata["num_warps"] == 1
    asm, llvm, ttgir = (data[key].decode() for key in ("amdgcn", "llir", "ttgir"))
    resources = entry["resources"]
    assert set(resources) == {
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private",
        "shared",
        "scratch",
    }
    for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
        assert resources[key] == int(re.search(r"\." + key + r":\s*(\d+)", asm)[1])
    assert resources["shared"] == metadata["shared"] == 0
    assert resources["scratch"] == metadata["global_scratch_size"] == 0
    assert (
        resources["private"]
        == int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1])
        == 0
    )
    assert resources["vgpr_spill_count"] == resources["sgpr_spill_count"] == 0
    op, sem, fence = (
        ("and", "acquire", "inv") if kind == "invalidate" else ("or", "release", "wb")
    )
    ops = re.findall(r"^\s+(\w*atomic\w*)\b", asm, re.M)
    assert ops == entry["atomic_ops"] and len(ops) == 1 and ops[0].endswith(op + "_b64")
    assert len(re.findall("global_" + fence + r"\s+scope:SCOPE_DEV", asm)) == 1
    atomic = [line for line in llvm.splitlines() if "atomicrmw " in line]
    buffer = re.findall(
        r"^.*call i64 @llvm\.amdgcn\.raw\.ptr\.buffer\.atomic\.(\w+)\.i64\(.*$",
        llvm,
        re.M,
    )
    if atomic:
        assert not buffer and len(atomic) == 1
        assert (
            f"atomicrmw {op} " in atomic[0]
            and 'syncscope("agent")' in atomic[0]
            and f" {sem}," in atomic[0]
        )
    else:
        assert buffer == [op]
        agent = re.findall(
            r'^.*fence syncscope\("agent"\) (acquire|release),.*$', llvm, re.M
        )
        assert agent == [sem]
        call = llvm.index(f"call i64 @llvm.amdgcn.raw.ptr.buffer.atomic.{op}.i64(")
        ordered = llvm.index(f'fence syncscope("agent") {sem},')
        assert call < ordered if kind == "invalidate" else ordered < call
    assert (
        len(
            re.findall(
                r"(?:tt\.atomic_rmw|amdg\.buffer_atomic_rmw) "
                + op
                + ", "
                + sem
                + r", gpu,",
                ttgir,
            )
        )
        == 1
    )


def native_sequence(root, entries, case, step, version, files, publish):
    kinds = ["invalidate"] * 2 + (["publish"] * 2 if publish else [])
    assert len(entries) == len(kinds)
    for index, (entry, kind) in enumerate(zip(entries, kinds, strict=True)):
        check_native(
            root,
            entry,
            dict(
                kind=kind,
                layer=index % 2,
                label=case.label,
                step=step,
                grid=[5, case.heads],
            ),
            version,
            files,
        )


def check_case(root, row, case, byte_files, native_files, version, native=True):
    assert row["case"] == case.record() and row["source_sha256"] == bind.STOCK_SHA
    assert row["cache_strides"] == list(spec.layout(case.heads, case.strided)[0])
    assert len(row["states"]) == 3
    previous = spec.initial_words(case.heads)
    for step, state in enumerate(row["states"]):
        enabled = (case.enabled, False, True)[step]
        assert state["step"] == step and state["enabled"] is enabled
        assert (
            state["destinations"] == list(spec.NEW)
            and state["raw_stock_parity"] is True
        )
        assert state["before_words"] == previous
        host = host_chunks(root, state["snapshot"], case, byte_files)
        assert set(state["before"]) == set(state["after"]) == {"stock", "candidate"}
        before = {
            arm: caches(root, data, byte_files) for arm, data in state["before"].items()
        }
        after = {
            arm: caches(root, data, byte_files) for arm, data in state["after"].items()
        }
        assert before["stock"] == before["candidate"]
        assert (
            after["stock"]
            == after["candidate"]
            == expected_copy(before["stock"], host, case)
        )
        strides = spec.layout(case.heads, case.strided)[0]
        clear = spec.oracle(
            previous, after["stock"]["V"], spec.NEW, case.heads, strides, False, False
        )
        expected = spec.oracle(
            previous,
            after["stock"]["V"],
            spec.NEW,
            case.heads,
            strides,
            case.publish,
            enabled,
        )
        assert state["precopy_words"] == clear and state["words"] == expected
        previous = expected
        assert state["word_guards"] == {
            arm: [[spec.WORD_GUARD] * 16 for _ in range(2)]
            for arm in ("stock", "candidate")
        }
        events = [dict(kind="invalidate_all_layers", slots=list(spec.NEW), words=clear)]
        for layer in range(2):
            for start in range(0, 5, case.chunk):
                for role in ("K", "V"):
                    events.append(
                        dict(
                            kind="scatter",
                            role=role,
                            layer=layer,
                            slots=list(spec.NEW[start : start + case.chunk]),
                            all_destination_words_clear=True if role == "V" else None,
                        )
                    )
        events.append(
            dict(kind="publish_stored_device_bytes", slots=list(spec.NEW))
            if case.publish
            else dict(kind="publish_disabled")
        )
        assert state["events"] == events
        if native:
            native_sequence(
                root, state["native"], case, step, version, native_files, case.publish
            )
        else:
            assert state["native"] == []


def check_partial(root, row, byte_files, native_files, version, native=True):
    case = spec.FIRST
    assert row["case"] == case.record()
    assert row["before_words"] == spec.initial_words(case.heads)
    before, after = (caches(root, row[key], byte_files) for key in ("before", "after"))
    host = host_chunks(root, row["snapshot"], case, byte_files, malformed=True)
    assert after == expected_copy(before, host, case, partial=True)
    clear = spec.oracle(
        row["before_words"],
        after["V"],
        spec.NEW,
        case.heads,
        spec.layout(case.heads, True)[0],
        False,
        False,
    )
    assert row["words"] == clear
    assert row["word_guards"] == [[spec.WORD_GUARD] * 16 for _ in range(2)]
    assert (
        row["later_layer_unchanged"]
        is row["publication_not_run"]
        is row["all_destinations_invalidated"]
        is True
    )
    assert row["events"] == [
        dict(kind="invalidate_all_layers", slots=list(spec.NEW), words=clear)
    ] + [
        dict(
            kind="scatter",
            role=role,
            layer=0,
            slots=list(spec.NEW[:2]),
            all_destination_words_clear=True if role == "V" else None,
        )
        for role in ("K", "V")
    ]
    if native:
        native_sequence(
            root, row["native"], case, "partial_failure", version, native_files, False
        )
    else:
        assert row["native"] == []


def check_cpu_xml(path):
    expected = {f"test_actual_cpu_raw_reload[{case.label}]" for case in spec.CASES}
    expected |= {
        f"test_all_stored_fp8_codes_against_torch[{code}]" for code in range(256)
    }
    expected |= {
        f"test_prelaunch_rejects_invalid_reload_slots[slots{i}]" for i in range(6)
    }
    expected |= {
        f"test_prelaunch_rejects_invalid_capacity[{value}]"
        for value in (0, 65, 128.0, True)
    }
    expected |= {
        "test_partial_copy_failure_invalidates_every_layer",
        "test_whole_method_restore_and_HND_gate",
        "test_empty_reload_is_a_metadata_noop",
        "test_all_destination_clear_witness_catches_late_invalidation",
        "test_reload_mapping_guard_fires_before_writes",
    }
    rows = ET.parse(path).findall(".//testcase")
    assert len(rows) == len(expected) == 335
    assert {row.attrib["name"] for row in rows} == expected
    assert {row.attrib["classname"] for row in rows} == {
        "sglang.kernels.ops.attention._v_reload_bench.test_cpu"
    }
    assert not any(
        row.find(tag) is not None
        for row in rows
        for tag in ("error", "failure", "skipped")
    )
    return dict(tests=len(rows), sha256=artifact.sha(path.read_bytes()))


def review(root, source_root, aiter_pin, sglang_pin, runner_sha256):
    identity = json.loads((root / "runtime_identity.json").read_text())
    assert identity["brief"] == "v1 + Amendment1" and identity["triton"] == "3.9.0"
    assert identity["aiter_head"] == aiter_pin and identity["sglang_head"] == sglang_pin
    assert (
        identity["arch"] == "gfx1250"
        and identity["device_count"] == 1
        and identity["twin_busy"] == "0"
    )
    name = identity["runner_filename"]
    assert re.fullmatch(r"REQ_codexA_41(?:r[0-9]+)?\.run\.sh", name)
    assert (
        identity["runner_sha256"]
        == runner_sha256
        == artifact.sha((root / name).read_bytes())
    )
    sources = {
        path.name: artifact.sha(path.read_bytes()) for path in source_root.glob("*.py")
    }
    assert sources == identity["sources"]
    assert (
        artifact.sha(bind.STOCK_PATH.read_bytes())
        == bind.STOCK_SHA
        == identity["stock_source_sha256"]
    )
    _, method_source = bind.methods(
        NS(synchronize=lambda: None), lambda *args: None, lambda *args: None
    )
    assert identity["method_source_sha256"] == artifact.sha(method_source.encode())
    byte_files, native_files = set(), set()
    launches = 0
    for phase in ("first", "full"):
        packet = json.loads((root / (phase + ".json")).read_text())
        assert packet["brief"] == "v1 + Amendment1" and packet["phase"] == phase
        assert packet["completed"] is packet["GPU_executed"] is True
        assert (
            packet["sources"] == sources
            and packet["stock_source_sha256"] == bind.STOCK_SHA
        )
        assert packet["triton"] == "3.9.0" and packet["torch"] == identity["torch"]
        for key in (
            "production_certificate_exists",
            "concurrent_visibility_proved",
            "energy_measured",
            "nomination_allowed",
        ):
            assert packet[key] is identity[key] is False
        cases = (spec.FIRST,) if phase == "first" else spec.CASES
        assert len(packet["cases"]) == len(cases)
        for row, case in zip(packet["cases"], cases, strict=True):
            check_case(root, row, case, byte_files, native_files, packet["triton"])
            launches += sum(len(state["native"]) for state in row["states"])
        if phase == "full":
            check_partial(
                root,
                packet["partial_failure"],
                byte_files,
                native_files,
                packet["triton"],
            )
            launches += len(packet["partial_failure"]["native"])
        else:
            assert packet["partial_failure"] is None
    assert launches == 590
    assert {path.stem for path in (root / "bytes").glob("*.bin")} == byte_files
    assert {
        str(path.relative_to(root))
        for path in (root / "native").rglob("*")
        if path.is_file()
    } == native_files
    return dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        CPU=check_cpu_xml(root / "cpu.xml"),
        cases=65,
        states=195,
        partial_failure_cases=1,
        native_launches=launches,
        native_payloads=len(native_files),
        byte_payloads=len(byte_files),
        identity=identity,
        production_certificate_exists=False,
        concurrent_visibility_proved=False,
        energy_measured=False,
        nomination_allowed=False,
        reader_sha256=artifact.sha(Path(__file__).read_bytes()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    parser.add_argument("--sglang-pin", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(
        args.root, args.source_root, args.aiter_pin, args.sglang_pin, args.runner_sha256
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("RETRACTION_RELOAD_UNIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
