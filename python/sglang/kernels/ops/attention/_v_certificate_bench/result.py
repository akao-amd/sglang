"""BRIEF v1 + Amendment1: independently read retained actual-writer unit data."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from . import spec

ARMS = ("stock", "ordered", "off")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def byte_payload(root, record):
    assert set(record) == {"sha256", "size"}
    assert type(record["size"]) is int and record["size"] >= 0
    assert re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
    raw = (root / "bytes" / (record["sha256"] + ".bin")).read_bytes()
    assert len(raw) == record["size"] and sha(raw) == record["sha256"]
    return raw


def word_shape(words, case):
    assert len(words) == case.capacity // 64
    assert all(len(row) == case.kv_heads for row in words)
    assert all(
        type(w) is int and -(1 << 63) <= w < (1 << 63) for row in words for w in row
    )


def check_state(root, case, state):
    step = state["step"]
    assert type(step) is int and step in (0, 1, 2)
    assert type(state["enabled"]) is bool and state["enabled"] == (step != 1)
    assert state["path"] in ("eager", "captured_replay")
    slots = spec.locations(case)
    if step == 2:
        slots[2] = case.capacity - 65
    assert state["slots"] == slots
    strides, size = spec.layout(case.capacity, case.kv_heads, case.strided)
    cache, before = {}, {}
    for key, dest in (("cache_bytes", cache), ("before_cache_bytes", before)):
        assert set(state[key]) == set(ARMS)
        for arm in ARMS:
            assert set(state[key][arm]) == {"kb", "vb"}
            dest[arm] = {
                name: byte_payload(root, value)
                for name, value in state[key][arm].items()
            }
            assert all(len(raw) == size + 128 for raw in dest[arm].values())
    allowed = spec.allowed_cache_offsets(slots, case.kv_heads, strides, case.capacity)
    for arm in ARMS:
        for name in ("kb", "vb"):
            assert cache[arm][name] == cache["stock"][name]
            changed = {
                i
                for i, pair in enumerate(
                    zip(before[arm][name], cache[arm][name], strict=True)
                )
                if pair[0] != pair[1]
            }
            assert changed <= allowed
            assert (
                cache[arm][name][:64]
                == cache[arm][name][-64:]
                == bytes([spec.BYTE_GUARD]) * 64
            )
    for key in ("before_words", "words", "off_words", "off_before_words"):
        word_shape(state[key], case)
    expected = spec.expected_words(
        state["before_words"],
        cache["stock"]["vb"],
        slots,
        state["enabled"],
        case.kv_heads,
        strides,
        case.capacity,
    )
    assert state["words"] == expected
    assert state["off_words"] == state["off_before_words"]
    assert state["word_guards"] == {arm: [spec.WORD_GUARD] * 16 for arm in ARMS}
    for key in (
        "guards_exact",
        "source_V_unchanged",
        "Q_K_and_cache_bytes_equal_stock",
    ):
        assert state[key] is True
    hashes = {}
    for data_key, hash_key in (
        ("QKV_bytes", "QKV_sha256"),
        ("Q_out_bytes", "Q_out_sha256"),
        ("source_V_bytes", "source_V_sha256"),
    ):
        assert set(state[data_key]) == set(state[hash_key]) == set(ARMS)
        raw = {arm: byte_payload(root, state[data_key][arm]) for arm in ARMS}
        hashes[hash_key] = {arm: sha(raw[arm]) for arm in ARMS}
        assert hashes[hash_key] == state[hash_key]
        assert raw["stock"] == raw["off"] == raw["ordered"]
        if data_key == "QKV_bytes":
            width = (case.heads + 2 * case.kv_heads) * 64
            assert all(
                len(value) == case.rows * (width + 16) * 2 for value in raw.values()
            )
            assert all(
                value[t * (width + 16) * 2 + width * 2 : (t + 1) * (width + 16) * 2]
                == bytes.fromhex("003e") * 16
                for value in raw.values()
                for t in range(case.rows)
            )
        elif data_key == "Q_out_bytes":
            assert all(
                len(value) == case.tokens * case.heads * 64 * (1 if case.fp8_q else 2)
                for value in raw.values()
            )
        else:
            assert all(
                len(value) == case.rows * case.kv_heads * 64 * 2
                for value in raw.values()
            )
    assert hashes["source_V_sha256"] == state["output_V_sha256"]
    optional_files = set()
    if case.fp8_q:
        assert set(state["Q_base_bytes"]) == set(ARMS)
        for arm in ARMS:
            raw = byte_payload(root, state["Q_base_bytes"][arm])
            assert len(raw) == case.tokens * case.heads * 64 + 128
            assert raw[:64] == raw[-64:] == bytes([spec.BYTE_GUARD]) * 64
            assert raw[64:-64] == byte_payload(root, state["Q_out_bytes"][arm])
            optional_files.add(state["Q_base_bytes"][arm]["sha256"])
    else:
        assert state["Q_base_bytes"] is None
    return (
        optional_files
        | {
            record["sha256"]
            for key in ("cache_bytes", "before_cache_bytes")
            for arm in ARMS
            for record in state[key][arm].values()
        }
        | {
            state[key][arm]["sha256"]
            for key in ("QKV_bytes", "Q_out_bytes", "source_V_bytes")
            for arm in ARMS
        }
    )


def stream(assembly):
    rows = [
        line.strip()
        for line in assembly.splitlines()
        if re.match(r"\s+(?:s_|v_|ds_|global_|flat_|buffer_|scratch_)\w+\b", line)
    ]
    labels = {}
    for row in rows:
        for label in re.findall(r"\.LBB\w+", row):
            labels.setdefault(label, "block" + str(len(labels)))
    return [re.sub(r"\.LBB\w+", lambda m: labels[m[0]], row) for row in rows]


def check_native(root, case, entries, version):
    assert len(entries) == 3 and [entry["context"]["arm"] for entry in entries] == list(
        ARMS
    )
    native_files, streams, resources_by_arm = set(), {}, {}
    name = (
        "_fused_qk_rope_cache_tiled_kernel"
        if case.tiled
        else "_fused_qk_rope_reshape_and_cache_kernel"
    )
    grid = (
        [(case.tokens + case.block_t - 1) // case.block_t, case.heads // case.hb + 1]
        if case.tiled
        else [case.tokens * case.heads + case.extra_kv * case.kv_heads, 1, 1]
    )
    for entry in entries:
        arm = entry["context"]["arm"]
        assert entry["context"] == dict(
            arm=arm,
            label=case.label,
            grid=grid,
            tiled=case.tiled,
            warps=4 if case.tiled else 1,
            capacity=case.capacity,
            q_heads=case.heads,
            kv_heads=case.kv_heads,
            optional_fp8_Q=case.fp8_q,
            extra_KV_latent=bool(case.extra_kv),
        )
        assert entry["name"] == name + ("_certificate" if arm != "stock" else "")
        hashes = entry["payload_sha256"]
        assert set(hashes) == {
            "ttir",
            "ttgir",
            "llir",
            "amdgcn",
            "hsaco",
            "metadata.json",
        }
        assert sha(json.dumps(hashes, sort_keys=True).encode()) == entry["bundle"]
        payloads = {}
        for key, digest in hashes.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
            path = root / "native" / entry["bundle"] / (entry["name"] + "." + key)
            payloads[key] = path.read_bytes()
            assert sha(payloads[key]) == digest
            native_files.add(str(path.relative_to(root)))
        metadata = json.loads(payloads["metadata.json"])
        assert metadata["name"] == entry["name"] and metadata["arch"] == "gfx1250"
        assert metadata["backend_name"] == "hip" and metadata["warp_size"] == 32
        assert metadata["num_warps"] == (4 if case.tiled else 1)
        assert metadata["num_ctas"] == 1
        # The native launcher uses the installed backend's default: box 3.9
        # selects two stages; the explicit local 3.8 compile fixture uses one.
        assert metadata["num_stages"] == (2 if version == "3.9.0" else 1)
        assert metadata["triton_version"] == version
        assembly, llir = payloads["amdgcn"].decode(), payloads["llir"].decode()
        assert "gfx1250" in assembly and "define" in llir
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
        assert (
            resources["shared"] == metadata["shared"]
            and resources["scratch"] == metadata["global_scratch_size"]
        )
        for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
            assert resources[key] == int(
                re.search(r"\." + key + r":\s*(\d+)", assembly)[1]
            )
        assert resources["private"] == int(
            re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly)[1]
        )
        assert (
            resources["private"]
            == resources["scratch"]
            == resources["vgpr_spill_count"]
            == 0
        )
        # Inherited BT16 SGPR spills are recorded, never hidden or treated as a win.
        ops = re.findall(r"^\s+(\w*atomic\w*)\b", assembly, re.M)
        assert ops == entry["atomic_ops"]
        atomic = [line for line in llir.splitlines() if "atomicrmw " in line]
        if arm == "ordered":
            count = 1 if case.tiled else 2
            if case.tiled and version == "3.9.0":
                # Box 3.9 lowers tiled accesses to buffer intrinsics with
                # separate agent fences, rather than LLVM atomicrmw.
                assert not atomic
                calls = re.findall(
                    r"^.*call i64 @llvm\.amdgcn\.raw\.ptr\.buffer\.atomic\.(and|or)\.i64\(.*$",
                    llir,
                    re.M,
                )
                assert calls == ["and", "or"]
                fences = re.findall(
                    r'^.*fence syncscope\("agent"\) (acquire|release),.*$',
                    llir,
                    re.M,
                )
                assert fences == ["acquire", "release"]
                assert (
                    llir.index("call i64 @llvm.amdgcn.raw.ptr.buffer.atomic.and.i64(")
                    < llir.index('fence syncscope("agent") acquire,')
                    < llir.index('fence syncscope("agent") release,')
                    < llir.index("call i64 @llvm.amdgcn.raw.ptr.buffer.atomic.or.i64(")
                )
                ttgir = payloads["ttgir"].decode()
                operations = re.findall(
                    r"^.*amdg\.buffer_atomic_rmw (and, acquire|or, release), gpu,.*%certificate_words_ptr.*$",
                    ttgir,
                    re.M,
                )
                assert operations == ["and, acquire", "or, release"]
                store = re.search(
                    r"^.*amdg\.buffer_store .*%value_cache_ptr.*$", ttgir, re.M
                )
                assert store is not None
                assert (
                    ttgir.index("amdg.buffer_atomic_rmw and, acquire, gpu,")
                    < store.start()
                    < ttgir.index("amdg.buffer_atomic_rmw or, release, gpu,")
                )
            else:
                assert len(atomic) == 2 * count
                assert (
                    sum(
                        'syncscope("agent")' in line
                        and "atomicrmw and " in line
                        and " acquire," in line
                        for line in atomic
                    )
                    == count
                )
                assert (
                    sum(
                        'syncscope("agent")' in line
                        and "atomicrmw or " in line
                        and " release," in line
                        for line in atomic
                    )
                    == count
                )
            assert sum(op.endswith("and_b64") for op in ops) == count
            assert sum(op.endswith("or_b64") for op in ops) == count
            assert len(ops) == 2 * count
            assert len(re.findall(r"global_inv\s+scope:SCOPE_DEV", assembly)) == count
            assert len(re.findall(r"global_wb\s+scope:SCOPE_DEV", assembly)) == count
        else:
            assert not ops and not atomic
        streams[arm] = stream(assembly)
        resources_by_arm[arm] = resources
    assert (
        streams["stock"] == streams["off"]
    ), "certificate-off instruction operands changed"
    assert resources_by_arm["stock"] == resources_by_arm["off"]
    return native_files


def check_packet(root, packet, phase, sources, native=True):
    assert packet["brief"] == "v1 + Amendment1" and packet["phase"] == phase
    assert packet["completed"] is packet["GPU_executed"] is True
    for key in (
        "production_certificate_exists",
        "concurrent_visibility_proved",
        "energy_measured",
        "nomination_allowed",
    ):
        assert packet[key] is False
    assert (
        packet["triton"] == "3.9.0" and packet["stock_source_sha256"] == spec.STOCK_SHA
    )
    assert packet["sources"] == sources
    cases = spec.CASES[:1] if phase == "first" else spec.CASES
    assert [row["case"] for row in packet["cases"]] == [case.record() for case in cases]
    byte_files, native_files = set(), set()
    for case, row in zip(cases, packet["cases"], strict=True):
        assert row["cache_strides"] == list(
            spec.layout(case.capacity, case.kv_heads, case.strided)[0]
        )
        assert [(s["step"], s["path"]) for s in row["states"]] == list(
            itertools.product(range(3), ("eager", "captured_replay"))
        )
        for index, state in enumerate(row["states"]):
            if index:
                previous = row["states"][index - 1]
                assert state["before_words"] == previous["words"]
                assert state["off_before_words"] == previous["off_words"]
                assert state["before_cache_bytes"] == previous["cache_bytes"]
            byte_files |= check_state(root, case, state)
        assert any(s["before_words"] != s["words"] for s in row["states"])
        assert (
            row["states"][2]["source_V_sha256"] != row["states"][0]["source_V_sha256"]
        )
        assert (
            row["states"][4]["source_V_sha256"] != row["states"][2]["source_V_sha256"]
        )
        if native:
            native_files |= check_native(root, case, row["native"], packet["triton"])
    return byte_files, native_files


def check_cpu_xml(path):
    rows = ET.parse(path).findall(".//testcase")
    expected = {
        f"test_fixture_destinations_and_byte_bounds[{case.label}]"
        for case in spec.CASES
    }
    expected |= {
        f"test_all_stored_e4m3_codes_against_torch[{code}]" for code in range(256)
    }
    expected |= {
        f"test_nonfinite_overwrite_invalidate_then_publish[{bit}-{head}]"
        for bit, head in itertools.product((0, 1, 31, 32, 62, 63), range(8))
    }
    expected |= {
        f"test_prelaunch_rejects_bad_mappings[slots{i}-{capacity}]"
        for i, capacity in enumerate((128, 128, 128, 128, 0, 65, 128.0, 128, 128))
    }
    expected |= {f"test_private_fixture_shape_guard[changes{i}]" for i in range(9)}
    expected |= {
        "test_sink_aliases_are_unknown_and_negative_slots_are_masked",
        "test_complete_native_bodies_restore_pinned_B12",
    }
    assert len(rows) == len(expected) == 339
    assert len({row.attrib["name"] for row in rows}) == len(rows)
    assert {row.attrib["name"] for row in rows} == expected
    assert {row.attrib["classname"] for row in rows} == {
        "sglang.kernels.ops.attention._v_certificate_bench.test_cpu"
    }
    assert not any(
        row.find(tag) is not None
        for row in rows
        for tag in ("error", "failure", "skipped")
    )
    return dict(tests=len(expected), sha256=sha(path.read_bytes()))


def review(root, source_root, aiter_pin, sglang_pin, runner_sha256):
    identity = json.loads((root / "runtime_identity.json").read_text())
    assert identity["brief"] == "v1 + Amendment1"
    assert identity["aiter_head"] == aiter_pin and identity["sglang_head"] == sglang_pin
    assert identity["runner_sha256"] == runner_sha256
    assert sha((root / "REQ_codexA_40.run.sh").read_bytes()) == runner_sha256
    assert identity["triton"] == "3.9.0" and identity["device_count"] == 1
    assert identity["arch"] == "gfx1250" and identity["twin_busy"] == "0"
    sources = {p.name: sha(p.read_bytes()) for p in source_root.glob("*.py")}
    assert sources == identity["sources"]
    assert sha(spec.STOCK_PATH.read_bytes()) == spec.STOCK_SHA
    byte_files, native_files = set(), set()
    for phase in ("first", "full"):
        packet = json.loads((root / (phase + ".json")).read_text())
        b, n = check_packet(root, packet, phase, sources)
        byte_files |= b
        native_files |= n
    assert {p.stem for p in (root / "bytes").glob("*.bin")} == byte_files
    assert {
        str(p.relative_to(root)) for p in (root / "native").rglob("*") if p.is_file()
    } == native_files
    return dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        cases=16,
        states=96,
        native_launches=48,
        payloads=len(native_files),
        byte_payloads=len(byte_files),
        CPU=check_cpu_xml(root / "cpu.xml"),
        identity=identity,
        production_certificate_exists=False,
        concurrent_visibility_proved=False,
        energy_measured=False,
        nomination_allowed=False,
        reader_sha256=sha(Path(__file__).read_bytes()),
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
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("FUSED_WRITER_UNIT_COMPLETE")


if __name__ == "__main__":
    main()
