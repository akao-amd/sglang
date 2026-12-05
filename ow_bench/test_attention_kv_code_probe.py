"""BRIEF v1 + Amendment1: bounds, byte provenance and lifecycle of KV probe."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "python/sglang/srt/layers/attention/aiter_kv_code_probe.py"
SPEC = importlib.util.spec_from_file_location("codexA_kv_code_probe_test", MODULE)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            dict(
                num_hidden_layers=36,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
                layer_types=["sliding_attention", "full_attention"] * 18,
            )
        )
    )
    return path


def fixture(tmp_path, device="cpu"):
    probe = PROBE.KVCodeProbe(tmp_path / "out", config(tmp_path))
    total = 512 * 64 * 4 * 64
    data = torch.from_numpy(np.tile(np.arange(256, dtype=np.uint8), total // 256))
    key = data.reshape(512, 64, 4, 64).to(device).view(torch.float8_e4m3fn)
    value = (
        torch.bitwise_xor(data, 0x5A)
        .reshape_as(key)
        .to(device)
        .view(torch.float8_e4m3fn)
    )
    table = torch.arange(512, dtype=torch.int32, device=device).reshape(1, -1)
    arguments = dict(
        rank=0,
        layer_id=1,
        key=key,
        value=value,
        table=table,
        lengths=[24065],
        k_scale=torch.tensor([1.0], device=device),
        v_scale=torch.tensor([0.25], device=device),
        capturing=False,
    )
    return probe, arguments


@pytest.mark.parametrize("stream", ("all_codes", "zero_codes", "three_exponents"))
def test_serial_format_accounting(stream):
    if stream == "all_codes":
        data = np.tile(np.arange(256, dtype=np.uint8), 16)
    elif stream == "zero_codes":
        data = np.zeros(4096, dtype=np.uint8)
    else:
        data = np.tile(np.array([0x20, 0x28, 0x30, 0x21], dtype=np.uint8), 1024)
    row = PROBE.code_summary(data)
    assert sum(row["histogram"]) == len(data)
    assert row["nan_codes"] == np.count_nonzero((data == 127) | (data == 255))
    for g in row["geometries"]:
        size, blocks = g["block_values"], g["blocks"]
        assert blocks * size == len(data)
        assert sum(g["exception_counts"]) == blocks
        assert g["offset_table_bytes"] == 4 * (blocks + 1)
        assert g["compressed_blocks"] + g["raw_blocks"] == blocks
        if stream == "all_codes":
            assert g["raw_blocks"] == blocks
            assert g["serialized_payload_bytes"] == (1 + size) * blocks
        else:
            assert g["raw_blocks"] == 0
            assert g["exception_counts"][0] == blocks
            assert g["serialized_payload_bytes"] == (5 + size * 3 // 4) * blocks
        assert (
            g["dense_bytes"] == g["serialized_payload_bytes"] + g["offset_table_bytes"]
        )
        assert all(
            n >= g["dense_bytes"] for n in g["independently_aligned_bytes"].values()
        )


@pytest.mark.parametrize("length", (8192, 8193, 8255, 24000, 24065, 32768))
def test_plan_only_complete_live_pages(length):
    table = np.arange(512, dtype=np.int32).reshape(1, -1)
    table[0, length // 64 :] = -1
    plan = PROBE.page_sample_plan([length], table, 512, 8192)
    assert plan["token_end"] <= length
    assert plan["token_end"] - plan["token_begin"] == 4096
    assert plan["token_end"] % 64 == 0
    assert plan["excluded_partial_tail"] == length % 64
    assert plan["physical_pages"] == list(range(length // 64 - 64, length // 64))


def test_plan_uses_real_rows_and_longest_context():
    table = np.tile(np.arange(512, dtype=np.int32), (4, 1))
    table[2:] = -1
    plan = PROBE.page_sample_plan([8192, 24065], table, 512, 24000)
    assert plan["sequence_index"] == 1
    assert PROBE.page_sample_plan([8191], table, 512, 8192) is None


@pytest.mark.parametrize(
    "fault", ("negative", "past_end", "duplicate", "short_table", "missing_rows")
)
def test_plan_bad_addresses_reject_before_gather(fault):
    table = np.arange(512, dtype=np.int32).reshape(1, -1)
    lengths = [8192]
    if fault == "negative":
        table[0, 127] = -1
    elif fault == "past_end":
        table[0, 127] = 512
    elif fault == "duplicate":
        table[0, 127] = table[0, 126]
    elif fault == "short_table":
        table = table[:, :127]
    elif fault == "missing_rows":
        lengths = [0, 8192]
    with pytest.raises(AssertionError):
        PROBE.page_sample_plan(lengths, table, 512, 8192)


@pytest.mark.parametrize("reason", ("capture", "decode", "sliding", "short"))
def test_skipped_calls_touch_no_cache_or_scales(tmp_path, reason):
    probe = PROBE.KVCodeProbe(tmp_path / "out", config(tmp_path))
    args = dict(
        rank=0,
        layer_id=1,
        key=object(),
        value=object(),
        table=object(),
        lengths=[24065],
        k_scale=object(),
        v_scale=object(),
        capturing=False,
    )
    if reason == "capture":
        args["capturing"] = True
    elif reason == "decode":
        args["prefill"] = False
    elif reason == "sliding":
        args["layer_id"] = 0
    elif reason == "short":
        args["lengths"] = [8191]
    probe.observe(**args)
    assert not probe.done and not list(probe.root.iterdir())


@pytest.mark.parametrize("fault", ("dtype", "stride", "rank", "scale", "page"))
def test_prelaunch_guards(tmp_path, monkeypatch, fault):
    probe, args = fixture(tmp_path)
    if fault == "dtype":
        args["key"] = args["key"].view(torch.uint8)
    elif fault == "stride":
        args["key"] = args["key"].transpose(1, 2)
    elif fault == "rank":
        args["rank"] = 2
    elif fault == "scale":
        args["v_scale"] = torch.tensor([float("nan")])
    elif fault == "page":
        args["table"][0, 375] = -1

    def fail_gather(*a, **k):
        raise AssertionError("gather was reached")

    monkeypatch.setattr(torch, "index_select", fail_gather)
    with pytest.raises(AssertionError) as error:
        probe.observe(**args)
    assert "gather was reached" not in str(error.value)
    assert not probe.done and not list(probe.root.iterdir())


def check_record_bytes(probe, args):
    key_before = args["key"].view(torch.uint8).clone()
    value_before = args["value"].view(torch.uint8).clone()
    probe.observe(**args)
    assert torch.equal(args["key"].view(torch.uint8), key_before)
    assert torch.equal(args["value"].view(torch.uint8), value_before)
    path = probe.root / f"kv_codes_tp{args['rank']}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2 and {r["threshold"] for r in rows} == {8192, 24000}
    ids = rows[0]["selection"]["physical_pages"]
    for name, cache in (("k", key_before), ("v", value_before)):
        selected = torch.stack([cache[p].cpu() for p in ids]).numpy()
        for head, result in enumerate(rows[0]["tensors"][name]):
            data = selected[:, :, head, :].ravel()
            assert result["histogram"] == np.bincount(data, minlength=256).tolist()
            assert result["bytes"] == 64 * 64 * 64
    saved = path.read_bytes()
    # A second call cannot retain/gather or append completed samples.
    args.update(key=object(), value=object(), k_scale=object(), v_scale=object())
    probe.observe(**args)
    assert path.read_bytes() == saved


def test_cpu_byte_read_and_idempotence(tmp_path):
    check_record_bytes(*fixture(tmp_path))


@pytest.mark.parametrize("enabled", (False, True))
def test_actual_backend_hook_preserves_return(enabled):
    tree = ast.parse(
        (ROOT / "python/sglang/srt/layers/attention/aiter_backend.py").read_text()
    )
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "AiterAttnBackend"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_forward_extend_unified"
    )
    call, returned = fn.body[-2:]
    assert ast.unparse(call.test) == "record_full_kv_codes is not None"
    assert isinstance(returned, ast.Return)
    args = [
        "self",
        "layer",
        "forward_batch",
        "k_paged",
        "v_paged",
        "pt",
        "k_descale",
        "v_descale",
        "o",
    ]
    wrapper = ast.parse("def hook(" + ",".join(args) + "): pass").body[0]
    wrapper.body = [call, returned]
    state, calls = {}, []
    state["record_full_kv_codes"] = (lambda *a: calls.append(a)) if enabled else None
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
            "actual backend hook",
            "exec",
        ),
        state,
    )
    output = torch.arange(2 * 32 * 64, dtype=torch.float32).reshape(2, 32, 64)
    layer = NS(tp_q_head_num=32, v_head_dim=64)
    values = [object(), layer] + [object() for _ in range(6)] + [output]
    returned = state["hook"](*values)
    assert returned.data_ptr() == output.data_ptr() and returned.shape == (2, 2048)
    assert torch.equal(returned, output.reshape(2, 2048))
    assert len(calls) == int(enabled)
    if enabled:
        assert all(a is b for a, b in zip(calls[0], values[:-1]))


@pytest.mark.parametrize(
    "kind", ("capturing", "decode", "speculative", "sliding", "warmup", "full")
)
def test_actual_entry_guards_and_argument_routing(monkeypatch, kind):
    seen = []
    observer = NS(observe=lambda **kwargs: seen.append(kwargs))
    monkeypatch.setattr(PROBE, "_PROBE", observer)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: kind == "capturing"
    )
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: NS(attn_tp_size=2, attn_tp_rank=1)
    runtime.get_exec = lambda: NS(
        graph=NS(cuda_graph_config=NS(prefill=NS(backend="disabled")))
    )
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    batch = NS(
        forward_mode=NS(name="DECODE" if kind == "decode" else "EXTEND"),
        spec_info=object() if kind == "speculative" else None,
        seq_lens_cpu=torch.tensor([24065]),
        req_pool_indices_cpu=None if kind == "warmup" else torch.tensor([7]),
    )
    layer = NS(layer_id=1, sliding_window_size=2047 if kind == "sliding" else -1)
    args = [object(), layer, batch] + [object() for _ in range(5)]
    PROBE.record_full_kv_codes(*args)
    assert len(seen) == int(kind == "full")
    if seen:
        assert seen[0]["rank"] == 1 and seen[0]["layer_id"] == 1
        assert seen[0]["lengths"] == [24065] and seen[0]["capturing"] is False
        assert all(
            seen[0][name] is value
            for name, value in zip(
                ("key", "value", "table", "k_scale", "v_scale"), args[3:]
            )
        )


@pytest.mark.parametrize("marker", ("missing", "none"))
def test_warmup_skips_initialization_and_all_cache_access(monkeypatch, marker):
    # The returned failure occurred on the 16384-token eager capture warmup.
    table = np.zeros((1, 256), dtype=np.int32)
    with pytest.raises(AssertionError, match="Aliased full-page sample"):
        PROBE.page_sample_plan([16384], table, 512, 8192)
    monkeypatch.setattr(PROBE, "_PROBE", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def forbidden(*a, **k):
        raise AssertionError("warmup touched initialization, KV or scale")

    monkeypatch.setattr(PROBE, "KVCodeProbe", forbidden)
    monkeypatch.setattr(torch, "index_select", forbidden)
    batch = NS(forward_mode=NS(name="EXTEND"), spec_info=None)
    if marker == "none":
        batch.req_pool_indices_cpu = None
    PROBE.record_full_kv_codes(
        object(),
        NS(layer_id=1, sliding_window_size=-1),
        batch,
        object(),
        object(),
        object(),
        object(),
        object(),
    )
    assert PROBE._PROBE is None


@pytest.mark.parametrize("graph_backend", ("breakable", "full"))
def test_live_graph_misconfiguration_rejects_before_initialization(
    monkeypatch, graph_backend
):
    monkeypatch.setattr(PROBE, "_PROBE", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: NS(attn_tp_size=2, attn_tp_rank=1)
    runtime.get_exec = lambda: NS(
        graph=NS(cuda_graph_config=NS(prefill=NS(backend=graph_backend)))
    )
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    batch = NS(
        forward_mode=NS(name="EXTEND"),
        spec_info=None,
        req_pool_indices_cpu=torch.tensor([7]),
        seq_lens_cpu=torch.tensor([16384]),
    )
    with pytest.raises(
        AssertionError, match="resolved --cuda-graph-backend-prefill=disabled"
    ):
        PROBE.record_full_kv_codes(
            object(),
            NS(layer_id=1, sliding_window_size=-1),
            batch,
            object(),
            object(),
            object(),
            object(),
            object(),
        )
    assert PROBE._PROBE is None


def test_actual_dummy_and_live_request_marker_contract():
    runner = ast.parse(
        (
            ROOT
            / "python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"
        ).read_text()
    )
    prepare = next(
        n
        for n in ast.walk(runner)
        if isinstance(n, ast.FunctionDef) and n.name == "capture_prepare"
    )
    call = next(
        n
        for n in ast.walk(prepare)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "ForwardBatch"
    )
    assert "req_pool_indices_cpu" not in {k.arg for k in call.keywords}
    fields = ast.parse(
        (ROOT / "python/sglang/srt/model_executor/forward_batch_info.py").read_text()
    )
    cls = next(
        n
        for n in fields.body
        if isinstance(n, ast.ClassDef) and n.name == "ForwardBatch"
    )
    marker = next(
        n
        for n in cls.body
        if isinstance(n, ast.AnnAssign)
        and ast.unparse(n.target) == "req_pool_indices_cpu"
    )
    assert ast.literal_eval(marker.value) is None
    real = next(
        n
        for n in ast.walk(fields)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "cls"
        and any(k.arg == "req_pool_indices_cpu" for k in n.keywords)
    )
    keyword = next(k for k in real.keywords if k.arg == "req_pool_indices_cpu")
    assert "getattr(batch, 'req_pool_indices_cpu', None)" in ast.unparse(keyword.value)
    assert "batch.forward_mode.is_extend_without_speculative()" in ast.unparse(
        keyword.value
    )
    model = ast.parse(
        (ROOT / "python/sglang/srt/model_executor/model_runner.py").read_text()
    )
    dummy = next(
        n
        for n in ast.walk(model)
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_dummy_forward_batch"
    )
    assert "req_pool_indices_cpu" not in ast.unparse(dummy)


def test_completion_requires_every_layer_and_threshold(tmp_path, monkeypatch):
    probe, args = fixture(tmp_path)
    # This test isolates bookkeeping; the preceding test checks byte contents.
    monkeypatch.setattr(PROBE, "code_summary", lambda head: dict(bytes=len(head)))
    for layer in probe.full_layers[:-1]:
        probe.observe(**dict(args, layer_id=layer))
    path = probe.root / "kv_codes_tp0.jsonl"
    assert all(
        json.loads(line)["kind"] == "kv_code_sample"
        for line in path.read_text().splitlines()
    )
    probe.observe(**dict(args, layer_id=probe.full_layers[-1], lengths=[8192]))
    assert 0 not in probe.completed
    probe.observe(**dict(args, layer_id=probe.full_layers[-1]))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 37 and records[-1]["kind"] == "kv_code_complete"
    assert records[-1]["sample_records"] == 36
    assert len(probe.done) == 36 and probe.completed == {0}
    assert {(r["layer_id"], r["threshold"]) for r in records[:-1]} == {
        (layer, t) for layer in probe.full_layers for t in PROBE.THRESHOLDS
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU required")
def test_native_byte_read_and_idempotence(tmp_path):
    check_record_bytes(*fixture(tmp_path, "cuda"))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="controller model config required"
)
def test_native_model_config_contract(tmp_path):
    probe = PROBE.KVCodeProbe(
        tmp_path / "model_config_probe",
        "/model/gpt-oss-120b-w-mxfp4-a-fp8/config.json",
    )
    assert len(probe.full_layers) == 18
    assert not probe.done and not probe.completed
