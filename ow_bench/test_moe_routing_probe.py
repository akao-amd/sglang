# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""CPU collection defects and optional native read/capture checks."""

from copy import deepcopy
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
from types import ModuleType
import subprocess
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "result", ROOT / "ow_bench/moe_routing_probe_result.py"
)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
probe = reader.probe
PINS = dict(
    sglang_pin="a" * 40,
    aiter_pin="b" * 40,
    probe_sha256="c" * 64,
    frontend_sha256="d" * 64,
)


def counts():
    values = [6] * 32 + [5] * 96
    prefix = [0]
    for value in values:
        prefix.append(prefix[-1] + value)
    return values, prefix


def context(sample):
    return dict(
        batch_size=168,
        forward_mode="decode",
        min_context=32768 + sample,
        max_context=32768 + sample,
        pass_key=probe.digest(dict(sample=sample)),
    )


@pytest.fixture
def packet(tmp_path):
    values, prefix = counts()
    manifest = dict(
        status="collecting",
        config_sha256="e" * 64,
        probe_sha256=PINS["probe_sha256"],
        frontend_sha256=PINS["frontend_sha256"],
        sglang_head=PINS["sglang_pin"],
        aiter_head=PINS["aiter_pin"],
        arch="gfx1250",
        tp_size=2,
        ep_size=1,
        decode_backend="disabled",
        prefill_backend="disabled",
        source="existing_aiter_routing_histogram",
        samples=20,
        layers=36,
        experts=128,
        batch_size=168,
    )
    result = {}
    for rank in (0, 1):
        collector = probe.Collector(tmp_path, rank, manifest)
        for sample in range(20):
            for layer in range(36):
                collector.add(
                    1000 + layer + rank * 1000, context(sample), values, prefix
                )
        assert collector.finished and not collector.pending
        result[rank] = [
            json.loads(line) for line in collector.path.read_text().splitlines()
        ]
    return result


def test_complete_packet(packet):
    result = reader.validate(packet, **PINS)
    assert result["histogram_records"] == 1440 and result["exact_tp_joins"] == 720
    assert result["metrics"]["active_experts"]["median"] == 128
    assert result["optimization_nominated"] is False


EDITS = {
    "missing_rank": lambda r: r.pop(1),
    "truncated": lambda r: r[0].pop(),
    "duplicate_layer": lambda r: r[0][2].update(layer=0),
    "duplicate_pass": lambda r: r[0][-1]["pass_keys"].__setitem__(
        1, r[0][-1]["pass_keys"][0]
    ),
    "wrong_sg_pin": lambda r: r[0][0].update(sglang_head="f" * 40),
    "wrong_aiter_pin": lambda r: r[0][0].update(aiter_head="f" * 40),
    "wrong_probe_hash": lambda r: r[0][0].update(probe_sha256="f" * 64),
    "wrong_frontend_hash": lambda r: r[0][0].update(frontend_sha256="f" * 64),
    "wrong_config_hash": lambda r: r[0][0].update(config_sha256="f" * 64),
    "graph_enabled": lambda r: r[0][0].update(decode_backend="full"),
    "wrong_counts": lambda r: r[0][1]["counts"].__setitem__(0, 7),
    "wrong_offsets": lambda r: r[0][1]["raw_offsets"].__setitem__(10, 100),
    "wrong_metrics": lambda r: r[0][1]["metrics"].update(active_experts=1),
    "context_mismatch": lambda r: r[1][1]["context"].update(max_context=40000),
    "symmetric_layer_context_mismatch": lambda r: [
        r[rank][2]["context"].update(max_context=40000) for rank in (0, 1)
    ],
    "weight_changed": lambda r: r[0][37].update(weight_address=100000),
    "integer_bool": lambda r: r[0][1]["counts"].__setitem__(0, True),
}


@pytest.mark.parametrize("defect", tuple(EDITS))
def test_packet_rejects(packet, defect):
    rows = deepcopy(packet)
    EDITS[defect](rows)
    with pytest.raises((AssertionError, KeyError)):
        reader.validate(rows, **PINS)


def test_rank_histogram_mismatch(packet):
    row = packet[1][1]
    row["counts"][0] += 1
    row["counts"][1] -= 1
    prefix = [0]
    for value in row["counts"]:
        prefix.append(prefix[-1] + value)
    row["raw_offsets"] = prefix
    row["metrics"] = probe.histogram_metrics(row["counts"], prefix)
    with pytest.raises(AssertionError, match="TP router"):
        reader.validate(packet, **PINS)


@pytest.mark.parametrize(
    "defect",
    (
        "duplicate_layer",
        "incomplete_pass",
        "changed_context",
        "duplicate_complete",
        "existing_output",
    ),
)
def test_collector_rejects(tmp_path, defect):
    collector = probe.Collector(tmp_path, 0, {})
    values, prefix = counts()
    collector.add(1000, context(0), values, prefix)
    with pytest.raises((AssertionError, FileExistsError)):
        if defect == "duplicate_layer":
            collector.add(1000, context(0), values, prefix)
        elif defect == "incomplete_pass":
            collector.add(1001, context(1), values, prefix)
        elif defect == "changed_context":
            collector.add(1001, context(0) | dict(max_context=40000), values, prefix)
        elif defect == "existing_output":
            probe.Collector(tmp_path, 0, {})
        else:
            for layer in range(1, 36):
                collector.add(1000 + layer, context(0), values, prefix)
            collector.add(1000, context(0), values, prefix)


@pytest.mark.parametrize(
    "kind",
    (
        "live",
        "no_batch",
        "prefill",
        "no_mirror",
        "small",
        "short",
        "alias",
        "device",
        "length",
    ),
)
def test_host_scope(kind):
    batch = NS(
        forward_mode=NS(is_decode=lambda: kind != "prefill"),
        batch_size=168,
        req_pool_indices_cpu=torch.arange(168, device="cpu"),
        seq_lens_cpu=torch.full((168,), 32768, dtype=torch.int64, device="cpu"),
    )
    if kind == "no_batch":
        batch = None
    elif kind == "no_mirror":
        batch.req_pool_indices_cpu = None
    elif kind == "small":
        batch.batch_size = 44
    elif kind == "short":
        batch.seq_lens_cpu.fill_(20000)
    elif kind == "alias":
        batch.req_pool_indices_cpu.zero_()
    elif kind == "device":
        batch.req_pool_indices_cpu = torch.empty(
            (168,), dtype=torch.int64, device="meta"
        )
    elif kind == "length":
        batch.seq_lens_cpu = batch.seq_lens_cpu[:167]
    if kind in ("alias", "device", "length"):
        with pytest.raises(AssertionError):
            probe.host_context(batch)
    else:
        result = probe.host_context(batch)
        assert (result is not None) is (kind == "live")


@pytest.mark.parametrize(
    "case", ("live", "warmup", "capture", "backend", "retained_flags", "finished")
)
def test_actual_observe_host_logic(tmp_path, monkeypatch, case):
    values, prefix = counts()
    batch = NS(
        forward_mode=NS(is_decode=lambda: True),
        batch_size=168,
        req_pool_indices_cpu=torch.arange(168, device="cpu"),
        seq_lens_cpu=torch.full((168,), 32768, dtype=torch.int64, device="cpu"),
    )
    batch.moe_routing_probe_context = probe.host_context(batch)
    batch.req_pool_indices_cpu = None
    modules = {}
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.runner_utils",
        "sglang.srt.model_executor.cuda_graph_config",
        "sglang.srt.runtime_context",
    ):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["sglang.srt.model_executor.runner_utils"].capture_mode = NS(
        is_capture_mode=case == "capture"
    )
    modules["sglang.srt.model_executor.cuda_graph_config"].check_cuda_graph_backend = (
        lambda *a: case != "backend"
    )
    modules["sglang.srt.runtime_context"].get_forward = lambda: NS(
        forward_batch=None if case == "warmup" else batch
    )
    modules["sglang.srt.runtime_context"].get_parallel = lambda: NS(
        tp_size=2, moe_ep_size=1, tp_rank=0
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    collector = probe.Collector(tmp_path, 0, {})
    collector.finished = case == "finished"
    monkeypatch.setattr(probe, "_collector", collector)
    histogram = torch.tensor(values, dtype=torch.int32, device="cpu")
    offsets = torch.tensor(prefix, dtype=torch.int32, device="cpu")
    routing = NS(block_m=16, expt_hist=histogram, expt_data=NS(token_offs_raw=offsets))
    hidden = torch.empty((168, 2880), dtype=torch.bfloat16, device="cpu")
    logits = torch.empty((168, 128), dtype=torch.bfloat16, device="cpu")
    weights = torch.empty((128, 1), dtype=torch.uint8, device="cpu")
    kwargs = dict(
        topk=4,
        expert_map=None,
        dispatched=None,
        preshuffled=True,
        backend="gluon",
        swizzle_mx_scale="GFX1250_SCALE",
        intermediate_size=1440,
        retained_flags=(True, True, True, case != "retained_flags", False),
    )
    if case in ("backend", "retained_flags"):
        with pytest.raises(AssertionError):
            probe.observe(str(tmp_path), routing, hidden, logits, weights, **kwargs)
    else:
        probe.observe(str(tmp_path), routing, hidden, logits, weights, **kwargs)
        assert bool(collector.pending) is (case == "live")
    assert histogram.tolist() == values and offsets.tolist() == prefix


def constructor_handoff(batch, enabled, monkeypatch):
    """Execute the actual constructor fields and diagnostic handoff AST."""
    relative = "python/sglang/srt/model_executor/forward_batch_info.py"
    tree = ast.parse((ROOT / relative).read_text())
    cls = next(
        x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "ForwardBatch"
    )
    init = next(
        x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "init_new"
    )
    constructor = deepcopy(
        next(
            x
            for x in init.body
            if isinstance(x, ast.Assign)
            and isinstance(x.value, ast.Call)
            and ast.unparse(x.targets[0]) == "ret"
        )
    )
    retained = {"forward_mode", "batch_size", "seq_lens_cpu", "req_pool_indices_cpu"}
    constructor.value.keywords = [
        kw for kw in constructor.value.keywords if kw.arg in retained
    ]
    assert {kw.arg for kw in constructor.value.keywords} == retained
    seq_assignment = next(
        x
        for x in init.body
        if isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "seq_lens_cpu"
    )
    handoff = next(
        x
        for x in init.body
        if isinstance(x, ast.If)
        and ast.unparse(x.test) == "envs.SGLANG_GFX1250_MOE_ROUTING_PROBE_OUT.get()"
    )
    module_name = "sglang.srt.layers.moe.fused_moe_triton.routing_histogram_probe"
    monkeypatch.setitem(sys.modules, module_name, probe)
    scope = dict(
        batch=batch,
        cls=NS,
        envs=NS(SGLANG_GFX1250_MOE_ROUTING_PROBE_OUT=NS(get=lambda: enabled)),
    )
    module = ast.Module(body=[seq_assignment, constructor, handoff], type_ignores=[])
    exec(compile(module, str(ROOT / relative), "exec"), scope)
    return scope["ret"]


@pytest.mark.parametrize(
    "case",
    (
        "live",
        "no_mirror",
        "warmup",
        "capture",
        "off",
        "small",
        "short",
        "prefill",
        "spec_info",
        "spec_algorithm",
        "alias",
        "length",
    ),
)
def test_real_constructor_handoff_and_observer(tmp_path, monkeypatch, case):
    size = 44 if case == "small" else 168
    scheduler = NS(
        forward_mode=NS(
            is_decode=lambda: case != "prefill",
            is_extend_without_speculative=lambda: case == "prefill",
        ),
        seq_lens=torch.full((size,), 32768, dtype=torch.int64),
        req_pool_indices_cpu=torch.arange(size),
        seq_lens_cpu=torch.full((size,), 32768, dtype=torch.int64),
        spec_info=object() if case == "spec_info" else None,
        spec_algorithm=NS(is_none=lambda: case != "spec_algorithm"),
    )
    if case == "no_mirror":
        scheduler.req_pool_indices_cpu = None
    elif case == "short":
        scheduler.seq_lens_cpu.fill_(20000)
    elif case == "alias":
        scheduler.req_pool_indices_cpu.zero_()
    elif case == "length":
        scheduler.seq_lens_cpu = scheduler.seq_lens_cpu[:167]
    if case in ("alias", "length"):
        with pytest.raises(AssertionError):
            constructor_handoff(scheduler, True, monkeypatch)
        return
    batch = constructor_handoff(scheduler, case != "off", monkeypatch)
    # The ordinary backend field stays absent on decode, even with probe enabled.
    if case != "prefill":
        assert batch.req_pool_indices_cpu is None
    snapshot = getattr(batch, "moe_routing_probe_context", None)
    assert (snapshot is not None) is (case in ("live", "warmup", "capture"))
    if snapshot is not None:
        assert all(type(x) in (int, str) for x in snapshot.values())
        original = deepcopy(snapshot)
        scheduler.req_pool_indices_cpu.add_(1000)
        scheduler.seq_lens_cpu.add_(1000)
        assert snapshot == original
    modules = {}
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.runner_utils",
        "sglang.srt.model_executor.cuda_graph_config",
        "sglang.srt.runtime_context",
    ):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["sglang.srt.model_executor.runner_utils"].capture_mode = NS(
        is_capture_mode=case == "capture"
    )
    modules["sglang.srt.model_executor.cuda_graph_config"].check_cuda_graph_backend = (
        lambda *a: True
    )
    modules["sglang.srt.runtime_context"].get_forward = lambda: NS(
        forward_batch=None if case == "warmup" else batch
    )
    modules["sglang.srt.runtime_context"].get_parallel = lambda: NS(
        tp_size=2, moe_ep_size=1, tp_rank=0
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    collector = probe.Collector(tmp_path, 0, {})
    monkeypatch.setattr(probe, "_collector", collector)
    values, prefix = counts()
    histogram = torch.tensor(values, dtype=torch.int32)
    offsets = torch.tensor(prefix, dtype=torch.int32)
    routing = NS(block_m=16, expt_hist=histogram, expt_data=NS(token_offs_raw=offsets))
    hidden = torch.empty((168, 2880), dtype=torch.bfloat16)
    logits = torch.empty((168, 128), dtype=torch.bfloat16)
    weights = torch.empty((128, 1), dtype=torch.uint8)
    probe.observe(
        str(tmp_path),
        routing,
        hidden,
        logits,
        weights,
        topk=4,
        expert_map=None,
        dispatched=None,
        preshuffled=True,
        backend="gluon",
        swizzle_mx_scale="GFX1250_SCALE",
        intermediate_size=1440,
        retained_flags=(True, True, True, True, False),
    )
    assert bool(collector.pending) is (case == "live")
    assert histogram.tolist() == values and offsets.tolist() == prefix


def test_default_off_source_is_b12():
    relative = "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
    parent = subprocess.run(
        ["git", "show", "a1deb9eead71624009248f5640fd07f49233d3ca:" + relative],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    actual = ast.parse((ROOT / relative).read_text())

    class Disabled(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) == "_ROUTING_PROBE_OUT":
                assert not node.orelse
                return []
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if (
                len(node.targets) == 1
                and ast.unparse(node.targets[0]) == "_ROUTING_PROBE_OUT"
            ):
                return []
            return self.generic_visit(node)

    assert ast.dump(Disabled().visit(actual)) == ast.dump(ast.parse(parent))


def test_default_off_forward_batch_is_b12():
    relative = "python/sglang/srt/model_executor/forward_batch_info.py"
    parent = subprocess.run(
        ["git", "show", "a1deb9eead71624009248f5640fd07f49233d3ca:" + relative],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    class Disabled(ast.NodeTransformer):
        def visit_If(self, node):
            if (
                ast.unparse(node.test)
                == "envs.SGLANG_GFX1250_MOE_ROUTING_PROBE_OUT.get()"
            ):
                assert not node.orelse
                return []
            return self.generic_visit(node)

        def visit_AnnAssign(self, node):
            if ast.unparse(node.target) == "moe_routing_probe_context":
                return []
            return self.generic_visit(node)

    actual = ast.parse((ROOT / relative).read_text())
    assert ast.dump(Disabled().visit(actual)) == ast.dump(ast.parse(parent))


@pytest.mark.gpu
def test_native_read_only(tmp_path):
    values, prefix = counts()
    histogram = torch.tensor(values, dtype=torch.int32, device="cuda")
    offsets = torch.tensor(prefix, dtype=torch.int32, device="cuda")
    before_histogram, before_offsets = histogram.clone(), offsets.clone()
    collector = probe.Collector(tmp_path, 0, {})
    collector.add(1000, context(0), histogram.cpu().tolist(), offsets.cpu().tolist())
    torch.testing.assert_close(histogram, before_histogram, rtol=0, atol=0)
    torch.testing.assert_close(offsets, before_offsets, rtol=0, atol=0)
    assert collector.pending[0]["counts"] == values


@pytest.mark.gpu
def test_native_capture_skips(tmp_path, monkeypatch):
    from sglang.srt.model_executor.runner_utils import capture_mode

    probe._collector = None
    kwargs = dict(
        topk=4,
        expert_map=None,
        dispatched=None,
        preshuffled=True,
        backend="gluon",
        swizzle_mx_scale="GFX1250_SCALE",
        intermediate_size=1440,
        retained_flags=(True, True, True, True, False),
    )
    with monkeypatch.context() as scope:
        scope.setattr(capture_mode, "is_capture_mode", True)
        probe.observe(str(tmp_path), None, None, None, None, **kwargs)
    graph = torch.cuda.CUDAGraph()
    sentinel = torch.zeros((), dtype=torch.int32, device="cuda")
    with torch.cuda.graph(graph):
        sentinel.add_(1)
        probe.observe(str(tmp_path), None, None, None, None, **kwargs)
    graph.replay()
    assert not list(tmp_path.iterdir()) and probe._collector is None
