"""BRIEF v1 + Amendment1: private actual-writer native byte/metadata unit.

All state is fixture-owned. This does not enable a serving certificate or omit
V. Ordering tests are same-stream eager/captured replay, not concurrent readers.
"""

import argparse
from contextlib import ExitStack
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import torch
import triton

from . import kernels, spec


stock = importlib.import_module(
    "sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache"
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def raw_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def retain(root, raw):
    digest = sha(raw)
    path = root / "bytes" / (digest + ".bin")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    return dict(sha256=digest, size=len(raw))


def native(compiled, root, context):
    payloads = {
        key: compiled.asm[key].encode() for key in ("ttir", "ttgir", "llir", "amdgcn")
    }
    payloads["hsaco"] = compiled.asm["hsaco"]
    metadata = {
        key: getattr(compiled.metadata, key)
        for key in (
            "name",
            "arch",
            "backend_name",
            "triton_version",
            "warp_size",
            "num_warps",
            "num_ctas",
            "num_stages",
            "shared",
            "global_scratch_size",
        )
    }
    payloads["metadata.json"] = json.dumps(metadata, sort_keys=True).encode()
    hashes = {key: sha(value) for key, value in payloads.items()}
    bundle = sha(json.dumps(hashes, sort_keys=True).encode())
    directory = root / "native" / bundle
    directory.mkdir(parents=True, exist_ok=True)
    for key, value in payloads.items():
        path = directory / (compiled.metadata.name + "." + key)
        if path.exists():
            assert path.read_bytes() == value
        else:
            path.write_bytes(value)
    assembly = payloads["amdgcn"].decode()
    resources = {
        key: int(re.search(r"\." + key + r":\s*(\d+)", assembly)[1])
        for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count")
    }
    resources.update(
        shared=compiled.metadata.shared,
        scratch=compiled.metadata.global_scratch_size,
        private=int(
            re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly)[1]
        ),
    )
    atomic_ops = re.findall(r"^\s+(\w*atomic\w*)\b", assembly, re.M)
    assert bool(atomic_ops) is (context["arm"] == "ordered")
    assert all("b64" in op for op in atomic_ops)
    # Record inherited BT16 scalar spills honestly; this is a unit, not a nomination.
    assert (
        resources["private"]
        == resources["scratch"]
        == resources["vgpr_spill_count"]
        == 0
    )
    return dict(
        bundle=bundle,
        name=compiled.metadata.name,
        payload_sha256=hashes,
        context=context,
        resources=resources,
        atomic_ops=atomic_ops,
    )


def backed_span(tensor):
    assert all(stride >= 0 for stride in tensor.stride())
    last = tensor.storage_offset() + sum(
        (dim - 1) * stride
        for dim, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    assert (
        tensor.storage_offset() >= 0
        and (last + 1) * tensor.element_size() <= tensor.untyped_storage().nbytes()
    )


class Frame:
    def __init__(self, case):
        self.case = case
        rows, heads, kh = case.rows, case.heads, case.kv_heads
        width = (heads + 2 * kh) * 64
        self.base = torch.full(
            (rows, width + 16), 0.125, dtype=torch.bfloat16, device="cuda"
        )
        data = self.base[:, :width]
        q, k, v = data.split((heads * 64, kh * 64, kh * 64), dim=1)
        self.q_all = q.view(rows, heads, 64)
        self.q = self.q_all[: case.tokens]
        self.k, self.v = k.view(rows, kh, 64), v.view(rows, kh, 64)
        self.q_all.copy_(
            torch.arange(self.q_all.numel(), device="cuda")
            .view_as(self.q_all)
            .remainder(31)
            .float()
            / 32
        )
        self.k.copy_(
            torch.arange(self.k.numel(), device="cuda")
            .view_as(self.k)
            .remainder(29)
            .float()
            / 32
        )
        codes = (
            (
                torch.arange(rows, device="cuda")[:, None, None] * 17
                + torch.arange(kh, device="cuda")[None, :, None] * 31
                + torch.arange(64, device="cuda")[None, None, :]
            )
            .remainder(256)
            .to(torch.uint8)
        )
        self.v.copy_(codes.view(torch.float8_e4m3fn).bfloat16())
        self.initial = self.base.clone()
        strides, count = spec.layout(case.capacity, kh, case.strided)
        self.cache_strides = strides
        self.kb = torch.full(
            (count + 128,), spec.BYTE_GUARD, dtype=torch.uint8, device="cuda"
        )
        self.vb = torch.full_like(self.kb, spec.BYTE_GUARD)
        self.kc = torch.as_strided(
            self.kb, (case.capacity // 64, 64, kh, 64), strides, 64
        ).view(torch.float8_e4m3fn)
        self.vc = torch.as_strided(self.vb, self.kc.shape, strides, 64).view(
            torch.float8_e4m3fn
        )
        self.qb = None
        self.qo = self.q
        if case.fp8_q:
            self.qb = torch.full(
                (self.q.numel() + 128,),
                spec.BYTE_GUARD,
                dtype=torch.uint8,
                device="cuda",
            )
            self.qo = self.qb[64:-64].view(torch.float8_e4m3fn).view_as(self.q)
        self.pos = torch.arange(rows, dtype=torch.int64, device="cuda")
        self.table = torch.zeros(rows, 64, dtype=torch.float32, device="cuda")
        self.table[:, :32] = 0.75
        self.table[:, 32:] = 0.25
        self.scale = torch.tensor(case.scale, dtype=torch.float32, device="cuda")
        self.slots = spec.locations(case)
        self.mapping = torch.tensor(self.slots, dtype=torch.int64, device="cuda")
        count = case.capacity // 64 * kh
        self.word_base = torch.full(
            (count + 16,), spec.WORD_GUARD, dtype=torch.int64, device="cuda"
        )
        self.words = self.word_base[8:-8].view(case.capacity // 64, kh)
        self.words.fill_(-1)
        self.words[0].fill_(-2)  # Sink0 is never certified, including initialization.
        self.enabled = torch.ones((), dtype=torch.int32, device="cuda")

    def bounds(self):
        case = self.case
        case.validate()
        spec.validate_locations(self.slots, case.capacity)
        assert self.k.shape == self.v.shape == (case.rows, case.kv_heads, 64)
        assert self.q.shape == self.qo.shape == (case.tokens, case.heads, 64)
        assert self.q.dtype == self.k.dtype == self.v.dtype == torch.bfloat16
        assert self.qo.dtype == (torch.float8_e4m3fn if case.fp8_q else torch.bfloat16)
        assert self.kc.dtype == self.vc.dtype == torch.float8_e4m3fn
        assert (
            self.kc.shape
            == self.vc.shape
            == (case.capacity // 64, 64, case.kv_heads, 64)
        )
        assert tuple(self.kc.stride()) == tuple(self.vc.stride()) == self.cache_strides
        assert self.kc.storage_offset() == self.vc.storage_offset() == 64
        assert self.mapping.shape == (case.rows,) and self.mapping.dtype == torch.int64
        assert self.words.shape == (case.capacity // 64, case.kv_heads)
        assert self.words.dtype == torch.int64 and self.enabled.dtype == torch.int32
        assert self.words.is_contiguous() and self.mapping.is_contiguous()
        assert self.scale.shape == self.enabled.shape == ()
        assert self.scale.dtype == self.table.dtype == torch.float32
        assert self.pos.shape == (case.rows,) and self.pos.dtype == torch.int64
        assert self.table.shape == (case.rows, 64) and self.table.stride() == (64, 1)
        assert self.q.data_ptr() == self.q_all.data_ptr()
        if not case.fp8_q:
            assert self.qo.data_ptr() == self.q.data_ptr()
        for tensor in (
            self.q,
            self.qo,
            self.q_all,
            self.k,
            self.v,
            self.kc,
            self.vc,
            self.pos,
            self.table,
            self.scale,
            self.mapping,
            self.words,
            self.enabled,
        ):
            backed_span(tensor)
        assert self.q.stride(0) == self.k.stride(0) == self.v.stride(0)
        assert self.q.stride(1) == self.k.stride(1) == self.v.stride(1) == 64

    def prepare(self, step):
        self.base.copy_(self.initial)
        if step == 1:
            self.v.fill_(0.5)
        elif step == 2:
            self.v.fill_(0.25)
            self.v[2, 0, 7] = float("nan")
            self.slots[2] = self.case.capacity - 65
            self.mapping.copy_(
                torch.tensor(self.slots, dtype=torch.int64, device="cuda")
            )
        self.enabled.fill_(int(step != 1))
        self.bounds()
        # This check is outside graph capture; no untrusted live slot changes exist.
        assert self.mapping.cpu().tolist() == self.slots

    def launch(self, arm):
        self.bounds()
        captures = []
        originals = {
            name: getattr(stock, name)
            for name in (
                "_fused_qk_rope_reshape_and_cache_kernel",
                "_fused_qk_rope_cache_tiled_kernel",
            )
        }
        frame = self

        class Probe:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, grid):
                def call(*args, **kwargs):
                    warps = kwargs.pop("num_warps")
                    original = originals[self.name]
                    values = dict(
                        inspect.signature(original.fn)
                        .bind_partial(*args, **kwargs)
                        .arguments
                    )
                    launch_grid = grid
                    if frame.case.extra_kv:
                        assert self.name == "_fused_qk_rope_reshape_and_cache_kernel"
                        values["T"] = frame.case.tokens
                        values["q_ptr"] = values["q_ptr"][: frame.case.tokens]
                        values["q_out_ptr"] = values["q_out_ptr"][: frame.case.tokens]
                        launch_grid = (
                            frame.case.tokens * frame.case.heads
                            + frame.case.extra_kv * frame.case.kv_heads,
                            1,
                            1,
                        )
                    else:
                        expected = (
                            (
                                triton.cdiv(frame.case.tokens, frame.case.block_t),
                                frame.case.heads // frame.case.hb + 1,
                            )
                            if frame.case.tiled
                            else (frame.case.tokens * frame.case.heads, 1, 1)
                        )
                        assert launch_grid == expected
                    if arm == "stock":
                        target = original
                    else:
                        target = getattr(kernels, self.name + "_certificate")
                        values.update(
                            certificate_words_ptr=frame.words,
                            certificate_enabled_ptr=frame.enabled,
                            CERTIFY=arm == "ordered",
                            CERT_CAPACITY=frame.case.capacity,
                            CERT_ORDERED=True,
                        )
                    compiled = target[launch_grid](**values, num_warps=warps)
                    captures.append(
                        (
                            compiled,
                            dict(
                                arm=arm,
                                label=frame.case.label,
                                grid=list(launch_grid),
                                tiled=frame.case.tiled,
                                warps=warps,
                                capacity=frame.case.capacity,
                                q_heads=frame.case.heads,
                                kv_heads=frame.case.kv_heads,
                                optional_fp8_Q=frame.case.fp8_q,
                                extra_KV_latent=bool(frame.case.extra_kv),
                            ),
                        )
                    )

                return call

        with ExitStack() as stack:
            for name in originals:
                stack.enter_context(patch.object(stock, name, Probe(name)))
            stock.fused_qk_rope_reshape_and_cache(
                self.q_all if self.case.extra_kv else self.q,
                self.k,
                self.v,
                self.kc,
                self.vc,
                self.mapping,
                self.pos,
                self.table,
                self.scale,
                self.scale,
                is_neox=True,
                flash_layout=True,
                q_out=self.q_all if self.case.extra_kv else self.qo,
                k_out=self.k,
                output_zeros=False,
            )
        assert len(captures) == 1
        return captures[0]


def check_state(
    root, case, frames, step, path, before_words, off_before, before_cache, source_v
):
    torch.cuda.synchronize()
    baseline, ordered, off = [frames[key] for key in ("stock", "ordered", "off")]
    cache = {
        arm: {name: raw_bytes(getattr(frame, name)) for name in ("kb", "vb")}
        for arm, frame in frames.items()
    }
    expected = spec.expected_words(
        before_words,
        cache["stock"]["vb"],
        ordered.slots,
        step != 1,
        case.kv_heads,
        ordered.cache_strides,
        case.capacity,
    )
    assert ordered.words.cpu().tolist() == expected
    assert off.words.cpu().tolist() == off_before
    allowed = spec.allowed_cache_offsets(
        ordered.slots, case.kv_heads, ordered.cache_strides, case.capacity
    )
    for arm, frame in frames.items():
        assert raw_bytes(frame.base) == raw_bytes(baseline.base)
        assert raw_bytes(frame.v) == source_v[arm]
        assert raw_bytes(frame.base[:, -16:]) == raw_bytes(frame.initial[:, -16:])
        assert (
            frame.word_base[:8].cpu().tolist()
            == frame.word_base[-8:].cpu().tolist()
            == [spec.WORD_GUARD] * 8
        )
        if case.fp8_q:
            assert raw_bytes(frame.qb) == raw_bytes(baseline.qb)
            assert (
                raw_bytes(frame.qb[:64])
                == raw_bytes(frame.qb[-64:])
                == bytes([spec.BYTE_GUARD]) * 64
            )
        for name in ("kb", "vb"):
            assert cache[arm][name] == cache["stock"][name]
            changed = {
                i
                for i, (a, b) in enumerate(
                    zip(before_cache[arm][name], cache[arm][name], strict=True)
                )
                if a != b
            }
            assert changed <= allowed
    return dict(
        step=step,
        path=path,
        enabled=step != 1,
        slots=ordered.slots.copy(),
        before_words=before_words,
        words=ordered.words.cpu().tolist(),
        off_words=off.words.cpu().tolist(),
        guards_exact=True,
        source_V_unchanged=True,
        Q_K_and_cache_bytes_equal_stock=True,
        cache_bytes={
            arm: {name: retain(root, raw) for name, raw in values.items()}
            for arm, values in cache.items()
        },
        before_cache_bytes={
            arm: {name: retain(root, raw) for name, raw in values.items()}
            for arm, values in before_cache.items()
        },
        QKV_bytes={
            arm: retain(root, raw_bytes(frame.base)) for arm, frame in frames.items()
        },
        Q_out_bytes={
            arm: retain(root, raw_bytes(frame.qo)) for arm, frame in frames.items()
        },
        Q_base_bytes=(
            {arm: retain(root, raw_bytes(frame.qb)) for arm, frame in frames.items()}
            if case.fp8_q
            else None
        ),
        source_V_bytes={arm: retain(root, source_v[arm]) for arm in frames},
        output_V_sha256={arm: sha(raw_bytes(frame.v)) for arm, frame in frames.items()},
        QKV_sha256={arm: sha(raw_bytes(frame.base)) for arm, frame in frames.items()},
        Q_out_sha256={arm: sha(raw_bytes(frame.qo)) for arm, frame in frames.items()},
        source_V_sha256={arm: sha(source_v[arm]) for arm in frames},
        word_guards={
            arm: frame.word_base[:8].cpu().tolist()
            + frame.word_base[-8:].cpu().tolist()
            for arm, frame in frames.items()
        },
    )


def run_case(case, root):
    case.validate()
    frames = {arm: Frame(case) for arm in ("stock", "ordered", "off")}
    graphs, native_records, states = {}, [], []
    try:
        for arm, frame in frames.items():
            frame.prepare(0)
            compiled, context = frame.launch(arm)
            native_records.append(native(compiled, root, context))
            torch.cuda.synchronize()
            frame.prepare(0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                frame.launch(arm)
            graphs[arm] = graph
        for step in range(3):
            for path in ("eager", "captured_replay"):
                for frame in frames.values():
                    frame.prepare(step)
                before_words = frames["ordered"].words.cpu().tolist()
                # Certificate-off words keep their original state across ordered updates.
                off_before = frames["off"].words.cpu().tolist()
                before_cache = {
                    arm: {
                        name: raw_bytes(getattr(frame, name)) for name in ("kb", "vb")
                    }
                    for arm, frame in frames.items()
                }
                source_v = {arm: raw_bytes(frame.v) for arm, frame in frames.items()}
                for arm, frame in frames.items():
                    if path == "eager":
                        frame.launch(arm)
                    else:
                        graphs[arm].replay()
                state = check_state(
                    root,
                    case,
                    frames,
                    step,
                    path,
                    before_words,
                    off_before,
                    before_cache,
                    source_v,
                )
                assert state["off_words"] == off_before
                state["off_before_words"] = off_before
                states.append(state)
        return dict(
            case=case.record(),
            cache_strides=list(frames["ordered"].cache_strides),
            native=native_records,
            states=states,
        )
    finally:
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("first", "full"), required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    root = args.output.parent
    root.mkdir(parents=True, exist_ok=True)
    assert sha(spec.STOCK_PATH.read_bytes()) == spec.STOCK_SHA
    assert triton.__version__.startswith("3.9.")
    assert os.environ.get("TWIN_BUSY", "0") == "0"
    assert torch.cuda.device_count() == 1
    assert "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    assert os.environ.get("SGLANG_FUSED_ROPE_KV_TILED_DECODE_MIN_T") == "84"
    cases = spec.CASES[:1] if args.phase == "first" else spec.CASES
    rows = []
    for case in cases:
        result = run_case(case, root)
        rows.append(result)
        print(
            json.dumps(
                dict(label=case.label, states=len(result["states"]), exact=True)
            ),
            flush=True,
        )
    packet = dict(
        brief="v1 + Amendment1",
        completed=True,
        phase=args.phase,
        cases=rows,
        triton=triton.__version__,
        stock_source_sha256=spec.STOCK_SHA,
        sources={
            p.name: sha(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")
        },
        GPU_executed=True,
        production_certificate_exists=False,
        concurrent_visibility_proved=False,
        energy_measured=False,
        nomination_allowed=False,
    )
    args.output.write_text(json.dumps(packet, indent=2) + "\n")
    print("UNIT_OK", flush=True)


if __name__ == "__main__":
    main()
