"""BRIEF v1 + Amendment1: actual B12 reload on private guarded device pools.

The B12 methods are whole AST copies, not production monkey patches. Native
mode uses real FP8 tensors and torch H2D/scatter; CPU mode keeps the same
FP8 storage/gather/scatter dtype with modeled word hooks and synchronization.
"""

import argparse
import itertools
import json
from pathlib import Path
from types import MethodType

import torch
import triton

from . import artifact, bind, kernels, spec


class Cache:
    def __init__(self, pool, role, layer):
        self.pool, self.role, self.layer = pool, role, layer
        strides, size = spec.layout(pool.heads, pool.case.strided)
        self.base = torch.full(
            (size + 128,), spec.BYTE_GUARD, dtype=torch.uint8, device=pool.device
        )
        raw = torch.as_strided(
            self.base[64:-64], (spec.CAPACITY, pool.heads, 64), strides
        )
        self.tensor = raw.view(torch.float8_e4m3fn)

    @property
    def device(self):
        return self.tensor.device

    def __getitem__(self, key):
        return self.tensor[key]

    def __setitem__(self, key, value):
        slots = key.cpu().tolist()
        if self.pool.candidate and self.role == "V":
            words = self.pool.word_values()
            # A witness before each real V scatter checks every destination in
            # every layer, including later chunks/layers not reached on failure.
            assert all(
                not ((words[layer][slot // 64][head] & spec.MASK) >> (slot & 63) & 1)
                for layer, slot, head in itertools.product(
                    range(spec.LAYERS), self.pool.destinations, range(self.pool.heads)
                )
            )
        self.tensor[key] = value
        self.pool.events.append(
            dict(
                kind="scatter",
                role=self.role,
                layer=self.layer,
                slots=slots,
                all_destination_words_clear=(
                    self.pool.candidate if self.role == "V" else None
                ),
            )
        )


class Pool:
    def __init__(self, case, device, candidate):
        case.validate()
        self.case, self.device, self.candidate = case, device, candidate
        self.heads, self.layer_num = case.heads, spec.LAYERS
        self.use_hnd = False
        self.cpu_offloading_chunk_size = case.chunk
        self.events, self.native_records = [], []
        self.destinations = []
        self.enabled = torch.tensor([case.enabled], dtype=torch.int32, device=device)
        self.word_bases = [
            torch.full(
                (2 * case.heads + 16,),
                spec.WORD_GUARD,
                dtype=torch.int64,
                device=device,
            )
            for _ in range(spec.LAYERS)
        ]
        self.words = [base[8:-8].reshape(2, case.heads) for base in self.word_bases]
        for tensor, initial in zip(
            self.words, spec.initial_words(case.heads), strict=True
        ):
            tensor.copy_(torch.tensor(initial, dtype=torch.int64, device=device))
        self.k_buffer = [Cache(self, "K", layer) for layer in range(spec.LAYERS)]
        self.v_buffer = [Cache(self, "V", layer) for layer in range(spec.LAYERS)]
        # This adapter executes the actual inherited ROCm synchronize body:
        # CudaDeviceMixin.synchronize -> torch.cuda.synchronize. CPU is modeled.
        platform = bind.platform(torch, device)
        methods, self.method_source = bind.methods(platform, invalidate, publish)
        self.get_cpu_copy = MethodType(methods["get_cpu_copy"], self)
        self.load_cpu_copy = MethodType(
            methods["load_cpu_copy_certificate" if candidate else "load_cpu_copy"], self
        )

    def word_values(self):
        return [tensor.cpu().tolist() for tensor in self.words]

    def cache_bytes(self):
        return {
            role: [
                artifact.raw_bytes(cache.base)
                for cache in getattr(self, role.lower() + "_buffer")
            ]
            for role in ("K", "V")
        }

    def validate(self, indices):
        assert indices.dtype == torch.int64 and indices.dim() == 1
        assert str(indices.device).startswith(self.device)
        slots = indices.cpu().tolist()
        spec.validate_slots(slots)
        assert self.layer_num == spec.LAYERS
        assert self.words[0].dtype == torch.int64
        for collection in (self.k_buffer, self.v_buffer):
            for cache in collection:
                assert cache.tensor.shape == (spec.CAPACITY, self.heads, 64)
                assert (
                    cache.tensor.stride()
                    == spec.layout(self.heads, self.case.strided)[0]
                )
                assert cache.tensor.data_ptr() == cache.base.data_ptr() + 64
                assert (
                    cache.base.numel()
                    == spec.layout(self.heads, self.case.strided)[1] + 128
                )
                assert cache.tensor.dtype == torch.float8_e4m3fn
        self.destinations = slots
        return slots


def invalidate(pool, indices):
    slots = pool.validate(indices)
    for layer in range(spec.LAYERS):
        if pool.device == "cuda":
            if not slots:
                continue
            compiled = kernels.invalidate_reload_tokens[(len(slots), pool.heads)](
                indices,
                pool.words[layer],
                spec.CAPACITY,
                pool.heads,
                num_warps=1,
                num_stages=1,
            )
            pool.native_records.append(
                artifact.native(
                    compiled,
                    pool.root,
                    dict(
                        kind="invalidate",
                        layer=layer,
                        label=pool.case.label,
                        step=pool.step,
                        grid=[len(slots), pool.heads],
                    ),
                )
            )
        else:
            for slot, head in itertools.product(slots, range(pool.heads)):
                word = int(pool.words[layer][slot // 64, head]) & spec.MASK
                pool.words[layer][slot // 64, head] = spec.signed(
                    word & (spec.MASK ^ (1 << (slot & 63)))
                )
    if pool.device == "cuda":
        torch.cuda.synchronize()
    pool.precopy_words = pool.word_values()
    pool.events.append(
        dict(kind="invalidate_all_layers", slots=slots, words=pool.precopy_words)
    )


def publish(pool, indices):
    if not pool.case.publish:
        pool.events.append(dict(kind="publish_disabled"))
        return
    # Called after the actual method's final synchronize; trust comes from
    # device V bytes, never from host-carried certificate bits.
    for layer in range(spec.LAYERS):
        if pool.device == "cuda":
            if not pool.destinations:
                continue
            compiled = kernels.publish_reloaded_tokens[
                (len(pool.destinations), pool.heads)
            ](
                pool.v_buffer[layer].tensor.view(torch.uint8),
                indices,
                pool.words[layer],
                pool.enabled,
                *pool.v_buffer[layer].tensor.stride(),
                spec.CAPACITY,
                pool.heads,
                num_warps=1,
                num_stages=1
            )
            pool.native_records.append(
                artifact.native(
                    compiled,
                    pool.root,
                    dict(
                        kind="publish",
                        layer=layer,
                        label=pool.case.label,
                        step=pool.step,
                        grid=[len(pool.destinations), pool.heads],
                    ),
                )
            )
        else:
            values = pool.cache_bytes()["V"]
            expected = spec.oracle(
                pool.word_values(),
                values,
                pool.destinations,
                pool.heads,
                spec.layout(pool.heads, pool.case.strided)[0],
                True,
                bool(pool.enabled.item()),
            )
            pool.words[layer].copy_(torch.tensor(expected[layer], dtype=torch.int64))
    if pool.device == "cuda":
        torch.cuda.synchronize()
    pool.events.append(
        dict(kind="publish_stored_device_bytes", slots=pool.destinations)
    )


def snapshots(pool, step):
    # Initialize old slots through the underlying fixture view before obtaining
    # the actual B12 host snapshot. This is fixture setup, outside certification.
    for layer, role in itertools.product(range(spec.LAYERS), ("K", "V")):
        cache = getattr(pool, role.lower() + "_buffer")[layer]
        values = torch.arange(5 * pool.heads * 64, dtype=torch.int64).reshape(
            5, pool.heads, 64
        )
        values = ((values * 11 + layer * 13 + (7 if role == "K" else 0)) % 127).to(
            torch.uint8
        )
        old = torch.tensor(spec.OLD, dtype=torch.int64, device=pool.device)
        typed = values.to(pool.device).view(cache.tensor.dtype)
        cache.tensor[old] = typed
    before = pool.cache_bytes()
    result = pool.get_cpu_copy(
        torch.tensor(spec.OLD, dtype=torch.int64, device=pool.device)
    )
    if step != 1:
        result[0][0][1].view(torch.uint8)[0, 0, 7] = 127
        result[1][-1][1].view(torch.uint8)[-1, -1, 63] = 255
    assert pool.cache_bytes() == before, "host snapshot aliases device backing"
    return result


def payload_snapshots(root, snapshot):
    return [
        [
            [artifact.retain(root, artifact.raw_bytes(tensor)) for tensor in chunk]
            for chunk in layer
        ]
        for layer in snapshot
    ]


def run_case(root, case, device):
    pools = {
        arm: Pool(case, device, arm == "candidate") for arm in ("stock", "candidate")
    }
    for pool in pools.values():
        pool.root = root
    states = []
    strides, size = spec.layout(case.heads, case.strided)
    for step, enabled in enumerate((case.enabled, False, True)):
        inputs = {arm: snapshots(pool, step) for arm, pool in pools.items()}
        assert payload_snapshots(root, inputs["stock"]) == payload_snapshots(
            root, inputs["candidate"]
        )
        before = {arm: pool.cache_bytes() for arm, pool in pools.items()}
        before_words = pools["candidate"].word_values()
        for arm, pool in pools.items():
            pool.events, pool.native_records = [], []
            pool.step = step
            pool.enabled.fill_(enabled)
            pool.load_cpu_copy(
                inputs[arm], torch.tensor(spec.NEW, dtype=torch.int64, device=device)
            )
        after = {arm: pool.cache_bytes() for arm, pool in pools.items()}
        assert after["stock"] == after["candidate"]
        expected = spec.oracle(
            before_words,
            after["stock"]["V"],
            spec.NEW,
            case.heads,
            strides,
            case.publish,
            enabled,
        )
        assert pools["candidate"].word_values() == expected
        clear = spec.oracle(
            before_words,
            after["stock"]["V"],
            spec.NEW,
            case.heads,
            strides,
            False,
            False,
        )
        assert pools["candidate"].precopy_words == clear
        assert pools["stock"].word_values() == spec.initial_words(case.heads)
        allowed = {
            spec.offset(slot, head, d, strides)
            for slot, head, d in itertools.product(
                spec.NEW, range(case.heads), range(64)
            )
        }
        for arm, role, layer in itertools.product(
            pools, ("K", "V"), range(spec.LAYERS)
        ):
            raw = after[arm][role][layer]
            assert len(raw) == size + 128
            assert raw[:64] == raw[-64:] == bytes([spec.BYTE_GUARD]) * 64
            assert {
                i
                for i, (a, b) in enumerate(
                    zip(before[arm][role][layer], raw, strict=True)
                )
                if a != b
            } <= allowed
        guards = {
            arm: [
                [int(x) for x in base[:8].cpu().tolist() + base[-8:].cpu().tolist()]
                for base in pool.word_bases
            ]
            for arm, pool in pools.items()
        }
        assert all(
            values == [spec.WORD_GUARD] * 16
            for rows in guards.values()
            for values in rows
        )
        states.append(
            dict(
                step=step,
                enabled=enabled,
                destinations=list(spec.NEW),
                before_words=before_words,
                precopy_words=clear,
                words=expected,
                word_guards=guards,
                snapshot=payload_snapshots(root, inputs["stock"]),
                before={
                    arm: {
                        role: [artifact.retain(root, raw) for raw in rows]
                        for role, rows in data.items()
                    }
                    for arm, data in before.items()
                },
                after={
                    arm: {
                        role: [artifact.retain(root, raw) for raw in rows]
                        for role, rows in data.items()
                    }
                    for arm, data in after.items()
                },
                events=pools["candidate"].events,
                native=pools["candidate"].native_records,
                raw_stock_parity=True,
            )
        )
    return dict(
        case=case.record(),
        states=states,
        cache_strides=list(strides),
        source_sha256=bind.STOCK_SHA,
    )


def run_partial_failure(root, device):
    case = spec.FIRST
    pool = Pool(case, device, True)
    pool.root, pool.step = root, "partial_failure"
    host = snapshots(pool, 1)
    # Fail the second chunk after the first has copied K and V, using the
    # existing stock shape check before any wrong-sized H2D write occurs.
    host[0][1][1] = host[0][1][1][:-1]
    before, before_words = pool.cache_bytes(), pool.word_values()
    try:
        pool.load_cpu_copy(
            host, torch.tensor(spec.NEW, dtype=torch.int64, device=device)
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("malformed second chunk accepted")
    if device == "cuda":
        torch.cuda.synchronize()
    after = pool.cache_bytes()
    clear = spec.oracle(
        before_words,
        after["V"],
        spec.NEW,
        case.heads,
        spec.layout(case.heads, True)[0],
        False,
        False,
    )
    assert pool.word_values() == clear
    assert any(
        event["kind"] == "scatter" and event["role"] == "V" for event in pool.events
    )
    assert not any(event["kind"].startswith("publish") for event in pool.events)
    assert [
        (event["role"], event["layer"], event["slots"])
        for event in pool.events
        if event["kind"] == "scatter"
    ] == [("K", 0, list(spec.NEW[:2])), ("V", 0, list(spec.NEW[:2]))]
    assert after["V"][1] == before["V"][1], "later layer reached after failed chunk"
    return dict(
        case=case.record(),
        before_words=before_words,
        words=clear,
        events=pool.events,
        native=pool.native_records,
        later_layer_unchanged=True,
        publication_not_run=True,
        all_destinations_invalidated=True,
        before={
            role: [artifact.retain(root, raw) for raw in rows]
            for role, rows in before.items()
        },
        after={
            role: [artifact.retain(root, raw) for raw in rows]
            for role, rows in after.items()
        },
        snapshot=payload_snapshots(root, host),
        word_guards=[
            base[:8].cpu().tolist() + base[-8:].cpu().tolist()
            for base in pool.word_bases
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("first", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert triton.__version__ == "3.9.0"
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1250"
    root = args.output.parent
    root.mkdir(parents=True, exist_ok=True)
    cases = (spec.FIRST,) if args.phase == "first" else spec.CASES
    rows = [run_case(root, case, "cuda") for case in cases]
    failure = run_partial_failure(root, "cuda") if args.phase == "full" else None
    result = dict(
        brief="v1 + Amendment1",
        phase=args.phase,
        completed=True,
        GPU_executed=True,
        triton=triton.__version__,
        torch=torch.__version__,
        cases=rows,
        partial_failure=failure,
        sources={
            p.name: artifact.sha(p.read_bytes())
            for p in Path(__file__).parent.glob("*.py")
        },
        stock_source_sha256=bind.STOCK_SHA,
        production_certificate_exists=False,
        concurrent_visibility_proved=False,
        energy_measured=False,
        nomination_allowed=False,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("RETRACTION_RELOAD_NATIVE_UNIT_OK", flush=True)


if __name__ == "__main__":
    main()
