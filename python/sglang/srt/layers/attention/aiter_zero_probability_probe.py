"""BRIEF v1 + Amendment1: read-only benchmark P8 frequency diagnostic.

This module and AITER's probability_stats API are diagnostic topics only.
They must not enter integration branches or authorize omission of V reads.
"""

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch


AITER_PIN = "69a136e56708c68d937f0bf272dd0d250798bf87"
BASE_AITER = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
BASE_SGLANG = "a1deb9eead71624009248f5640fd07f49233d3ca"
MIN_CONTEXT = 24000
SAMPLE_GAP = 64
SLOTS = 168
SPLIT = 2
SENTINEL = -777
COUNTER_SCHEMA = "ordered_full_pages_v1"
FIELDS = (
    "full_pages",
    "tail_pages",
    "zero_pair_pages",
    "zero_first_head_pages",
    "zero_second_head_pages",
    "zero_elements",
    "live_elements",
    "zero_to_zero",
    "zero_to_nonzero",
    "nonzero_to_zero",
    "nonzero_to_nonzero",
    "first_zero",
    "last_zero",
    "zero_runs",
    "predictor_skipped_v_pages",
)
_PROBE = None


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def model_layers(config):
    assert config["num_hidden_layers"] == 36
    assert config["num_attention_heads"] == 64 and config["num_key_value_heads"] == 8
    assert config["head_dim"] == 64
    assert len(config["layer_types"]) == 36
    assert set(config["layer_types"]) == {"full_attention", "sliding_attention"}
    full = tuple(
        i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention"
    )
    assert len(full) == 18
    return full


def validate_metadata(
    lengths, requests, table, pool_pages, request_rows, request_width
):
    """Check all indexed map/cache bounds before any diagnostic GPU gather."""
    lengths, requests, table = map(np.asarray, (lengths, requests, table))
    assert lengths.dtype in (np.int32, np.int64) and lengths.shape == (SLOTS,)
    assert requests.dtype in (np.int32, np.int64) and requests.shape == (SLOTS,)
    assert table.dtype in (np.int32, np.int64) and table.ndim == 2
    assert table.shape[0] == SLOTS and table.shape[1] > 0
    assert type(pool_pages) is int and pool_pages > 0
    assert type(request_rows) is int and request_rows >= SLOTS
    assert type(request_width) is int and request_width > 0
    assert np.all((lengths >= MIN_CONTEXT) & (lengths <= 1048576))
    assert int(lengths.max()) <= request_width
    assert len(np.unique(requests)) == SLOTS
    assert np.all((requests >= 0) & (requests < request_rows))
    pages = (lengths.astype(np.int64) + 63) // 64
    assert int(pages.max()) <= table.shape[1]
    used = np.arange(table.shape[1])[None, :] < pages[:, None]
    assert np.all((table[used] >= 0) & (table[used] < pool_pages))
    return used


def validate_mapping(lengths, table, starts, ends):
    """Join declared page IDs to both live endpoints in the request map."""
    lengths, table, starts, ends = map(np.asarray, (lengths, table, starts, ends))
    pages = (lengths.astype(np.int64) + 63) // 64
    columns = int(pages.max())
    assert starts.shape == ends.shape == (SLOTS, columns)
    assert starts.dtype in (np.int32, np.int64) and ends.dtype in (np.int32, np.int64)
    used = np.arange(columns)[None, :] < pages[:, None]
    begin = starts[used].astype(np.int64)
    finish = ends[used].astype(np.int64)
    expected_pages = table[:, :columns][used].astype(np.int64)
    tail_offsets = np.minimum(
        63, lengths[:, None].astype(np.int64) - np.arange(columns)[None, :] * 64 - 1
    )[used]
    assert np.all(begin >= 0) and np.all(begin % 64 == 0)
    assert np.array_equal(begin // 64, expected_pages)
    assert np.array_equal(finish, begin + tail_offsets)
    return dict(
        endpoint_checks=int(used.sum()) * 2,
        request_map_start_sha256=array_hash(begin),
        request_map_end_sha256=array_hash(finish),
        used_page_table_sha256=array_hash(expected_pages),
    )


def validate_stats(stats, lengths):
    """Independently derive every segment's liveness, page and element totals."""
    values, lengths = np.asarray(stats), np.asarray(lengths)
    assert values.dtype == np.int32 and values.shape == (SLOTS, 2, SPLIT, len(FIELDS))
    assert lengths.dtype in (np.int32, np.int64) and lengths.shape == (SLOTS,)
    assert np.all((lengths >= MIN_CONTEXT) & (lengths <= 1048576))
    for row, length in enumerate(lengths.tolist()):
        pages = (length + 63) // 64
        span = (length + SPLIT * 64 - 1) // (SPLIT * 64)
        for segment in range(SPLIT):
            begin = segment * span
            end = min(begin + span, pages)
            assert begin < end
            full = min(end, length // 64) - begin
            tail = end - begin - full
            live = (min(end * 64, length) - begin * 64) * 16
            for pair in range(2):
                count = values[row, pair, segment]
                assert np.all(count >= 0)
                assert (int(count[0]), int(count[1]), int(count[6])) == (
                    full,
                    tail,
                    live,
                )
                zero, first, second = map(int, count[2:5])
                assert zero <= min(first, second) and max(first, second) <= full
                assert zero >= first + second - full
                assert zero * 1024 <= int(count[5]) <= live
                zz, zn, nz, nn, start_zero, end_zero, runs, avoided = map(
                    int, count[7:]
                )
                assert start_zero in (0, 1) and end_zero in (0, 1)
                assert zz + zn + nz + nn == full - 1
                assert zero == start_zero + nz + zz
                assert full - zero == 1 - start_zero + zn + nn
                assert runs == start_zero + nz == end_zero + zn
                assert avoided == zz + (start_zero if segment == 0 else 0)
                assert avoided == zero - runs + (start_zero if segment == 0 else 0)
                assert max(0, 2 * zero - full - (segment != 0)) <= avoided
                assert avoided <= (zero if segment == 0 else max(0, zero - 1))
    totals = values.sum(axis=(0, 1, 2), dtype=np.int64)
    assert int(totals[6]) == int(lengths.astype(np.int64).sum()) * 32
    return dict(zip(FIELDS, map(int, totals)))


def runtime_identity():
    import triton

    assert triton.__version__ == "3.9.0"
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua._UA_PRIMARY_DECODE_SPLIT is True
    root = Path(ua.__file__).resolve().parents[4]
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    assert head == AITER_PIN
    assert ua.DEVICE_ARCH == "gfx1250"
    return dict(
        aiter_pin=head,
        aiter_wrapper_sha256=hashlib.sha256(Path(ua.__file__).read_bytes()).hexdigest(),
        aiter_kernel_sha256=hashlib.sha256(
            (
                root / "aiter/ops/triton/_triton_kernels/attention/unified_attention.py"
            ).read_bytes()
        ).hexdigest(),
        triton_version=triton.__version__,
        torch_version=torch.__version__,
    )


class ZeroProbabilityProbe:
    def __init__(self, root, config_path, origin="benchmark_random_id_kv"):
        assert origin in ("benchmark_random_id_kv", "synthetic_native_fixture")
        self.root = Path(root)
        self.config_body = Path(config_path).read_bytes()
        self.full_layers = model_layers(json.loads(self.config_body))
        self.config_sha256 = hashlib.sha256(self.config_body).hexdigest()
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.backend_sha256 = hashlib.sha256(
            Path(__file__).with_name("aiter_backend.py").read_bytes()
        ).hexdigest()
        self.sglang_pin = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[5],
            text=True,
        ).strip()
        self.identity = runtime_identity()
        self.origin = origin
        self.done = {}
        self.completed = set()
        self.root.mkdir(parents=True, exist_ok=True)

    def observe(
        self,
        *,
        rank,
        layer_id,
        lengths,
        requests,
        request_map,
        kwargs,
        output,
        capturing=False,
    ):
        if capturing or layer_id not in self.full_layers:
            return
        assert type(rank) is int and rank in (0, 1)
        key = rank, layer_id
        previous = self.done.get(key, [])
        if len(previous) == 2:
            return
        assert isinstance(lengths, torch.Tensor) and lengths.device.type == "cpu"
        assert lengths.dtype in (torch.int32, torch.int64) and lengths.shape == (SLOTS,)
        cpu_lengths = lengths.numpy()
        if int(cpu_lengths.min()) < MIN_CONTEXT:
            return
        if previous and int(cpu_lengths.min()) < previous[0] + SAMPLE_GAP:
            return
        assert not torch.cuda.is_current_stream_capturing()
        q, k, v = (kwargs[name] for name in ("q", "k", "v"))
        assert q.dtype == k.dtype == v.dtype == torch.float8_e4m3fn
        assert q.shape == (SLOTS, 32, 64) and q.stride(-1) == 1
        assert k.shape == v.shape and k.ndim == 4 and k.shape[1:] == (64, 4, 64)
        assert k.stride() == v.stride() == (16384, 256, 64, 1)
        assert (
            q.is_cuda
            and q.device
            == k.device
            == v.device
            == requests.device
            == request_map.device
        )
        assert requests.dtype in (torch.int32, torch.int64) and requests.shape == (
            SLOTS,
        )
        assert request_map.dtype in (torch.int32, torch.int64) and request_map.ndim == 2
        assert kwargs["window_size"] == (-1, -1) and kwargs["causal"] is True
        assert kwargs["max_seqlen_q"] == 1 and not kwargs["softcap"]
        assert math.isfinite(float(kwargs["softmax_scale"]))
        assert float(kwargs["softmax_scale"]) > 0
        assert 0 < kwargs["max_seqlen_k"] <= 1048576
        assert not set(kwargs) & {
            "out",
            "skip_reduce",
            "probability_stats",
            "output_scale",
        }
        table = kwargs["block_table"]
        assert table.device == q.device and table.dtype in (torch.int32, torch.int64)
        assert kwargs["seqused_k"].device == q.device
        assert kwargs["seqused_k"].dtype in (torch.int32, torch.int64)
        assert kwargs["seqused_k"].shape == (SLOTS,)
        assert torch.equal(kwargs["seqused_k"].cpu(), lengths)
        assert torch.equal(
            kwargs["cu_seqlens_q"].cpu(),
            torch.arange(SLOTS + 1, dtype=kwargs["cu_seqlens_q"].dtype),
        )
        cpu_requests = requests.cpu().numpy()
        cpu_table = table.cpu().numpy()
        validate_metadata(
            cpu_lengths,
            cpu_requests,
            cpu_table,
            int(k.shape[0]),
            int(request_map.shape[0]),
            int(request_map.shape[1]),
        )
        columns = int(((cpu_lengths + 63) // 64).max())
        offsets = torch.arange(columns, dtype=torch.int64, device=q.device) * 64
        request_ids = requests.to(torch.int64)[:, None]
        starts = request_map[request_ids, offsets[None, :]].cpu().numpy()
        endpoints = torch.minimum(
            offsets[None, :] + 63, kwargs["seqused_k"].to(torch.int64)[:, None] - 1
        )
        ends = request_map[request_ids, endpoints].cpu().numpy()
        mapping = validate_mapping(cpu_lengths, cpu_table, starts, ends)
        scales = {}
        for name in ("q_descale", "k_descale", "v_descale"):
            scale = kwargs[name]
            assert (
                isinstance(scale, torch.Tensor)
                and scale.numel() == 1
                and scale.device == q.device
            )
            value = float(scale.float().cpu().item())
            assert math.isfinite(value) and value > 0
            scales[name] = value
        sinks = kwargs["sinks"]
        assert (
            isinstance(sinks, torch.Tensor)
            and sinks.shape == (32,)
            and sinks.device == q.device
        )
        assert sinks.dtype in (torch.bfloat16, torch.float32)
        sink_values = sinks.float().cpu().numpy()
        assert np.isfinite(sink_values).all()
        ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
        # Both extra calls own their out buffer; stock serving output is retained.
        scratch_out = torch.empty_like(output)
        stock = ua.unified_attention(out=scratch_out, **kwargs, skip_reduce=True)
        assert isinstance(stock, tuple) and len(stock) == 3
        assert stock[0].shape == (SLOTS, 32, SPLIT, 64)
        assert stock[1].shape == stock[2].shape == (SLOTS, 32, SPLIT)
        storage = torch.full(
            (SLOTS * 2 * SPLIT * len(FIELDS) + 128,),
            SENTINEL,
            dtype=torch.int32,
            device=q.device,
        )
        stats = storage[64:-64].reshape(SLOTS, 2, SPLIT, len(FIELDS))
        probe = ua.unified_attention(
            out=scratch_out, **kwargs, skip_reduce=True, probability_stats=stats
        )
        assert isinstance(probe, tuple) and len(probe) == 3
        partials = []
        for name, reference, observed in zip(
            ("accumulator", "maximum", "denominator"), stock, probe
        ):
            assert (
                reference.dtype == observed.dtype == torch.float32
                and reference.shape == observed.shape
            )
            assert bool(torch.isfinite(reference).all()) and bool(
                torch.isfinite(observed).all()
            )
            assert torch.equal(
                reference.view(torch.uint8), observed.view(torch.uint8)
            ), name
            reference_hash = array_hash(
                reference.cpu().contiguous().view(torch.uint8).numpy()
            )
            observed_hash = array_hash(
                observed.cpu().contiguous().view(torch.uint8).numpy()
            )
            assert reference_hash == observed_hash
            partials.append(
                dict(
                    name=name,
                    elements=reference.numel(),
                    exact=True,
                    finite=True,
                    stock_sha256=reference_hash,
                    probe_sha256=observed_hash,
                )
            )
        assert bool((storage[:64] == SENTINEL).all()) and bool(
            (storage[-64:] == SENTINEL).all()
        )
        cpu_stats = stats.cpu().numpy()
        totals = validate_stats(cpu_stats, cpu_lengths)
        record = dict(
            brief="v1",
            amendment=1,
            kind="zero_probability_sample",
            diagnostic_only=True,
            nomination_allowed=False,
            integration_allowed=False,
            counter_schema=COUNTER_SCHEMA,
            finite_V_certificate_assumed_for_predictor_count=True,
            actual_V_skips_performed=False,
            origin=self.origin,
            stage="decode_after_stock_attention",
            capturing=False,
            rank=rank,
            layer_id=layer_id,
            sample=len(previous),
            full_layer_ids=list(self.full_layers),
            slots=SLOTS,
            split=SPLIT,
            min_context=MIN_CONTEXT,
            sample_gap=SAMPLE_GAP,
            lengths=cpu_lengths.tolist(),
            request_ids=cpu_requests.tolist(),
            request_map_shape=list(request_map.shape),
            page_table_shape=list(table.shape),
            cache_pages=int(k.shape[0]),
            cache_shape=list(k.shape),
            cache_strides=list(k.stride()),
            page_size=64,
            kv_heads=4,
            q_heads=32,
            head_dim=64,
            q_dtype=str(q.dtype),
            kv_dtype=str(k.dtype),
            q_sha256=array_hash(q.contiguous().cpu().view(torch.uint8).numpy()),
            q_k_v_descales=scales,
            softmax_scale=float(kwargs["softmax_scale"]),
            sink_dtype=str(sinks.dtype),
            sinks=sink_values.tolist(),
            sink_sha256=array_hash(sink_values),
            partials=partials,
            fields=list(FIELDS),
            stats=cpu_stats.tolist(),
            stats_sha256=array_hash(cpu_stats),
            totals=totals,
            mapping=mapping,
            config_sha256=self.config_sha256,
            probe_sha256=self.source_sha256,
            backend_sha256=self.backend_sha256,
            sglang_pin=self.sglang_pin,
            baseline_aiter=BASE_AITER,
            baseline_sglang=BASE_SGLANG,
            runtime=self.identity,
            epoch_s=time.time(),
        )
        config_path = self.root / f"probability_config_tp{rank}.json"
        if config_path.exists():
            assert config_path.read_bytes() == self.config_body
        else:
            config_path.write_bytes(self.config_body)
        with (self.root / f"probability_tp{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.done[key] = [*previous, int(cpu_lengths.min())]
        expected = {(rank, layer) for layer in self.full_layers}
        if (
            all(len(self.done.get(key, [])) == 2 for key in expected)
            and rank not in self.completed
        ):
            complete = dict(
                brief="v1",
                amendment=1,
                kind="zero_probability_complete",
                rank=rank,
                sample_records=36,
                full_layer_ids=list(self.full_layers),
                diagnostic_only=True,
                nomination_allowed=False,
                integration_allowed=False,
                counter_schema=COUNTER_SCHEMA,
                finite_V_certificate_assumed_for_predictor_count=True,
                actual_V_skips_performed=False,
                origin=self.origin,
                config_sha256=self.config_sha256,
                probe_sha256=self.source_sha256,
                backend_sha256=self.backend_sha256,
                sglang_pin=self.sglang_pin,
                runtime=self.identity,
                epoch_s=time.time(),
            )
            with (self.root / f"probability_tp{rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(complete, allow_nan=False) + "\n")
            self.completed.add(rank)


def record_full_zero_probability(backend, layer, batch, kwargs, output):
    """Sample only long live eager decode, after ordinary stock attention."""
    if batch.forward_mode.name != "DECODE" or batch.spec_info is not None:
        return
    if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
        return
    if torch.cuda.is_current_stream_capturing() or batch.batch_size != SLOTS:
        return
    lengths = getattr(batch, "seq_lens_cpu", None)
    if lengths is None:
        return
    assert isinstance(lengths, torch.Tensor) and lengths.device.type == "cpu"
    assert lengths.dtype in (torch.int32, torch.int64) and lengths.shape == (SLOTS,)
    if int(lengths.min()) < MIN_CONTEXT:
        return
    from sglang.srt.runtime_context import get_exec, get_parallel

    graph = get_exec().graph.cuda_graph_config
    assert graph.decode.backend == graph.prefill.backend == "disabled"
    parallel = get_parallel()
    assert parallel.attn_tp_size == 2
    global _PROBE
    if _PROBE is None:
        _PROBE = ZeroProbabilityProbe(
            os.environ["SGLANG_GFX1250_ZERO_PROBABILITY_PROBE_OUT"],
            os.environ.get(
                "SGLANG_GFX1250_ZERO_PROBABILITY_PROBE_CONFIG",
                "/model/gpt-oss-120b-w-mxfp4-a-fp8/config.json",
            ),
        )
    _PROBE.observe(
        rank=parallel.attn_tp_rank,
        layer_id=layer.layer_id,
        lengths=lengths,
        requests=batch.req_pool_indices,
        request_map=backend.req_to_token,
        kwargs=kwargs,
        output=output,
    )
