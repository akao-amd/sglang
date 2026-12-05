"""BRIEF v1 + Amendment1: bounded diagnostic of actual full-attention KV codes.

This private opt-in records byte histograms and serial codec size accounting
from live full pages. It changes no KV, query, attention output or scales.
Its synchronizations make the diagnostic run unsuitable for performance.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch


THRESHOLDS = (8192, 24000)
SAMPLE_PAGES = 64
BASE_AITER = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
BASE_SGLANG = "a1deb9eead71624009248f5640fd07f49233d3ca"
_PROBE = None
PACKET_VALUES = (64, 128, 256, 512, 4096)


def constant_bit_summary(codes):
    """Count actual constant-bit packets; do not infer grouping from marginals."""
    assert codes.dtype == np.uint8 and codes.ndim == 1
    assert len(codes) > 0 and len(codes) % 4096 == 0
    geometries = []
    for count in PACKET_VALUES:
        blocks = codes.reshape(-1, count)
        and_codes = np.bitwise_and.reduce(blocks, axis=1)
        or_codes = np.bitwise_or.reduce(blocks, axis=1)
        bits = []
        for bit in range(8):
            zero = int(np.count_nonzero((or_codes & (1 << bit)) == 0))
            one = int(np.count_nonzero((and_codes & (1 << bit)) != 0))
            bits.append(
                dict(
                    bit=bit,
                    zero_packets=zero,
                    one_packets=one,
                    mixed_packets=len(blocks) - zero - one,
                )
            )
        geometries.append(dict(block_values=count, blocks=len(blocks), bits=bits))
    return dict(head_stream_values=len(codes), geometries=geometries)


def constant_bit_joint_summary(heads):
    """Exact same-coordinate four-head eligibility masks for each bit/size."""
    assert heads.dtype == np.uint8 and heads.ndim == 2 and heads.shape[0] == 4
    assert heads.shape[1] > 0 and heads.shape[1] % 4096 == 0
    geometries = []
    for count in PACKET_VALUES:
        blocks = heads.reshape(4, -1, count)
        and_codes = np.bitwise_and.reduce(blocks, axis=2)
        or_codes = np.bitwise_or.reduce(blocks, axis=2)
        common = and_codes | np.bitwise_not(or_codes)
        bits = []
        for bit in range(8):
            eligible = (common >> bit) & 1
            masks = (eligible * np.array([1, 2, 4, 8], dtype=np.uint8)[:, None]).sum(
                axis=0
            )
            bits.append(
                dict(
                    bit=bit,
                    head_mask_counts=np.bincount(
                        masks.astype(np.int64), minlength=16
                    ).tolist(),
                )
            )
        geometries.append(dict(block_values=count, blocks=blocks.shape[1], bits=bits))
    return dict(head_stream_values=heads.shape[1], geometries=geometries)


def code_summary(codes):
    """Summarize one head's byte stream, charging every format overhead."""
    assert codes.dtype == np.uint8 and codes.ndim == 1 and len(codes) > 0
    assert len(codes) % 512 == 0
    histogram = np.bincount(codes, minlength=256)
    probability = histogram[histogram > 0] / len(codes)
    geometries = []
    for count in (64, 128, 256, 512):
        blocks = codes.reshape(-1, count)
        exponents = (blocks >> 3) & 15
        frequencies = np.zeros((len(blocks), 16), dtype=np.int64)
        np.add.at(
            frequencies,
            (np.repeat(np.arange(len(blocks)), count), exponents.ravel()),
            1,
        )
        exceptions = count - np.sort(frequencies, axis=1)[:, -3:].sum(axis=1)
        compressed = 5 + count * 3 // 4 + (exceptions + 1) // 2
        payload = np.minimum(compressed, 1 + count)
        raw = compressed >= 1 + count
        index_bytes = (len(blocks) + 1) * 4
        dense = int(payload.sum()) + index_bytes
        aligned = {
            str(a): int(((payload + a - 1) // a * a).sum()) + index_bytes
            for a in (16, 32, 64, 128)
        }
        geometries.append(
            dict(
                block_values=count,
                blocks=len(blocks),
                raw_blocks=int(raw.sum()),
                compressed_blocks=int((~raw).sum()),
                exception_counts=np.bincount(exceptions, minlength=count + 1).tolist(),
                serialized_payload_bytes=int(payload.sum()),
                offset_table_bytes=index_bytes,
                dense_bytes=dense,
                independently_aligned_bytes=aligned,
            )
        )
    return dict(
        bytes=len(codes),
        sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
        histogram=histogram.tolist(),
        marginal_byte_entropy_bits=float(-(probability * np.log2(probability)).sum()),
        zero_codes=int(histogram[0] + histogram[128]),
        nan_codes=int(histogram[127] + histogram[255]),
        geometries=geometries,
        constant_bit_packets=constant_bit_summary(codes),
    )


def page_sample_plan(lengths, table, pages, threshold):
    """Select a bounded logical tail made only of completely live pages."""
    assert isinstance(lengths, list) and lengths
    assert all(type(n) is int and n >= 0 for n in lengths)
    assert table.ndim == 2 and table.shape[0] >= len(lengths)
    assert type(pages) is int and pages > 0
    seq = max(range(len(lengths)), key=lengths.__getitem__)
    length = lengths[seq]
    if length < threshold:
        return None
    end_page = length // 64
    begin_page = end_page - SAMPLE_PAGES
    assert begin_page >= 0 and end_page <= table.shape[1]
    ids = table[seq, begin_page:end_page].tolist()
    assert len(ids) == SAMPLE_PAGES
    assert all(type(i) is int and 0 <= i < pages for i in ids)
    assert len(set(ids)) == SAMPLE_PAGES, "Aliased full-page sample"
    return dict(
        sequence_index=seq,
        context=length,
        token_begin=begin_page * 64,
        token_end=end_page * 64,
        excluded_partial_tail=length % 64,
        physical_pages=ids,
    )


class KVCodeProbe:
    def __init__(self, root, config_path):
        self.root = Path(root)
        config_body = Path(config_path).read_bytes()
        config = json.loads(config_body)
        assert config["num_hidden_layers"] == 36
        assert config["num_attention_heads"] == 64
        assert config["num_key_value_heads"] == 8
        assert config["head_dim"] == 64
        assert len(config["layer_types"]) == 36
        assert set(config["layer_types"]) == {"full_attention", "sliding_attention"}
        self.full_layers = tuple(
            i
            for i, kind in enumerate(config["layer_types"])
            if kind == "full_attention"
        )
        assert len(self.full_layers) == 18
        self.config_sha256 = hashlib.sha256(config_body).hexdigest()
        self.config_body = config_body
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.backend_sha256 = hashlib.sha256(
            Path(__file__).with_name("aiter_backend.py").read_bytes()
        ).hexdigest()
        self.sglang_pin = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[5],
            text=True,
        ).strip()
        self.done = set()
        self.completed = set()
        self.root.mkdir(parents=True, exist_ok=True)

    def observe(
        self,
        *,
        rank,
        layer_id,
        key,
        value,
        table,
        lengths,
        k_scale,
        v_scale,
        capturing,
        prefill=True,
    ):
        if capturing or not prefill or layer_id not in self.full_layers:
            return
        assert type(rank) is int and rank in (0, 1)
        pending = [t for t in THRESHOLDS if (rank, layer_id, t) not in self.done]
        if not pending or max(lengths) < min(pending):
            return
        assert key.dtype == value.dtype == torch.float8_e4m3fn
        assert key.device == value.device == table.device
        assert key.ndim == value.ndim == 4
        assert key.shape == value.shape and key.shape[1:] == (64, 4, 64)
        assert key.stride() == value.stride() == (16384, 256, 64, 1)
        assert table.dtype in (torch.int32, torch.int64)
        assert table.ndim == 2 and table.shape[0] >= len(lengths)
        scales = {}
        for name, scale in (("k", k_scale), ("v", v_scale)):
            assert isinstance(scale, torch.Tensor) and scale.numel() == 1
            x = float(scale.detach().float().cpu().item())
            assert math.isfinite(x) and x > 0
            scales[name] = x
        table_cpu = table.detach().cpu().numpy()
        for threshold in pending:
            plan = page_sample_plan(lengths, table_cpu, key.shape[0], threshold)
            if plan is None:
                continue
            # Bounds and full-page liveness are checked on CPU before any gather.
            indices = torch.tensor(
                plan["physical_pages"], device=key.device, dtype=torch.int64
            )
            tensors = {}
            joint = {}
            for name, cache in (("k", key), ("v", value)):
                byte_pages = torch.index_select(cache.view(torch.uint8), 0, indices)
                byte_pages = byte_pages.detach().cpu().numpy()
                heads = byte_pages.transpose(2, 0, 1, 3).reshape(4, -1)
                tensors[name] = [code_summary(head) for head in heads]
                joint[name] = constant_bit_joint_summary(heads)
            record = dict(
                brief="v1",
                amendment=1,
                kind="kv_code_sample",
                diagnostic_only=True,
                nomination_allowed=False,
                baseline_aiter=BASE_AITER,
                baseline_sglang=BASE_SGLANG,
                config_sha256=self.config_sha256,
                probe_sha256=self.source_sha256,
                backend_sha256=self.backend_sha256,
                sglang_pin=self.sglang_pin,
                full_layer_ids=list(self.full_layers),
                rank=rank,
                layer_id=layer_id,
                threshold=threshold,
                stage="prefill_after_attention",
                captured_graph=False,
                page_size=64,
                kv_heads=4,
                head_dim=64,
                dtype="torch.float8_e4m3fn",
                device=str(key.device),
                cache_pages=key.shape[0],
                page_table_shape=list(table.shape),
                cache_strides=list(key.stride()),
                k_v_descales=scales,
                batch_lengths=lengths,
                selection=plan,
                tensors=tensors,
                tensor_constant_bit_joint=joint,
                epoch_s=time.time(),
                qualification="Actual live-page byte histograms and serial format sizes only; not hardware traffic, decoder work, gross energy, accuracy or ITL.",
            )
            path = self.root / f"kv_codes_tp{rank}.jsonl"
            config_path = self.root / f"kv_config_tp{rank}.json"
            if config_path.exists():
                assert config_path.read_bytes() == self.config_body
            else:
                config_path.write_bytes(self.config_body)
            with path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            self.done.add((rank, layer_id, threshold))
        expected = {(rank, layer, t) for layer in self.full_layers for t in THRESHOLDS}
        if expected <= self.done and rank not in self.completed:
            complete = dict(
                brief="v1",
                amendment=1,
                kind="kv_code_complete",
                rank=rank,
                sample_records=len(expected),
                full_layer_ids=list(self.full_layers),
                thresholds=list(THRESHOLDS),
                config_sha256=self.config_sha256,
                probe_sha256=self.source_sha256,
                backend_sha256=self.backend_sha256,
                sglang_pin=self.sglang_pin,
                diagnostic_only=True,
                nomination_allowed=False,
                epoch_s=time.time(),
            )
            with (self.root / f"kv_codes_tp{rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(complete) + "\n")
            self.completed.add(rank)


def record_full_kv_codes(backend, layer, batch, key, value, table, k_scale, v_scale):
    """Called only by the private opt-in, outside a captured prefill graph."""
    if torch.cuda.is_current_stream_capturing():
        return
    if batch.forward_mode.name != "EXTEND" or batch.spec_info is not None:
        return
    if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
        return
    # Graph capture's eager warmup is EXTEND and is not stream-capturing.
    # Its dummy batch has no scheduler-allocated CPU request slots. Require
    # that live-request mirror before initializing the probe or touching KV.
    request_slots = getattr(batch, "req_pool_indices_cpu", None)
    if request_slots is None:
        return
    assert isinstance(request_slots, torch.Tensor)
    assert request_slots.device.type == "cpu"
    assert request_slots.dtype in (torch.int32, torch.int64)
    assert request_slots.ndim == 1
    assert request_slots.numel() == batch.seq_lens_cpu.numel()
    from sglang.srt.runtime_context import get_exec, get_parallel

    assert (
        get_exec().graph.cuda_graph_config.prefill.backend == "disabled"
    ), "KV code probe requires resolved --cuda-graph-backend-prefill=disabled"
    global _PROBE
    if _PROBE is None:
        root = os.environ["SGLANG_GFX1250_KV_CODE_PROBE_OUT"]
        config = os.environ.get(
            "SGLANG_GFX1250_KV_CODE_PROBE_CONFIG",
            "/model/gpt-oss-120b-w-mxfp4-a-fp8/config.json",
        )
        _PROBE = KVCodeProbe(root, config)
    parallel = get_parallel()
    assert parallel.attn_tp_size == 2
    _PROBE.observe(
        rank=parallel.attn_tp_rank,
        layer_id=layer.layer_id,
        key=key,
        value=value,
        table=table,
        lengths=batch.seq_lens_cpu.tolist(),
        k_scale=k_scale,
        v_scale=v_scale,
        capturing=False,
    )
