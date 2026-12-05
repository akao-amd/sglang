"""BRIEF v1 + Amendment1: strict actual-KV diagnostic accounting, never rank ITL."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integers(values, count, total):
    require(isinstance(values, list) and len(values) == count, "Wrong histogram extent")
    require(all(type(v) is int and v >= 0 for v in values), "Invalid histogram count")
    require(sum(values) == total, "Wrong histogram total")


def head_accounting(head):
    require(
        type(head["bytes"]) is int and head["bytes"] == 262144,
        "Wrong sampled head bytes",
    )
    require(re.fullmatch(r"[0-9a-f]{64}", head["sha256"]), "Missing byte digest")
    integers(head["histogram"], 256, head["bytes"])
    h = head["histogram"]
    require(head["zero_codes"] == h[0] + h[128], "Wrong signed-zero count")
    require(head["nan_codes"] == h[127] + h[255], "Wrong NaN-code count")
    probability = [n / head["bytes"] for n in h if n]
    entropy = -sum(p * math.log2(p) for p in probability)
    require(
        math.isclose(
            entropy, head["marginal_byte_entropy_bits"], abs_tol=1e-12, rel_tol=1e-12
        ),
        "Wrong marginal entropy",
    )
    geometries = head["geometries"]
    require(
        len(geometries) == 4
        and [g["block_values"] for g in geometries] == [64, 128, 256, 512],
        "Wrong block geometry schedule",
    )
    for g in geometries:
        count = g["block_values"]
        require(
            all(
                type(g[k]) is int and g[k] >= 0
                for k in (
                    "block_values",
                    "blocks",
                    "raw_blocks",
                    "compressed_blocks",
                    "serialized_payload_bytes",
                    "offset_table_bytes",
                    "dense_bytes",
                )
            ),
            "Invalid geometry count",
        )
        blocks = head["bytes"] // count
        require(g["blocks"] == blocks, "Wrong block count")
        integers(g["exception_counts"], count + 1, blocks)
        payload = 0
        raw = 0
        aligned = {str(a): 0 for a in (16, 32, 64, 128)}
        for exceptions, instances in enumerate(g["exception_counts"]):
            compressed = 5 + count * 3 // 4 + (exceptions + 1) // 2
            raw += instances * int(compressed >= count + 1)
            size = min(compressed, count + 1)
            payload += instances * size
            for a in (16, 32, 64, 128):
                aligned[str(a)] += instances * ((size + a - 1) // a * a)
        index = (blocks + 1) * 4
        require(
            g["raw_blocks"] == raw and g["compressed_blocks"] == blocks - raw,
            "Wrong raw fallback accounting",
        )
        require(
            g["serialized_payload_bytes"] == payload
            and g["offset_table_bytes"] == index,
            "Missing payload/header/index bytes",
        )
        require(g["dense_bytes"] == payload + index, "Wrong dense size")
        require(
            g["independently_aligned_bytes"]
            == {a: n + index for a, n in aligned.items()},
            "Wrong independent block padding",
        )


def validate(root, *, sglang_pin, probe_sha256, backend_sha256, native=True):
    root = Path(root)
    require(re.fullmatch(r"[0-9a-f]{40}", sglang_pin), "Invalid immutable pin")
    for digest in (probe_sha256, backend_sha256):
        require(
            re.fullmatch(r"[0-9a-f]{64}", digest), "Invalid expected source receipt"
        )
    configs = [(root / f"kv_config_tp{rank}.json").read_bytes() for rank in (0, 1)]
    require(configs[0] == configs[1], "Ranks used different model config bytes")
    cfg = json.loads(configs[0])
    require(
        cfg["num_hidden_layers"] == 36
        and cfg["num_attention_heads"] == 64
        and cfg["num_key_value_heads"] == 8
        and cfg["head_dim"] == 64,
        "Wrong model geometry",
    )
    require(
        len(cfg["layer_types"]) == 36
        and set(cfg["layer_types"]) == {"sliding_attention", "full_attention"},
        "Wrong declared layer kinds",
    )
    full = [i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"]
    require(len(full) == 18, "Expected all 18 full-attention layers")
    cfg_sha = hashlib.sha256(configs[0]).hexdigest()
    schedule = {(layer, t) for layer in full for t in (8192, 24000)}
    audited = []
    for rank in (0, 1):
        rows = [
            json.loads(line)
            for line in (root / f"kv_codes_tp{rank}.jsonl").read_text().splitlines()
        ]
        require(
            len(rows) == 37 and rows[-1]["kind"] == "kv_code_complete",
            "Missing or repeated terminal collection",
        )
        samples, complete = rows[:-1], rows[-1]
        require(
            all(r["kind"] == "kv_code_sample" for r in samples),
            "Unexpected collection kind",
        )
        require(
            {(r["layer_id"], r["threshold"]) for r in samples} == schedule,
            "Incomplete/duplicate layer-stage coverage",
        )
        for row in rows:
            require(
                row["brief"] == "v1" and row["amendment"] == 1, "Wrong brief version"
            )
            require(type(row["rank"]) is int and row["rank"] == rank, "Wrong TP rank")
            require(
                row["diagnostic_only"] is True and row["nomination_allowed"] is False,
                "Diagnostic mislabelled as nomination",
            )
            require(
                row["config_sha256"] == cfg_sha
                and row["probe_sha256"] == probe_sha256
                and row["backend_sha256"] == backend_sha256
                and row["sglang_pin"] == sglang_pin,
                "Wrong immutable/config source receipts",
            )
            require(row["full_layer_ids"] == full, "Wrong full-layer inventory")
            require(
                math.isfinite(row["epoch_s"]) and row["epoch_s"] > 0,
                "Missing timestamp",
            )
        require(
            complete["sample_records"] == 36
            and complete["thresholds"] == [8192, 24000],
            "Wrong terminal coverage",
        )
        for row in samples:
            require(
                type(row["layer_id"]) is int and type(row["threshold"]) is int,
                "Invalid layer/stage ID",
            )
            require(
                row["baseline_aiter"] == "40c2bdd475e5b0b726394e65e3e1bc460606396e"
                and row["baseline_sglang"]
                == "a1deb9eead71624009248f5640fd07f49233d3ca",
                "Wrong named baseline",
            )
            require(
                row["stage"] == "prefill_after_attention"
                and row["captured_graph"] is False,
                "Wrong capture/stage origin",
            )
            require(
                row["page_size"] == 64
                and row["kv_heads"] == 4
                and row["head_dim"] == 64
                and row["dtype"] == "torch.float8_e4m3fn",
                "Wrong served KV representation",
            )
            require(row["cache_strides"] == [16384, 256, 64, 1], "Wrong NHD strides")
            if native:
                require(
                    re.fullmatch(r"cuda:\d+", row["device"]),
                    "Expected native GPU cache sample",
                )
            lengths, selected = row["batch_lengths"], row["selection"]
            require(
                isinstance(lengths, list)
                and lengths
                and all(type(n) is int and n >= 0 for n in lengths),
                "Wrong actual lengths",
            )
            sequence = selected["sequence_index"]
            require(
                type(sequence) is int and 0 <= sequence < len(lengths),
                "Wrong selected sequence",
            )
            context = lengths[sequence]
            require(
                context == max(lengths)
                and context == selected["context"]
                and context >= row["threshold"],
                "Selected context does not qualify",
            )
            require(
                selected["token_end"] == context // 64 * 64
                and selected["token_begin"] == selected["token_end"] - 4096
                and selected["token_begin"] >= 0,
                "Wrong live full-page span",
            )
            require(
                selected["excluded_partial_tail"] == context % 64,
                "Partial tail was counted",
            )
            shape = row["page_table_shape"]
            require(
                len(shape) == 2
                and shape[0] >= len(lengths)
                and shape[1] * 64 >= selected["token_end"],
                "Page table does not cover sample",
            )
            ids = selected["physical_pages"]
            require(
                type(row["cache_pages"]) is int and row["cache_pages"] > 0,
                "Wrong backing page count",
            )
            require(
                len(ids) == len(set(ids)) == 64
                and all(type(i) is int and 0 <= i < row["cache_pages"] for i in ids),
                "Aliased/OOB page sample",
            )
            require(
                set(row["k_v_descales"]) == {"k", "v"}
                and all(
                    math.isfinite(x) and x > 0 for x in row["k_v_descales"].values()
                ),
                "Wrong actual K/V scales",
            )
            require(set(row["tensors"]) == {"k", "v"}, "Missing K/V stream")
            for name, heads in row["tensors"].items():
                require(len(heads) == 4, "Missing TP-local head")
                for head_id, head in enumerate(heads):
                    head_accounting(head)
                    audited.append(
                        dict(
                            rank=rank,
                            layer=row["layer_id"],
                            threshold=row["threshold"],
                            context=context,
                            tensor=name,
                            head=head_id,
                            byte_entropy=head["marginal_byte_entropy_bits"],
                            zero_codes=head["zero_codes"],
                            nan_codes=head["nan_codes"],
                            geometries=head["geometries"],
                        )
                    )
    return dict(
        brief="v1",
        amendment=1,
        status="diagnostic_complete",
        sample_records=72,
        head_streams=len(audited),
        sampled_bytes=72 * 2 * 4 * 262144,
        native_device_required=native,
        full_layer_ids=full,
        config_sha256=cfg_sha,
        sglang_pin=sglang_pin,
        probe_sha256=probe_sha256,
        backend_sha256=backend_sha256,
        rows=audited,
        diagnostic_only=True,
        nomination_allowed=False,
        qualification="Actual live-page histograms and lossless serial size accounting only. Two stages may share a sample when prefill jumps across thresholds. No hardware-byte, decoder-energy, accuracy or ITL claim.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--sglang-pin", required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--backend-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = validate(
        args.results,
        sglang_pin=args.sglang_pin,
        probe_sha256=args.probe_sha256,
        backend_sha256=args.backend_sha256,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
