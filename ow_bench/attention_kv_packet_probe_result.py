"""BRIEF v1 + Amendment1: strict direct constant-bit packet/joint accounting."""

import argparse
import hashlib
import json
from pathlib import Path

from attention_kv_code_probe_result import require, validate as validate_original


PACKET_VALUES = (64, 128, 256, 512, 4096)


def validate_counts(summary, histogram):
    total = sum(histogram)
    require(summary["head_stream_values"] == total, "Wrong constant-bit head extent")
    geometries = summary["geometries"]
    require(
        [g["block_values"] for g in geometries] == list(PACKET_VALUES),
        "Wrong constant-bit packet schedule",
    )
    for geometry in geometries:
        size = geometry["block_values"]
        blocks = total // size
        require(
            type(geometry["blocks"]) is int and geometry["blocks"] == blocks,
            "Wrong constant-bit packet count",
        )
        require(
            len(geometry["bits"]) == 8
            and [b["bit"] for b in geometry["bits"]] == list(range(8)),
            "Wrong bit inventory",
        )
        for bit in geometry["bits"]:
            require(type(bit["bit"]) is int, "Invalid bit ID")
            require(
                all(
                    type(bit[k]) is int and bit[k] >= 0
                    for k in ("zero_packets", "one_packets", "mixed_packets")
                ),
                "Invalid constant-bit count",
            )
            zero, one, mixed = (
                bit[k] for k in ("zero_packets", "one_packets", "mixed_packets")
            )
            require(zero + one + mixed == blocks, "Missing packet states")
            ones = sum(
                n for value, n in enumerate(histogram) if value & (1 << bit["bit"])
            )
            zeros = total - ones
            require(
                one * size + mixed <= ones <= (one + mixed) * size - mixed,
                "One-packet counts incompatible with histogram",
            )
            require(
                zero * size + mixed <= zeros <= (zero + mixed) * size - mixed,
                "Zero-packet counts incompatible with histogram",
            )
    return geometries


def validate(root, **options):
    original = validate_original(root, **options)
    root = Path(root)
    audited = []
    for rank in (0, 1):
        rows = [
            json.loads(line)
            for line in (root / f"kv_codes_tp{rank}.jsonl").read_text().splitlines()
        ][:-1]
        for row in rows:
            joint = row["tensor_constant_bit_joint"]
            require(set(joint) == {"k", "v"}, "Missing tensor joint masks")
            for tensor in ("k", "v"):
                heads = row["tensors"][tensor]
                head_geometries = [
                    validate_counts(h["constant_bit_packets"], h["histogram"])
                    for h in heads
                ]
                item = joint[tensor]
                require(
                    type(item["head_stream_values"]) is int
                    and item["head_stream_values"] == 262144,
                    "Wrong joint head extent",
                )
                require(
                    [g["block_values"] for g in item["geometries"]]
                    == list(PACKET_VALUES),
                    "Wrong joint packet schedule",
                )
                for index, geometry in enumerate(item["geometries"]):
                    size, blocks = (
                        geometry["block_values"],
                        262144 // geometry["block_values"],
                    )
                    require(
                        type(geometry["blocks"]) is int
                        and geometry["blocks"] == blocks,
                        "Wrong joint packet count",
                    )
                    require(
                        len(geometry["bits"]) == 8
                        and [b["bit"] for b in geometry["bits"]] == list(range(8)),
                        "Wrong joint bit inventory",
                    )
                    for bit in geometry["bits"]:
                        require(type(bit["bit"]) is int, "Invalid joint bit ID")
                        counts = bit["head_mask_counts"]
                        require(
                            isinstance(counts, list)
                            and len(counts) == 16
                            and all(type(n) is int and n >= 0 for n in counts),
                            "Invalid head-mask counts",
                        )
                        require(sum(counts) == blocks, "Wrong joint mask total")
                        for head in range(4):
                            measured = head_geometries[head][index]["bits"][bit["bit"]]
                            eligible = (
                                measured["zero_packets"] + measured["one_packets"]
                            )
                            require(
                                sum(
                                    n
                                    for mask, n in enumerate(counts)
                                    if mask & (1 << head)
                                )
                                == eligible,
                                "Joint masks disagree with head packet eligibility",
                            )
                        audited.append(
                            dict(
                                rank=rank,
                                layer=row["layer_id"],
                                threshold=row["threshold"],
                                tensor=tensor,
                                block_values=size,
                                bit=bit["bit"],
                                blocks=blocks,
                                head_mask_counts=counts,
                            )
                        )
    require(len(audited) == 72 * 2 * 5 * 8, "Incomplete joint sample inventory")
    return dict(
        brief="v1",
        amendment=1,
        status="direct_packet_diagnostic_complete",
        original_collection=original,
        joint_rows=audited,
        direct_joint_records=len(audited),
        diagnostic_only=True,
        nomination_allowed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        qualification="Direct bounded benchmark random-ID KV packet and same-coordinate head masks only. Marginal consistency does not replace collector source/byte provenance. No hardware traffic, natural-text eligibility, native codec numerics or gross-J nomination.",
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
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("original_collection", "joint_rows")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
