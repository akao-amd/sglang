#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: complete two-rank B12 routing histogram audit.

Report measured benchmark expert loads and row-tile reuse. This diagnostic
does not qualify the packed FC2 candidate, memory lifecycle or serving time.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
PROBE = (
    ROOT / "python/sglang/srt/layers/moe/fused_moe_triton/routing_histogram_probe.py"
)
spec = importlib.util.spec_from_file_location("routing_histogram_probe", PROBE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def validate(rank_rows, *, sglang_pin, aiter_pin, probe_sha256, frontend_sha256):
    assert set(rank_rows) == {0, 1}
    histograms, manifests, summaries = {}, [], []
    for rank, rows in sorted(rank_rows.items()):
        assert len(rows) == 722
        assert all(
            r["brief"] == "v1 + Amendment1"
            and type(r["rank"]) is int
            and r["rank"] == rank
            for r in rows
        )
        manifest, complete = rows[0], rows[-1]
        assert manifest["kind"] == "manifest" and manifest["status"] == "collecting"
        assert (
            manifest["sglang_head"] == sglang_pin
            and manifest["aiter_head"] == aiter_pin
        )
        assert manifest["probe_sha256"] == probe_sha256
        assert manifest["frontend_sha256"] == frontend_sha256
        assert re.fullmatch("[0-9a-f]{64}", manifest["config_sha256"])
        assert all(
            manifest[k] == v
            for k, v in dict(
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
            ).items()
        )
        assert complete["kind"] == "complete"
        assert (
            complete["samples"] == 20
            and complete["layers"] == 36
            and complete["records"] == 720
        )
        assert len(complete["pass_keys"]) == len(set(complete["pass_keys"])) == 20
        manifests.append(manifest)
        rank_layers, rank_hist, pass_contexts = {}, {}, {}
        for index, row in enumerate(rows[1:-1]):
            sample, layer = divmod(index, 36)
            assert (
                row["kind"] == "histogram"
                and row["sample"] == sample
                and row["layer"] == layer
            )
            assert type(row["sample"]) is int and type(row["layer"]) is int
            ctx = row["context"]
            assert ctx["batch_size"] == 168 and ctx["forward_mode"] == "decode"
            assert (
                ctx["min_context"] >= 24000 and ctx["max_context"] >= ctx["min_context"]
            )
            assert ctx["pass_key"] == complete["pass_keys"][sample]
            assert re.fullmatch("[0-9a-f]{64}", ctx["pass_key"])
            if sample in pass_contexts:
                assert (
                    ctx == pass_contexts[sample]
                ), "Different layer contexts within one decode pass"
            pass_contexts[sample] = ctx
            address = row["weight_address"]
            assert type(address) is int and address > 0
            if layer in rank_layers:
                assert rank_layers[layer] == address
            rank_layers[layer] = address
            metrics = probe.histogram_metrics(row["counts"], row["raw_offsets"])
            assert row["metrics"] == metrics
            rank_hist[sample, layer] = row
            summaries.append(metrics)
        assert len(set(rank_layers.values())) == 36
        histograms[rank] = rank_hist
    assert manifests[0]["config_sha256"] == manifests[1]["config_sha256"]
    for key in histograms[0]:
        a, b = histograms[0][key], histograms[1][key]
        assert (
            a["context"] == b["context"]
        ), "Different scheduler passes across TP ranks"
        assert (
            a["counts"] == b["counts"] and a["raw_offsets"] == b["raw_offsets"]
        ), "Different TP router histograms"
    by_layer = []
    for layer in range(36):
        observations = [histograms[0][s, layer]["metrics"] for s in range(20)]
        by_layer.append(
            dict(
                layer=layer,
                metrics={
                    key: dict(
                        min=min(r[key] for r in observations),
                        median=statistics.median(r[key] for r in observations),
                        max=max(r[key] for r in observations),
                    )
                    for key in observations[0]
                },
            )
        )
    return dict(
        brief="v1 + Amendment1",
        status="pass",
        ranks=2,
        samples_per_rank=20,
        layers_per_sample=36,
        histogram_records=1440,
        exact_tp_joins=720,
        sglang_pin=sglang_pin,
        aiter_pin=aiter_pin,
        metrics={
            key: dict(
                min=min(r[key] for r in summaries),
                median=statistics.median(r[key] for r in summaries),
                max=max(r[key] for r in summaries),
            )
            for key in summaries[0]
        },
        per_layer=by_layer,
        optimization_nominated=False,
        caveat=__doc__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--sglang-pin", required=True)
    parser.add_argument("--aiter-pin", required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--frontend-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    paths = [args.results / ("moe_routing_tp" + str(r) + ".jsonl") for r in (0, 1)]
    rows = {
        r: [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        for r, p in enumerate(paths)
    }
    result = validate(
        rows,
        sglang_pin=args.sglang_pin,
        aiter_pin=args.aiter_pin,
        probe_sha256=args.probe_sha256,
        frontend_sha256=args.frontend_sha256,
    )
    result["input_sha256"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (*paths, Path(__file__))
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("per_layer", "input_sha256")}
        )
    )


if __name__ == "__main__":
    main()
