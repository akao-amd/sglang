"""A/B of the gpt-oss-120b TP2 decode MoE: the stock W4A8 path vs the prepared MegaMoE core.

Partial runtime, not a server: each of the two processes (one per TP rank, one GPU each)
prepares the MoE weights of all decoder layers exactly as SGLang does, then replays the MoE
phase of one decode step (every layer, back to back, in one graph) for each arm. Both ranks
run the same arm at the same time, so a two-partition card sees both partitions busy, as
in serving.

Arms (both start from the router logits; the router GEMM is excluded from both):
  stock          aiter_w4a8_gfx1250_forward: fused decode routing, gather + static FP8
                 quant, FC1 (+SwiGLU, requant), FC2 (+combine) on the gluon kernels.
  megamoe:G<g>:O<o>
                 aiter top-k, then the prepared GptOssMegaMoEEngine (one persistent launch
                 per layer), resident grid = g workgroups per CU, FC1->FC2 overlap o.
Both return the rank's TP partial, before the all-reduce.

Routing: served per-layer expert counts at 168 rows (gpt_oss_c168_routing_counts.json),
reconstructed into a legal top-4 assignment and encoded as router logits.
Weights: --model <gpt-oss-120b W-MXFP4 A-FP8 Quark checkpoint> loads each rank's real
shard with SGLang's slicing; without --model, synthetic weights of the same shapes.

Launch (one card = two GPUs):
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node 2 bench_gpt_oss_megamoe_ab.py \
      --model /path/gpt-oss-120b-w-mxfp4-a-fp8 --arms stock,megamoe:G3:O1,megamoe:G1:O1
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

# The serving configuration of the stock path (TP2, 32k, c168). Set before any SGLang or
# aiter import: both read these at import time. An existing environment value wins.
STOCK_ENV = {
    "ENABLE_CK": "0",
    "SGLANG_USE_AITER": "1",
    "SGLANG_GFX1250_W4A8_BACKEND": "triton",
    "SGLANG_GFX1250_W4A8_KERNEL_GATHER": "0",
    "SGLANG_GFX1250_W4A8_FLYDSL": "1",
    "SGLANG_GFX1250_W4A8_FLYDSL_MIN_TOKENS": "384",
    "SGLANG_GFX1250_W4A8_FUSED_GATHER_QUANT": "1",
    "SGLANG_GFX1250_W4A8_BYPASS_TOPK": "1",
    "AITER_32K_MOE_UP_ROW_TILES": "1",
    "AITER_FUSED_ROUTING_DECODE": "1",
    "AITER_TRITON_USE_HERD": "0",
    "AITER_GPT_OSS_SPARSE_FC1_WMMA": "1",
    "AITER_GPT_OSS_SPARSE_FC1_EPILOGUE": "1",
    "AITER_GPT_OSS_MOE_GENERAL": "1",
    "AITER_GPT_OSS_FC1_WEIGHT_N_BOUND": "1",
    "AITER_GPT_OSS_FC1_EPILOGUE_ROW8": "1",
    "SGLANG_GFX1250_W4A8_ZERO_PAD_FC1": "1",
    "SGLANG_GFX1250_W4A8_ZERO_PAD_FC2_K": "1",
    "SGLANG_GFX1250_W4A8_ZERO_PAD_GENERAL": "1",
}
for _key, _value in STOCK_ENV.items():
    os.environ.setdefault(_key, _value)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

E, H, I_FULL, TOPK = 128, 2880, 2880, 4
TP = 2
I_RANK = I_FULL // TP
HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", help="Quark W-MXFP4 A-FP8 gpt-oss-120b checkpoint dir; synthetic weights if omitted")
    p.add_argument("--routing", default=str(HERE / "gpt_oss_c168_routing_counts.json"))
    p.add_argument("--samples", default="0,5,10,15", help="routing sample indices (decode steps)")
    p.add_argument("--layers", type=int, default=36)
    p.add_argument("--arms", default="stock,megamoe:G3:O1",
                   help="comma list: stock | megamoe:G<1|2|3>:O<0|1>; the first arm is the baseline")
    p.add_argument("--replays", type=int, default=20, help="timed graph replays per arm, sample and round")
    p.add_argument("--warmup-s", type=float, default=10.0,
                   help="seconds of baseline replays on both ranks before timing (clocks and power settle)")
    p.add_argument("--rounds", type=int, default=3, help="rounds of the arm sequence; the baseline also closes it")
    p.add_argument("--check", action="store_true", help="compare each arm's output to the baseline (sample 0)")
    p.add_argument("--trace", help="directory for one torch-profiler trace per arm (rank 0, sample 0)")
    p.add_argument("--out", default="gpt_oss_megamoe_ab.json")
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def parse_arm(name):
    if name == "stock":
        return dict(name=name, kind="stock")
    kind, g, o = name.split(":")
    if kind != "megamoe" or g[0] != "G" or o[0] != "O":
        raise ValueError(f"bad arm {name!r}: expected stock or megamoe:G<g>:O<o>")
    return dict(name=name, kind="megamoe", cta_per_cu=int(g[1:]), overlap=bool(int(o[1:])))


# ---------------------------------------------------------------- weights (loaded layout)
def synthetic_layer(layer, rank, device):
    """Loaded-layout buffers (unpadded, gate/up separated), random payloads."""
    g = torch.Generator(device=device).manual_seed(1000 * layer + rank)
    u8 = dict(dtype=torch.uint8, device=device, generator=g)
    return dict(
        w13=torch.randint(0, 256, (E, 2 * I_RANK, H // 2), **u8),
        w13_scale=torch.randint(118, 128, (E, 2 * I_RANK, H // 32), **u8),
        w13_bias=torch.randn((E, 2 * I_RANK), device=device, generator=g) * 0.5,
        w2=torch.randint(0, 256, (E, H, I_RANK // 2), **u8),
        w2_scale=torch.randint(118, 128, (E, H, I_RANK // 32), **u8),
        w2_bias=(torch.randn((E, H), device=device, generator=g) * 0.5) if rank == 0
        else torch.zeros((E, H), device=device),
        # Static FP8 scales sized so neither GEMM input exceeds the e4m3 range.
        a13=torch.tensor(0.01, device=device),
        a2=torch.tensor(0.25, device=device),
    )


class Checkpoint:
    def __init__(self, path):
        from safetensors import safe_open

        self.path = Path(path)
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.safe_open = safe_open
        self.handles = {}

    def get(self, name):
        f = self.index[name]
        if f not in self.handles:
            self.handles[f] = self.safe_open(str(self.path / f), framework="pt", device="cpu")
        return self.handles[f].get_tensor(name)


def checkpoint_layer(ckpt, layer, rank, device):
    """The rank's shard, sliced as SGLang's Quark per-expert loader does."""
    lo, hi = rank * I_RANK, (rank + 1) * I_RANK
    out = dict(
        w13=torch.empty((E, 2 * I_RANK, H // 2), dtype=torch.uint8),
        w13_scale=torch.empty((E, 2 * I_RANK, H // 32), dtype=torch.uint8),
        w13_bias=torch.empty((E, 2 * I_RANK), dtype=torch.float32),
        w2=torch.empty((E, H, I_RANK // 2), dtype=torch.uint8),
        w2_scale=torch.empty((E, H, I_RANK // 32), dtype=torch.uint8),
        w2_bias=torch.zeros((E, H), dtype=torch.float32),
    )
    a13 = a2 = 0.0
    for e in range(E):
        p = f"model.layers.{layer}.mlp.experts.{e}."
        for src, dst in (("gate_up_proj.weight", "w13"), ("gate_up_proj.weight_scale", "w13_scale"),
                         ("gate_up_proj.bias", "w13_bias")):
            t = ckpt.get(p + src)  # rows interleaved [g0, u0, g1, u1, ...]
            out[dst][e, :I_RANK] = t[0::2][lo:hi].to(out[dst].dtype)
            out[dst][e, I_RANK:] = t[1::2][lo:hi].to(out[dst].dtype)
        out["w2"][e] = ckpt.get(p + "down_proj.weight")[:, lo // 2: hi // 2]
        out["w2_scale"][e] = ckpt.get(p + "down_proj.weight_scale")[:, lo // 32: hi // 32]
        if rank == 0:
            out["w2_bias"][e] = ckpt.get(p + "down_proj.bias").float()
        a13 = max(a13, float(ckpt.get(p + "gate_up_proj.input_scale")))
        a2 = max(a2, float(ckpt.get(p + "down_proj.input_scale")))
    out = {k: v.to(device) for k, v in out.items()}
    out["a13"] = torch.tensor(a13, dtype=torch.float32, device=device)
    out["a2"] = torch.tensor(a2, dtype=torch.float32, device=device)
    return out


# ---------------------------------------------------------------- routing
def legal_ids(counts, rows):
    """A top-4 assignment with these per-expert counts (each expert on distinct rows)."""
    assert len(counts) == E and sum(counts) == rows * TOPK and max(counts) <= rows
    slots = [[] for _ in range(rows)]
    for expert in sorted(range(E), key=lambda e: (-counts[e], e)):
        for row in sorted(range(rows), key=lambda r: (len(slots[r]), r))[: counts[expert]]:
            slots[row].append(expert)
    assert all(len(s) == TOPK and len(set(s)) == TOPK for s in slots)
    return torch.tensor(slots, dtype=torch.long)


def router_logits(counts, rows, generator):
    ids = legal_ids(counts, rows)
    logits = torch.randn((rows, E), generator=generator).clamp_(-3.5, 3.5)
    logits.scatter_(1, ids, 6.0 + torch.rand((rows, TOPK), generator=generator) * 2.0)
    return logits.to(torch.bfloat16)


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != TP:
        raise SystemExit(f"run with torchrun --nproc-per-node {TP} (one process per TP rank)")
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)

    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
        aiter_w4a8_gfx1250_forward,
        prepare_w4a8_gfx1250_flydsl_weights,
    )
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import QuarkW4A8MXFp4MoE

    arms = [parse_arm(a) for a in args.arms.split(",")]
    if any(a["kind"] == "megamoe" for a in arms):
        from aiter.ops.flydsl.gpt_oss_mega_moe import GptOssMegaMoEEngine
        from aiter.ops.triton.moe.moe_routing.topk import topk as aiter_topk
        from sglang.srt.layers.moe.fused_moe_triton.gpt_oss_megamoe import MAX_ROWS, make_binding

    routing = json.loads(Path(args.routing).read_text())
    rows = routing["rows"]
    samples = [int(s) for s in args.samples.split(",")]
    L = args.layers
    log = (lambda *m: print(f"[{time.strftime('%H:%M:%S')}]", *m, flush=True)) if rank == 0 else (lambda *m: None)

    # Weights: loaded layout -> SGLang's FlyDSL layout (+ gluon views), per layer.
    t0 = time.time()
    ckpt = Checkpoint(args.model) if args.model else None
    layers = []
    for layer in range(L):
        raw = checkpoint_layer(ckpt, layer, rank, device) if ckpt else synthetic_layer(layer, rank, device)
        fw = prepare_w4a8_gfx1250_flydsl_weights(
            raw["w13"], raw["w13_scale"], raw["w13_bias"], raw["w2"], raw["w2_scale"], raw["w2_bias"])
        layers.append(dict(fw=fw, a13=raw["a13"], a2=raw["a2"],
                           gemm=QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(SimpleNamespace(flydsl_weights=fw), None)))
        del raw
    torch.cuda.synchronize()
    log(f"weights ({'checkpoint' if ckpt else 'synthetic'}) prepared for {L} layers in {time.time() - t0:.0f} s; "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    # Static inputs: hidden states per layer; logits buffers refilled per routing sample.
    g = torch.Generator().manual_seed(args.seed)
    x = [(torch.randn((rows, H), generator=g) * 0.5).to(torch.bfloat16).to(device) for _ in range(L)]
    logits = [torch.empty((rows, E), dtype=torch.bfloat16, device=device) for _ in range(L)]
    sample_logits = {s: [router_logits(routing["samples"][s][l], rows, torch.Generator().manual_seed(
        args.seed + 100 * s + l)) for l in range(L)] for s in samples}

    def load_sample(s):
        for l in range(L):
            logits[l].copy_(sample_logits[s][l], non_blocking=True)

    # Arms.
    shared = None
    for arm in arms:
        if arm["kind"] != "megamoe":
            continue
        if shared is None:
            shared = torch.empty((MAX_ROWS, H), dtype=torch.bfloat16, device=device)
        arm["bindings"] = []
        for lw in layers:
            b = make_binding(lw["fw"], lw["a13"], lw["a2"], rank, (rows,), GptOssMegaMoEEngine, shared,
                             overlap=arm["overlap"], cta_per_cu=arm["cta_per_cu"])
            if not b.supports(rows):
                raise SystemExit(f"{arm['name']}: engine refused {rows} rows: {b.engine.refusal_reasons}")
            arm["bindings"].append(b)
        log(f"{arm['name']}: prepared {L} engines, workspace {sum(b.workspace_bytes for b in arm['bindings']) / 2**20:.0f} MiB")

    def layer_call(arm, l):
        if arm["kind"] == "stock":
            lw = layers[l]
            return aiter_w4a8_gfx1250_forward(
                hidden_states=x[l], router_logits=logits[l], topk=TOPK, a13_scale=lw["a13"], a2_scale=lw["a2"],
                gemm1_alpha=1.702, gemm1_limit=7.0, renormalize=True, apply_router_weight_on_input=False,
                expert_map=None, num_local_experts=E, **lw["gemm"])
        weights, ids, _ = aiter_topk(logits[l], TOPK, weights_dtype=torch.float32, ids_dtype=torch.int32)
        out = arm["bindings"][l].forward(x[l], weights, ids)
        if out is None:
            raise RuntimeError(f"{arm['name']} layer {l}: binding declined the launch")
        return out

    def step(arm):
        return [layer_call(arm, l) for l in range(L)]

    # Numerics (sample 0, eager): each arm vs the baseline, per layer.
    load_sample(samples[0])
    report = dict(args=vars(args), rank=rank, rows=rows, layers=L, env={k: os.environ[k] for k in STOCK_ENV},
                  weights="checkpoint" if ckpt else "synthetic", arms=[a["name"] for a in arms], check={}, timing=[])
    for arm in arms:  # warm-up and JIT, both ranks
        step(arm)
        torch.cuda.synchronize()
    if args.check:
        # Clone per layer: the MegaMoE arm writes every layer into one shared buffer.
        ref = [layer_call(arms[0], l).float().clone() for l in range(L)]
        for arm in arms[1:]:
            got = [layer_call(arm, l).float().clone() for l in range(L)]
            rel = [float((a - b).norm() / b.norm().clamp_min(1e-30)) for a, b in zip(got, ref)]
            bits = [int((a != b).sum()) for a, b in zip(got, ref)]
            bad = (sum(int((~t.isfinite()).sum()) for t in ref), sum(int((~t.isfinite()).sum()) for t in got))
            report["check"][arm["name"]] = dict(max_rel_l2=max(rel), mean_rel_l2=statistics.mean(rel),
                                                differing_values_max_layer=max(bits), values_per_layer=rows * H,
                                                nonfinite_baseline=bad[0], nonfinite_arm=bad[1])
            log(f"check {arm['name']} vs {arms[0]['name']}: rel L2 max {max(rel):.2e} mean {statistics.mean(rel):.2e}; "
                f"max differing values/layer {max(bits)}/{rows * H}; non-finite {bad[0]} / {bad[1]}")

    # One graph per arm: the MoE phase of one decode step (all layers).
    graphs = {}
    pool = torch.cuda.graph_pool_handle()
    for arm in arms:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            step(arm)
        graphs[arm["name"]] = graph
    torch.cuda.synchronize()

    if args.trace and rank == 0:
        from torch.profiler import ProfilerActivity, profile

        Path(args.trace).mkdir(parents=True, exist_ok=True)
        for arm in arms:
            graphs[arm["name"]].replay()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                graphs[arm["name"]].replay()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(Path(args.trace) / f"{arm['name'].replace(':', '_')}.json"))
        log(f"traces in {args.trace}")
    dist.barrier()

    def measure(arm_name, sample):
        load_sample(sample)
        graphs[arm_name].replay()  # settle after the switch
        torch.cuda.synchronize()
        dist.barrier()  # both partitions start the arm together
        times = []
        for _ in range(args.replays):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            graphs[arm_name].replay()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        return times

    sequence = [a["name"] for a in arms]
    load_sample(samples[0])
    dist.barrier()
    t_end = time.time() + args.warmup_s
    while time.time() < t_end:
        for _ in range(10):
            graphs[sequence[0]].replay()
        torch.cuda.synchronize()
    dist.barrier()
    log(f"warm-up {args.warmup_s:.0f} s done")
    report["timing_start_unix"] = time.time()
    for r in range(args.rounds):
        for name in sequence + ([sequence[0]] if r == args.rounds - 1 else []):
            for s in samples:
                t = measure(name, s)
                report["timing"].append(dict(round=r, arm=name, sample=s, step_us=t, end_unix=time.time()))
        log(f"round {r + 1}/{args.rounds} done")

    # Summary: per arm, the median over replays of each (round, sample), then the median of those.
    gathered = [None] * world
    dist.all_gather_object(gathered, report["timing"])
    summary = {}
    for name in sequence:
        per_rank = []
        for timing in gathered:
            cells = [statistics.median(c["step_us"]) for c in timing if c["arm"] == name]
            per_rank.append(dict(step_us=statistics.median(cells), cell_min=min(cells), cell_max=max(cells),
                                 cells=len(cells)))
        summary[name] = per_rank
    base = sequence[0]
    report["summary"] = summary
    if rank == 0:
        print(f"\nMoE phase of one decode step: {L} layers, {rows} rows, samples {samples}, "
              f"{'checkpoint' if ckpt else 'synthetic'} weights; median of per-cell medians "
              f"(cells = rounds x samples, {args.replays} replays each)")
        print(f"{'arm':<18}{'rank':>5}{'step us':>11}{'us/layer':>10}{'vs ' + base:>14}{'cell range':>22}")
        for name in sequence:
            for rk, v in enumerate(summary[name]):
                ref = summary[base][rk]["step_us"]
                print(f"{name:<18}{rk:>5}{v['step_us']:>11.1f}{v['step_us'] / L:>10.2f}"
                      f"{(v['step_us'] / ref - 1) * 100:>+13.2f}%{v['cell_min']:>11.1f}-{v['cell_max']:<10.1f}")
    out = Path(args.out)
    out = out.with_name(f"{out.stem}.rank{rank}{out.suffix}")
    out.write_text(json.dumps(report, indent=1))
    log(f"wrote {out}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
