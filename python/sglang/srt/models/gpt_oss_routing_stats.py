# SPDX-License-Identifier: Apache-2.0
"""Opt-in served-routing statistics for GPT-OSS decode (SGLANG_GPT_OSS_ROUTING_STATS=<dir>).

Measurement only, for A/B comparisons: a forward pre-hook on each MoE block recomputes the router logits of the
block's input and their top-k expert ids (the routing decision of the stock path) and accumulates, per layer,
on device buffers that are updated in place (so the hook also runs inside captured decode graphs):
expert counts, decode steps, active experts per step, busiest-expert rows per step, and padded rows seen.
Only decode forwards are counted; padded rows (beyond num_token_non_padded) are excluded from the counts.
A daemon thread appends a cumulative snapshot to <dir>/routing_stats_tp<rank>_<pid>.jsonl every 20 s (a window = the
difference of two snapshots). It adds one router GEMM + top-k per layer,
so arms with it on are not timing arms."""

import json
import os
import threading
import time

import torch


class GptOssRoutingStats:
    _layers = {}
    _thread = None

    def __init__(self, block):
        self.block = block
        self.counts = None  # [E] int64
        self.misc = None  # [steps, active_sum, busiest_sum, padded_rows, rows] float64

    @classmethod
    def maybe_register(cls, block, out_dir: str):
        if not out_dir:
            return None
        st = cls(block)
        cls._layers[block.layer_id] = st
        block.register_forward_pre_hook(st._hook)
        if cls._thread is None:
            cls._thread = threading.Thread(target=cls._dump_loop, args=(out_dir,), daemon=True)
            cls._thread.start()
        return st

    def _hook(self, module, args):
        if len(args) < 2:
            return None
        hidden_states, forward_batch = args[0], args[1]
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_decode() or not torch.is_tensor(hidden_states):
            return None
        if hidden_states.shape[0] == 0:
            return None
        x = hidden_states[..., : module.hidden_size]
        with torch.no_grad():
            logits, _ = module.router(x)
            num_experts = logits.shape[-1]
            ids = torch.topk(logits.float(), module.top_k, dim=-1).indices
            rows = ids.shape[0]
            if self.counts is None:
                self.counts = torch.zeros(num_experts, dtype=torch.int64, device=logits.device)
                self.misc = torch.zeros(5, dtype=torch.float64, device=logits.device)
                self._row_idx = torch.arange(4096, device=logits.device)
            valid = getattr(forward_batch, "num_token_non_padded", None)
            if torch.is_tensor(valid) and rows <= self._row_idx.numel():
                live = (self._row_idx[:rows] < valid.reshape(1)).to(torch.int64)
            else:
                live = torch.ones(rows, dtype=torch.int64, device=logits.device)
            per_step = torch.zeros(num_experts, dtype=torch.int64, device=logits.device)
            per_step.index_add_(0, ids.reshape(-1), live[:, None].expand(rows, module.top_k).reshape(-1))
            self.counts += per_step
            n_live = live.sum().double()
            upd = torch.stack([
                torch.ones((), dtype=torch.float64, device=logits.device),
                (per_step > 0).sum().double(),
                per_step.max().double(),
                rows - n_live,
                n_live,
            ])
            self.misc += upd
        return None

    @classmethod
    def _dump_loop(cls, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        try:
            from sglang.srt.distributed import get_tensor_model_parallel_rank

            rank = f"tp{get_tensor_model_parallel_rank()}_"
        except Exception:  # noqa: BLE001
            rank = ""
        path = os.path.join(out_dir, f"routing_stats_{rank}{os.getpid()}.jsonl")
        while True:
            time.sleep(20)
            try:
                rows = {}
                for lid, st in sorted(cls._layers.items()):
                    if st.counts is None:
                        continue
                    steps, active, busiest, padded, live = st.misc.tolist()
                    rows[lid] = dict(
                        counts=st.counts.tolist(),
                        steps=steps,
                        mean_active_experts=active / max(steps, 1),
                        mean_busiest_rows=busiest / max(steps, 1),
                        padded_rows=padded,
                        live_rows=live,
                    )
                with open(path, "a") as f:
                    f.write(json.dumps({"time": time.time(), "layers": rows}) + "\n")
            except Exception:  # noqa: BLE001
                pass
