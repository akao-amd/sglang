# SPDX-License-Identifier: Apache-2.0
"""Binding and graph preparation for the optional GPT-OSS TP-partial engine."""

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

HIDDEN_SIZE = 2880
MAX_ROWS = 168


def _weight_signature(weights, a13_scale, a2_scale):
    tensors = (
        weights.w13, weights.w13_scale, weights.w13_bias,
        weights.w2, weights.w2_scale, weights.w2_bias, a13_scale, a2_scale,
    )
    return tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in tensors)


def _tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def prepare_gpt_oss_router(model):
    """Resolve optional router operators before graph warmup and capture."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_GPT_OSS_MEGAMOE.get():
        return
    topk = None
    try:
        from aiter.ops.triton.moe.moe_routing.topk import topk as aiter_topk

        topk = aiter_topk
    except ImportError:
        logger.warning("GPT-OSS selected routing operator is unavailable; using ordinary routing")
    for layer in model.model.layers:
        block = getattr(layer, "mlp", None)
        if block is not None:
            block.gpt_oss_router_topk = topk


class GptOssRoutes(NamedTuple):
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor

    @property
    def format(self):
        from sglang.srt.layers.moe.topk import TopKOutputFormat

        return TopKOutputFormat.STANDARD


@dataclass
class GptOssMegaMoEBinding:
    engine: object
    outputs: dict
    full_valid_rows: dict
    admitted_rows: frozenset
    requested_rows: frozenset
    weight_signature: tuple
    workspace_bytes: int
    output_storage: torch.Tensor
    layer_id: int | None = None
    logged_rows: set = field(default_factory=set)

    def supports(self, rows):
        return rows in self.admitted_rows

    def forward(self, x, topk_weights, topk_ids, valid_rows=None):
        """Return the prepared TP partial, or None before any unsupported launch."""
        rows = x.shape[0]
        if not self.supports(rows):
            return None
        out = self.outputs[rows]
        if (
            x.ndim != 2 or x.shape[1] != 2880 or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.device != out.device
            or topk_weights.shape != (rows, 4) or topk_ids.shape != (rows, 4)
            or topk_weights.dtype != torch.float32 or topk_ids.dtype != torch.int32
            or not topk_weights.is_contiguous() or not topk_ids.is_contiguous()
            or topk_weights.device != x.device or topk_ids.device != x.device
        ):
            return None
        if valid_rows is None:
            valid_rows = self.full_valid_rows[rows]
        if (
            valid_rows.numel() != 1 or valid_rows.dtype != torch.int32
            or valid_rows.device != x.device or not valid_rows.is_contiguous()
        ):
            return None
        result = self.engine.forward(x, topk_weights, topk_ids, valid_rows, out)
        if result is not out:
            raise RuntimeError("GPT-OSS MegaMoE must return its prepared output buffer")
        if rows not in self.logged_rows:
            logger.info(
                "GPT-OSS MegaMoE dispatched rank %s layer %s rows %s overlap %s cta_per_cu %s",
                getattr(self.engine, "rank", None), self.layer_id, rows,
                self.engine.enable_overlap, getattr(self.engine, "cta_per_cu", None),
            )
            self.logged_rows.add(rows)
        return result


def make_binding(weights, a13_scale, a2_scale, rank, row_buckets, engine_factory,
                 output_storage=None, overlap=False, cta_per_cu=1):
    """Prepare an engine over existing weight storage, without copying weights."""
    rows = tuple(sorted(set(row_buckets)))
    engine = engine_factory(
        w13=weights.w13,
        w13_scale=weights.w13_scale.view(weights.w13.shape[0], weights.w13.shape[1], -1),
        w13_bias=weights.w13_bias,
        w2=weights.w2,
        w2_scale=weights.w2_scale.view(weights.w2.shape[0], weights.w2.shape[1], -1),
        w2_bias=weights.w2_bias,
        a13_scale=a13_scale, a2_scale=a2_scale, rank=rank, row_buckets=rows,
        enable_overlap=overlap, cta_per_cu=cta_per_cu,
    )
    signature = _weight_signature(weights, a13_scale, a2_scale)
    device = weights.w13.device
    if output_storage is None:
        output_storage = torch.empty((MAX_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    allocated_before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    engine.prepare(output_buffer=output_storage)
    if getattr(engine, "refusal_reasons", None):
        logger.error("GPT-OSS MegaMoE rank %s resource admission refused: %s", rank, engine.refusal_reasons)
    if _weight_signature(weights, a13_scale, a2_scale) != signature:
        raise RuntimeError("GPT-OSS engine preparation changed bound weight storage")
    allocated_after = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    manifest = engine.workspace_manifest() if hasattr(engine, "workspace_manifest") else None
    workspace_bytes = sum(manifest.values()) if manifest is not None else None
    if workspace_bytes is not None and allocated_after - allocated_before > workspace_bytes:
        raise RuntimeError("GPT-OSS engine preparation allocated beyond declared workspace")
    admitted = frozenset(row for row in rows if engine.supports(row))
    outputs = {row: output_storage[:row] for row in admitted}
    bounds = {
        row: torch.full((1,), row, dtype=torch.int32, device=weights.w13.device)
        for row in admitted
    }
    return GptOssMegaMoEBinding(
        engine, outputs, bounds, admitted, frozenset(rows), signature,
        workspace_bytes if workspace_bytes is not None else max(0, allocated_after - allocated_before),
        output_storage,
    )


def prepare_gpt_oss_megamoe(model, row_buckets):
    """Prepare TP2 engines and agree on each graph bucket before capture."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_GPT_OSS_MEGAMOE.get():
        return
    if type(model).__name__ != "GptOssForCausalLM":
        return
    prepare_gpt_oss_router(model)
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang.srt.utils import is_gfx1250_supported, is_hip

    parallel = get_parallel()
    if (
        not is_hip() or not is_gfx1250_supported() or parallel.tp_size != 2
        or parallel.moe_ep_size != 1 or parallel.moe_tp_size != 2
        or parallel.moe_dp_size != 1 or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1 or parallel.dwdp_size != 1
        or not get_moe_a2a_backend().is_none()
        or get_exec().offload.cpu_offload_gb > 0
        or get_exec().deterministic.enable_deterministic_inference
    ):
        logger.warning("GPT-OSS MegaMoE setup is unsupported; using the ordinary MoE path")
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("GPT-OSS MegaMoE preparation must run outside capture")
    try:
        from aiter.ops.flydsl.gpt_oss_mega_moe import GptOssMegaMoEEngine
    except ImportError:
        GptOssMegaMoEEngine = None
    try:
        configured_rows = {
            int(row.strip())
            for row in envs.SGLANG_GPT_OSS_MEGAMOE_ROWS.get().split(",")
            if row.strip()
        }
        if any(row < 1 or row > MAX_ROWS for row in configured_rows):
            raise ValueError("prepared row widths must be in [1,168]")
    except ValueError as exc:
        logger.error(
            "GPT-OSS MegaMoE rank %s row configuration refused: %s",
            parallel.tp_rank, exc,
        )
        return
    rows = tuple(sorted(set(row_buckets) & configured_rows))
    if not rows:
        return
    overlap = envs.SGLANG_GPT_OSS_MEGAMOE_OVERLAP.get()
    cta_per_cu = envs.SGLANG_GPT_OSS_MEGAMOE_CTA_PER_CU.get()
    if cta_per_cu not in (1, 2, 3):
        logger.error(
            "GPT-OSS MegaMoE rank %s refused: SGLANG_GPT_OSS_MEGAMOE_CTA_PER_CU must be 1, 2 or 3",
            parallel.tp_rank,
        )
        return
    shared_output = getattr(model, "gpt_oss_megamoe_output", None)
    total_workspace = 0
    total_weights = 0
    for layer in model.model.layers:
        block = getattr(layer, "mlp", None)
        if block is None or not hasattr(block, "experts"):
            continue
        scheme = getattr(block.experts, "scheme", None)
        weights = getattr(scheme, "flydsl_weights", None)
        binding = None
        existing = getattr(scheme, "gpt_oss_megamoe", None)
        if (
            GptOssMegaMoEEngine is not None and weights is not None
            and block.hidden_size == 2880 and block.top_k == 4
            and weights.intermediate_size == 1440
            and block.experts.num_experts == 128
            and not block.experts.reduce_results
        ):
            try:
                signature = _weight_signature(
                    weights, block.experts.w13_input_scale, block.experts.w2_input_scale
                )
                if (
                    existing is not None and existing.requested_rows == frozenset(rows)
                    and existing.weight_signature == signature
                    and existing.engine.enable_overlap == overlap
                    and getattr(existing.engine, "cta_per_cu", 1) == cta_per_cu
                ):
                    binding = existing
                else:
                    if shared_output is None:
                        shared_output = torch.empty(
                            (MAX_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16,
                            device=weights.w13.device,
                        )
                        model.gpt_oss_megamoe_output = shared_output
                    binding = make_binding(
                        weights, block.experts.w13_input_scale, block.experts.w2_input_scale,
                        parallel.tp_rank, rows, GptOssMegaMoEEngine, shared_output,
                        overlap=overlap, cta_per_cu=cta_per_cu,
                    )
            except Exception as exc:
                binding = None
                logger.error("GPT-OSS MegaMoE rank %s admission refused: %s", parallel.tp_rank, exc)
        device = block.router.weight.device
        ready = torch.tensor(
            [int(binding is not None and binding.supports(row)) for row in rows],
            dtype=torch.int32, device=device,
        )
        torch.distributed.all_reduce(
            ready, op=torch.distributed.ReduceOp.MIN, group=parallel.tp_group.device_group
        )
        agreed = frozenset(row for row, flag in zip(rows, ready.tolist()) if flag)
        if binding is not None:
            binding.admitted_rows = agreed
            binding.layer_id = block.layer_id
        if scheme is not None:
            scheme.gpt_oss_megamoe = binding if agreed else None
        if binding is not None:
            total_workspace += binding.workspace_bytes
        if weights is not None:
            total_weights += sum(_tensor_bytes(t) for t in (
                weights.w13, weights.w13_scale, weights.w13_bias,
                weights.w2, weights.w2_scale, weights.w2_bias,
            ))
        logger.info("GPT-OSS MegaMoE FlyDSL-layout layer %s admitted rows %s", block.layer_id, sorted(agreed))
    logger.info(
        "GPT-OSS MegaMoE rank %s bound weight bytes %s, workspace bytes %s, shared output bytes %s",
        parallel.tp_rank, total_weights, total_workspace,
        _tensor_bytes(shared_output) if shared_output is not None else 0,
    )


def gpt_oss_router_topk(block, x):
    """Return prepared routes for the optional engine or router epilogue."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import is_expert_remapping_enabled
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
    from sglang.srt.utils import is_gfx1250_supported, is_hip

    scheme = getattr(block.experts, "scheme", None)
    engine = getattr(scheme, "gpt_oss_megamoe", None)
    use_engine = engine is not None and engine.supports(x.shape[0])
    cfg = block.topk.topk_config
    parallel = get_parallel()
    if (
        not use_engine or not x.is_cuda or not is_hip()
        or not is_gfx1250_supported() or x.dtype != torch.bfloat16
        or block.hidden_size != 2880 or block.top_k != 4
        or block.router.weight.shape != (128, 2880)
        or block.router.weight.dtype != torch.bfloat16
        or not block.router.weight.is_contiguous()
        or block.router.weight.device != x.device or x.ndim != 2
        or x.shape[1] != 2880 or x.stride(1) != 1
        or parallel.tp_size != 2 or parallel.moe_ep_size != 1
        or parallel.moe_tp_size != 2 or parallel.moe_dp_size != 1
        or parallel.attn_dp_size != 1 or parallel.attn_cp_size != 1
        or parallel.dwdp_size != 1 or not get_moe_a2a_backend().is_none()
        or not getattr(scheme, "routes_from_router_logits", False)
        or get_exec().deterministic.enable_deterministic_inference
        or get_exec().moe.expert_distribution_recorder_mode is not None
        or get_exec().features.enable_return_routed_experts
        or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        or cfg.use_grouped_topk or cfg.custom_routing_function is not None
        or cfg.correction_bias is not None or not cfg.renormalize
        or cfg.scoring_func != "softmax"
        or block.topk.enable_waterfill or is_expert_remapping_enabled()
        or get_lora().enable_lora or get_lora().lora_paths
    ):
        return None
    bias = block.router.bias
    if bias is not None and (
        bias.shape != (128,) or bias.dtype not in (torch.bfloat16, torch.float32)
        or not bias.is_contiguous() or bias.device != x.device
    ):
        return None
    topk = getattr(block, "gpt_oss_router_topk", None)
    if topk is None:
        return None
    logits, _ = block.router(x)
    weights, ids, _ = topk(logits, 4, weights_dtype=torch.float32, ids_dtype=torch.int32)
    return GptOssRoutes(weights, ids, logits)
