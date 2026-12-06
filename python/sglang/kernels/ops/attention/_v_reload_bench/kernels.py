"""BRIEF v1 + Amendment1: same-stream native invalidate/publish for reload."""

import triton
import triton.language as tl


@triton.jit
def invalidate_reload_tokens(
    Locations, Words, CAPACITY: tl.constexpr, HEADS: tl.constexpr
):
    token = tl.load(Locations + tl.program_id(0)).to(tl.int64)
    head = tl.program_id(1)
    valid = (token >= 0) & (token < CAPACITY)
    bit = tl.full((), 1, tl.uint64) << (token % 64).to(tl.uint64)
    tl.atomic_and(
        Words + (token // 64) * HEADS + head,
        ~bit.to(tl.int64),
        mask=valid,
        sem="acquire",
        scope="gpu",
    )


@triton.jit
def publish_reloaded_tokens(
    Values,
    Locations,
    Words,
    Enabled,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    CAPACITY: tl.constexpr,
    HEADS: tl.constexpr,
):
    token = tl.load(Locations + tl.program_id(0)).to(tl.int64)
    head = tl.program_id(1)
    channels = tl.arange(0, 64)
    valid = (token >= 0) & (token < CAPACITY)
    codes = tl.load(
        Values + token * STRIDE_TOKEN + head * STRIDE_HEAD + channels * STRIDE_CHANNEL,
        mask=valid,
        other=127,
    )
    finite = tl.sum(((codes & 127) != 127).to(tl.int32), 0) == 64
    enabled = tl.load(Enabled) != 0
    bit = tl.full((), 1, tl.uint64) << (token % 64).to(tl.uint64)
    tl.atomic_or(
        Words + (token // 64) * HEADS + head,
        bit,
        mask=valid & (token > 0) & finite & enabled,
        sem="release",
        scope="gpu",
    )
