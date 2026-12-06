"""BRIEF v1 + Amendment1: private fixtures and independent stored-byte oracle."""

from dataclasses import asdict, dataclass
from pathlib import Path


STOCK_SHA = "b50461acd6a5752c7ad307cb51d638926db2cb688b230303ee3c6b2e0a0d513d"
STOCK_PATH = Path(__file__).resolve().parents[1] / "fused_qk_rope_reshape_and_cache.py"
WORD_MASK = (1 << 64) - 1
WORD_GUARD = 0x123456789ABCDEF
BYTE_GUARD = 23


@dataclass(frozen=True)
class Case:
    label: str
    tokens: int
    heads: int
    strided: bool = False
    fp8_q: bool = False
    scale: float = 1.0
    extra_kv: int = 0

    @property
    def kv_heads(self):
        return self.heads // 8

    @property
    def rows(self):
        return self.tokens + self.extra_kv

    @property
    def capacity(self):
        return 1024

    @property
    def tiled(self):
        return self.tokens >= 84 and not self.extra_kv

    @property
    def block_t(self):
        return (16 if self.tokens >= 256 else 4) if self.tiled else 1

    @property
    def hb(self):
        return (8 if self.tokens >= 256 else 4) if self.tiled else 1

    def validate(self):
        assert type(self.tokens) is int and 3 <= self.tokens <= 512
        assert self.heads in (32, 64) and type(self.heads) is int
        assert type(self.extra_kv) is int and 0 <= self.extra_kv <= 2
        assert not self.extra_kv or (self.tokens == 3 and not self.fp8_q)
        assert type(self.strided) is bool and type(self.fp8_q) is bool
        assert self.scale in (1.0, 2.0, 1 / 512)
        assert self.rows < self.capacity - 64

    def record(self):
        return asdict(self) | dict(
            kv_heads=self.kv_heads,
            capacity=self.capacity,
            tiled=self.tiled,
            block_t=self.block_t,
            hb=self.hb,
        )


CASES = (
    Case("first_strided_bf16", 5, 32, True),
    Case("decode8_bf16", 8, 32),
    Case("decode48_bf16", 48, 32, True),
    Case("decode48_tp1_bf16", 48, 64, True),
    Case("decode168_bf16", 168, 32),
    Case("decode168_strided_bf16", 168, 32, True, scale=2.0),
    Case("decode168_tp1_bf16", 168, 64, True),
    Case("decode85_tail_bf16", 85, 32, True),
    Case("prefill336_bf16", 336, 32, True),
    Case("prefill337_tp1_tail_bf16", 337, 64, True),
    Case("optional_fp8_q_decode48", 48, 32, True, True),
    Case("optional_fp8_q_decode168", 168, 32, True, True),
    Case("optional_fp8_q_prefill337", 337, 32, True, True),
    Case("cast_overflow_scale", 168, 32, True, scale=1 / 512),
    Case("latent_extra_kv", 3, 32, True, extra_kv=2),
)


def validate_locations(locations, capacity):
    assert type(capacity) is int and 0 < capacity < (1 << 31) and capacity % 64 == 0
    assert all(
        type(slot) is int and -(1 << 63) <= slot < capacity for slot in locations
    )
    positive = [slot for slot in locations if slot > 0]
    assert len(positive) == len(set(positive)), "duplicate positive V destination"


def locations(case):
    case.validate()
    result = list(range(64, 64 + case.rows))
    result[:3] = [0, -1, 63]
    result[-1] = case.capacity - 1
    validate_locations(result, case.capacity)
    return result


def signed(value):
    assert type(value) is int and 0 <= value <= WORD_MASK
    return value - (1 << 64) if value >> 63 else value


def layout(capacity, heads, strided):
    head = 64 + (9 if strided else 0)
    slot = heads * head + (13 if strided else 0)
    page = 64 * slot + (7 if strided else 0)
    strides = (page, slot, head, 1)
    count = (capacity // 64 - 1) * page + 63 * slot + (heads - 1) * head + 64
    return strides, count


def value_offset(slot, head, channel, strides):
    page, bit = divmod(slot, 64)
    return 64 + page * strides[0] + bit * strides[1] + head * strides[2] + channel


def expected_words(before, value_bytes, slots, enabled, heads, strides, capacity):
    assert type(enabled) is bool
    validate_locations(slots, capacity)
    assert len(before) == capacity // 64 and all(len(p) == heads for p in before)
    words = [[int(x) & WORD_MASK for x in row] for row in before]
    for slot in slots:
        if slot < 0:
            continue
        page, bit = divmod(slot, 64)
        for h in range(heads):
            words[page][h] &= ~(1 << bit) & WORD_MASK
            codes = [value_bytes[value_offset(slot, h, d, strides)] for d in range(64)]
            if enabled and slot > 0 and all(code not in (127, 255) for code in codes):
                words[page][h] |= 1 << bit
    return [[signed(w) for w in row] for row in words]


def allowed_cache_offsets(slots, heads, strides, capacity):
    validate_locations(slots, capacity)
    return {
        value_offset(slot, head, d, strides)
        for slot in slots
        if slot >= 0
        for head in range(heads)
        for d in range(64)
    }
