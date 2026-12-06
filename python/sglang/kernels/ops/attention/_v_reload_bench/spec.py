"""BRIEF v1 + Amendment1: bounded NHD reload fixtures and raw-code oracle."""

from dataclasses import asdict, dataclass
import itertools

MASK = (1 << 64) - 1
BYTE_GUARD = 23
WORD_GUARD = 0x123456789ABCDEF
CAPACITY = 128
LAYERS = 2
OLD = (1, 2, 63, 64, 65)
NEW = (0, 67, 95, 96, 127)


@dataclass(frozen=True)
class Case:
    heads: int
    chunk: int
    publish: bool
    enabled: bool
    strided: bool = True

    @property
    def label(self):
        return f"h{self.heads}_c{self.chunk}_p{int(self.publish)}_e{int(self.enabled)}_s{int(self.strided)}"

    def validate(self):
        assert type(self.heads) is int and self.heads in (4, 8)
        assert type(self.chunk) is int and self.chunk in (1, 2, 4, 8192)
        assert all(
            type(value) is bool for value in (self.publish, self.enabled, self.strided)
        )

    def record(self):
        self.validate()
        return dict(label=self.label, **asdict(self))


CASES = tuple(
    Case(*values)
    for values in itertools.product(
        (4, 8), (1, 2, 4, 8192), (False, True), (False, True), (False, True)
    )
)
FIRST = Case(4, 2, True, True)


def validate_slots(slots, capacity=CAPACITY):
    assert type(capacity) is int and capacity > 0 and capacity % 64 == 0
    assert len(slots) == len(set(slots))
    assert all(type(slot) is int and 0 <= slot < capacity for slot in slots)


def layout(heads, strided):
    channel = 2 if strided else 1
    head = 64 * channel + (9 if strided else 0)
    token = heads * head + (13 if strided else 0)
    strides = (token, head, channel)
    size = (CAPACITY - 1) * token + (heads - 1) * head + 63 * channel + 1
    return strides, size


def offset(slot, head, channel, strides):
    return 64 + slot * strides[0] + head * strides[1] + channel * strides[2]


def signed(word):
    assert type(word) is int and 0 <= word <= MASK
    return word - (1 << 64) if word >> 63 else word


def initial_words(heads):
    return [
        [
            [signed(MASK & ~(1 if page == 0 else 0)) for _ in range(heads)]
            for page in range(2)
        ]
        for _ in range(LAYERS)
    ]


def oracle(before, values, slots, heads, strides, publish, enabled):
    validate_slots(slots)
    words = [
        [[int(word) & MASK for word in page] for page in layer] for layer in before
    ]
    assert len(values) == len(words) == LAYERS
    for layer, slot, head in itertools.product(range(LAYERS), slots, range(heads)):
        page, bit = divmod(slot, 64)
        words[layer][page][head] &= MASK ^ (1 << bit)
        codes = [values[layer][offset(slot, head, d, strides)] for d in range(64)]
        if (
            publish
            and enabled
            and slot > 0
            and all(code not in (127, 255) for code in codes)
        ):
            words[layer][page][head] |= 1 << bit
    return [[[signed(word) for word in page] for page in layer] for layer in words]
