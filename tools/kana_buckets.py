"""Exact storage for 28-bit kana contexts, paired with CTC's context_contains."""


def emit_context(name, keys):
    # An odd multiplier permutes the 28-bit key space. Store the upper
    # 12 bits implicitly in the bucket index and the lower 16 explicitly.
    if len(keys) >= 65536:
        raise ValueError("context table too large")
    buckets = [[] for _ in range(4096)]
    for key in sorted(keys):
        if not 0 < key < 1 << 28:
            raise ValueError("invalid kana context")
        value = (key * 0x9e3779b9) & 0xfffffff
        buckets[value >> 16].append(value & 65535)
    offsets, words = [0], []
    for row in buckets:
        words.extend(row)
        offsets.append(len(words))
    for suffix, data in (("offsets", offsets), ("keys", words)):
        print(f"constexpr uint16_t {name}_{suffix}[] = {{")
        for i in range(0, len(data), 16):
            print("    " + ", ".join(map(str, data[i:i+16])) + ",")
        print("};")
