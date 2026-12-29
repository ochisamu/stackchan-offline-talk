#pragma once
#include <algorithm>
#include <cstdint>

// A tiny mora language model for the pinned ja-mora-v0 vocabulary.
// The tables are read-only and accessed directly from flash.
namespace mora_prior {
constexpr int size = 157;
struct Context {
    uint16_t start;
    uint8_t bigram, backoff;
};
struct Edge {
    uint8_t token, multiplier;
};
#include "mora_prior.inc"
constexpr int histories = sizeof(contexts) / sizeof(Context) - 1;
static_assert(sizeof(offsets) / sizeof(*offsets) == size);
static_assert(sizeof(slots) == size * size);
static_assert(contexts[histories].start == sizeof(edges) / sizeof(Edge));

// A row has at most 157 distinct contexts. Repeated empty histories
// can share their score without storing a separate four-byte entry.
inline const Context &lookup(int a, int b) {
    return contexts[offsets[a] + slots[a * size + b]];
}

inline float bonus(int prev, int last, int id) {
    const auto *ctx = &lookup(prev, last);
    int lo = ctx->start, hi = ctx[1].start;
    int multiplier = ctx->backoff;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (edges[mid].token == id) {
            multiplier = edges[mid].multiplier;
            break;
        }
        if (edges[mid].token < id) lo = mid + 1;
        else hi = mid;
    }
    return (lookup(last, id).bigram * multiplier) * (1.f / (64 * 32));
}
// Short, known-length clips may also use a sparse conversational prior.
// Unknown triples retain their original weight.
#include "conversation_prior.inc"
static_assert(sizeof(chatOffsets) / sizeof(*chatOffsets) == size + 1);
static_assert(chatOffsets[size] == sizeof(chatKeys) / sizeof(*chatKeys));
inline bool conversational(int prev, int last, int id) {
    return std::binary_search(chatKeys + chatOffsets[prev], chatKeys + chatOffsets[prev + 1],
                              uint16_t((last << 8) | id));
}
} // namespace mora_prior
