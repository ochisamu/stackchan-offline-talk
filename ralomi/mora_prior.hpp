#pragma once
#include <cstdint>

// A tiny mora language model for the pinned ja-mora-v0 vocabulary.
// Both arrays are read-only and accessed directly from flash.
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
static_assert(sizeof(contexts) / sizeof(Context) == size * size + 1);
static_assert(contexts[size * size].start == sizeof(edges) / sizeof(Edge));

inline float bonus(int prev, int last, int id) {
    const auto *ctx = contexts + prev * size + last;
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
    return (contexts[last * size + id].bigram * multiplier) * (1.f / (64 * 32));
}
} // namespace mora_prior
