#pragma once
#include "klm.h"
#include "../generated/token_hints.h"

// Longer prompts benefit from one pass over the weights. Keep speculative
// suffixes short to avoid projecting more tokens that will be discarded.
enum { KLM_DRAFT_LIMIT = KLM_BATCH < 12 ? KLM_BATCH : 12 };

static inline uint64_t draft_push(uint64_t history, int token) {
    return ((history << 10) | (unsigned)token) & ((1ULL << 50) - 1);
}

static inline int draft_next(uint64_t history) {
    for (int bits = 50; bits >= 20; bits -= 10) {
        uint64_t key = history & ((1ULL << bits) - 1);
        if (!(key >> (bits - 10))) continue;
        unsigned lo = 0, hi = sizeof(suffix_hints) / sizeof(suffix_hints[0]);
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            uint64_t row = suffix_hints[mid];
            if ((row >> 10) == key) return row & 1023;
            if ((row >> 10) < key) lo = mid + 1;
            else hi = mid;
        }
    }
    return token_hints[history & 1023];
}

// The same start of a reply may have several continuations. Use the
// prefill state only to propose which one to verify, never to accept it.
static inline int draft_context(uint64_t key, const int8_t *state) {
#ifndef KLM_CONTEXT_HINTS
    (void)key;
    (void)state;
    return -1;
#else
    int best = -1, score = INT32_MIN;
    for (unsigned i = 0; i < sizeof(draft_heads)/sizeof(draft_heads[0]); ++i) {
        if ((draft_heads[i].key_token >> 10) != key) continue;
        int dot = 0;
        for (int j = 0; j < draft_width; ++j) dot += state[j] * draft_heads[i].w[j];
        if (dot > score) {
            score = dot;
            best = draft_heads[i].key_token & 1023;
        }
    }
    return best;
#endif
}

// Only verified tokens enter persistent history. A zero hint ends the draft.
static inline int draft_tokens(uint64_t history, int token, int *ids, int remaining, const int8_t *state) {
    int n = 0;
    do {
        ids[n++] = token;
        history = draft_push(history, token);
        int hint = -1;
        if (state && n <= 5)
            hint = draft_context(history & ((1ULL << (10*n)) - 1), state);
        token = hint >= 0 ? hint : draft_next(history);
    } while (token && n < KLM_DRAFT_LIMIT && n < remaining);
    return n;
}
