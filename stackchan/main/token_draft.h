#pragma once
#include "klm.h"
#include "../generated/token_hints.h"

enum { KLM_DRAFT_LIMIT = KLM_BATCH };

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

// Only verified tokens enter persistent history. A zero hint ends the draft.
static inline int draft_tokens(uint64_t history, int token, int *ids, int remaining) {
    int n = 0;
    do {
        ids[n++] = token;
        history = draft_push(history, token);
        token = draft_next(history);
    } while (token && n < KLM_DRAFT_LIMIT && n < remaining);
    return n;
}
