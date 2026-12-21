#pragma once
#include "../generated/token_hints.h"

enum { KLM_DRAFT_LIMIT = 6 };

// Token IDs only. Neither a candidate nor its successors are committed until
// the full model verifies them in order. A zero hint ends the draft.
static inline int draft_tokens(int previous, int token, int *ids, int remaining) {
    int n = 1;
    ids[0] = token;
    while (n < KLM_DRAFT_LIMIT && n < remaining) {
        const uint32_t key = ((uint32_t)previous << 10) | token;
        unsigned lo = 0, hi = sizeof(context_hints) / sizeof(context_hints[0]);
        int next = token_hints[token];
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            uint32_t row = context_hints[mid];
            if ((row >> 10) == key) {
                next = row & 1023;
                break;
            }
            if ((row >> 10) < key) lo = mid + 1;
            else hi = mid;
        }
        if (!next) break;
        ids[n++] = next;
        previous = token;
        token = next;
    }
    return n;
}
