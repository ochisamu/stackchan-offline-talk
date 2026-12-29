#pragma once
#include "klm.h"
#include "../generated/memory_gate.h"
#include <string.h>

// Exactly one exchange, independently encoded. No previous SEP, which would
// trigger a second refinement. See training/conversation12/learn.py.
typedef struct {
    int ids[18], length, cached;
    int scene, last105;
    KlmConversation chat;
    int64_t timestamp;
} TurnMemory;

static inline int turn_known(unsigned a, unsigned b, unsigned offset) {
    unsigned k = ((a*1024u+b)*2654435761u) >> 19;
    return (turn_pairs[offset+(k>>3)] >> (k&7)) & 1;
}

static inline int turn_prepare(TurnMemory *prev, klm *m, int *ids, int n, int64_t now, int *start) {
    int p = prev->length;
    int ask=0;
    int live=now>=prev->timestamp && now-prev->timestamp<60000000;
    if(!live)prev->chat=(KlmConversation){0};
    int scene=klm_scene(m,ids,n,&prev->chat,&ask,now);
    prev->scene=scene;
    int cls=klm_intent105(m,ids,n,live?prev->last105:0),mode=0;
    if(cls<0){mode=-cls;cls=prev->last105;}
    if(cls==65 || cls==66){
        mode=cls-64;
        cls=live && mode!=(prev->last105>>7)?(prev->last105&127):0;
    }
    // Re-asking the same question within a minute is a request to rephrase.
    if(live && cls && !mode && cls==prev->last105)mode=3;
    prev->last105=0;
    // Keep preference recall and explicit stop/quiet controls ahead of the new model.
    int stay=(cls==91 && scene==62 && ask==2);
    if(cls && (!ask || mode || stay)){
        klm_reset(m);
        klm_activate105(m,cls,mode);
        prev->length=0;
        prev->scene=0;
        prev->chat.proposal=prev->chat.voice=prev->chat.beat=0;
        *start=0;
        return 0;
    }
    if(scene && ask){
        klm_reset(m);
        klm_context(m,scene,ask);
        prev->length=0;
        *start=0;
        return 0;
    }
    *start = 0;
    for (int j=1; p && j<n; ++j) {
        unsigned first = j>1 ? ids[j-2] : 0;
        if (!turn_known(ids[j-1], ids[j], 0) ||
            !turn_known(first*1024u + ids[j-1], ids[j], 1024)) p=0;
    }
    if (p && turn_known(4096+prev->ids[p-2], prev->ids[p-1], 0) && live && n+p <= 56) {
        memmove(ids+p, ids, n*sizeof(int));
        memcpy(ids, prev->ids, p*sizeof(int));
        if (prev->cached && klm_rewind(m, prev->cached)) *start = prev->cached;
    } else p = 0;
    if (!*start) klm_reset(m);
    prev->length = 0;
    return p;
}

static inline void turn_save(TurnMemory *prev, klm *m, const int *ids, int n,
                             int prefix, const char *answer, int64_t now) {
    prev->last105=klm_trace105(m);
    int r[82], nr = klm_encode(m, answer, r, 82);
    prev->length = 0;
    if (nr < 3) return;
    int q = n > 14 ? 12 : n-2;
    int a = nr > 6 ? 4 : nr-2;
    prev->ids[0] = 1;
    memcpy(prev->ids+1, ids+n-1-q, q*sizeof(int));
    prev->ids[1+q] = 0;
    memcpy(prev->ids+2+q, r+nr-1-a, a*sizeof(int));
    prev->length = 2+q+a;
    // Only an untruncated, standalone question has identical positions and KV.
    prev->cached = !prefix && n <= 14 ? n-1 : 0;
    prev->timestamp = now;
}
