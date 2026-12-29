#ifndef KLM_H
#define KLM_H
#include <stddef.h>
#include <stdint.h>
#ifndef KLM_BATCH
#define KLM_BATCH 8
#endif
typedef struct klm klm;
/* Blob must remain alive and 16-byte aligned until close. Supports character v1, kana BPE v2 and recurrent v3/v4. */
klm *klm_open(const void *blob, size_t bytes);
void klm_close(klm *m);
typedef struct {
    // Preferences expire from the original mention, not from later recalls.
    int64_t since[7];
    uint8_t favorites[7], focus, topic, proposal, voice, beat;
} KlmConversation;
int klm_scene(klm *,const int *ids,int n,KlmConversation *s,int *kind,int64_t now);
void klm_context(klm *,int scene,int question);
void klm_reset(klm *m);
/* Reuse an identical prompt prefix from the immediately preceding call. */
int klm_rewind(klm *m, int prefix);
int klm_encode(const klm *m, const char *text, int *ids, int capacity);
/* Consume the last 1..KLM_BATCH prompt tokens and predict the first reply token. */
int klm_prompt(klm *m, const int *tokens, int count, float *logits);
/* Consume 1..KLM_BATCH known prompt tokens with no output. */
int klm_prefill(klm *m, const int *tokens, int count);
int klm_prefill_token(klm *m, int token);
int klm_step(klm *m, int token, float *logits); /* next token or negative error */
#ifdef KLM_BPE
int klm_refinements(const klm *m);
#endif
/* Borrowed until the next decoder call. Read directly after klm_prompt. */
const int8_t *klm_draft_state(const klm *m);
/* ids[0] is confirmed. Verify up to KLM_BATCH-1 following IDs with greedy
   decoding. On success consume *used IDs and return the next prediction. */
int klm_verify(klm *m, const int *ids, int count, int *used, float *logits);
int klm_append(const klm *m, int token, char *out, size_t capacity);
/* Orthographic kana punctuation -> sanoTTS pause marks, not full Japanese G2P. */
int klm_tts_text(const char *text, char *out, size_t capacity);
size_t klm_workspace_bytes(void);
int klm_kernel_selftest(void);
#endif

#define KLM_EXT_BYTES 1065024u
int klm_attach(klm *,const void *,size_t);
void klm_baseline(klm*,int);
int klm_journal(klm*,const void*,size_t,const void*,size_t);
int klm_path(const klm *);

#define KLM_THIRD_BYTES 259904u
#define KLM_THIRD_RAM 489216u
// Blob must remain valid and read-only until klm_close.
int klm_add_third(klm *,const void *,size_t);

int klm_add105(klm*,const void*,const void*);
int klm_intent105(klm*,const int*,int,int previous);
int klm_trace105(const klm*);
void klm_activate105(klm*,int,int);
