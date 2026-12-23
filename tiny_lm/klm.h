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
void klm_reset(klm *m);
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
