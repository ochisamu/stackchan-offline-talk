#ifndef KLM_W6_H
#define KLM_W6_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Fixed K151 layout. Only the 16 main matrices are packed. Scales, tables
// and the tied recurrent adapters stay byte-identical. No second PSRAM blob.
enum { KLM_PACKED_BYTES = 2887600, KLM_EXPANDED_BYTES = 3674032 };

static inline int klm_unpack_w6(void *buffer, size_t capacity) {
  if (!buffer || capacity < KLM_EXPANDED_BYTES)
    return 0;
  uint8_t *b = (uint8_t *)buffer;
  uint32_t h[12];
  memcpy(h, b, sizeof h);
  if (memcmp(b, "KLMW6v1", 8) || h[2] != KLM_PACKED_BYTES || h[3] != 4 ||
      h[4] != 256 || h[5] != 8 || h[6] != 1024 || h[7] != 1024 || h[8] != 96)
    return 0;
  const unsigned sizes[] = {3 * 256 * 256, 256 * 256, 256 * 1024, 1024 * 256};
  const unsigned rows[] = {768, 256, 1024, 256};
  unsigned pos = 48 + 40960 + 5520 + 1024 * 260 + 256 * 96 * 4, offsets[16];
  for (unsigned i = 0; i < 16; i++) {
    unsigned k = i % 4;
    if (!(k & 1))
      pos += 1024;
    offsets[i] = pos;
    pos += sizes[k] * 3 / 4 + 4 * rows[k];
  }
  // Traverse backwards so no write can touch unread data.
  unsigned src = KLM_PACKED_BYTES, dst = KLM_EXPANDED_BYTES;
  for (int i = 15; i >= 0; --i) {
    unsigned end = offsets[i] + sizes[i % 4] * 3 / 4, gap = src - end;
    dst -= gap;
    memmove(b + dst, b + end, gap);
    for (src = end; src > offsets[i];) {
      src -= 3;
      unsigned u =
          b[src] | ((unsigned)b[src + 1] << 8) | ((unsigned)b[src + 2] << 16);
      dst -= 4;
      for (int j = 0; j < 4; j++, u >>= 6)
        b[dst + j] = ((u & 63) ^ 32) - 32;
    }
  }
  if (src != dst)
    return 0;
  memcpy(b, "KLMW8v5", 8);
  h[2] = KLM_EXPANDED_BYTES;
  memcpy(b + 8, h + 2, 4);
  // klm_open validates the full expanded payload against h[9].
  return 1;
}
#endif
