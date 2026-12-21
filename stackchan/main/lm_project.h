#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// S3-only hooks. The caller retains the original projection on failure.
void chibi_pack8(const float *src, int8_t *dst, int groups, const float *factor);
int klm_prepare_s3(const int8_t *weights, size_t bytes);
int klm_project_s3(const int8_t *weights, const float *scales, int rows, int cols,
                   const int8_t *inputs, int stride, const float *factors, int count, float *out);

#ifdef __cplusplus
}
#endif
