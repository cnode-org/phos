#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ocl_digest_hasher ocl_digest_hasher;

typedef struct ocl_digest_string {
  char* data;
  size_t len;
} ocl_digest_string;

void ocl_digest_string_free(ocl_digest_string value);

int ocl_digest_hasher_new(ocl_digest_hasher** out);
void ocl_digest_hasher_free(ocl_digest_hasher* hasher);
int ocl_digest_hasher_update(ocl_digest_hasher* hasher, const uint8_t* bytes, size_t len);
int ocl_digest_hasher_finish_base58b8(const ocl_digest_hasher* hasher, ocl_digest_string* out);
int ocl_digest_hasher_finish_base58b12(const ocl_digest_hasher* hasher, ocl_digest_string* out);
int ocl_digest_hasher_finish_prefixed_base58b12(
  const ocl_digest_hasher* hasher,
  const char* prefix,
  ocl_digest_string* out
);

int ocl_digest_blake3_base58b8(const uint8_t* bytes, size_t len, ocl_digest_string* out);
int ocl_digest_blake3_base58b12(const uint8_t* bytes, size_t len, ocl_digest_string* out);
int ocl_digest_blake3_prefixed_base58b12(
  const char* prefix,
  const uint8_t* bytes,
  size_t len,
  ocl_digest_string* out
);

#ifdef __cplusplus
}
#endif
