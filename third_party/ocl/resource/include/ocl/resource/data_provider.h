#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OCLDataProvider* OCLDataProviderRef;

OCLDataProviderRef OCLDataProviderCreateWithBytes(const uint8_t* bytes, size_t length);

OCLDataProviderRef OCLDataProviderRetain(OCLDataProviderRef provider);
void OCLDataProviderRelease(OCLDataProviderRef provider);
uint64_t OCLDataProviderGetLength(OCLDataProviderRef provider);
bool OCLDataProviderRead(
  OCLDataProviderRef provider,
  uint64_t offset,
  uint8_t* destination,
  size_t length
);
const uint8_t* OCLDataProviderGetContiguousBytes(
  OCLDataProviderRef provider,
  uint64_t* length
);

#ifdef __cplusplus
}
#endif
