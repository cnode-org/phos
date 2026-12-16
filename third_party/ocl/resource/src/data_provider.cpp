#include "ocl/resource/data_provider.h"

#include <atomic>
#include <cstring>
#include <new>
#include <vector>

struct OCLDataProvider {
  std::atomic_uint32_t retainCount{1};
  std::vector<uint8_t> ownedBytes;
};

OCLDataProviderRef OCLDataProviderCreateWithBytes(const uint8_t* bytes, size_t length) {
  if (length != 0 && bytes == nullptr) return nullptr;
  auto* provider = new (std::nothrow) OCLDataProvider;
  if (provider == nullptr) return nullptr;
  try {
    if (length != 0) provider->ownedBytes.assign(bytes, bytes + length);
  } catch (...) {
    delete provider;
    return nullptr;
  }
  return provider;
}

OCLDataProviderRef OCLDataProviderRetain(OCLDataProviderRef provider) {
  if (provider != nullptr) provider->retainCount.fetch_add(1, std::memory_order_relaxed);
  return provider;
}

void OCLDataProviderRelease(OCLDataProviderRef provider) {
  if (provider != nullptr &&
      provider->retainCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete provider;
  }
}

uint64_t OCLDataProviderGetLength(OCLDataProviderRef provider) {
  return provider == nullptr ? 0 : provider->ownedBytes.size();
}

bool OCLDataProviderRead(
  OCLDataProviderRef provider,
  uint64_t offset,
  uint8_t* destination,
  size_t length
) {
  if (provider == nullptr || (length != 0 && destination == nullptr)) return false;
  const auto providerLength = static_cast<uint64_t>(provider->ownedBytes.size());
  if (offset > providerLength || length > providerLength - offset) return false;
  if (length == 0) return true;
  std::memcpy(destination, provider->ownedBytes.data() + static_cast<size_t>(offset), length);
  return true;
}

const uint8_t* OCLDataProviderGetContiguousBytes(
  OCLDataProviderRef provider,
  uint64_t* length
) {
  if (length != nullptr) *length = provider == nullptr ? 0 : provider->ownedBytes.size();
  if (provider == nullptr) return nullptr;
  return provider->ownedBytes.empty() ? nullptr : provider->ownedBytes.data();
}
