#include "ocl/digest/digest.hpp"
#include "ocl/digest/digest_c.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ocl::digest {

namespace {

constexpr char kBase58Alphabet[] =
  "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

std::span<const std::uint8_t> fixedDigestBytes(
  std::span<const std::uint8_t> digest,
  std::size_t byteLength
) {
  if (digest.size() < byteLength) {
    throw std::invalid_argument("digest is shorter than requested base58 width");
  }
  return digest.subspan(0, byteLength);
}

void validatePrefix(std::string_view prefix) {
  if (prefix.size() != kPrefixBytes) {
    throw std::invalid_argument("identity prefix must be exactly 3 characters");
  }
  for (const char value : prefix) {
    const bool lower = value >= 'a' && value <= 'z';
    const bool digit = value >= '0' && value <= '9';
    if (!lower && !digit) {
      throw std::invalid_argument("identity prefix must contain only lowercase ASCII letters or digits");
    }
  }
}

std::vector<std::uint8_t> base58Decode(std::string_view encoded) {
  if (encoded.empty()) {
    throw std::invalid_argument("base58 payload is empty");
  }

  std::size_t zeroes = 0;
  while (zeroes < encoded.size() && encoded[zeroes] == '1') {
    zeroes += 1;
  }

  std::vector<std::uint8_t> bytes((encoded.size() - zeroes) * 733 / 1000 + 1);
  std::size_t length = 0;
  for (std::size_t index = zeroes; index < encoded.size(); ++index) {
    const char* alphabet = std::find(kBase58Alphabet, kBase58Alphabet + 58, encoded[index]);
    if (alphabet == kBase58Alphabet + 58) {
      throw std::invalid_argument("base58 payload contains an invalid character");
    }
    int carry = static_cast<int>(alphabet - kBase58Alphabet);
    std::size_t digit = 0;
    for (
      auto it = bytes.rbegin();
      (carry != 0 || digit < length) && it != bytes.rend();
      ++it, ++digit
    ) {
      carry += 58 * (*it);
      *it = static_cast<std::uint8_t>(carry % 256);
      carry /= 256;
    }
    length = digit;
  }

  auto first = bytes.begin() + static_cast<std::ptrdiff_t>(bytes.size() - length);
  while (first != bytes.end() && *first == 0) {
    ++first;
  }

  std::vector<std::uint8_t> out;
  out.reserve(zeroes + static_cast<std::size_t>(bytes.end() - first));
  out.insert(out.end(), zeroes, 0);
  out.insert(out.end(), first, bytes.end());
  return out;
}

} // namespace

std::string base58Encode(std::span<const std::uint8_t> bytes) {
  std::size_t zeroes = 0;
  while (zeroes < bytes.size() && bytes[zeroes] == 0) {
    zeroes += 1;
  }

  std::vector<std::uint8_t> digits((bytes.size() - zeroes) * 138 / 100 + 1);
  std::size_t length = 0;

  for (std::size_t index = zeroes; index < bytes.size(); ++index) {
    int carry = bytes[index];
    std::size_t digit = 0;

    for (
      auto it = digits.rbegin();
      (carry != 0 || digit < length) && it != digits.rend();
      ++it, ++digit
    ) {
      carry += 256 * (*it);
      *it = static_cast<std::uint8_t>(carry % 58);
      carry /= 58;
    }

    length = digit;
  }

  auto first = digits.begin() + static_cast<std::ptrdiff_t>(digits.size() - length);
  while (first != digits.end() && *first == 0) {
    ++first;
  }

  std::string out;
  out.reserve(zeroes + static_cast<std::size_t>(digits.end() - first));
  out.append(zeroes, '1');
  while (first != digits.end()) {
    out.push_back(kBase58Alphabet[*first]);
    ++first;
  }

  return out;
}

std::string base58b8FromDigest(std::span<const std::uint8_t> digest) {
  return base58Encode(fixedDigestBytes(digest, kBase58b8Bytes));
}

std::string base58b12FromDigest(std::span<const std::uint8_t> digest) {
  return base58Encode(fixedDigestBytes(digest, kBase58b12Bytes));
}

std::string prefixed(std::string_view prefix, std::string_view base58) {
  validatePrefix(prefix);
  std::string out;
  out.reserve(prefix.size() + 1 + base58.size());
  out.append(prefix);
  out.push_back('-');
  out.append(base58);
  return out;
}

void validatePrefixedBase58b12(std::string_view value, std::string_view prefix, std::string_view label) {
  const std::string expectedPrefix = std::string(prefix) + "-";
  if (value.rfind(expectedPrefix, 0) != 0) {
    throw std::invalid_argument(std::string(label) + " identity has the wrong prefix");
  }
  const std::vector<std::uint8_t> decoded = base58Decode(value.substr(expectedPrefix.size()));
  if (decoded.size() != kBase58b12Bytes) {
    throw std::invalid_argument(std::string(label) + " identity payload has the wrong decoded width");
  }
}

DigestHasher::DigestHasher() {
  blake3_hasher_init(&hasher_);
}

void DigestHasher::update(std::span<const std::uint8_t> bytes) {
  blake3_hasher_update(&hasher_, bytes.data(), bytes.size());
}

Blake3Digest DigestHasher::digest() const {
  Blake3Digest out{};
  blake3_hasher_finalize(&hasher_, out.data(), out.size());
  return out;
}

std::string DigestHasher::base58b8() const {
  const Blake3Digest out = digest();
  return base58b8FromDigest(out);
}

std::string DigestHasher::base58b12() const {
  const Blake3Digest out = digest();
  return base58b12FromDigest(out);
}

std::string DigestHasher::prefixedBase58b12(std::string_view prefix) const {
  return prefixed(prefix, base58b12());
}

Blake3Digest blake3Digest(std::span<const std::uint8_t> bytes) {
  DigestHasher hasher;
  hasher.update(bytes);
  return hasher.digest();
}

std::string blake3Base58b8(std::span<const std::uint8_t> bytes) {
  DigestHasher hasher;
  hasher.update(bytes);
  return hasher.base58b8();
}

std::string blake3Base58b12(std::span<const std::uint8_t> bytes) {
  DigestHasher hasher;
  hasher.update(bytes);
  return hasher.base58b12();
}

std::string blake3PrefixedBase58b12(std::string_view prefix, std::span<const std::uint8_t> bytes) {
  return prefixed(prefix, blake3Base58b12(bytes));
}

std::string revisionIdentity(std::string_view imgnode, std::string_view iccProfile) {
  validatePrefixedBase58b12(imgnode, "img", "imgnode");
  validatePrefixedBase58b12(iccProfile, "icc", "ICC profile");
  DigestHasher hasher;
  const std::string stream =
    "domain=ocl:revision\nimgnode=" + std::string(imgnode) +
    "\nicc_profile=" + std::string(iccProfile) + "\n";
  hasher.update(std::span<const std::uint8_t>(
    reinterpret_cast<const std::uint8_t*>(stream.data()),
    stream.size()
  ));
  return hasher.prefixedBase58b12("rev");
}

} // namespace ocl::digest

struct ocl_digest_hasher {
  ocl::digest::DigestHasher inner;
};

namespace {

std::span<const std::uint8_t> cCheckedBytes(const std::uint8_t* bytes, std::size_t len) {
  if (len == 0) {
    return {};
  }
  if (!bytes) {
    throw std::invalid_argument("digest input pointer is null");
  }
  return { bytes, len };
}

ocl_digest_string cCopyString(std::string_view value) {
  if (value.size() > std::numeric_limits<std::size_t>::max() - 1) {
    throw std::bad_alloc();
  }

  auto* data = static_cast<char*>(std::malloc(value.size() + 1));
  if (!data) {
    throw std::bad_alloc();
  }
  std::memcpy(data, value.data(), value.size());
  data[value.size()] = '\0';
  return { data, value.size() };
}

template <typename Callback>
int cProtect(Callback callback) {
  try {
    callback();
    return 0;
  } catch (const std::bad_alloc&) {
    return 2;
  } catch (...) {
    return 1;
  }
}

} // namespace

extern "C" {

void ocl_digest_string_free(ocl_digest_string value) {
  std::free(value.data);
}

int ocl_digest_hasher_new(ocl_digest_hasher** out) {
  return cProtect([&]() {
    if (!out) {
      throw std::invalid_argument("digest hasher output pointer is null");
    }
    *out = new ocl_digest_hasher();
  });
}

void ocl_digest_hasher_free(ocl_digest_hasher* hasher) {
  delete hasher;
}

int ocl_digest_hasher_update(
  ocl_digest_hasher* hasher,
  const std::uint8_t* bytes,
  std::size_t len
) {
  return cProtect([&]() {
    if (!hasher) {
      throw std::invalid_argument("digest hasher pointer is null");
    }
    hasher->inner.update(cCheckedBytes(bytes, len));
  });
}

int ocl_digest_hasher_finish_base58b8(
  const ocl_digest_hasher* hasher,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!hasher || !out) {
      throw std::invalid_argument("digest finish requires hasher and output pointers");
    }
    *out = cCopyString(hasher->inner.base58b8());
  });
}

int ocl_digest_hasher_finish_base58b12(
  const ocl_digest_hasher* hasher,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!hasher || !out) {
      throw std::invalid_argument("digest finish requires hasher and output pointers");
    }
    *out = cCopyString(hasher->inner.base58b12());
  });
}

int ocl_digest_hasher_finish_prefixed_base58b12(
  const ocl_digest_hasher* hasher,
  const char* prefix,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!hasher || !prefix || !out) {
      throw std::invalid_argument("digest prefixed finish requires hasher, prefix, and output pointers");
    }
    *out = cCopyString(hasher->inner.prefixedBase58b12(prefix));
  });
}

int ocl_digest_blake3_base58b8(
  const std::uint8_t* bytes,
  std::size_t len,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!out) {
      throw std::invalid_argument("digest output pointer is null");
    }
    *out = cCopyString(
      ocl::digest::blake3Base58b8(cCheckedBytes(bytes, len))
    );
  });
}

int ocl_digest_blake3_base58b12(
  const std::uint8_t* bytes,
  std::size_t len,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!out) {
      throw std::invalid_argument("digest output pointer is null");
    }
    *out = cCopyString(
      ocl::digest::blake3Base58b12(cCheckedBytes(bytes, len))
    );
  });
}

int ocl_digest_blake3_prefixed_base58b12(
  const char* prefix,
  const std::uint8_t* bytes,
  std::size_t len,
  ocl_digest_string* out
) {
  return cProtect([&]() {
    if (!prefix || !out) {
      throw std::invalid_argument("digest prefixed output requires prefix and output pointers");
    }
    *out = cCopyString(
      ocl::digest::blake3PrefixedBase58b12(prefix, cCheckedBytes(bytes, len))
    );
  });
}

} // extern "C"
