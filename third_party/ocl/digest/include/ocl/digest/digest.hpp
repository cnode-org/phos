#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "blake3.h"

namespace ocl::digest {

constexpr std::size_t kBlake3DigestBytes = 32;
constexpr std::size_t kBase58b8Bytes = 8;
constexpr std::size_t kBase58b12Bytes = 12;
constexpr std::size_t kPrefixBytes = 3;

using Blake3Digest = std::array<std::uint8_t, kBlake3DigestBytes>;

std::string base58Encode(std::span<const std::uint8_t> bytes);
std::string base58b8FromDigest(std::span<const std::uint8_t> digest);
std::string base58b12FromDigest(std::span<const std::uint8_t> digest);
std::string prefixed(std::string_view prefix, std::string_view base58);
void validatePrefixedBase58b12(std::string_view value, std::string_view prefix, std::string_view label);

class DigestHasher {
public:
  DigestHasher();

  void update(std::span<const std::uint8_t> bytes);

  Blake3Digest digest() const;
  std::string base58b8() const;
  std::string base58b12() const;
  std::string prefixedBase58b12(std::string_view prefix) const;

private:
  blake3_hasher hasher_;
};

Blake3Digest blake3Digest(std::span<const std::uint8_t> bytes);
std::string blake3Base58b8(std::span<const std::uint8_t> bytes);
std::string blake3Base58b12(std::span<const std::uint8_t> bytes);
std::string blake3PrefixedBase58b12(std::string_view prefix, std::span<const std::uint8_t> bytes);
std::string revisionIdentity(std::string_view imgnode, std::string_view iccProfile);

} // namespace ocl::digest
