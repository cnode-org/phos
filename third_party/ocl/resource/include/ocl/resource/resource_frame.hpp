#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ocl::resource {

inline constexpr std::string_view kResourceMagic = "COLOR";
inline constexpr std::uint8_t kResourceVersion = 1;
inline constexpr std::size_t kResourcePrefixLength = 10;
inline constexpr std::size_t kResourceHeaderMaxLength = 0xffffffffull;

enum class MessagePackValueType {
  nil,
  boolean,
  signedInteger,
  unsignedInteger,
  floating,
  string,
  binary,
  array,
  map
};

struct MessagePackValue {
  MessagePackValueType type = MessagePackValueType::nil;
  bool boolean = false;
  std::int64_t signedInteger = 0;
  std::uint64_t unsignedInteger = 0;
  double floating = 0.0;
  std::string string;
  std::vector<std::uint8_t> binary;
  std::vector<MessagePackValue> array;
  std::vector<std::pair<std::string, MessagePackValue>> map;

  static MessagePackValue makeNil();
  static MessagePackValue makeBool(bool value);
  static MessagePackValue makeSigned(std::int64_t value);
  static MessagePackValue makeUnsigned(std::uint64_t value);
  static MessagePackValue makeString(std::string value);
  static MessagePackValue makeBinary(std::vector<std::uint8_t> value);
  static MessagePackValue makeArray(std::vector<MessagePackValue> value);
  static MessagePackValue makeMap(std::vector<std::pair<std::string, MessagePackValue>> value);

  const MessagePackValue* field(std::string_view key) const;
};

struct ResourceFramePrefix {
  std::uint8_t version = kResourceVersion;
  std::size_t headerOffset = kResourcePrefixLength;
  std::size_t headerLength = 0;
  std::size_t payloadOffset = kResourcePrefixLength;
};

struct ResourceFrameView {
  ResourceFramePrefix prefix;
  MessagePackValue header;
  std::string payload;
  std::span<const std::uint8_t> payloadBytes;
};

std::optional<ResourceFramePrefix> readResourceFramePrefix(std::span<const std::uint8_t> value);
bool hasResourceFramePrefix(std::span<const std::uint8_t> value);

MessagePackValue decodeMessagePack(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encodeMessagePack(const MessagePackValue& value);
MessagePackValue decodeDeterministicCbor(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encodeDeterministicCbor(const MessagePackValue& value);

ResourceFrameView readResourceFrame(std::span<const std::uint8_t> value);
std::vector<std::uint8_t> encodeResourceFrame(
  const MessagePackValue& header,
  std::span<const std::uint8_t> payloadBytes
);

std::string messagePackToJson(const MessagePackValue& value);

} // namespace ocl::resource
