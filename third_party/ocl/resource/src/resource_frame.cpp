#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ocl::resource {
namespace {

bool isUtf8Continuation(std::uint8_t byte) {
  return (byte & 0xc0u) == 0x80u;
}

bool isValidUtf8(std::span<const std::uint8_t> bytes) {
  std::size_t index = 0;
  while (index < bytes.size()) {
    const std::uint8_t byte = bytes[index++];
    if (byte <= 0x7f) {
      continue;
    }
    if (byte >= 0xc2 && byte <= 0xdf) {
      if (index >= bytes.size() || !isUtf8Continuation(bytes[index++])) return false;
      continue;
    }
    if (byte == 0xe0) {
      if (index + 1 >= bytes.size() || bytes[index] < 0xa0 || bytes[index] > 0xbf || !isUtf8Continuation(bytes[index + 1])) return false;
      index += 2;
      continue;
    }
    if ((byte >= 0xe1 && byte <= 0xec) || byte == 0xee || byte == 0xef) {
      if (index + 1 >= bytes.size() || !isUtf8Continuation(bytes[index]) || !isUtf8Continuation(bytes[index + 1])) return false;
      index += 2;
      continue;
    }
    if (byte == 0xed) {
      if (index + 1 >= bytes.size() || bytes[index] < 0x80 || bytes[index] > 0x9f || !isUtf8Continuation(bytes[index + 1])) return false;
      index += 2;
      continue;
    }
    if (byte == 0xf0) {
      if (index + 2 >= bytes.size() || bytes[index] < 0x90 || bytes[index] > 0xbf || !isUtf8Continuation(bytes[index + 1]) || !isUtf8Continuation(bytes[index + 2])) return false;
      index += 3;
      continue;
    }
    if (byte >= 0xf1 && byte <= 0xf3) {
      if (index + 2 >= bytes.size() || !isUtf8Continuation(bytes[index]) || !isUtf8Continuation(bytes[index + 1]) || !isUtf8Continuation(bytes[index + 2])) return false;
      index += 3;
      continue;
    }
    if (byte == 0xf4) {
      if (index + 2 >= bytes.size() || bytes[index] < 0x80 || bytes[index] > 0x8f || !isUtf8Continuation(bytes[index + 1]) || !isUtf8Continuation(bytes[index + 2])) return false;
      index += 3;
      continue;
    }
    return false;
  }
  return true;
}

class Parser {
public:
  explicit Parser(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  MessagePackValue parse() {
    MessagePackValue value = parseValue(0);
    if (offset_ != bytes_.size()) {
      throw std::invalid_argument("MessagePack header has trailing bytes");
    }
    return value;
  }

private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;

  std::uint8_t takeByte() {
    require(1);
    return bytes_[offset_++];
  }

  void require(std::size_t count) const {
    if (count > bytes_.size() - offset_) {
      throw std::invalid_argument("truncated MessagePack value");
    }
  }

  std::uint64_t takeUnsigned(std::size_t bytes) {
    if (bytes == 0 || bytes > 8) {
      throw std::logic_error("invalid integer width");
    }
    require(bytes);
    std::uint64_t value = 0;
    for (std::size_t index = 0; index < bytes; ++index) {
      value = (value << 8u) | bytes_[offset_++];
    }
    return value;
  }

  std::int64_t takeSigned(std::size_t bytes) {
    const std::uint64_t raw = takeUnsigned(bytes);
    const unsigned bits = static_cast<unsigned>(bytes * 8);
    const std::uint64_t signBit = 1ull << (bits - 1);
    if ((raw & signBit) == 0) {
      return static_cast<std::int64_t>(raw);
    }

    const std::uint64_t mask = bytes == 8 ? std::numeric_limits<std::uint64_t>::max() : ((1ull << bits) - 1ull);
    const std::uint64_t magnitude = ((~raw) & mask) + 1ull;
    if (magnitude == (1ull << 63u)) {
      return std::numeric_limits<std::int64_t>::min();
    }
    return -static_cast<std::int64_t>(magnitude);
  }

  std::span<const std::uint8_t> takeBytes(std::size_t count) {
    require(count);
    const std::span<const std::uint8_t> out = bytes_.subspan(offset_, count);
    offset_ += count;
    return out;
  }

  MessagePackValue parseString(std::uint64_t length) {
    if (length > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("MessagePack string is too large");
    }
    const std::span<const std::uint8_t> bytes = takeBytes(static_cast<std::size_t>(length));
    if (!isValidUtf8(bytes)) {
      throw std::invalid_argument("MessagePack string is not valid UTF-8");
    }
    return MessagePackValue::makeString(std::string(
      reinterpret_cast<const char*>(bytes.data()),
      bytes.size()
    ));
  }

  MessagePackValue parseBinary(std::uint64_t length) {
    if (length > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("MessagePack binary value is too large");
    }
    const std::span<const std::uint8_t> bytes = takeBytes(static_cast<std::size_t>(length));
    return MessagePackValue::makeBinary(std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
  }

  MessagePackValue parseArray(std::uint64_t count, unsigned depth) {
    if (depth >= 64) {
      throw std::invalid_argument("MessagePack nesting is too deep");
    }
    if (count > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("MessagePack array is too large");
    }
    std::vector<MessagePackValue> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t index = 0; index < count; ++index) {
      values.push_back(parseValue(depth + 1));
    }
    return MessagePackValue::makeArray(std::move(values));
  }

  MessagePackValue parseMap(std::uint64_t count, unsigned depth) {
    if (depth >= 64) {
      throw std::invalid_argument("MessagePack nesting is too deep");
    }
    if (count > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("MessagePack map is too large");
    }
    std::vector<std::pair<std::string, MessagePackValue>> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t index = 0; index < count; ++index) {
      MessagePackValue key = parseValue(depth + 1);
      if (key.type != MessagePackValueType::string) {
        throw std::invalid_argument("OCL resource header keys must be strings");
      }
      MessagePackValue value = parseValue(depth + 1);
      values.emplace_back(std::move(key.string), std::move(value));
    }
    return MessagePackValue::makeMap(std::move(values));
  }

  MessagePackValue parseValue(unsigned depth) {
    const std::uint8_t type = takeByte();
    if (type <= 0x7f) return MessagePackValue::makeUnsigned(type);
    if ((type & 0xf0u) == 0x80u) return parseMap(type & 0x0fu, depth);
    if ((type & 0xf0u) == 0x90u) return parseArray(type & 0x0fu, depth);
    if ((type & 0xe0u) == 0xa0u) return parseString(type & 0x1fu);
    if (type >= 0xe0) return MessagePackValue::makeSigned(static_cast<std::int64_t>(type) - 256);

    switch (type) {
      case 0xc0: return MessagePackValue::makeNil();
      case 0xc2: return MessagePackValue::makeBool(false);
      case 0xc3: return MessagePackValue::makeBool(true);
      case 0xc4: return parseBinary(takeUnsigned(1));
      case 0xc5: return parseBinary(takeUnsigned(2));
      case 0xc6: return parseBinary(takeUnsigned(4));
      case 0xca: {
        const std::uint32_t bits = static_cast<std::uint32_t>(takeUnsigned(4));
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        MessagePackValue out = MessagePackValue::makeNil();
        out.type = MessagePackValueType::floating;
        out.floating = value;
        return out;
      }
      case 0xcb: {
        const std::uint64_t bits = takeUnsigned(8);
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        MessagePackValue out = MessagePackValue::makeNil();
        out.type = MessagePackValueType::floating;
        out.floating = value;
        return out;
      }
      case 0xcc: return MessagePackValue::makeUnsigned(takeUnsigned(1));
      case 0xcd: return MessagePackValue::makeUnsigned(takeUnsigned(2));
      case 0xce: return MessagePackValue::makeUnsigned(takeUnsigned(4));
      case 0xcf: return MessagePackValue::makeUnsigned(takeUnsigned(8));
      case 0xd0: return MessagePackValue::makeSigned(takeSigned(1));
      case 0xd1: return MessagePackValue::makeSigned(takeSigned(2));
      case 0xd2: return MessagePackValue::makeSigned(takeSigned(4));
      case 0xd3: return MessagePackValue::makeSigned(takeSigned(8));
      case 0xd9: return parseString(takeUnsigned(1));
      case 0xda: return parseString(takeUnsigned(2));
      case 0xdb: return parseString(takeUnsigned(4));
      case 0xdc: return parseArray(takeUnsigned(2), depth);
      case 0xdd: return parseArray(takeUnsigned(4), depth);
      case 0xde: return parseMap(takeUnsigned(2), depth);
      case 0xdf: return parseMap(takeUnsigned(4), depth);
      default:
        throw std::invalid_argument("unsupported MessagePack value in OCL resource header");
    }
  }
};

class DeterministicCborParser {
public:
  explicit DeterministicCborParser(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  MessagePackValue parse() {
    MessagePackValue value = parseValue(0);
    if (offset_ != bytes_.size()) {
      throw std::invalid_argument("deterministic CBOR value has trailing bytes");
    }
    return value;
  }

private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;

  std::uint8_t takeByte() {
    require(1);
    return bytes_[offset_++];
  }

  void require(std::size_t count) const {
    if (count > bytes_.size() - offset_) {
      throw std::invalid_argument("truncated deterministic CBOR value");
    }
  }

  std::span<const std::uint8_t> takeBytes(std::size_t count) {
    require(count);
    const std::span<const std::uint8_t> out = bytes_.subspan(offset_, count);
    offset_ += count;
    return out;
  }

  std::uint64_t takeUnsigned(std::size_t count) {
    if (count == 0 || count > 8) {
      throw std::logic_error("invalid CBOR integer width");
    }
    require(count);
    std::uint64_t value = 0;
    for (std::size_t index = 0; index < count; ++index) {
      value = (value << 8u) | bytes_[offset_++];
    }
    return value;
  }

  std::uint64_t parseArgument(std::uint8_t additional) {
    if (additional < 24) return additional;
    if (additional == 24) {
      const std::uint64_t value = takeUnsigned(1);
      if (value < 24) {
        throw std::invalid_argument("non-canonical deterministic CBOR integer");
      }
      return value;
    }
    if (additional == 25) {
      const std::uint64_t value = takeUnsigned(2);
      if (value <= 0xff) {
        throw std::invalid_argument("non-canonical deterministic CBOR integer");
      }
      return value;
    }
    if (additional == 26) {
      const std::uint64_t value = takeUnsigned(4);
      if (value <= 0xffff) {
        throw std::invalid_argument("non-canonical deterministic CBOR integer");
      }
      return value;
    }
    if (additional == 27) {
      const std::uint64_t value = takeUnsigned(8);
      if (value <= 0xffffffffull) {
        throw std::invalid_argument("non-canonical deterministic CBOR integer");
      }
      return value;
    }
    if (additional == 31) {
      throw std::invalid_argument("indefinite-length CBOR is not permitted");
    }
    throw std::invalid_argument("unsupported deterministic CBOR additional information");
  }

  MessagePackValue parseText(std::uint64_t length) {
    if (length > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("deterministic CBOR string is too large");
    }
    const std::span<const std::uint8_t> bytes = takeBytes(static_cast<std::size_t>(length));
    if (!isValidUtf8(bytes)) {
      throw std::invalid_argument("deterministic CBOR string is not valid UTF-8");
    }
    return MessagePackValue::makeString(std::string(
      reinterpret_cast<const char*>(bytes.data()),
      bytes.size()
    ));
  }

  MessagePackValue parseBinary(std::uint64_t length) {
    if (length > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("deterministic CBOR binary value is too large");
    }
    const std::span<const std::uint8_t> bytes = takeBytes(static_cast<std::size_t>(length));
    return MessagePackValue::makeBinary(std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
  }

  MessagePackValue parseArray(std::uint64_t count, unsigned depth) {
    if (depth >= 64) {
      throw std::invalid_argument("deterministic CBOR nesting is too deep");
    }
    if (count > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("deterministic CBOR array is too large");
    }
    std::vector<MessagePackValue> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t index = 0; index < count; ++index) {
      values.push_back(parseValue(depth + 1));
    }
    return MessagePackValue::makeArray(std::move(values));
  }

  MessagePackValue parseMap(std::uint64_t count, unsigned depth) {
    if (depth >= 64) {
      throw std::invalid_argument("deterministic CBOR nesting is too deep");
    }
    if (count > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("deterministic CBOR map is too large");
    }
    std::vector<std::pair<std::string, MessagePackValue>> values;
    values.reserve(static_cast<std::size_t>(count));
    std::vector<std::uint8_t> previousKey;
    bool havePreviousKey = false;
    for (std::uint64_t index = 0; index < count; ++index) {
      const std::size_t keyOffset = offset_;
      MessagePackValue key = parseValue(depth + 1);
      if (key.type != MessagePackValueType::string) {
        throw std::invalid_argument("OCL deterministic CBOR map keys must be strings");
      }
      const std::vector<std::uint8_t> encodedKey(bytes_.begin() + static_cast<std::ptrdiff_t>(keyOffset),
        bytes_.begin() + static_cast<std::ptrdiff_t>(offset_));
      if (havePreviousKey && !(previousKey < encodedKey)) {
        throw std::invalid_argument("deterministic CBOR map keys must be unique and sorted by encoded key bytes");
      }
      previousKey = encodedKey;
      havePreviousKey = true;
      MessagePackValue value = parseValue(depth + 1);
      values.emplace_back(std::move(key.string), std::move(value));
    }
    return MessagePackValue::makeMap(std::move(values));
  }

  MessagePackValue parseValue(unsigned depth) {
    const std::uint8_t initial = takeByte();
    const std::uint8_t major = initial >> 5u;
    const std::uint8_t additional = initial & 0x1fu;
    switch (major) {
      case 0:
        return MessagePackValue::makeUnsigned(parseArgument(additional));
      case 1: {
        const std::uint64_t encoded = parseArgument(additional);
        if (encoded > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          throw std::invalid_argument("deterministic CBOR negative integer is outside int64 domain");
        }
        return MessagePackValue::makeSigned(-1 - static_cast<std::int64_t>(encoded));
      }
      case 2:
        return parseBinary(parseArgument(additional));
      case 3:
        return parseText(parseArgument(additional));
      case 4:
        return parseArray(parseArgument(additional), depth);
      case 5:
        return parseMap(parseArgument(additional), depth);
      case 6:
        throw std::invalid_argument("CBOR tags are not permitted in OCL deterministic artifacts");
      case 7:
        if (additional == 20) return MessagePackValue::makeBool(false);
        if (additional == 21) return MessagePackValue::makeBool(true);
        if (additional == 22) return MessagePackValue::makeNil();
        if (additional == 27) {
          const std::uint64_t bits = takeUnsigned(8);
          double value = 0.0;
          std::memcpy(&value, &bits, sizeof(value));
          if (!std::isfinite(value)) {
            throw std::invalid_argument("non-finite deterministic CBOR floating value");
          }
          MessagePackValue out = MessagePackValue::makeNil();
          out.type = MessagePackValueType::floating;
          out.floating = value;
          return out;
        }
        if (additional == 31) {
          throw std::invalid_argument("break code is not valid outside indefinite-length CBOR");
        }
        throw std::invalid_argument("unsupported deterministic CBOR simple or floating value");
      default:
        throw std::logic_error("unreachable CBOR major type");
    }
  }
};

void appendBigEndian(std::vector<std::uint8_t>& out, std::uint64_t value, std::size_t bytes) {
  for (std::size_t index = 0; index < bytes; ++index) {
    const std::size_t shift = (bytes - index - 1) * 8;
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffu));
  }
}

void appendCborArgument(std::vector<std::uint8_t>& out, std::uint8_t major, std::uint64_t value) {
  const std::uint8_t base = static_cast<std::uint8_t>(major << 5u);
  if (value < 24) {
    out.push_back(static_cast<std::uint8_t>(base | value));
  } else if (value <= 0xff) {
    out.push_back(static_cast<std::uint8_t>(base | 24u));
    appendBigEndian(out, value, 1);
  } else if (value <= 0xffff) {
    out.push_back(static_cast<std::uint8_t>(base | 25u));
    appendBigEndian(out, value, 2);
  } else if (value <= 0xffffffffull) {
    out.push_back(static_cast<std::uint8_t>(base | 26u));
    appendBigEndian(out, value, 4);
  } else {
    out.push_back(static_cast<std::uint8_t>(base | 27u));
    appendBigEndian(out, value, 8);
  }
}

void encodeCborValue(const MessagePackValue& value, std::vector<std::uint8_t>& out);

std::vector<std::uint8_t> encodeCborTextKey(std::string_view key) {
  if (!isValidUtf8({ reinterpret_cast<const std::uint8_t*>(key.data()), key.size() })) {
    throw std::invalid_argument("deterministic CBOR map key is not valid UTF-8");
  }
  std::vector<std::uint8_t> out;
  appendCborArgument(out, 3, key.size());
  out.insert(out.end(), key.begin(), key.end());
  return out;
}

void encodeCborValue(const MessagePackValue& value, std::vector<std::uint8_t>& out) {
  switch (value.type) {
    case MessagePackValueType::nil:
      out.push_back(0xf6);
      return;
    case MessagePackValueType::boolean:
      out.push_back(value.boolean ? 0xf5 : 0xf4);
      return;
    case MessagePackValueType::unsignedInteger:
      appendCborArgument(out, 0, value.unsignedInteger);
      return;
    case MessagePackValueType::signedInteger:
      if (value.signedInteger >= 0) {
        appendCborArgument(out, 0, static_cast<std::uint64_t>(value.signedInteger));
      } else {
        const std::uint64_t encoded =
          static_cast<std::uint64_t>(-(value.signedInteger + 1));
        appendCborArgument(out, 1, encoded);
      }
      return;
    case MessagePackValueType::floating: {
      if (!std::isfinite(value.floating)) {
        throw std::invalid_argument("non-finite deterministic CBOR floating value");
      }
      std::uint64_t bits = 0;
      std::memcpy(&bits, &value.floating, sizeof(bits));
      out.push_back(0xfb);
      appendBigEndian(out, bits, 8);
      return;
    }
    case MessagePackValueType::string:
      if (!isValidUtf8({ reinterpret_cast<const std::uint8_t*>(value.string.data()), value.string.size() })) {
        throw std::invalid_argument("deterministic CBOR string is not valid UTF-8");
      }
      appendCborArgument(out, 3, value.string.size());
      out.insert(out.end(), value.string.begin(), value.string.end());
      return;
    case MessagePackValueType::binary:
      appendCborArgument(out, 2, value.binary.size());
      out.insert(out.end(), value.binary.begin(), value.binary.end());
      return;
    case MessagePackValueType::array:
      appendCborArgument(out, 4, value.array.size());
      for (const MessagePackValue& entry : value.array) {
        encodeCborValue(entry, out);
      }
      return;
    case MessagePackValueType::map: {
      appendCborArgument(out, 5, value.map.size());
      struct Field {
        std::vector<std::uint8_t> keyBytes;
        const MessagePackValue* value = nullptr;
      };
      std::vector<Field> fields;
      fields.reserve(value.map.size());
      for (const auto& [key, entry] : value.map) {
        fields.push_back({ encodeCborTextKey(key), &entry });
      }
      std::sort(fields.begin(), fields.end(), [](const Field& lhs, const Field& rhs) {
        return lhs.keyBytes < rhs.keyBytes;
      });
      for (std::size_t index = 1; index < fields.size(); ++index) {
        if (fields[index - 1].keyBytes == fields[index].keyBytes) {
          throw std::invalid_argument("deterministic CBOR map contains duplicate key");
        }
      }
      for (const Field& field : fields) {
        out.insert(out.end(), field.keyBytes.begin(), field.keyBytes.end());
        encodeCborValue(*field.value, out);
      }
      return;
    }
  }
}

void appendLength(
  std::vector<std::uint8_t>& out,
  std::uint64_t length,
  std::uint8_t fixBase,
  std::uint8_t marker8,
  std::uint8_t marker16,
  std::uint8_t marker32
) {
  if (fixBase == 0x80 || fixBase == 0x90) {
    if (length <= 15) {
      out.push_back(static_cast<std::uint8_t>(fixBase | length));
    } else if (length <= 0xffff) {
      out.push_back(marker16);
      appendBigEndian(out, length, 2);
    } else if (length <= 0xffffffffull) {
      out.push_back(marker32);
      appendBigEndian(out, length, 4);
    } else {
      throw std::invalid_argument("MessagePack collection is too large");
    }
    return;
  }

  if (fixBase == 0xa0) {
    if (length <= 31) {
      out.push_back(static_cast<std::uint8_t>(fixBase | length));
    } else if (length <= 0xff) {
      out.push_back(marker8);
      appendBigEndian(out, length, 1);
    } else if (length <= 0xffff) {
      out.push_back(marker16);
      appendBigEndian(out, length, 2);
    } else if (length <= 0xffffffffull) {
      out.push_back(marker32);
      appendBigEndian(out, length, 4);
    } else {
      throw std::invalid_argument("MessagePack collection is too large");
    }
    return;
  }

  if (length <= 0xff) {
    out.push_back(marker8);
    appendBigEndian(out, length, 1);
  } else if (length <= 0xffff) {
    out.push_back(marker16);
    appendBigEndian(out, length, 2);
  } else if (length <= 0xffffffffull) {
    out.push_back(marker32);
    appendBigEndian(out, length, 4);
  } else {
    throw std::invalid_argument("MessagePack collection is too large");
  }
}

void encodeValue(const MessagePackValue& value, std::vector<std::uint8_t>& out) {
  switch (value.type) {
    case MessagePackValueType::nil:
      out.push_back(0xc0);
      return;
    case MessagePackValueType::boolean:
      out.push_back(value.boolean ? 0xc3 : 0xc2);
      return;
    case MessagePackValueType::unsignedInteger:
      if (value.unsignedInteger <= 0x7f) {
        out.push_back(static_cast<std::uint8_t>(value.unsignedInteger));
      } else if (value.unsignedInteger <= 0xff) {
        out.push_back(0xcc);
        appendBigEndian(out, value.unsignedInteger, 1);
      } else if (value.unsignedInteger <= 0xffff) {
        out.push_back(0xcd);
        appendBigEndian(out, value.unsignedInteger, 2);
      } else if (value.unsignedInteger <= 0xffffffffull) {
        out.push_back(0xce);
        appendBigEndian(out, value.unsignedInteger, 4);
      } else {
        out.push_back(0xcf);
        appendBigEndian(out, value.unsignedInteger, 8);
      }
      return;
    case MessagePackValueType::signedInteger:
      if (value.signedInteger >= 0) {
        encodeValue(MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(value.signedInteger)), out);
      } else if (value.signedInteger >= -32) {
        out.push_back(static_cast<std::uint8_t>(value.signedInteger));
      } else if (value.signedInteger >= std::numeric_limits<std::int8_t>::min()) {
        out.push_back(0xd0);
        appendBigEndian(out, static_cast<std::uint8_t>(value.signedInteger), 1);
      } else if (value.signedInteger >= std::numeric_limits<std::int16_t>::min()) {
        out.push_back(0xd1);
        appendBigEndian(out, static_cast<std::uint16_t>(value.signedInteger), 2);
      } else if (value.signedInteger >= std::numeric_limits<std::int32_t>::min()) {
        out.push_back(0xd2);
        appendBigEndian(out, static_cast<std::uint32_t>(value.signedInteger), 4);
      } else {
        out.push_back(0xd3);
        appendBigEndian(out, static_cast<std::uint64_t>(value.signedInteger), 8);
      }
      return;
    case MessagePackValueType::floating: {
      if (!std::isfinite(value.floating)) {
        throw std::invalid_argument("non-finite MessagePack floating value");
      }
      std::uint64_t bits = 0;
      std::memcpy(&bits, &value.floating, sizeof(bits));
      out.push_back(0xcb);
      appendBigEndian(out, bits, 8);
      return;
    }
    case MessagePackValueType::string:
      if (!isValidUtf8({ reinterpret_cast<const std::uint8_t*>(value.string.data()), value.string.size() })) {
        throw std::invalid_argument("MessagePack string is not valid UTF-8");
      }
      appendLength(out, value.string.size(), 0xa0, 0xd9, 0xda, 0xdb);
      out.insert(out.end(), value.string.begin(), value.string.end());
      return;
    case MessagePackValueType::binary:
      appendLength(out, value.binary.size(), 0, 0xc4, 0xc5, 0xc6);
      out.insert(out.end(), value.binary.begin(), value.binary.end());
      return;
    case MessagePackValueType::array:
      appendLength(out, value.array.size(), 0x90, 0xdc, 0xdc, 0xdd);
      for (const MessagePackValue& entry : value.array) {
        encodeValue(entry, out);
      }
      return;
    case MessagePackValueType::map:
      appendLength(out, value.map.size(), 0x80, 0xde, 0xde, 0xdf);
      for (const auto& [key, entry] : value.map) {
        encodeValue(MessagePackValue::makeString(key), out);
        encodeValue(entry, out);
      }
      return;
  }
}

void appendJsonString(std::string& out, std::string_view value) {
  out.push_back('"');
  for (const unsigned char c : value) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          constexpr char digits[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(digits[(c >> 4u) & 0x0fu]);
          out.push_back(digits[c & 0x0fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

void appendJson(const MessagePackValue& value, std::string& out) {
  switch (value.type) {
    case MessagePackValueType::nil:
      out += "null";
      return;
    case MessagePackValueType::boolean:
      out += value.boolean ? "true" : "false";
      return;
    case MessagePackValueType::signedInteger:
      out += std::to_string(value.signedInteger);
      return;
    case MessagePackValueType::unsignedInteger:
      out += std::to_string(value.unsignedInteger);
      return;
    case MessagePackValueType::floating:
      if (!std::isfinite(value.floating)) {
        out += "null";
      } else {
        std::ostringstream stream;
        stream.precision(17);
        stream << value.floating;
        out += stream.str();
      }
      return;
    case MessagePackValueType::string:
      appendJsonString(out, value.string);
      return;
    case MessagePackValueType::binary:
      out += "{\"__type\":\"binary\",\"length\":";
      out += std::to_string(value.binary.size());
      out += "}";
      return;
    case MessagePackValueType::array:
      out.push_back('[');
      for (std::size_t index = 0; index < value.array.size(); ++index) {
        if (index > 0) out.push_back(',');
        appendJson(value.array[index], out);
      }
      out.push_back(']');
      return;
    case MessagePackValueType::map:
      out.push_back('{');
      for (std::size_t index = 0; index < value.map.size(); ++index) {
        if (index > 0) out.push_back(',');
        appendJsonString(out, value.map[index].first);
        out.push_back(':');
        appendJson(value.map[index].second, out);
      }
      out.push_back('}');
      return;
  }
}

const MessagePackValue& requireHeaderMap(const MessagePackValue& header) {
  if (header.type != MessagePackValueType::map) {
    throw std::invalid_argument("OCL resource header must be a MessagePack map");
  }
  return header;
}

std::string requirePayload(const MessagePackValue& header) {
  const MessagePackValue* payload = requireHeaderMap(header).field("payload");
  if (!payload || payload->type != MessagePackValueType::string || payload->string.empty()) {
    throw std::invalid_argument("OCL resource header requires string payload");
  }
  return payload->string;
}

} // namespace

MessagePackValue MessagePackValue::makeNil() {
  return {};
}

MessagePackValue MessagePackValue::makeBool(bool value) {
  MessagePackValue out;
  out.type = MessagePackValueType::boolean;
  out.boolean = value;
  return out;
}

MessagePackValue MessagePackValue::makeSigned(std::int64_t value) {
  MessagePackValue out;
  out.type = MessagePackValueType::signedInteger;
  out.signedInteger = value;
  return out;
}

MessagePackValue MessagePackValue::makeUnsigned(std::uint64_t value) {
  MessagePackValue out;
  out.type = MessagePackValueType::unsignedInteger;
  out.unsignedInteger = value;
  return out;
}

MessagePackValue MessagePackValue::makeString(std::string value) {
  MessagePackValue out;
  out.type = MessagePackValueType::string;
  out.string = std::move(value);
  return out;
}

MessagePackValue MessagePackValue::makeBinary(std::vector<std::uint8_t> value) {
  MessagePackValue out;
  out.type = MessagePackValueType::binary;
  out.binary = std::move(value);
  return out;
}

MessagePackValue MessagePackValue::makeArray(std::vector<MessagePackValue> value) {
  MessagePackValue out;
  out.type = MessagePackValueType::array;
  out.array = std::move(value);
  return out;
}

MessagePackValue MessagePackValue::makeMap(std::vector<std::pair<std::string, MessagePackValue>> value) {
  MessagePackValue out;
  out.type = MessagePackValueType::map;
  out.map = std::move(value);
  return out;
}

const MessagePackValue* MessagePackValue::field(std::string_view key) const {
  if (type != MessagePackValueType::map) {
    return nullptr;
  }
  const auto it = std::find_if(map.begin(), map.end(), [key](const auto& entry) {
    return entry.first == key;
  });
  return it == map.end() ? nullptr : &it->second;
}

std::optional<ResourceFramePrefix> readResourceFramePrefix(std::span<const std::uint8_t> value) {
  if (value.size() < kResourcePrefixLength) {
    return std::nullopt;
  }
  if (!std::equal(kResourceMagic.begin(), kResourceMagic.end(), value.begin())) {
    return std::nullopt;
  }
  if (value[5] != kResourceVersion) {
    return std::nullopt;
  }

  const std::size_t headerLength = static_cast<std::size_t>(value[6]) |
    (static_cast<std::size_t>(value[7]) << 8u) |
    (static_cast<std::size_t>(value[8]) << 16u) |
    (static_cast<std::size_t>(value[9]) << 24u);
  const std::size_t payloadOffset = kResourcePrefixLength + headerLength;
  if (value.size() < payloadOffset) {
    return std::nullopt;
  }

  return ResourceFramePrefix{
    kResourceVersion,
    kResourcePrefixLength,
    headerLength,
    payloadOffset
  };
}

bool hasResourceFramePrefix(std::span<const std::uint8_t> value) {
  return readResourceFramePrefix(value).has_value();
}

MessagePackValue decodeMessagePack(std::span<const std::uint8_t> bytes) {
  return Parser(bytes).parse();
}

std::vector<std::uint8_t> encodeMessagePack(const MessagePackValue& value) {
  std::vector<std::uint8_t> out;
  encodeValue(value, out);
  return out;
}

MessagePackValue decodeDeterministicCbor(std::span<const std::uint8_t> bytes) {
  return DeterministicCborParser(bytes).parse();
}

std::vector<std::uint8_t> encodeDeterministicCbor(const MessagePackValue& value) {
  std::vector<std::uint8_t> out;
  encodeCborValue(value, out);
  return out;
}

ResourceFrameView readResourceFrame(std::span<const std::uint8_t> value) {
  const std::optional<ResourceFramePrefix> prefix = readResourceFramePrefix(value);
  if (!prefix) {
    throw std::invalid_argument("Invalid OCL resource frame");
  }

  MessagePackValue header = decodeMessagePack(value.subspan(prefix->headerOffset, prefix->headerLength));
  std::string payload = requirePayload(header);

  return ResourceFrameView{
    *prefix,
    std::move(header),
    std::move(payload),
    value.subspan(prefix->payloadOffset)
  };
}

std::vector<std::uint8_t> encodeResourceFrame(
  const MessagePackValue& header,
  std::span<const std::uint8_t> payloadBytes
) {
  (void)requirePayload(header);

  const std::vector<std::uint8_t> headerBytes = encodeMessagePack(header);
  if (headerBytes.size() > kResourceHeaderMaxLength) {
    throw std::invalid_argument("OCL resource header exceeds 32-bit length");
  }

  std::vector<std::uint8_t> out;
  out.reserve(kResourcePrefixLength + headerBytes.size() + payloadBytes.size());
  out.insert(out.end(), kResourceMagic.begin(), kResourceMagic.end());
  out.push_back(kResourceVersion);
  out.push_back(static_cast<std::uint8_t>(headerBytes.size() & 0xffu));
  out.push_back(static_cast<std::uint8_t>((headerBytes.size() >> 8u) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((headerBytes.size() >> 16u) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((headerBytes.size() >> 24u) & 0xffu));
  out.insert(out.end(), headerBytes.begin(), headerBytes.end());
  out.insert(out.end(), payloadBytes.begin(), payloadBytes.end());
  return out;
}

std::string messagePackToJson(const MessagePackValue& value) {
  std::string out;
  appendJson(value, out);
  return out;
}

} // namespace ocl::resource
