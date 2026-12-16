#include "ocl/coloragent/coloragent.hpp"

#include "ocl/coloragent/detail/icc_lut.hpp"
#include "ocl/digest/digest.hpp"
#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ocl::coloragent {
namespace {

std::uint32_t readU32(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return (static_cast<std::uint32_t>(bytes[offset]) << 24) |
    (static_cast<std::uint32_t>(bytes[offset + 1]) << 16) |
    (static_cast<std::uint32_t>(bytes[offset + 2]) << 8) |
    static_cast<std::uint32_t>(bytes[offset + 3]);
}

std::uint16_t readU16(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return (static_cast<std::uint16_t>(bytes[offset]) << 8) |
    static_cast<std::uint16_t>(bytes[offset + 1]);
}

std::int32_t readI32(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return static_cast<std::int32_t>(readU32(bytes, offset));
}

double u8Fixed8ToDouble(std::uint16_t value) {
  return static_cast<double>(value) / 256.0;
}

double s15Fixed16ToDouble(std::int32_t value) {
  return static_cast<double>(value) / 65536.0;
}

std::string fourccAt(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return std::string(
    reinterpret_cast<const char*>(bytes.data() + offset),
    reinterpret_cast<const char*>(bytes.data() + offset + 4)
  );
}

std::string_view dataColourSpaceToken(IccDataColourSpace model) {
  switch (model) {
    case IccDataColourSpace::xyz: return "xyz";
    case IccDataColourSpace::lab: return "lab";
    case IccDataColourSpace::luv: return "luv";
    case IccDataColourSpace::ycbcr: return "ycbcr";
    case IccDataColourSpace::yxy: return "yxy";
    case IccDataColourSpace::rgb: return "rgb";
    case IccDataColourSpace::gray: return "gray";
    case IccDataColourSpace::hsv: return "hsv";
    case IccDataColourSpace::hls: return "hls";
    case IccDataColourSpace::cmyk: return "cmyk";
    case IccDataColourSpace::cmy: return "cmy";
    case IccDataColourSpace::named: return "named";
    case IccDataColourSpace::multiChannel: return "multichannel";
    case IccDataColourSpace::nColour: return "n-colour";
    case IccDataColourSpace::luvK: return "luvk";
  }
  throw std::invalid_argument("ColorAgent ColorSpace ICC model is unsupported");
}

IccDataColourSpace dataColourSpaceFromToken(std::string_view value) {
  if (value == "xyz") return IccDataColourSpace::xyz;
  if (value == "lab") return IccDataColourSpace::lab;
  if (value == "luv") return IccDataColourSpace::luv;
  if (value == "ycbcr") return IccDataColourSpace::ycbcr;
  if (value == "yxy") return IccDataColourSpace::yxy;
  if (value == "rgb") return IccDataColourSpace::rgb;
  if (value == "gray") return IccDataColourSpace::gray;
  if (value == "hsv") return IccDataColourSpace::hsv;
  if (value == "hls") return IccDataColourSpace::hls;
  if (value == "cmyk") return IccDataColourSpace::cmyk;
  if (value == "cmy") return IccDataColourSpace::cmy;
  if (value == "named") return IccDataColourSpace::named;
  if (value == "multichannel") return IccDataColourSpace::multiChannel;
  if (value == "n-colour") return IccDataColourSpace::nColour;
  if (value == "luvk") return IccDataColourSpace::luvK;
  throw std::invalid_argument("ColorAgent ColorSpace ICC model is unknown");
}

void addUnsigned(
  std::vector<std::pair<std::string, ocl::resource::MessagePackValue>>& fields,
  std::string key,
  std::uint64_t value
) {
  fields.emplace_back(std::move(key), ocl::resource::MessagePackValue::makeUnsigned(value));
}

void addSignature(
  std::vector<std::pair<std::string, ocl::resource::MessagePackValue>>& fields,
  std::string key,
  const IccSignature& signature
) {
  fields.emplace_back(std::move(key), ocl::resource::MessagePackValue::makeString(signature.str()));
}

void addBool(
  std::vector<std::pair<std::string, ocl::resource::MessagePackValue>>& fields,
  std::string key,
  bool value
) {
  fields.emplace_back(std::move(key), ocl::resource::MessagePackValue::makeBool(value));
}

const ocl::resource::MessagePackValue& requireField(
  const ocl::resource::MessagePackValue& parent,
  std::string_view key
) {
  const auto* value = parent.field(key);
  if (value == nullptr) {
    throw std::invalid_argument(std::string("ColorAgent ColorSpace requires field ") + std::string(key));
  }
  return *value;
}

std::string requireStringField(
  const ocl::resource::MessagePackValue& parent,
  std::string_view key
) {
  const auto& value = requireField(parent, key);
  if (value.type != ocl::resource::MessagePackValueType::string || value.string.empty()) {
    throw std::invalid_argument(std::string("ColorAgent ColorSpace requires string ") + std::string(key));
  }
  return value.string;
}

std::string optionalStringField(
  const ocl::resource::MessagePackValue& parent,
  std::string_view key
) {
  const auto* value = parent.field(key);
  if (value == nullptr || value->type == ocl::resource::MessagePackValueType::nil) return {};
  if (value->type != ocl::resource::MessagePackValueType::string) {
    throw std::invalid_argument(std::string("ColorAgent ColorSpace field is not a string: ") + std::string(key));
  }
  return value->string;
}

std::uint32_t requireU32Field(
  const ocl::resource::MessagePackValue& parent,
  std::string_view key
) {
  const auto& value = requireField(parent, key);
  if (value.type != ocl::resource::MessagePackValueType::unsignedInteger ||
      value.unsignedInteger > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(std::string("ColorAgent ColorSpace requires u32 ") + std::string(key));
  }
  return static_cast<std::uint32_t>(value.unsignedInteger);
}

bool optionalBoolField(const ocl::resource::MessagePackValue& parent, std::string_view key) {
  const auto* value = parent.field(key);
  if (value == nullptr || value->type == ocl::resource::MessagePackValueType::nil) return false;
  if (value->type != ocl::resource::MessagePackValueType::boolean) {
    throw std::invalid_argument(std::string("ColorAgent ColorSpace field is not boolean: ") + std::string(key));
  }
  return value->boolean;
}

ocl::resource::MessagePackValue colorSpaceValue(
  const ColorSpace& colorSpace
) {
  return std::visit([](const auto& value) -> ocl::resource::MessagePackValue {
    using T = std::decay_t<decltype(value)>;
    using ocl::resource::MessagePackValue;
    std::vector<std::pair<std::string, MessagePackValue>> fields;
    if constexpr (std::is_same_v<T, NamedColorSpace>) {
      fields.emplace_back("type", MessagePackValue::makeString("named"));
      fields.emplace_back("encoding", MessagePackValue::makeString(value.encoding.str()));
      if (value.exactIccEvidence) {
        fields.emplace_back("icc_evidence", MessagePackValue::makeString(value.exactIccEvidence->str()));
      }
    } else if constexpr (std::is_same_v<T, IccColorSpace>) {
      fields.emplace_back("type", MessagePackValue::makeString("icc"));
      fields.emplace_back("profile", MessagePackValue::makeString(value.profile.identity.str()));
      fields.emplace_back("model", MessagePackValue::makeString(std::string(dataColourSpaceToken(value.profile.dataColourSpace))));
      if (value.namedEquivalent) {
        fields.emplace_back("named_equivalent", MessagePackValue::makeString(value.namedEquivalent->str()));
      }
      addSignature(fields, "profile_class", value.profile.profileClassSignature);
      addSignature(fields, "data_colour_space", value.profile.dataColourSpaceSignature);
      addSignature(fields, "pcs", value.profile.pcsSignature);
      addUnsigned(fields, "version", value.profile.versionRaw);
      addUnsigned(fields, "channels", value.profile.channelCount);
    } else if constexpr (std::is_same_v<T, NclxColorSpace>) {
      fields.emplace_back("type", MessagePackValue::makeString("nclx"));
      addUnsigned(fields, "primaries", value.nclx.colorPrimaries);
      addUnsigned(fields, "transfer", value.nclx.transferCharacteristics);
      addUnsigned(fields, "matrix", value.nclx.matrixCoefficients);
      addBool(fields, "full_range", value.nclx.fullRange);
      if (value.namedEquivalent) {
        fields.emplace_back("named_equivalent", MessagePackValue::makeString(value.namedEquivalent->str()));
      }
    }
    return MessagePackValue::makeMap(std::move(fields));
  }, colorSpace);
}

ColorSpace colorSpaceFromValue(
  const ocl::resource::MessagePackValue& colorSpace
) {
  if (colorSpace.type != ocl::resource::MessagePackValueType::map) {
    throw std::invalid_argument("ColorAgent ColorSpace must be a map");
  }
  const std::string type = requireStringField(colorSpace, "type");
  if (type == "named") {
    std::optional<ColorProfileId> exactIccEvidence;
    if (const std::string evidence = optionalStringField(colorSpace, "icc_evidence"); !evidence.empty()) {
      exactIccEvidence = ColorProfileId::parse(evidence);
    }
    return NamedColorSpace{
      NamedProfileId::parse(requireStringField(colorSpace, "encoding")),
      std::move(exactIccEvidence)
    };
  }
  if (type == "icc") {
    const IccSignature profileClassSignature =
      IccSignature::parse(requireStringField(colorSpace, "profile_class"));
    const IccSignature dataColourSpaceSignature =
      IccSignature::parse(requireStringField(colorSpace, "data_colour_space"));
    const IccSignature pcsSignature = IccSignature::parse(requireStringField(colorSpace, "pcs"));
    const IccDataColourSpace dataColourSpace =
      dataColourSpaceFromToken(requireStringField(colorSpace, "model"));
    if (iccDataColourSpaceForSignature(dataColourSpaceSignature) != dataColourSpace) {
      throw std::invalid_argument(
        "ColorAgent ColorSpace ICC model contradicts data colour-space signature"
      );
    }
    const std::uint32_t version = requireU32Field(colorSpace, "version");
    const std::uint32_t channels = requireU32Field(colorSpace, "channels");
    if (version == 0 || channels == 0) {
      throw std::invalid_argument(
        "ColorAgent ColorSpace ICC version and channels are required"
      );
    }
    std::optional<NamedProfileId> namedEquivalent;
    if (const std::string named = optionalStringField(colorSpace, "named_equivalent"); !named.empty()) {
      namedEquivalent = NamedProfileId::parse(named);
    }
    return IccColorSpace{
      IccProfileFacts{
        ColorProfileId::parse(requireStringField(colorSpace, "profile")),
        iccProfileClassForSignature(profileClassSignature),
        dataColourSpace,
        profileConnectionSpaceForSignature(pcsSignature),
        profileClassSignature,
        dataColourSpaceSignature,
        pcsSignature,
        version,
        channels
      },
      std::move(namedEquivalent)
    };
  }
  if (type == "nclx") {
    NclxColor nclx;
    nclx.colorPrimaries = static_cast<std::uint16_t>(requireU32Field(colorSpace, "primaries"));
    nclx.transferCharacteristics = static_cast<std::uint16_t>(requireU32Field(colorSpace, "transfer"));
    nclx.matrixCoefficients = static_cast<std::uint16_t>(requireU32Field(colorSpace, "matrix"));
    nclx.fullRange = optionalBoolField(colorSpace, "full_range");
    NclxColorSpace out = characterizeNclx(nclx);
    if (const std::string named = optionalStringField(colorSpace, "named_equivalent"); !named.empty()) {
      const NamedProfileId serialized = NamedProfileId::parse(named);
      if (!out.namedEquivalent || *out.namedEquivalent != serialized) {
        throw std::invalid_argument(
          "ColorAgent ColorSpace NCLX named equivalent contradicts its numeric color space"
        );
      }
    }
    return out;
  }
  throw std::invalid_argument("ColorAgent ColorSpace has unknown type");
}

bool isBlankFourcc(std::string_view value) {
  return value.size() == 4 &&
    value[0] == '\0' &&
    value[1] == '\0' &&
    value[2] == '\0' &&
    value[3] == '\0';
}

std::string headerFourcc(std::span<const std::uint8_t> bytes, std::size_t offset) {
  std::string value = fourccAt(bytes, offset);
  return isBlankFourcc(value) ? std::string() : value;
}

bool hasAcsProfileMagic(std::span<const std::uint8_t> bytes) {
  return bytes.size() >= 40 &&
    bytes[36] == static_cast<std::uint8_t>('a') &&
    bytes[37] == static_cast<std::uint8_t>('c') &&
    bytes[38] == static_cast<std::uint8_t>('s') &&
    bytes[39] == static_cast<std::uint8_t>('p');
}

bool bytesAreZero(std::span<const std::uint8_t> bytes, std::size_t offset, std::size_t length) {
  if (offset > bytes.size() || length > bytes.size() - offset) {
    return false;
  }
  return std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(offset),
    bytes.begin() + static_cast<std::ptrdiff_t>(offset + length),
    [](std::uint8_t byte) { return byte == 0; });
}

bool containsFourcc(std::initializer_list<std::string_view> values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

std::uint8_t profileMajorVersion(std::uint32_t versionRaw) {
  return static_cast<std::uint8_t>(versionRaw >> 24);
}

bool knownProfileVersion(std::uint32_t versionRaw) {
  const std::uint8_t major = profileMajorVersion(versionRaw);
  return major == 2 || major == 4 || major == 5;
}

bool executableProfileVersion(std::uint32_t versionRaw) {
  const std::uint8_t major = static_cast<std::uint8_t>(versionRaw >> 24);
  return major == 2 || major == 4;
}

bool legalProfileClass(std::string_view value) {
  return containsFourcc({
    "scnr", "mntr", "prtr", "link", "spac", "abst", "nmcl"
  }, value);
}

bool legalDataColorSpace(std::string_view value) {
  return containsFourcc({
    "XYZ ", "Lab ", "Luv ", "YCbr", "Yxy ", "RGB ", "GRAY", "HSV ",
    "HLS ", "CMYK", "CMY ", "2CLR", "3CLR", "4CLR", "5CLR", "6CLR",
    "7CLR", "8CLR", "9CLR", "ACLR", "BCLR", "CCLR", "DCLR", "ECLR", "FCLR"
  }, value);
}

bool legalPcs(std::string_view value) {
  return value == "XYZ " || value == "Lab ";
}

bool currentlyExecutableColorSpace(std::string_view value) {
  return value == "RGB " || value == "GRAY";
}

void addDiagnostic(
  ParseResult& result,
  DiagnosticCode code,
  std::size_t offset,
  std::string_view message
) {
  result.diagnostics.push_back(Diagnostic{ code, offset, std::string(message) });
}

ParseResult rejected(DiagnosticCode code, std::size_t offset, std::string_view message) {
  ParseResult result;
  addDiagnostic(result, code, offset, message);
  return result;
}

ProfileValidationResult validationFromParse(const ParseResult& parsed) {
  ProfileValidationResult result;
  result.status = parsed.status;
  result.diagnostics = parsed.diagnostics;
  result.normalizedBytes = parsed.normalizedBytes;
  result.identity = parsed.identity;
  return result;
}

const TagRecord* findTag(const ParseResult& parsed, std::string_view signature) {
  const auto it = std::find_if(parsed.tags.begin(), parsed.tags.end(), [&](const TagRecord& tag) {
    return tag.signature == signature;
  });
  return it == parsed.tags.end() ? nullptr : &*it;
}

std::uint32_t rotr32(std::uint32_t value, std::uint32_t bits) {
  return (value >> bits) | (value << (32 - bits));
}

std::string sha256Hex(std::span<const std::uint8_t> bytes) {
  constexpr std::array<std::uint32_t, 64> k{
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
  };
  std::array<std::uint32_t, 8> h{
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
  };
  std::vector<std::uint8_t> padded(bytes.begin(), bytes.end());
  const std::uint64_t bitLength = static_cast<std::uint64_t>(bytes.size()) * 8ull;
  padded.push_back(0x80);
  while (padded.size() % 64 != 56) {
    padded.push_back(0);
  }
  for (int shift = 56; shift >= 0; shift -= 8) {
    padded.push_back(static_cast<std::uint8_t>(bitLength >> shift));
  }

  for (std::size_t chunk = 0; chunk < padded.size(); chunk += 64) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
      w[i] = readU32(std::span<const std::uint8_t>(padded), chunk + i * 4);
    }
    for (std::size_t i = 16; i < w.size(); ++i) {
      const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    std::uint32_t a = h[0];
    std::uint32_t b = h[1];
    std::uint32_t c = h[2];
    std::uint32_t d = h[3];
    std::uint32_t e = h[4];
    std::uint32_t f = h[5];
    std::uint32_t g = h[6];
    std::uint32_t hh = h[7];
    for (std::size_t i = 0; i < 64; ++i) {
      const std::uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
      const std::uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (std::uint32_t word : h) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      out.push_back(digits[(word >> shift) & 0x0f]);
    }
  }
  return out;
}

std::span<const std::uint8_t> tagBytes(const ParseResult& parsed, const TagRecord& tag) {
  return std::span<const std::uint8_t>(parsed.normalizedBytes).subspan(tag.offset, tag.size);
}

std::string cleanText(std::span<const std::uint8_t> bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (std::uint8_t byte : bytes) {
    if (byte == 0) {
      break;
    }
    if (byte >= 0x20 && byte < 0x7f) {
      out.push_back(static_cast<char>(byte));
    }
  }
  return out;
}

std::string cleanUtf16BeText(std::span<const std::uint8_t> bytes) {
  std::string out;
  out.reserve(bytes.size() / 2);
  for (std::size_t index = 0; index + 1 < bytes.size(); index += 2) {
    const std::uint16_t code = readU16(bytes, index);
    if (code == 0) {
      break;
    }
    if (code >= 0x20 && code < 0x7f) {
      out.push_back(static_cast<char>(code));
    }
  }
  return out;
}

std::optional<std::string> readTextTag(const ParseResult& parsed, std::string_view signature) {
  const TagRecord* tag = findTag(parsed, signature);
  if (!tag) {
    return std::nullopt;
  }

  const auto bytes = tagBytes(parsed, *tag);
  if (bytes.size() >= 12 && fourccAt(bytes, 0) == "desc") {
    const std::uint32_t count = readU32(bytes, 8);
    if (count > 0 && 12ull + count <= bytes.size()) {
      return cleanText(bytes.subspan(12, count));
    }
  }
  if (bytes.size() >= 8 && fourccAt(bytes, 0) == "text") {
    return cleanText(bytes.subspan(8));
  }
  if (bytes.size() >= 28 && fourccAt(bytes, 0) == "mluc") {
    const std::uint32_t recordCount = readU32(bytes, 8);
    const std::uint32_t recordSize = readU32(bytes, 12);
    if (recordSize < 12 || 16ull + static_cast<std::uint64_t>(recordCount) * recordSize > bytes.size()) {
      return std::nullopt;
    }

    std::optional<std::string> first;
    for (std::uint32_t index = 0; index < recordCount; ++index) {
      const std::size_t record = 16ull + static_cast<std::uint64_t>(index) * recordSize;
      const std::uint16_t language = readU16(bytes, record);
      const std::uint16_t country = readU16(bytes, record + 2);
      const std::uint32_t length = readU32(bytes, record + 4);
      const std::uint32_t offset = readU32(bytes, record + 8);
      if (offset > bytes.size() || static_cast<std::uint64_t>(offset) + length > bytes.size()) {
        continue;
      }
      const std::string text = cleanUtf16BeText(bytes.subspan(offset, length));
      if (text.empty()) {
        continue;
      }
      if (!first) {
        first = text;
      }
      if (language == 0x656e && country == 0x5553) {
        return text;
      }
    }
    return first;
  }
  return std::nullopt;
}

std::optional<XyzNumber> readXyzTag(const ParseResult& parsed, std::string_view signature) {
  const TagRecord* tag = findTag(parsed, signature);
  if (!tag) {
    return std::nullopt;
  }
  const auto bytes = tagBytes(parsed, *tag);
  if (bytes.size() < 20 || fourccAt(bytes, 0) != "XYZ ") {
    return std::nullopt;
  }
  return XyzNumber{
    readI32(bytes, 8),
    readI32(bytes, 12),
    readI32(bytes, 16)
  };
}

std::optional<Matrix3> readChromaticAdaptationTag(const ParseResult& parsed) {
  const TagRecord* tag = findTag(parsed, "chad");
  if (!tag) {
    return std::nullopt;
  }
  const auto bytes = tagBytes(parsed, *tag);
  if (bytes.size() != 44 || fourccAt(bytes, 0) != "sf32") {
    return std::nullopt;
  }
  Matrix3 matrix;
  for (std::size_t index = 0; index < matrix.values.size(); ++index) {
    matrix.values[index] = s15Fixed16ToDouble(readI32(bytes, 8 + index * 4));
  }
  return matrix;
}

std::optional<ToneCurveInfo> readToneCurve(const ParseResult& parsed, std::string_view signature) {
  const TagRecord* tag = findTag(parsed, signature);
  if (!tag) {
    return std::nullopt;
  }
  const auto bytes = tagBytes(parsed, *tag);
  const std::string type = bytes.size() >= 4 ? fourccAt(bytes, 0) : "";
  if (type == "curv") {
    if (bytes.size() < 12) {
      return std::nullopt;
    }
    ToneCurveInfo curve;
    const std::uint32_t count = readU32(bytes, 8);
    curve.tableEntryCount = count;
    if (count == 0) {
      curve.kind = ToneCurveKind::identity;
      return curve;
    }
    if (count == 1) {
      if (bytes.size() < 14) {
        return std::nullopt;
      }
      curve.kind = ToneCurveKind::gamma;
      curve.gamma = u8Fixed8ToDouble(readU16(bytes, 12));
      return curve;
    }
    if (12ull + static_cast<std::uint64_t>(count) * 2ull > bytes.size()) {
      return std::nullopt;
    }
    curve.kind = ToneCurveKind::table;
    curve.table.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      curve.table.push_back(static_cast<double>(readU16(bytes, 12ull + static_cast<std::uint64_t>(i) * 2ull)) / 65535.0);
    }
    return curve;
  }

  if (type != "para" || bytes.size() < 12) {
    return std::nullopt;
  }

  ToneCurveInfo curve;
  curve.kind = ToneCurveKind::parametric;
  curve.functionType = readU16(bytes, 8);
  std::size_t parameterCount = 0;
  switch (curve.functionType) {
    case 0:
      parameterCount = 1;
      break;
    case 1:
      parameterCount = 3;
      break;
    case 2:
      parameterCount = 4;
      break;
    case 3:
      parameterCount = 5;
      break;
    case 4:
      parameterCount = 7;
      break;
    default:
      return std::nullopt;
  }
  if (12ull + static_cast<std::uint64_t>(parameterCount) * 4ull > bytes.size()) {
    return std::nullopt;
  }
  for (std::size_t index = 0; index < parameterCount; ++index) {
    curve.parameters[index] = s15Fixed16ToDouble(readI32(bytes, 12 + index * 4));
  }
  return curve;
}

bool hasTagBytesEqual(const ParseResult& parsed, std::string_view left, std::string_view right) {
  const TagRecord* leftTag = findTag(parsed, left);
  const TagRecord* rightTag = findTag(parsed, right);
  if (!leftTag || !rightTag || leftTag->size != rightTag->size) {
    return false;
  }
  const auto leftBytes = tagBytes(parsed, *leftTag);
  const auto rightBytes = tagBytes(parsed, *rightTag);
  return std::equal(leftBytes.begin(), leftBytes.end(), rightBytes.begin(), rightBytes.end());
}

bool tagPresent(const ParseResult& parsed, std::string_view signature) {
  return findTag(parsed, signature) != nullptr;
}

bool validRequiredTextTag(
  const ParseResult& parsed,
  std::string_view signature,
  std::initializer_list<std::string_view> allowedTypes
) {
  const TagRecord* tag = findTag(parsed, signature);
  if (!tag) {
    return false;
  }
  const auto bytes = tagBytes(parsed, *tag);
  if (bytes.size() < 8 || !containsFourcc(allowedTypes, fourccAt(bytes, 0))) {
    return false;
  }
  return readTextTag(parsed, signature).has_value();
}

std::optional<Diagnostic> validateRequiredProfileTags(const ParseResult& parsed) {
  const auto missing = [&](std::string_view signature) {
    return Diagnostic{
      DiagnosticCode::missingRequiredTag,
      128,
      "ICC profile is missing required " + std::string(signature) + " tag"
    };
  };
  const auto invalid = [&](std::string_view signature) {
    const TagRecord* tag = findTag(parsed, signature);
    return Diagnostic{
      DiagnosticCode::invalidRequiredTag,
      tag ? tag->offset : 128,
      "ICC profile has invalid required " + std::string(signature) + " tag"
    };
  };

  for (std::string_view signature : { "desc", "cprt", "wtpt" }) {
    if (!tagPresent(parsed, signature)) {
      return missing(signature);
    }
  }
  if (!validRequiredTextTag(parsed, "desc", { "desc", "mluc" })) {
    return invalid("desc");
  }
  if (!validRequiredTextTag(parsed, "cprt", { "text", "mluc" })) {
    return invalid("cprt");
  }
  if (!readXyzTag(parsed, "wtpt")) {
    return invalid("wtpt");
  }

  if (parsed.profileClass == "mntr" && parsed.pcs == "XYZ " && parsed.colorSpace == "RGB ") {
    for (std::string_view signature : { "rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC" }) {
      if (!tagPresent(parsed, signature)) {
        return missing(signature);
      }
    }
    for (std::string_view signature : { "rXYZ", "gXYZ", "bXYZ" }) {
      if (!readXyzTag(parsed, signature)) {
        return invalid(signature);
      }
    }
    for (std::string_view signature : { "rTRC", "gTRC", "bTRC" }) {
      if (!readToneCurve(parsed, signature)) {
        return invalid(signature);
      }
    }
  }

  if (parsed.profileClass == "mntr" && parsed.pcs == "XYZ " && parsed.colorSpace == "GRAY") {
    if (!tagPresent(parsed, "kTRC")) {
      return missing("kTRC");
    }
    if (!readToneCurve(parsed, "kTRC")) {
      return invalid("kTRC");
    }
  }
  return std::nullopt;
}

std::string readTextFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open ICC manifest: " + path.string());
  }
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

std::vector<std::uint8_t> readBinaryFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open ICC profile: " + path.string());
  }
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), {});
}

void skipWhitespace(std::string_view text, std::size_t& offset) {
  while (offset < text.size() && std::isspace(static_cast<unsigned char>(text[offset]))) {
    ++offset;
  }
}

void requireChar(std::string_view text, std::size_t& offset, char expected, std::string_view context) {
  skipWhitespace(text, offset);
  if (offset >= text.size() || text[offset] != expected) {
    throw std::runtime_error("malformed ICC profile manifest near " + std::string(context));
  }
  ++offset;
}

std::string parseJsonString(std::string_view text, std::size_t& offset) {
  requireChar(text, offset, '"', "string");
  std::string out;
  while (offset < text.size()) {
    const char ch = text[offset++];
    if (ch == '"') {
      return out;
    }
    if (ch == '\\') {
      if (offset >= text.size()) {
        throw std::runtime_error("malformed ICC profile manifest string escape");
      }
      const char escaped = text[offset++];
      switch (escaped) {
        case '"':
        case '\\':
        case '/':
          out.push_back(escaped);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        default:
          throw std::runtime_error("unsupported ICC profile manifest string escape");
      }
    } else {
      out.push_back(ch);
    }
  }
  throw std::runtime_error("unterminated ICC profile manifest string");
}

std::string parseJsonNumberLiteral(std::string_view text, std::size_t& offset) {
  skipWhitespace(text, offset);
  const std::size_t start = offset;
  while (offset < text.size() &&
         (std::isdigit(static_cast<unsigned char>(text[offset])) || text[offset] == '-')) {
    ++offset;
  }
  if (start == offset) {
    throw std::runtime_error("malformed ICC profile manifest number");
  }
  return std::string(text.substr(start, offset - start));
}

std::string parseJsonBoolLiteral(std::string_view text, std::size_t& offset) {
  skipWhitespace(text, offset);
  if (text.substr(offset, 4) == "true") {
    offset += 4;
    return "true";
  }
  if (text.substr(offset, 5) == "false") {
    offset += 5;
    return "false";
  }
  throw std::runtime_error("malformed ICC profile manifest boolean");
}

using ManifestObject = std::map<std::string, std::string>;

ManifestObject parseManifestObject(std::string_view text, std::size_t& offset) {
  ManifestObject object;
  requireChar(text, offset, '{', "object");
  skipWhitespace(text, offset);
  if (offset < text.size() && text[offset] == '}') {
    ++offset;
    return object;
  }

  while (offset < text.size()) {
    std::string key = parseJsonString(text, offset);
    requireChar(text, offset, ':', "object field");
    skipWhitespace(text, offset);
    if (offset >= text.size()) {
      throw std::runtime_error("malformed ICC profile manifest object value");
    }
    std::string value;
    if (text[offset] == '"') {
      value = parseJsonString(text, offset);
    } else if (text[offset] == 't' || text[offset] == 'f') {
      value = parseJsonBoolLiteral(text, offset);
    } else {
      value = parseJsonNumberLiteral(text, offset);
    }
    object[std::move(key)] = std::move(value);

    skipWhitespace(text, offset);
    if (offset < text.size() && text[offset] == ',') {
      ++offset;
      continue;
    }
    if (offset < text.size() && text[offset] == '}') {
      ++offset;
      return object;
    }
    throw std::runtime_error("malformed ICC profile manifest object separator");
  }
  throw std::runtime_error("unterminated ICC profile manifest object");
}

std::vector<ManifestObject> parseManifestArray(std::string_view text, std::string_view key) {
  const std::string quotedKey = "\"" + std::string(key) + "\"";
  const std::size_t arrayKey = text.find(quotedKey);
  if (arrayKey == std::string_view::npos) {
    throw std::runtime_error("ICC profile manifest has no " + std::string(key) + " array");
  }
  std::size_t offset = arrayKey + quotedKey.size();
  requireChar(text, offset, ':', key);
  requireChar(text, offset, '[', std::string(key) + " array");

  std::vector<ManifestObject> objects;
  skipWhitespace(text, offset);
  if (offset < text.size() && text[offset] == ']') {
    ++offset;
    return objects;
  }
  while (offset < text.size()) {
    objects.push_back(parseManifestObject(text, offset));
    skipWhitespace(text, offset);
    if (offset < text.size() && text[offset] == ',') {
      ++offset;
      continue;
    }
    if (offset < text.size() && text[offset] == ']') {
      ++offset;
      return objects;
    }
    throw std::runtime_error("malformed ICC profile manifest " + std::string(key) + " array");
  }
  throw std::runtime_error("unterminated ICC profile manifest " + std::string(key) + " array");
}

std::vector<ManifestObject> parseManifestProfiles(std::string_view text) {
  return parseManifestArray(text, "profiles");
}

std::string requiredField(const ManifestObject& object, std::string_view field) {
  const auto it = object.find(std::string(field));
  if (it == object.end() || it->second.empty()) {
    throw std::runtime_error("ICC profile manifest entry missing " + std::string(field));
  }
  return it->second;
}

std::size_t requiredSizeField(const ManifestObject& object, std::string_view field) {
  const std::string text = requiredField(object, field);
  std::size_t consumed = 0;
  const unsigned long long value = std::stoull(text, &consumed);
  if (consumed != text.size()) {
    throw std::runtime_error("ICC profile manifest entry has invalid " + std::string(field));
  }
  return static_cast<std::size_t>(value);
}

bool requiredBoolField(const ManifestObject& object, std::string_view field) {
  const std::string text = requiredField(object, field);
  if (text == "true") {
    return true;
  }
  if (text == "false") {
    return false;
  }
  throw std::runtime_error("ICC profile manifest entry has invalid " + std::string(field));
}

bool isSha256Hex(std::string_view value) {
  return value.size() == 64 &&
    std::all_of(value.begin(), value.end(), [](char character) {
      return std::isxdigit(static_cast<unsigned char>(character)) != 0;
    });
}

bool startsWith(std::string_view value, std::string_view prefix) {
  return value.substr(0, prefix.size()) == prefix;
}

std::optional<std::string> structurallyRecognizedToken(const ProfileInspection& inspection);

bool currentlyRecognizedToken(std::string_view token) {
  constexpr std::array<std::string_view, 14> tokens{ {
    "srgb",
    "srgb@linear",
    "adobe-rgb",
    "adobe-rgb@linear",
    "display-p3",
    "display-p3@linear",
    "dci-p3",
    "dci-p3@linear",
    "rec2020@linear",
    "aces2065-1@linear",
    "aces-ap1@linear",
    "romm",
    "romm@linear",
    "us-web-coated-swop"
  } };
  return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

std::string expectedGamutForToken(std::string_view token) {
  const std::size_t split = token.find('@');
  return std::string(token.substr(0, split));
}

std::string expectedTransferForToken(std::string_view token) {
  const std::size_t split = token.find('@');
  if (split != std::string_view::npos) {
    return std::string(token.substr(split + 1));
  }
  if (token == "srgb" || token == "display-p3") {
    return "srgb";
  }
  if (token == "adobe-rgb") {
    return "adobe-rgb-gamma";
  }
  if (token == "dci-p3") {
    return "gamma-2.6";
  }
  if (token == "romm") {
    return "gamma-1.8";
  }
  if (token == "us-web-coated-swop") {
    return "profile";
  }
  throw std::runtime_error("ICC profile manifest token is not recognized by this library: " + std::string(token));
}

void verifyManifestInspection(const ProfileManifestEntry& entry) {
  if (entry.inspection.identity != entry.iccIdentity) {
    throw std::runtime_error("ICC profile manifest identity mismatch for " + entry.filename);
  }
  if (sha256Hex(entry.normalizedBytes) != entry.sha256) {
    throw std::runtime_error("ICC profile manifest SHA-256 mismatch for " + entry.filename);
  }
  if (entry.normalizedBytes.size() != entry.byteLength) {
    throw std::runtime_error("ICC profile manifest byte length mismatch for " + entry.filename);
  }
  if (entry.inspection.profileClass != entry.profileClass) {
    throw std::runtime_error("ICC profile manifest profile class mismatch for " + entry.filename);
  }
  if (entry.inspection.colorSpace != entry.dataColorSpace) {
    throw std::runtime_error("ICC profile manifest color space mismatch for " + entry.filename);
  }
  if (entry.inspection.pcs != entry.pcs) {
    throw std::runtime_error("ICC profile manifest PCS mismatch for " + entry.filename);
  }
  if (entry.expectedGamut != expectedGamutForToken(entry.token)) {
    throw std::runtime_error("ICC profile manifest expected gamut mismatch for " + entry.filename);
  }
  if (entry.expectedTransfer != expectedTransferForToken(entry.token)) {
    throw std::runtime_error("ICC profile manifest expected transfer mismatch for " + entry.filename);
  }
  if (entry.expectedWhite != "d50-pcs") {
    throw std::runtime_error("ICC profile manifest expected white mismatch for " + entry.filename);
  }
  if (entry.requiresChromaticAdaptation && !entry.inspection.hasChromaticAdaptation) {
    throw std::runtime_error("ICC profile manifest chromatic adaptation mismatch for " + entry.filename);
  }
  const std::optional<std::string> structuralToken = structurallyRecognizedToken(entry.inspection);
  if (!structuralToken || *structuralToken != entry.token) {
    throw std::runtime_error("ICC profile manifest structural recognition mismatch for " + entry.filename);
  }
}

bool nearly(double actual, double expected, double tolerance) {
  return std::abs(actual - expected) <= tolerance;
}

bool toneCurveLooksLinear(const ToneCurveInfo& curve) {
  switch (curve.kind) {
    case ToneCurveKind::identity:
      return true;
    case ToneCurveKind::gamma:
      return nearly(curve.gamma, 1.0, 0.01);
    case ToneCurveKind::parametric:
      return curve.functionType == 0 && nearly(curve.parameters[0], 1.0, 0.01);
    case ToneCurveKind::table:
      if (curve.table.size() < 2) {
        return false;
      }
      for (std::size_t index = 0; index < curve.table.size(); ++index) {
        const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
        if (!nearly(curve.table[index], raw, 0.002)) {
          return false;
        }
      }
      return true;
  }
  return false;
}

double srgbToLinear(double value) {
  return value <= 0.04045
    ? value / 12.92
    : std::pow((value + 0.055) / 1.055, 2.4);
}

bool toneCurveLooksSrgb(const ToneCurveInfo& curve) {
  if (curve.kind == ToneCurveKind::parametric &&
      curve.functionType == 4 &&
      nearly(curve.parameters[0], 2.4, 0.001) &&
      nearly(curve.parameters[1], 0.9478672985781991, 0.001) &&
      nearly(curve.parameters[2], 0.05213270142180095, 0.001) &&
      nearly(curve.parameters[3], 0.07739938080495357, 0.001) &&
      nearly(curve.parameters[4], 0.04045, 0.001) &&
      nearly(curve.parameters[5], 0.0, 0.001) &&
      nearly(curve.parameters[6], 0.0, 0.001)) {
    return true;
  }
  if (curve.kind != ToneCurveKind::table || curve.table.size() < 8) {
    return false;
  }
  for (std::size_t index = 0; index < curve.table.size(); ++index) {
    const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
    if (!nearly(curve.table[index], srgbToLinear(raw), 0.01)) {
      return false;
    }
  }
  return true;
}

bool toneCurveLooksGamma(const ToneCurveInfo& curve, double gamma) {
  if (curve.kind == ToneCurveKind::gamma) {
    return nearly(curve.gamma, gamma, 0.04);
  }
  if (curve.kind == ToneCurveKind::parametric && curve.functionType == 0) {
    return nearly(curve.parameters[0], gamma, 0.04);
  }
  if (curve.kind != ToneCurveKind::table || curve.table.size() < 8) {
    return false;
  }
  for (std::size_t index = 0; index < curve.table.size(); ++index) {
    const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
    if (!nearly(curve.table[index], std::pow(raw, gamma), 0.01)) {
      return false;
    }
  }
  return true;
}

bool toneCurveLooksRomm(const ToneCurveInfo& curve) {
  if (toneCurveLooksGamma(curve, 1.8)) {
    return true;
  }
  return curve.kind == ToneCurveKind::parametric &&
    curve.functionType == 3 &&
    nearly(curve.parameters[0], 1.8, 0.01) &&
    nearly(curve.parameters[1], 1.0, 0.001) &&
    nearly(curve.parameters[2], 0.0, 0.001) &&
    nearly(curve.parameters[3], 0.0625, 0.001) &&
    nearly(curve.parameters[4], 0.001953125, 0.00001);
}

bool sharedRgbCurveLooks(const ProfileInspection& inspection, bool (*predicate)(const ToneCurveInfo&)) {
  return inspection.hasSharedRgbTrc &&
    inspection.redToneCurve.has_value() &&
    predicate(*inspection.redToneCurve);
}

bool sharedRgbCurveLooksGamma(const ProfileInspection& inspection, double gamma) {
  return inspection.hasSharedRgbTrc &&
    inspection.redToneCurve.has_value() &&
    toneCurveLooksGamma(*inspection.redToneCurve, gamma);
}

struct XyCoordinate {
  double x = 0.0;
  double y = 0.0;
};

struct XyzDouble {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

XyzDouble xyzToDouble(const XyzNumber& xyz) {
  return XyzDouble{
    s15Fixed16ToDouble(xyz.x),
    s15Fixed16ToDouble(xyz.y),
    s15Fixed16ToDouble(xyz.z)
  };
}

std::optional<XyCoordinate> xyFromXyz(const XyzDouble& xyz) {
  const double sum = xyz.x + xyz.y + xyz.z;
  if (sum <= 0.0) {
    return std::nullopt;
  }
  return XyCoordinate{ xyz.x / sum, xyz.y / sum };
}

XyzDouble xyzFromS15Fixed16(const std::array<std::int32_t, 3>& value) {
  return XyzDouble{
    s15Fixed16ToDouble(value[0]),
    s15Fixed16ToDouble(value[1]),
    s15Fixed16ToDouble(value[2])
  };
}

XyzDouble multiply(const Matrix3& matrix, const XyzDouble& xyz) {
  return XyzDouble{
    matrix.values[0] * xyz.x + matrix.values[1] * xyz.y + matrix.values[2] * xyz.z,
    matrix.values[3] * xyz.x + matrix.values[4] * xyz.y + matrix.values[5] * xyz.z,
    matrix.values[6] * xyz.x + matrix.values[7] * xyz.y + matrix.values[8] * xyz.z
  };
}

std::optional<Matrix3> invert(const Matrix3& matrix) {
  const double a = matrix.values[0];
  const double b = matrix.values[1];
  const double c = matrix.values[2];
  const double d = matrix.values[3];
  const double e = matrix.values[4];
  const double f = matrix.values[5];
  const double g = matrix.values[6];
  const double h = matrix.values[7];
  const double i = matrix.values[8];
  const double determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::abs(determinant) < 1e-12) {
    return std::nullopt;
  }
  const double inv = 1.0 / determinant;
  return Matrix3{ {
    (e * i - f * h) * inv,
    (c * h - b * i) * inv,
    (b * f - c * e) * inv,
    (f * g - d * i) * inv,
    (a * i - c * g) * inv,
    (c * d - a * f) * inv,
    (d * h - e * g) * inv,
    (b * g - a * h) * inv,
    (a * e - b * d) * inv
  } };
}

bool xyClose(const XyzDouble& actual, double expectedX, double expectedY) {
  constexpr double tolerance = 0.0005;
  const std::optional<XyCoordinate> actualXy = xyFromXyz(actual);
  return actualXy.has_value() &&
    nearly(actualXy->x, expectedX, tolerance) &&
    nearly(actualXy->y, expectedY, tolerance);
}

bool xyzClose(const std::optional<XyzNumber>& actual, double expectedX, double expectedY) {
  return actual.has_value() && xyClose(xyzToDouble(*actual), expectedX, expectedY);
}

bool xyzClose(const std::optional<XyzNumber>& actual, const std::array<std::int32_t, 3>& expected) {
  const std::optional<XyCoordinate> expectedXy = xyFromXyz(xyzFromS15Fixed16(expected));
  return actual.has_value() &&
    expectedXy.has_value() &&
    xyClose(xyzToDouble(*actual), expectedXy->x, expectedXy->y);
}

std::optional<XyzDouble> nativeXyzFromPcs(const ProfileInspection& inspection, const std::optional<XyzNumber>& value) {
  if (!value || !inspection.chromaticAdaptation) {
    return std::nullopt;
  }
  const std::optional<Matrix3> inverseChad = invert(*inspection.chromaticAdaptation);
  if (!inverseChad) {
    return std::nullopt;
  }
  return multiply(*inverseChad, xyzToDouble(*value));
}

bool hasRgbProfileShape(const ProfileInspection& inspection) {
  return inspection.isRgb &&
    inspection.profileClass == "mntr" &&
    inspection.pcs == "XYZ " &&
    inspection.redColorant.has_value() &&
    inspection.greenColorant.has_value() &&
    inspection.blueColorant.has_value() &&
    inspection.mediaWhitePoint.has_value();
}

bool hasRgbColorantsWithChad(
  const ProfileInspection& inspection,
  double redX,
  double redY,
  double greenX,
  double greenY,
  double blueX,
  double blueY,
  double whiteX,
  double whiteY
) {
  const std::optional<XyzDouble> nativeRed = nativeXyzFromPcs(inspection, inspection.redColorant);
  const std::optional<XyzDouble> nativeGreen = nativeXyzFromPcs(inspection, inspection.greenColorant);
  const std::optional<XyzDouble> nativeBlue = nativeXyzFromPcs(inspection, inspection.blueColorant);
  const std::optional<XyzDouble> nativeWhite = nativeXyzFromPcs(inspection, inspection.mediaWhitePoint);
  return hasRgbProfileShape(inspection) &&
    nativeRed.has_value() &&
    nativeGreen.has_value() &&
    nativeBlue.has_value() &&
    nativeWhite.has_value() &&
    xyClose(*nativeRed, redX, redY) &&
    xyClose(*nativeGreen, greenX, greenY) &&
    xyClose(*nativeBlue, blueX, blueY) &&
    xyClose(*nativeWhite, whiteX, whiteY);
}

bool hasRgbColorantsWithoutChad(
  const ProfileInspection& inspection,
  const std::array<std::int32_t, 3>& redD50,
  const std::array<std::int32_t, 3>& greenD50,
  const std::array<std::int32_t, 3>& blueD50,
  double whiteX,
  double whiteY
) {
  return hasRgbProfileShape(inspection) &&
    !inspection.hasChromaticAdaptation &&
    xyzClose(inspection.redColorant, redD50) &&
    xyzClose(inspection.greenColorant, greenD50) &&
    xyzClose(inspection.blueColorant, blueD50) &&
    xyzClose(inspection.mediaWhitePoint, whiteX, whiteY);
}

bool hasRgbColorants(
  const ProfileInspection& inspection,
  double redX,
  double redY,
  double greenX,
  double greenY,
  double blueX,
  double blueY,
  double whiteX,
  double whiteY,
  const std::array<std::int32_t, 3>& redD50,
  const std::array<std::int32_t, 3>& greenD50,
  const std::array<std::int32_t, 3>& blueD50
) {
  return hasRgbColorantsWithChad(
      inspection,
      redX, redY,
      greenX, greenY,
      blueX, blueY,
      whiteX, whiteY
    ) ||
    hasRgbColorantsWithoutChad(
      inspection,
      redD50,
      greenD50,
      blueD50,
      whiteX,
      whiteY
    );
}

std::optional<std::string> structurallyRecognizedToken(const ProfileInspection& inspection) {
  if (inspection.identity == "icc-wB86zGgP1dH8u7GX" ||
      (inspection.colorSpace == "CMYK" &&
       inspection.profileClass == "prtr" &&
       inspection.pcs == "Lab " &&
       inspection.description.has_value() &&
       *inspection.description == "U.S. Web Coated (SWOP) v2")) {
    return std::string(kUsWebCoatedSwopProfile);
  }
  if (hasRgbColorants(
        inspection,
        0.6400, 0.3300,
        0.3000, 0.6000,
        0.1500, 0.0600,
        0.3127, 0.3290,
        { 28579, 14582, 913 },
        { 25236, 46981, 6364 },
        { 9377, 3973, 46804 }
      )) {
    if (sharedRgbCurveLooks(inspection, toneCurveLooksSrgb)) {
      return "srgb";
    }
    if (sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
      return "srgb@linear";
    }
  }
  if (hasRgbColorants(
        inspection,
        0.6400, 0.3300,
        0.2100, 0.7100,
        0.1500, 0.0600,
        0.3127, 0.3290,
        { 39957, 20388, 1277 },
        { 13451, 41004, 3991 },
        { 9782, 4144, 48825 }
      )) {
    if (sharedRgbCurveLooksGamma(inspection, 2.19921875)) {
      return "adobe-rgb";
    }
    if (sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
      return "adobe-rgb@linear";
    }
  }
  if (hasRgbColorants(
        inspection,
        0.6800, 0.3200,
        0.2650, 0.6900,
        0.1500, 0.0600,
        0.3127, 0.3290,
        { 33756, 15805, -69 },
        { 19133, 45366, 2745 },
        { 10301, 4364, 51416 }
      )) {
    if (sharedRgbCurveLooks(inspection, toneCurveLooksSrgb)) {
      return "display-p3";
    }
    if (sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
      return "display-p3@linear";
    }
  }
  if (hasRgbColorants(
        inspection,
        0.6800, 0.3200,
        0.2650, 0.6900,
        0.1500, 0.0600,
        0.3140, 0.3510,
        { 31860, 14855, -52 },
        { 21223, 46552, 2834 },
        { 10108, 4129, 51298 }
      )) {
    if (sharedRgbCurveLooksGamma(inspection, 2.6)) {
      return "dci-p3";
    }
    if (sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
      return "dci-p3@linear";
    }
  }
  if (hasRgbColorants(
        inspection,
        0.7080, 0.2920,
        0.1700, 0.7970,
        0.1310, 0.0460,
        0.3127, 0.3290,
        { 44134, 18286, -126 },
        { 10855, 44259, 1965 },
        { 8200, 2991, 52254 }
      ) &&
      sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
    return "rec2020@linear";
  }
  if (hasRgbColorants(
        inspection,
        0.7347, 0.2653,
        0.0000, 1.0000,
        0.0001, -0.0770,
        0.32168, 0.33767,
        { 64936, 23716, -178 },
        { 802, 47350, 540 },
        { -2547, -5530, 53717 }
      ) &&
      sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
    return std::string(kAces2065LinearProfile);
  }
  if (hasRgbColorants(
        inspection,
        0.7130, 0.2930,
        0.1650, 0.8300,
        0.1280, 0.0440,
        0.32168, 0.33767,
        { 45214, 18647, -396 },
        { 9816, 44018, 655 },
        { 8166, 2871, 53815 }
      ) &&
      sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
    return std::string(kAcesAp1LinearProfile);
  }
  if (hasRgbColorants(
        inspection,
        0.7347, 0.2653,
        0.1596, 0.8404,
        0.0366, 0.0001,
        0.3457, 0.3585,
        { 52276, 18877, 0 },
        { 8860, 46654, 0 },
        { 2054, 6, 54061 }
      ) &&
      sharedRgbCurveLooks(inspection, toneCurveLooksRomm)) {
    return std::string(kRommProfile);
  }
  if (hasRgbColorants(
        inspection,
        0.7347, 0.2653,
        0.1596, 0.8404,
        0.0366, 0.0001,
        0.3457, 0.3585,
        { 52276, 18877, 0 },
        { 8860, 46654, 0 },
        { 2054, 6, 54061 }
      ) &&
      sharedRgbCurveLooks(inspection, toneCurveLooksLinear)) {
    return std::string(kRommLinearProfile);
  }
  return std::nullopt;
}

std::string trimFourcc(std::string_view value) {
  std::string out(value);
  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

std::string profileTokenDisplayName(std::string_view token) {
  if (token == kSrgbProfile) {
    return "sRGB";
  }
  if (token == kSrgbLinearProfile) {
    return "sRGB Linear";
  }
  if (token == "display-p3") {
    return "Display P3";
  }
  if (token == "display-p3@linear") {
    return "Display P3 Linear";
  }
  if (token == "adobe-rgb") {
    return "Adobe RGB";
  }
  if (token == "adobe-rgb@linear") {
    return "Adobe RGB Linear";
  }
  if (token == kRec2020LinearProfile) {
    return "Rec. 2020 Linear";
  }
  if (token == kAces2065LinearProfile) {
    return "ACES2065-1";
  }
  if (token == kAcesAp1LinearProfile) {
    return "ACEScg";
  }
  if (token == kRommProfile) {
    return "ROMM RGB";
  }
  if (token == kRommLinearProfile) {
    return "ROMM RGB Linear";
  }
  if (token == kUsWebCoatedSwopProfile) {
    return "U.S. Web Coated (SWOP) v2";
  }
  return std::string(token);
}

std::string profileClassLabel(std::string_view value) {
  if (value == "mntr") return "Display";
  if (value == "scnr") return "Input";
  if (value == "prtr") return "Output";
  if (value == "spac") return "Color Space";
  if (value == "link") return "Device Link";
  if (value == "abst") return "Abstract";
  if (value == "nmcl") return "Named Color";
  return trimFourcc(value);
}

std::string colorSpaceLabel(std::string_view value) {
  if (value == "RGB ") return "RGB";
  if (value == "GRAY") return "Gray";
  if (value == "CMYK") return "CMYK";
  if (value == "Lab ") return "Lab";
  if (value == "XYZ ") return "XYZ";
  return trimFourcc(value);
}

std::string pcsLabel(std::string_view value) {
  if (value == "XYZ ") return "XYZ";
  if (value == "Lab ") return "Lab";
  return trimFourcc(value);
}

std::optional<XyzDouble> displayXyzFromPcs(
  const ProfileInspection& inspection,
  const std::optional<XyzNumber>& value
) {
  if (!value) {
    return std::nullopt;
  }
  if (inspection.chromaticAdaptation) {
    return nativeXyzFromPcs(inspection, value);
  }
  return xyzToDouble(*value);
}

std::optional<XyChromaticity> publicXyFromXyz(const std::optional<XyzDouble>& xyz) {
  if (!xyz) {
    return std::nullopt;
  }
  const std::optional<XyCoordinate> xy = xyFromXyz(*xyz);
  if (!xy) {
    return std::nullopt;
  }
  return XyChromaticity{ xy->x, xy->y };
}

bool xyChromaticityClose(const XyChromaticity& actual, double expectedX, double expectedY) {
  constexpr double tolerance = 0.004;
  return nearly(actual.x, expectedX, tolerance) && nearly(actual.y, expectedY, tolerance);
}

std::string whitePointLabel(const ProfileChromaticities& chromaticities) {
  if (!chromaticities.white) {
    return {};
  }
  const XyChromaticity& white = *chromaticities.white;
  if (xyChromaticityClose(white, 0.3127, 0.3290)) {
    return "D65";
  }
  if (xyChromaticityClose(white, 0.3457, 0.3585)) {
    return "D50";
  }
  if (xyChromaticityClose(white, 0.3140, 0.3510)) {
    return "DCI";
  }
  if (xyChromaticityClose(white, 0.32168, 0.33767)) {
    return "ACES";
  }
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "x=%.4f y=%.4f", white.x, white.y);
  return buffer;
}

std::string gammaSummary(double gamma) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "Gamma %.4g", gamma);
  return buffer;
}

std::string toneCurveSummary(const ToneCurveInfo& curve) {
  if (toneCurveLooksSrgb(curve)) {
    return "sRGB";
  }
  if (toneCurveLooksLinear(curve)) {
    return "Linear";
  }
  if (toneCurveLooksRomm(curve)) {
    return "ROMM";
  }
  switch (curve.kind) {
    case ToneCurveKind::identity:
      return "Linear";
    case ToneCurveKind::gamma:
      return gammaSummary(curve.gamma);
    case ToneCurveKind::table:
      return "Table";
    case ToneCurveKind::parametric:
      return "Parametric";
  }
  return "Custom";
}

std::string profileTransferSummary(const ProfileInspection& inspection) {
  if (inspection.isGray && inspection.grayToneCurve) {
    return toneCurveSummary(*inspection.grayToneCurve);
  }
  if (inspection.isRgb && inspection.hasSharedRgbTrc && inspection.redToneCurve) {
    return toneCurveSummary(*inspection.redToneCurve);
  }
  if (
    inspection.isRgb &&
    inspection.redToneCurve &&
    inspection.greenToneCurve &&
    inspection.blueToneCurve
  ) {
    return "Per-channel";
  }
  return {};
}

std::string profileDisplayName(
  const ProfileInspection& inspection,
  const std::optional<NamedProfileRecognition>& recognition
) {
  if (recognition) {
    return profileTokenDisplayName(recognition->token);
  }
  if (inspection.description && !inspection.description->empty()) {
    return *inspection.description;
  }
  if (!inspection.identity.empty()) {
    return inspection.identity;
  }
  return "ICC Profile";
}

constexpr std::array<std::int32_t, 3> kD50Xyz = { 0x0000f6d6, 0x00010000, 0x0000d32d };

void appendU16(std::vector<std::uint8_t>& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value >> 8));
  out.push_back(static_cast<std::uint8_t>(value));
}

void appendU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value >> 24));
  out.push_back(static_cast<std::uint8_t>(value >> 16));
  out.push_back(static_cast<std::uint8_t>(value >> 8));
  out.push_back(static_cast<std::uint8_t>(value));
}

void appendI32(std::vector<std::uint8_t>& out, std::int32_t value) {
  appendU32(out, static_cast<std::uint32_t>(value));
}

void appendFourcc(std::vector<std::uint8_t>& out, std::string_view fourcc) {
  if (fourcc.size() != 4) {
    throw std::invalid_argument("ICC fourcc values must be four bytes");
  }
  out.insert(out.end(), fourcc.begin(), fourcc.end());
}

void writeU32(std::vector<std::uint8_t>& out, std::size_t offset, std::uint32_t value) {
  out.at(offset) = static_cast<std::uint8_t>(value >> 24);
  out.at(offset + 1) = static_cast<std::uint8_t>(value >> 16);
  out.at(offset + 2) = static_cast<std::uint8_t>(value >> 8);
  out.at(offset + 3) = static_cast<std::uint8_t>(value);
}

void pad4(std::vector<std::uint8_t>& out) {
  while (out.size() % 4 != 0) {
    out.push_back(0);
  }
}

std::vector<std::uint8_t> textTag(std::string_view text) {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "text");
  appendU32(out, 0);
  out.insert(out.end(), text.begin(), text.end());
  out.push_back(0);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> descTag(std::string_view text) {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "desc");
  appendU32(out, 0);
  appendU32(out, static_cast<std::uint32_t>(text.size() + 1));
  out.insert(out.end(), text.begin(), text.end());
  out.push_back(0);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> xyzTag(const std::array<std::int32_t, 3>& xyz) {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "XYZ ");
  appendU32(out, 0);
  appendI32(out, xyz[0]);
  appendI32(out, xyz[1]);
  appendI32(out, xyz[2]);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> curveTagGammaOne() {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "curv");
  appendU32(out, 0);
  appendU32(out, 1);
  appendU16(out, 0x0100);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> curveTagGamma(std::uint16_t gamma) {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "curv");
  appendU32(out, 0);
  appendU32(out, 1);
  appendU16(out, gamma);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> paraTagSrgb() {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "para");
  appendU32(out, 0);
  appendU16(out, 4);
  appendU16(out, 0);
  appendI32(out, 157286);
  appendI32(out, 62119);
  appendI32(out, 3417);
  appendI32(out, 5072);
  appendI32(out, 2651);
  appendI32(out, 0);
  appendI32(out, 0);
  pad4(out);
  return out;
}

std::vector<std::uint8_t> sf32Tag(const std::array<std::int32_t, 9>& values) {
  std::vector<std::uint8_t> out;
  appendFourcc(out, "sf32");
  appendU32(out, 0);
  for (std::int32_t value : values) {
    appendI32(out, value);
  }
  pad4(out);
  return out;
}

struct ProfileTag {
  std::string_view signature;
  std::vector<std::uint8_t> data;
};

void initializeRgbProfileHeader(
  std::vector<std::uint8_t>& profile,
  std::uint32_t iccVersion,
  const std::array<std::uint16_t, 6>& createdAt,
  std::string_view model
) {
  if (model.size() != 4) {
    throw std::invalid_argument("ICC profile model must be four bytes");
  }
  profile.at(4) = 'O';
  profile.at(5) = 'C';
  profile.at(6) = 'L';
  profile.at(7) = ' ';
  writeU32(profile, 8, iccVersion);
  profile.at(12) = 'm';
  profile.at(13) = 'n';
  profile.at(14) = 't';
  profile.at(15) = 'r';
  profile.at(16) = 'R';
  profile.at(17) = 'G';
  profile.at(18) = 'B';
  profile.at(19) = ' ';
  profile.at(20) = 'X';
  profile.at(21) = 'Y';
  profile.at(22) = 'Z';
  profile.at(23) = ' ';

  for (std::size_t i = 0; i < createdAt.size(); ++i) {
    profile.at(24 + i * 2) = static_cast<std::uint8_t>(createdAt[i] >> 8);
    profile.at(25 + i * 2) = static_cast<std::uint8_t>(createdAt[i]);
  }

  profile.at(36) = 'a';
  profile.at(37) = 'c';
  profile.at(38) = 's';
  profile.at(39) = 'p';
  profile.at(48) = 'O';
  profile.at(49) = 'C';
  profile.at(50) = 'L';
  profile.at(51) = ' ';
  profile.at(52) = static_cast<std::uint8_t>(model[0]);
  profile.at(53) = static_cast<std::uint8_t>(model[1]);
  profile.at(54) = static_cast<std::uint8_t>(model[2]);
  profile.at(55) = static_cast<std::uint8_t>(model[3]);
  for (std::size_t i = 0; i < kD50Xyz.size(); ++i) {
    const std::size_t offset = 68 + i * 4;
    writeU32(profile, offset, static_cast<std::uint32_t>(kD50Xyz[i]));
  }
  profile.at(80) = 'O';
  profile.at(81) = 'C';
  profile.at(82) = 'L';
  profile.at(83) = ' ';
}

std::vector<std::uint8_t> makeRgbMatrixIcc(
  std::string_view description,
  std::string_view contract,
  std::string_view model,
  std::uint32_t iccVersion,
  const std::array<std::uint16_t, 6>& createdAt,
  const std::array<std::int32_t, 3>& red,
  const std::array<std::int32_t, 3>& green,
  const std::array<std::int32_t, 3>& blue,
  std::vector<std::uint8_t> redTrc,
  std::vector<std::uint8_t> greenTrc,
  std::vector<std::uint8_t> blueTrc,
  const std::array<std::int32_t, 9>& chromaticAdaptation
) {
  std::vector<ProfileTag> tags;
  tags.reserve(10);
  tags.push_back({ "desc", descTag(description) });
  tags.push_back({ "cprt", textTag("Generated by OCL. Profile contract: " + std::string(contract) + ".") });
  tags.push_back({ "wtpt", xyzTag(kD50Xyz) });
  tags.push_back({ "rXYZ", xyzTag(red) });
  tags.push_back({ "gXYZ", xyzTag(green) });
  tags.push_back({ "bXYZ", xyzTag(blue) });
  tags.push_back({ "rTRC", std::move(redTrc) });
  tags.push_back({ "gTRC", std::move(greenTrc) });
  tags.push_back({ "bTRC", std::move(blueTrc) });
  tags.push_back({ "chad", sf32Tag(chromaticAdaptation) });

  std::vector<std::uint8_t> profile(128, 0);
  initializeRgbProfileHeader(profile, iccVersion, createdAt, model);

  appendU32(profile, static_cast<std::uint32_t>(tags.size()));
  const std::size_t tableOffset = profile.size();
  profile.resize(tableOffset + tags.size() * 12, 0);

  std::vector<std::pair<std::uint32_t, std::uint32_t>> locations;
  locations.reserve(tags.size());
  for (const ProfileTag& tag : tags) {
    pad4(profile);
    if (profile.size() > std::numeric_limits<std::uint32_t>::max() ||
        tag.data.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("ICC profile exceeds 32-bit ICC limits");
    }
    const std::size_t offset = profile.size();
    profile.insert(profile.end(), tag.data.begin(), tag.data.end());
    locations.push_back({
      static_cast<std::uint32_t>(offset),
      static_cast<std::uint32_t>(tag.data.size())
    });
  }

  if (profile.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("ICC profile exceeds 32-bit size");
  }
  writeU32(profile, 0, static_cast<std::uint32_t>(profile.size()));

  for (std::size_t i = 0; i < tags.size(); ++i) {
    const std::size_t record = tableOffset + i * 12;
    profile.at(record) = static_cast<std::uint8_t>(tags[i].signature[0]);
    profile.at(record + 1) = static_cast<std::uint8_t>(tags[i].signature[1]);
    profile.at(record + 2) = static_cast<std::uint8_t>(tags[i].signature[2]);
    profile.at(record + 3) = static_cast<std::uint8_t>(tags[i].signature[3]);
    writeU32(profile, record + 4, locations[i].first);
    writeU32(profile, record + 8, locations[i].second);
  }

  return profile;
}

std::array<std::int32_t, 9> d65ToD50BradfordChad() {
  return {
    68669, 1500, -3285,
    1936, 64912, -1117,
    -605, 986, 49292
  };
}

std::array<std::int32_t, 9> d60ToD50BradfordChad() {
  return {
    67773, 1101, -2453,
    1416, 65027, -833,
    -454, 741, 53301
  };
}

std::array<std::int32_t, 9> dciToD50BradfordChad() {
  return {
    70372, 2542, -2415,
    3641, 63176, -939,
    -281, 346, 56563
  };
}

std::array<std::int32_t, 9> identityChad() {
  return {
    65536, 0, 0,
    0, 65536, 0,
    0, 0, 65536
  };
}

std::int32_t s15Fixed16(double value) {
  return static_cast<std::int32_t>(std::round(value * 65536.0));
}

std::uint16_t u8Fixed8(double value) {
  return static_cast<std::uint16_t>(
    std::clamp(std::round(value * 256.0), 0.0, 65535.0)
  );
}

std::vector<std::uint8_t> xyzTagFloat(const std::array<float, 3>& xyz) {
  return xyzTag({
    s15Fixed16(xyz[0]),
    s15Fixed16(xyz[1]),
    s15Fixed16(xyz[2])
  });
}

std::uint32_t parametricFunctionType(
  ProfileTransferCurveKind kind,
  std::uint32_t& paramCount
) {
  switch (kind) {
    case ProfileTransferCurveKind::parametric0: paramCount = 1; return 0;
    case ProfileTransferCurveKind::parametric1: paramCount = 3; return 1;
    case ProfileTransferCurveKind::parametric2: paramCount = 4; return 2;
    case ProfileTransferCurveKind::parametric3: paramCount = 5; return 3;
    case ProfileTransferCurveKind::parametric4: paramCount = 7; return 4;
    default: paramCount = 0; return 0;
  }
}

IccProfileStatus makeProfileTransferTag(
  ProfileTransferCurve curve,
  std::vector<std::uint8_t>& bytes
) {
  bytes.clear();
  if (curve.kind == ProfileTransferCurveKind::identity) {
    appendFourcc(bytes, "curv");
    appendU32(bytes, 0);
    appendU32(bytes, 0);
    return {};
  }
  if (curve.kind == ProfileTransferCurveKind::gamma) {
    appendFourcc(bytes, "curv");
    appendU32(bytes, 0);
    appendU32(bytes, 1);
    appendU16(bytes, u8Fixed8(curve.params[0]));
    appendU16(bytes, 0);
    return {};
  }
  if (curve.kind == ProfileTransferCurveKind::sampledCurve) {
    appendFourcc(bytes, "curv");
    appendU32(bytes, 0);
    appendU32(bytes, static_cast<std::uint32_t>(kProfileTransferTableSize));
    for (float sample : curve.sampledTable) {
      appendU16(bytes, static_cast<std::uint16_t>(
        std::clamp(std::round(static_cast<double>(sample) * 65535.0), 0.0, 65535.0)
      ));
    }
    pad4(bytes);
    return {};
  }

  std::uint32_t paramCount = 0;
  const std::uint32_t functionType = parametricFunctionType(curve.kind, paramCount);
  if (paramCount == 0 || curve.paramCount < paramCount) {
    return { IccProfileStatusCode::unsupportedTransferCurve };
  }
  appendFourcc(bytes, "para");
  appendU32(bytes, 0);
  appendU16(bytes, static_cast<std::uint16_t>(functionType));
  appendU16(bytes, 0);
  for (std::uint32_t index = 0; index < paramCount; ++index) {
    appendI32(bytes, s15Fixed16(curve.params[index]));
  }
  pad4(bytes);
  return {};
}

IccProfileStatus validateGeneratedProfile(
  std::vector<std::uint8_t>& output,
  std::string* identity = nullptr
) {
  const ProfileValidationResult validated = validateAndNormalizeProfile(output);
  if (!validated.valid()) {
    output.clear();
    if (identity != nullptr) {
      identity->clear();
    }
    return { IccProfileStatusCode::writerFailure };
  }
  output = validated.normalizedBytes;
  if (identity != nullptr) {
    *identity = validated.identity;
  }
  return {};
}

double evaluateProfileTransfer(double raw, ProfileTransferCurve curve) {
  const double value = std::clamp(raw, 0.0, 1.0);
  switch (curve.kind) {
    case ProfileTransferCurveKind::identity:
      return value;
    case ProfileTransferCurveKind::gamma:
      return std::pow(value, curve.params[0]);
    case ProfileTransferCurveKind::sampledCurve:
      if (curve.sampledTable.size() < 2) {
        return value;
      }
      {
        const double scaled = value * static_cast<double>(curve.sampledTable.size() - 1);
        const auto left = static_cast<std::size_t>(std::floor(scaled));
        const std::size_t right = std::min(left + 1, curve.sampledTable.size() - 1);
        const double mix = scaled - static_cast<double>(left);
        return curve.sampledTable[left] * (1.0 - mix) + curve.sampledTable[right] * mix;
      }
    case ProfileTransferCurveKind::parametric0:
    case ProfileTransferCurveKind::parametric1:
    case ProfileTransferCurveKind::parametric2:
    case ProfileTransferCurveKind::parametric3:
    case ProfileTransferCurveKind::parametric4:
      break;
  }

  const double g = curve.params[0];
  const double a = curve.params[1];
  const double b = curve.params[2];
  const double c = curve.params[3];
  const double d = curve.params[4];
  const double e = curve.params[5];
  const double f = curve.params[6];
  switch (curve.kind) {
    case ProfileTransferCurveKind::parametric0:
      return std::pow(value, g);
    case ProfileTransferCurveKind::parametric1:
      return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) : 0.0;
    case ProfileTransferCurveKind::parametric2:
      return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) + c : c;
    case ProfileTransferCurveKind::parametric3:
      return value >= d ? std::pow(a * value + b, g) : c * value;
    case ProfileTransferCurveKind::parametric4:
      return value >= d ? std::pow(a * value + b, g) + e : c * value + f;
    default:
      return value;
  }
}

const TagRecord* sourceToPcsLutTagForEvaluation(const ParseResult& parsed) {
  if (const TagRecord* tag = findTag(parsed, "A2B1")) {
    return tag;
  }
  return findTag(parsed, "A2B0");
}

std::optional<detail::RgbA2B> rgbA2BFromParsedProfile(const ParseResult& parsed) {
  const TagRecord* tag = sourceToPcsLutTagForEvaluation(parsed);
  if (tag == nullptr) {
    return std::nullopt;
  }
  return detail::parseRgbA2B(tagBytes(parsed, *tag));
}

std::optional<ProfileTransferCurve> profileTransferCurveFromToneCurve(const ToneCurveInfo& toneCurve) {
  ProfileTransferCurve curve;
  switch (toneCurve.kind) {
    case ToneCurveKind::identity:
      curve.kind = ProfileTransferCurveKind::identity;
      return curve;
    case ToneCurveKind::gamma:
      curve.kind = ProfileTransferCurveKind::gamma;
      curve.paramCount = 1;
      curve.params[0] = static_cast<float>(toneCurve.gamma);
      return curve;
    case ToneCurveKind::table:
      if(toneCurve.table.size() < 2) {
        return std::nullopt;
      }
      curve.kind = ProfileTransferCurveKind::sampledCurve;
      curve.paramCount = 0;
      for(std::size_t index = 0; index < curve.sampledTable.size(); ++index) {
        const double position =
          static_cast<double>(index) *
          static_cast<double>(toneCurve.table.size() - 1) /
          static_cast<double>(curve.sampledTable.size() - 1);
        const auto left = static_cast<std::size_t>(std::floor(position));
        const std::size_t right = std::min(left + 1, toneCurve.table.size() - 1);
        const double mix = position - static_cast<double>(left);
        curve.sampledTable[index] = static_cast<float>(
          toneCurve.table[left] * (1.0 - mix) + toneCurve.table[right] * mix
        );
      }
      return curve;
    case ToneCurveKind::parametric:
      switch(toneCurve.functionType) {
        case 0:
          curve.kind = ProfileTransferCurveKind::parametric0;
          curve.paramCount = 1;
          break;
        case 1:
          curve.kind = ProfileTransferCurveKind::parametric1;
          curve.paramCount = 3;
          break;
        case 2:
          curve.kind = ProfileTransferCurveKind::parametric2;
          curve.paramCount = 4;
          break;
        case 3:
          curve.kind = ProfileTransferCurveKind::parametric3;
          curve.paramCount = 5;
          break;
        case 4:
          curve.kind = ProfileTransferCurveKind::parametric4;
          curve.paramCount = 7;
          break;
        default:
          return std::nullopt;
      }
      for(std::uint32_t index = 0; index < curve.paramCount; ++index) {
        curve.params[index] = static_cast<float>(toneCurve.parameters[index]);
      }
      return curve;
  }
  return std::nullopt;
}

std::optional<MatrixTrcRgbProfile> matrixTrcRgbProfileFromInspection(const ProfileInspection& inspection) {
  if(!inspection.isRgb ||
     !inspection.hasMatrixRgb ||
     !inspection.redToneCurve ||
     !inspection.greenToneCurve ||
     !inspection.blueToneCurve) {
    return std::nullopt;
  }

  const std::optional<ProfileTransferCurve> redCurve =
    profileTransferCurveFromToneCurve(*inspection.redToneCurve);
  const std::optional<ProfileTransferCurve> greenCurve =
    profileTransferCurveFromToneCurve(*inspection.greenToneCurve);
  const std::optional<ProfileTransferCurve> blueCurve =
    profileTransferCurveFromToneCurve(*inspection.blueToneCurve);
  if(!redCurve || !greenCurve || !blueCurve) {
    return std::nullopt;
  }

  MatrixTrcRgbProfile profile;
  profile.rgbToD50Xyz = {{
    {{
      static_cast<float>(s15Fixed16ToDouble(inspection.redColorant->x)),
      static_cast<float>(s15Fixed16ToDouble(inspection.greenColorant->x)),
      static_cast<float>(s15Fixed16ToDouble(inspection.blueColorant->x)),
      0.0f
    }},
    {{
      static_cast<float>(s15Fixed16ToDouble(inspection.redColorant->y)),
      static_cast<float>(s15Fixed16ToDouble(inspection.greenColorant->y)),
      static_cast<float>(s15Fixed16ToDouble(inspection.blueColorant->y)),
      0.0f
    }},
    {{
      static_cast<float>(s15Fixed16ToDouble(inspection.redColorant->z)),
      static_cast<float>(s15Fixed16ToDouble(inspection.greenColorant->z)),
      static_cast<float>(s15Fixed16ToDouble(inspection.blueColorant->z)),
      0.0f
    }}
  }};
  profile.transfer = {{ *redCurve, *greenCurve, *blueCurve }};
  return profile;
}

D50LinearXyz matrixTrcRgbToD50Xyz(
  MatrixTrcRgbProfile source,
  std::array<double, 3> encoded
) {
  const std::array<double, 3> linear{
    evaluateProfileTransfer(encoded[0], source.transfer[0]),
    evaluateProfileTransfer(encoded[1], source.transfer[1]),
    evaluateProfileTransfer(encoded[2], source.transfer[2])
  };
  return {
    source.rgbToD50Xyz[0][0] * linear[0] +
      source.rgbToD50Xyz[0][1] * linear[1] +
      source.rgbToD50Xyz[0][2] * linear[2],
    source.rgbToD50Xyz[1][0] * linear[0] +
      source.rgbToD50Xyz[1][1] * linear[1] +
      source.rgbToD50Xyz[1][2] * linear[2],
    source.rgbToD50Xyz[2][0] * linear[0] +
      source.rgbToD50Xyz[2][1] * linear[1] +
      source.rgbToD50Xyz[2][2] * linear[2]
  };
}

double clampXyzCarrier(double value) {
  if (!std::isfinite(value)) {
    return 0.0;
  }
  return std::clamp(value, 0.0, 1.999969482421875);
}

bool fitsBoundedXyzCarrier(double value) {
  return std::isfinite(value) && value >= 0.0 && value <= 1.999969482421875;
}

std::uint16_t xyzCarrierU1Fixed15(double value) {
  return static_cast<std::uint16_t>(
    std::clamp(std::round(clampXyzCarrier(value) * 32768.0), 0.0, 65535.0)
  );
}

std::vector<std::uint8_t> identityCurveElement() {
  return curveTagGammaOne();
}

IccProfileStatus makeMabA2B0Tag(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  D50XyzTransformSampler sampler,
  void* userdata,
  std::vector<std::uint8_t>& out
) {
  out.clear();
  appendFourcc(out, "mAB ");
  appendU32(out, 0);
  out.push_back(3);
  out.push_back(3);
  appendU16(out, 0);
  const std::size_t bCurveOffsetField = 12;
  const std::size_t matrixOffsetField = 16;
  const std::size_t mCurveOffsetField = 20;
  const std::size_t clutOffsetField = 24;
  const std::size_t aCurveOffsetField = 28;
  for (std::size_t index = 0; index < 5; ++index) {
    appendU32(out, 0);
  }

  const std::vector<std::uint8_t> identity = identityCurveElement();
  writeU32(out, aCurveOffsetField, static_cast<std::uint32_t>(out.size()));
  for (std::size_t channel = 0; channel < 3; ++channel) {
    out.insert(out.end(), identity.begin(), identity.end());
  }

  writeU32(out, clutOffsetField, static_cast<std::uint32_t>(out.size()));
  for (std::size_t channel = 0; channel < 16; ++channel) {
    out.push_back(channel < 3 ? static_cast<std::uint8_t>(samplingPolicy.gridPointsPerChannel) : 0);
  }
  out.push_back(2);
  out.push_back(0);
  out.push_back(0);
  out.push_back(0);

  const double divisor = static_cast<double>(samplingPolicy.gridPointsPerChannel - 1);
  for (std::uint32_t red = 0; red < samplingPolicy.gridPointsPerChannel; ++red) {
    for (std::uint32_t green = 0; green < samplingPolicy.gridPointsPerChannel; ++green) {
      for (std::uint32_t blue = 0; blue < samplingPolicy.gridPointsPerChannel; ++blue) {
        const std::array<double, 3> encoded{
          static_cast<double>(red) / divisor,
          static_cast<double>(green) / divisor,
          static_cast<double>(blue) / divisor
        };
        D50LinearXyz terminal;
        const IccProfileStatus status =
          sampler(matrixTrcRgbToD50Xyz(source, encoded), terminal, userdata);
        if (!status.ok()) {
          out.clear();
          return status;
        }
        if(samplingPolicy.carrierRangePolicy == IccCarrierRangePolicy::boundedD50XyzRejectOutOfRange &&
           (!fitsBoundedXyzCarrier(terminal.x) ||
            !fitsBoundedXyzCarrier(terminal.y) ||
            !fitsBoundedXyzCarrier(terminal.z))) {
          out.clear();
          return { IccProfileStatusCode::invalidSample };
        }
        appendU16(out, xyzCarrierU1Fixed15(terminal.x));
        appendU16(out, xyzCarrierU1Fixed15(terminal.y));
        appendU16(out, xyzCarrierU1Fixed15(terminal.z));
      }
    }
  }
  pad4(out);

  writeU32(out, bCurveOffsetField, static_cast<std::uint32_t>(out.size()));
  for (std::size_t channel = 0; channel < 3; ++channel) {
    out.insert(out.end(), identity.begin(), identity.end());
  }
  writeU32(out, matrixOffsetField, 0);
  writeU32(out, mCurveOffsetField, 0);
  return {};
}

BufferView colorProgramF32SampleBufferView(
  std::vector<float>& samples,
  std::uint32_t sampleCount
) {
  BufferView view;
  view.data = samples.data();
  view.byteLength = samples.size() * sizeof(float);
  view.pixelStride = sizeof(float) * 3;
  view.rowStride = view.pixelStride * sampleCount;
  view.width = sampleCount;
  view.height = 1;
  view.format.width = sampleCount;
  view.format.height = 1;
  view.format.bitDepth = 32;
  view.format.sampleStorage = SampleStorage::f32;
  view.format.channelLayout = ChannelLayout::rgb;
  view.resourceKind = BufferResourceKind::cpuPointer;
  view.synchronizationOwner = BufferSynchronizationOwner::caller;
  view.lifetimeOwner = BufferLifetimeOwner::caller;
  view.region = { 0, 0, sampleCount, 1 };
  return view;
}

IccProfileStatus makeMabA2B0Tag(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& out
) {
  out.clear();
  const std::uint64_t grid = samplingPolicy.gridPointsPerChannel;
  const std::uint64_t sampleCount64 = grid * grid * grid;
  if(sampleCount64 > std::numeric_limits<std::uint32_t>::max()) {
    return { IccProfileStatusCode::samplingPolicyOutOfRange };
  }
  const auto sampleCount = static_cast<std::uint32_t>(sampleCount64);
  std::vector<float> input(static_cast<std::size_t>(sampleCount) * 3);
  const double divisor = static_cast<double>(samplingPolicy.gridPointsPerChannel - 1);
  std::size_t offset = 0;
  for(std::uint32_t red = 0; red < samplingPolicy.gridPointsPerChannel; ++red) {
    for(std::uint32_t green = 0; green < samplingPolicy.gridPointsPerChannel; ++green) {
      for(std::uint32_t blue = 0; blue < samplingPolicy.gridPointsPerChannel; ++blue) {
        const std::array<double, 3> encoded{
          static_cast<double>(red) / divisor,
          static_cast<double>(green) / divisor,
          static_cast<double>(blue) / divisor
        };
        const D50LinearXyz d50 = matrixTrcRgbToD50Xyz(source, encoded);
        input[offset++] = static_cast<float>(d50.x);
        input[offset++] = static_cast<float>(d50.y);
        input[offset++] = static_cast<float>(d50.z);
      }
    }
  }

  std::vector<float> terminal(input.size());
  BufferView sourceView = colorProgramF32SampleBufferView(input, sampleCount);
  BufferView terminalView = colorProgramF32SampleBufferView(terminal, sampleCount);
  ExecutionPolicy policy;
  policy.executor = ExecutionExecutor::scalarCpu;
  policy.precision = ExecutionPrecision::fast;
  policy.conformance = ExecutionConformance::bounded;
  const ExecutionResult execution = executeColorProgramD50LinearXyzBuffer(
    program,
    snapshot,
    sourceView,
    terminalView,
    policy
  );
  if(!execution.ok()) {
    return { IccProfileStatusCode::writerFailure };
  }

  appendFourcc(out, "mAB ");
  appendU32(out, 0);
  out.push_back(3);
  out.push_back(3);
  appendU16(out, 0);
  const std::size_t bCurveOffsetField = 12;
  const std::size_t matrixOffsetField = 16;
  const std::size_t mCurveOffsetField = 20;
  const std::size_t clutOffsetField = 24;
  const std::size_t aCurveOffsetField = 28;
  for(std::size_t index = 0; index < 5; ++index) {
    appendU32(out, 0);
  }

  const std::vector<std::uint8_t> identity = identityCurveElement();
  writeU32(out, aCurveOffsetField, static_cast<std::uint32_t>(out.size()));
  for(std::size_t channel = 0; channel < 3; ++channel) {
    out.insert(out.end(), identity.begin(), identity.end());
  }

  writeU32(out, clutOffsetField, static_cast<std::uint32_t>(out.size()));
  for(std::size_t channel = 0; channel < 16; ++channel) {
    out.push_back(channel < 3 ? static_cast<std::uint8_t>(samplingPolicy.gridPointsPerChannel) : 0);
  }
  out.push_back(2);
  out.push_back(0);
  out.push_back(0);
  out.push_back(0);

  for(std::size_t sample = 0; sample < static_cast<std::size_t>(sampleCount); ++sample) {
    const double x = terminal[sample * 3];
    const double y = terminal[sample * 3 + 1];
    const double z = terminal[sample * 3 + 2];
    if(samplingPolicy.carrierRangePolicy == IccCarrierRangePolicy::boundedD50XyzRejectOutOfRange &&
       (!fitsBoundedXyzCarrier(x) || !fitsBoundedXyzCarrier(y) || !fitsBoundedXyzCarrier(z))) {
      out.clear();
      return { IccProfileStatusCode::invalidSample };
    }
    appendU16(out, xyzCarrierU1Fixed15(x));
    appendU16(out, xyzCarrierU1Fixed15(y));
    appendU16(out, xyzCarrierU1Fixed15(z));
  }
  pad4(out);

  writeU32(out, bCurveOffsetField, static_cast<std::uint32_t>(out.size()));
  for(std::size_t channel = 0; channel < 3; ++channel) {
    out.insert(out.end(), identity.begin(), identity.end());
  }
  writeU32(out, matrixOffsetField, 0);
  writeU32(out, mCurveOffsetField, 0);
  return {};
}

IccProfileStatus assembleSampledRgbD50XyzProfile(
  std::vector<std::uint8_t> a2b0,
  std::vector<std::uint8_t>& output
) {
  std::vector<ProfileTag> tags;
  tags.reserve(5);
  tags.push_back({ "desc", descTag("OCL sampled RGB to D50 XYZ") });
  tags.push_back({ "cprt", textTag("Generated by OCL. Profile contract: sampled-rgb-d50-v1.") });
  tags.push_back({ "wtpt", xyzTag(kD50Xyz) });
  tags.push_back({ "chad", sf32Tag(identityChad()) });
  tags.push_back({ "A2B0", std::move(a2b0) });

  output.assign(128, 0);
  initializeRgbProfileHeader(output, 0x04300000, { 2026, 1, 1, 0, 0, 0 }, "SLUT");
  output.at(12) = 's';
  output.at(13) = 'c';
  output.at(14) = 'n';
  output.at(15) = 'r';
  appendU32(output, static_cast<std::uint32_t>(tags.size()));
  const std::size_t tableOffset = output.size();
  output.resize(tableOffset + tags.size() * 12, 0);

  std::vector<std::pair<std::uint32_t, std::uint32_t>> locations;
  locations.reserve(tags.size());
  for (const ProfileTag& tag : tags) {
    pad4(output);
    if (output.size() > std::numeric_limits<std::uint32_t>::max() ||
        tag.data.size() > std::numeric_limits<std::uint32_t>::max()) {
      output.clear();
      return { IccProfileStatusCode::writerFailure };
    }
    const std::size_t offset = output.size();
    output.insert(output.end(), tag.data.begin(), tag.data.end());
    locations.push_back({
      static_cast<std::uint32_t>(offset),
      static_cast<std::uint32_t>(tag.data.size())
    });
  }
  if (output.size() > std::numeric_limits<std::uint32_t>::max()) {
    output.clear();
    return { IccProfileStatusCode::writerFailure };
  }
  writeU32(output, 0, static_cast<std::uint32_t>(output.size()));
  for (std::size_t i = 0; i < tags.size(); ++i) {
    const std::size_t record = tableOffset + i * 12;
    output.at(record) = static_cast<std::uint8_t>(tags[i].signature[0]);
    output.at(record + 1) = static_cast<std::uint8_t>(tags[i].signature[1]);
    output.at(record + 2) = static_cast<std::uint8_t>(tags[i].signature[2]);
    output.at(record + 3) = static_cast<std::uint8_t>(tags[i].signature[3]);
    writeU32(output, record + 4, locations[i].first);
    writeU32(output, record + 8, locations[i].second);
  }
  return {};
}

} // namespace

std::vector<std::uint8_t> encodeColorSpaceCbor(
  const ColorSpace& colorSpace
) {
  return ocl::resource::encodeDeterministicCbor(colorSpaceValue(colorSpace));
}

ColorSpace readColorSpaceCbor(std::span<const std::uint8_t> bytes) {
  return colorSpaceFromValue(ocl::resource::decodeDeterministicCbor(bytes));
}

const char* iccProfileStatusMessage(IccProfileStatusCode code) {
  switch (code) {
    case IccProfileStatusCode::ok: return "ok";
    case IccProfileStatusCode::nullPointer: return "null pointer";
    case IccProfileStatusCode::missingSamplingPolicy: return "missing ICC sampling policy";
    case IccProfileStatusCode::unsupportedTransferCurve: return "unsupported ICC transfer curve";
    case IccProfileStatusCode::outputBufferTooSmall: return "output buffer too small";
    case IccProfileStatusCode::writerFailure: return "ICC writer failure";
    case IccProfileStatusCode::samplingPolicyOutOfRange: return "ICC sampling policy out of range";
    case IccProfileStatusCode::invalidSample: return "invalid color sample";
  }
  return "unknown ColorAgent ICC profile status";
}

IccSamplingPolicy defaultIccSamplingPolicy() {
  return {
    IccSamplingPolicyKind::regularRgbGrid,
    kDefaultIccRegularGridPointsPerChannel,
    kDefaultIccShaperSamples,
    IccCarrierRangePolicy::boundedD50XyzClip
  };
}

IccSamplingPolicy defaultIccComparisonSamplingPolicy() {
  return {
    IccSamplingPolicyKind::regularRgbGrid,
    kDefaultIccComparisonGridPointsPerChannel,
    kDefaultIccComparisonShaperSamples,
    IccCarrierRangePolicy::boundedD50XyzClip
  };
}

IccProfileStatus validateIccSamplingPolicy(IccSamplingPolicy samplingPolicy) {
  if (samplingPolicy.kind != IccSamplingPolicyKind::regularRgbGrid ||
      samplingPolicy.gridPointsPerChannel < 2 ||
      samplingPolicy.shaperSamples < 2) {
    return { IccProfileStatusCode::missingSamplingPolicy };
  }
  if (samplingPolicy.gridPointsPerChannel > kMaxIccRegularGridPointsPerChannel ||
      samplingPolicy.shaperSamples > kMaxIccShaperSamples) {
    return { IccProfileStatusCode::samplingPolicyOutOfRange };
  }
  if(samplingPolicy.carrierRangePolicy != IccCarrierRangePolicy::boundedD50XyzClip &&
     samplingPolicy.carrierRangePolicy != IccCarrierRangePolicy::boundedD50XyzRejectOutOfRange) {
    return { IccProfileStatusCode::samplingPolicyOutOfRange };
  }
  return {};
}

IccProfileStatus writeMatrixTrcRgbProfileIccArtifact(
  MatrixTrcRgbProfile source,
  IccProfileArtifact& artifact
) {
  artifact = {};

  std::vector<std::uint8_t> redTrc;
  IccProfileStatus status = makeProfileTransferTag(source.transfer[0], redTrc);
  if (!status.ok()) {
    return status;
  }
  std::vector<std::uint8_t> greenTrc;
  status = makeProfileTransferTag(source.transfer[1], greenTrc);
  if (!status.ok()) {
    return status;
  }
  std::vector<std::uint8_t> blueTrc;
  status = makeProfileTransferTag(source.transfer[2], blueTrc);
  if (!status.ok()) {
    return status;
  }

  std::vector<ProfileTag> tags;
  tags.reserve(10);
  tags.push_back({ "desc", descTag("OCL matrix/TRC RGB") });
  tags.push_back({ "cprt", textTag("Generated by OCL. Profile contract: matrix-trc-rgb-d50-v1.") });
  tags.push_back({ "wtpt", xyzTag(kD50Xyz) });
  tags.push_back({ "rXYZ", xyzTagFloat({
    source.rgbToD50Xyz[0][0],
    source.rgbToD50Xyz[1][0],
    source.rgbToD50Xyz[2][0]
  }) });
  tags.push_back({ "gXYZ", xyzTagFloat({
    source.rgbToD50Xyz[0][1],
    source.rgbToD50Xyz[1][1],
    source.rgbToD50Xyz[2][1]
  }) });
  tags.push_back({ "bXYZ", xyzTagFloat({
    source.rgbToD50Xyz[0][2],
    source.rgbToD50Xyz[1][2],
    source.rgbToD50Xyz[2][2]
  }) });
  tags.push_back({ "rTRC", std::move(redTrc) });
  tags.push_back({ "gTRC", std::move(greenTrc) });
  tags.push_back({ "bTRC", std::move(blueTrc) });
  tags.push_back({ "chad", sf32Tag(identityChad()) });

  std::vector<std::uint8_t>& output = artifact.normalizedBytes;
  output.assign(128, 0);
  initializeRgbProfileHeader(output, 0x04300000, { 2026, 1, 1, 0, 0, 0 }, "MTRC");
  appendU32(output, static_cast<std::uint32_t>(tags.size()));
  const std::size_t tableOffset = output.size();
  output.resize(tableOffset + tags.size() * 12, 0);

  std::vector<std::pair<std::uint32_t, std::uint32_t>> locations;
  locations.reserve(tags.size());
  for (const ProfileTag& tag : tags) {
    pad4(output);
    if (output.size() > std::numeric_limits<std::uint32_t>::max() ||
        tag.data.size() > std::numeric_limits<std::uint32_t>::max()) {
      output.clear();
      return { IccProfileStatusCode::writerFailure };
    }
    const std::size_t offset = output.size();
    output.insert(output.end(), tag.data.begin(), tag.data.end());
    locations.push_back({
      static_cast<std::uint32_t>(offset),
      static_cast<std::uint32_t>(tag.data.size())
    });
  }
  if (output.size() > std::numeric_limits<std::uint32_t>::max()) {
    output.clear();
    return { IccProfileStatusCode::writerFailure };
  }
  writeU32(output, 0, static_cast<std::uint32_t>(output.size()));

  for (std::size_t i = 0; i < tags.size(); ++i) {
    const std::size_t record = tableOffset + i * 12;
    output.at(record) = static_cast<std::uint8_t>(tags[i].signature[0]);
    output.at(record + 1) = static_cast<std::uint8_t>(tags[i].signature[1]);
    output.at(record + 2) = static_cast<std::uint8_t>(tags[i].signature[2]);
    output.at(record + 3) = static_cast<std::uint8_t>(tags[i].signature[3]);
    writeU32(output, record + 4, locations[i].first);
    writeU32(output, record + 8, locations[i].second);
  }
  return validateGeneratedProfile(output, &artifact.identity);
}

IccProfileStatus writeMatrixTrcRgbProfileIcc(
  MatrixTrcRgbProfile source,
  std::vector<std::uint8_t>& output
) {
  IccProfileArtifact artifact;
  const IccProfileStatus status = writeMatrixTrcRgbProfileIccArtifact(source, artifact);
  output = std::move(artifact.normalizedBytes);
  return status;
}

IccProfileStatus writeSampledRgbD50XyzProfileIccArtifact(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  D50XyzTransformSampler sampler,
  void* userdata,
  IccProfileArtifact& artifact
) {
  artifact = {};
  if (sampler == nullptr) {
    return { IccProfileStatusCode::nullPointer };
  }
  const IccProfileStatus samplingStatus = validateIccSamplingPolicy(samplingPolicy);
  if (!samplingStatus.ok()) {
    return samplingStatus;
  }

  std::vector<std::uint8_t> a2b0;
  IccProfileStatus status = makeMabA2B0Tag(source, samplingPolicy, sampler, userdata, a2b0);
  if (!status.ok()) {
    return status;
  }
  status = assembleSampledRgbD50XyzProfile(std::move(a2b0), artifact.normalizedBytes);
  return status.ok() ? validateGeneratedProfile(artifact.normalizedBytes, &artifact.identity) : status;
}

IccProfileStatus writeSampledRgbD50XyzProfileIcc(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  D50XyzTransformSampler sampler,
  void* userdata,
  std::vector<std::uint8_t>& output
) {
  IccProfileArtifact artifact;
  const IccProfileStatus status = writeSampledRgbD50XyzProfileIccArtifact(
    source,
    samplingPolicy,
    sampler,
    userdata,
    artifact
  );
  output = std::move(artifact.normalizedBytes);
  return status;
}

IccProfileStatus writeSampledRgbD50XyzColorProgramIccArtifact(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  IccProfileArtifact& artifact
) {
  artifact = {};
  const IccProfileStatus samplingStatus = validateIccSamplingPolicy(samplingPolicy);
  if(!samplingStatus.ok()) {
    return samplingStatus;
  }

  std::vector<std::uint8_t> a2b0;
  IccProfileStatus status = makeMabA2B0Tag(source, samplingPolicy, program, snapshot, a2b0);
  if(!status.ok()) {
    return status;
  }
  status = assembleSampledRgbD50XyzProfile(std::move(a2b0), artifact.normalizedBytes);
  return status.ok() ? validateGeneratedProfile(artifact.normalizedBytes, &artifact.identity) : status;
}

IccProfileStatus writeSampledRgbD50XyzColorProgramIcc(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output
) {
  IccProfileArtifact artifact;
  const IccProfileStatus status = writeSampledRgbD50XyzColorProgramIccArtifact(
    source,
    samplingPolicy,
    program,
    snapshot,
    artifact
  );
  output = std::move(artifact.normalizedBytes);
  return status;
}

IccProfileStatus evaluateRgbToD50XyzIcc(
  std::span<const std::uint8_t> profileBytes,
  std::span<const RgbF64> input,
  std::span<D50LinearXyz> output
) {
  if (profileBytes.empty() || input.size() != output.size()) {
    return { IccProfileStatusCode::nullPointer };
  }
  const ParseResult parsed = parseProfile(profileBytes);
  if (!parsed.parsed()) {
    return { IccProfileStatusCode::writerFailure };
  }
  const ProfileInspection inspection = inspectParsedProfile(parsed);
  if (!inspection.isRgb) {
    return { IccProfileStatusCode::invalidSample };
  }
  if (const std::optional<MatrixTrcRgbProfile> matrix = matrixTrcRgbProfileFromInspection(inspection)) {
    for (std::size_t index = 0; index < input.size(); ++index) {
      output[index] = matrixTrcRgbToD50Xyz(*matrix, { input[index].r, input[index].g, input[index].b });
    }
    return {};
  }
  if (const std::optional<detail::RgbA2B> a2b = rgbA2BFromParsedProfile(parsed)) {
    for (std::size_t index = 0; index < input.size(); ++index) {
      const std::array<double, 3> xyz = detail::evaluateRgbA2B(
        *a2b,
        { input[index].r, input[index].g, input[index].b }
      );
      output[index] = { xyz[0], xyz[1], xyz[2] };
    }
    return {};
  }
  return { IccProfileStatusCode::writerFailure };
}

namespace {

constexpr double kD50X = static_cast<double>(0x0000f6d6) / 65536.0;
constexpr double kD50Y = 1.0;
constexpr double kD50Z = static_cast<double>(0x0000d32d) / 65536.0;

double labF(double value) {
  constexpr double delta = 6.0 / 29.0;
  constexpr double delta3 = delta * delta * delta;
  if(value > delta3) {
    return std::cbrt(value);
  }
  return value / (3.0 * delta * delta) + 4.0 / 29.0;
}

double labL(double y) {
  const double f = labF(y / kD50Y);
  return std::max(0.0, 116.0 * f - 16.0);
}

XyChromaticity d50WhiteChromaticity() {
  const double sum = kD50X + kD50Y + kD50Z;
  return { kD50X / sum, kD50Y / sum };
}

XyChromaticity pcsWhiteChromaticity(const ProfileInspection& inspection) {
  if(inspection.mediaWhitePoint) {
    if(const std::optional<XyCoordinate> xy = xyFromXyz(xyzToDouble(*inspection.mediaWhitePoint))) {
      return { xy->x, xy->y };
    }
  }
  return d50WhiteChromaticity();
}

std::array<double, 3> d50XyzToLinearSrgb(D50LinearXyz xyz) {
  return {
    3.133856367791652 * xyz.x - 1.616866770291180 * xyz.y - 0.490614772798302 * xyz.z,
    -0.978768563127027 * xyz.x + 1.916141552624325 * xyz.y + 0.033454116302537 * xyz.z,
    0.071945168281734 * xyz.x - 0.228991277298882 * xyz.y + 1.405242674153571 * xyz.z
  };
}

double encodeLinearSrgbPreview(double value) {
  const double clamped = std::clamp(value, 0.0, 1.0);
  return clamped <= 0.0031308
    ? clamped * 12.92
    : 1.055 * std::pow(clamped, 1.0 / 2.4) - 0.055;
}

std::array<double, 3> previewSrgbFromD50Xyz(D50LinearXyz xyz) {
  const std::array<double, 3> linear = d50XyzToLinearSrgb(xyz);
  return {
    encodeLinearSrgbPreview(linear[0]),
    encodeLinearSrgbPreview(linear[1]),
    encodeLinearSrgbPreview(linear[2])
  };
}

ProfileGamutVertex convertGamutVertex(
  D50LinearXyz xyz,
  ProfileGamutCoordinateSpace coordinateSpace,
  RgbF64 sourceRgb,
  XyChromaticity pcsWhite
) {
  ProfileGamutVertex vertex;
  switch(coordinateSpace) {
    case ProfileGamutCoordinateSpace::xyz:
      vertex.x = xyz.x;
      vertex.y = xyz.y;
      vertex.z = xyz.z;
      break;
    case ProfileGamutCoordinateSpace::xyy: {
      const double sum = xyz.x + xyz.y + xyz.z;
      if(sum <= 0.0) {
        vertex.x = pcsWhite.x;
        vertex.y = pcsWhite.y;
        vertex.z = xyz.y;
      } else {
        vertex.x = xyz.x / sum;
        vertex.y = xyz.y / sum;
        vertex.z = xyz.y;
      }
      break;
    }
    case ProfileGamutCoordinateSpace::lab: {
      const double fx = labF(xyz.x / kD50X);
      const double fy = labF(xyz.y / kD50Y);
      const double fz = labF(xyz.z / kD50Z);
      vertex.x = std::max(0.0, 116.0 * fy - 16.0);
      vertex.y = 500.0 * (fx - fy);
      vertex.z = 200.0 * (fy - fz);
      break;
    }
    case ProfileGamutCoordinateSpace::luv: {
      const double denominator = xyz.x + 15.0 * xyz.y + 3.0 * xyz.z;
      const double whiteDenominator = kD50X + 15.0 * kD50Y + 3.0 * kD50Z;
      const double uPrime = denominator > 0.0 ? 4.0 * xyz.x / denominator : 0.0;
      const double vPrime = denominator > 0.0 ? 9.0 * xyz.y / denominator : 0.0;
      const double whiteUPrime = 4.0 * kD50X / whiteDenominator;
      const double whiteVPrime = 9.0 * kD50Y / whiteDenominator;
      const double l = labL(xyz.y);
      vertex.x = l;
      vertex.y = 13.0 * l * (uPrime - whiteUPrime);
      vertex.z = 13.0 * l * (vPrime - whiteVPrime);
      break;
    }
    case ProfileGamutCoordinateSpace::yuv: {
      const double denominator = xyz.x + 15.0 * xyz.y + 3.0 * xyz.z;
      vertex.x = xyz.y;
      if(denominator > 0.0) {
        vertex.y = 4.0 * xyz.x / denominator;
        vertex.z = 6.0 * xyz.y / denominator;
      } else {
        const double whiteDenominator = kD50X + 15.0 * kD50Y + 3.0 * kD50Z;
        vertex.y = 4.0 * kD50X / whiteDenominator;
        vertex.z = 6.0 * kD50Y / whiteDenominator;
      }
      break;
    }
  }
  vertex.sourceR = sourceRgb.r;
  vertex.sourceG = sourceRgb.g;
  vertex.sourceB = sourceRgb.b;
  const std::array<double, 3> displayRgb = previewSrgbFromD50Xyz(xyz);
  vertex.displayR = displayRgb[0];
  vertex.displayG = displayRgb[1];
  vertex.displayB = displayRgb[2];
  return vertex;
}

RgbF64 boundaryRgb(std::uint32_t face, double u, double v) {
  switch(face) {
    case 0: return { 0.0, u, v };
    case 1: return { 1.0, u, v };
    case 2: return { u, 0.0, v };
    case 3: return { u, 1.0, v };
    case 4: return { u, v, 0.0 };
    case 5: return { u, v, 1.0 };
  }
  return {};
}

void addGamutBounds(ProfileGamutBounds& bounds, const ProfileGamutVertex& vertex, bool& initialized) {
  if(!initialized) {
    bounds.minimum = vertex;
    bounds.maximum = vertex;
    initialized = true;
    return;
  }
  bounds.minimum.x = std::min(bounds.minimum.x, vertex.x);
  bounds.minimum.y = std::min(bounds.minimum.y, vertex.y);
  bounds.minimum.z = std::min(bounds.minimum.z, vertex.z);
  bounds.maximum.x = std::max(bounds.maximum.x, vertex.x);
  bounds.maximum.y = std::max(bounds.maximum.y, vertex.y);
  bounds.maximum.z = std::max(bounds.maximum.z, vertex.z);
}

} // namespace

IccProfileStatus buildProfileGamutMesh(
  std::span<const std::uint8_t> profileBytes,
  ProfileGamutOptions options,
  ProfileGamutMesh& output
) {
  if(profileBytes.empty()) {
    return { IccProfileStatusCode::nullPointer };
  }
  if(options.gridPointsPerAxis < 2 ||
     options.gridPointsPerAxis > kMaxIccRegularGridPointsPerChannel) {
    return { IccProfileStatusCode::samplingPolicyOutOfRange };
  }
  if(options.coordinateSpace != ProfileGamutCoordinateSpace::xyz &&
     options.coordinateSpace != ProfileGamutCoordinateSpace::xyy &&
     options.coordinateSpace != ProfileGamutCoordinateSpace::lab &&
     options.coordinateSpace != ProfileGamutCoordinateSpace::luv &&
     options.coordinateSpace != ProfileGamutCoordinateSpace::yuv) {
    return { IccProfileStatusCode::invalidSample };
  }

  const ProfileValidationResult validation = validateAndNormalizeProfile(profileBytes);
  if(!validation.valid()) {
    return { IccProfileStatusCode::writerFailure };
  }
  const ProfileInspection inspection = inspectProfile(
    std::span<const std::uint8_t>(validation.normalizedBytes)
  );
  if(!inspection.isRgb) {
    return { IccProfileStatusCode::invalidSample };
  }

  const std::uint32_t grid = options.gridPointsPerAxis;
  const std::size_t verticesPerFace = static_cast<std::size_t>(grid) * grid;
  std::vector<RgbF64> rgb;
  rgb.reserve(6 * verticesPerFace);
  for(std::uint32_t face = 0; face < 6; ++face) {
    for(std::uint32_t y = 0; y < grid; ++y) {
      for(std::uint32_t x = 0; x < grid; ++x) {
        const double u = grid == 1 ? 0.0 : static_cast<double>(x) / static_cast<double>(grid - 1);
        const double v = grid == 1 ? 0.0 : static_cast<double>(y) / static_cast<double>(grid - 1);
        rgb.push_back(boundaryRgb(face, u, v));
      }
    }
  }

  std::vector<D50LinearXyz> pcs(rgb.size());
  const IccProfileStatus evaluationStatus = evaluateRgbToD50XyzIcc(
    std::span<const std::uint8_t>(validation.normalizedBytes),
    std::span<const RgbF64>(rgb),
    std::span<D50LinearXyz>(pcs)
  );
  if(!evaluationStatus.ok()) {
    return evaluationStatus;
  }

  ProfileGamutMesh mesh;
  mesh.identity = validation.identity;
  mesh.coordinateSpace = options.coordinateSpace;
  mesh.gridPointsPerAxis = grid;
  mesh.chromaticities = profileChromaticities(inspection);
  const XyChromaticity pcsWhite = pcsWhiteChromaticity(inspection);
  mesh.vertices.reserve(pcs.size());
  bool boundsInitialized = false;
  for(std::size_t index = 0; index < pcs.size(); ++index) {
    const ProfileGamutVertex vertex = convertGamutVertex(
      pcs[index],
      options.coordinateSpace,
      rgb[index],
      pcsWhite
    );
    addGamutBounds(mesh.bounds, vertex, boundsInitialized);
    mesh.vertices.push_back(vertex);
  }

  mesh.triangles.reserve(6 * static_cast<std::size_t>(grid - 1) * (grid - 1) * 2);
  mesh.outlineSegments.reserve(6 * 4 * static_cast<std::size_t>(grid - 1));
  for(std::uint32_t face = 0; face < 6; ++face) {
    const std::uint32_t base = face * grid * grid;
    for(std::uint32_t x = 0; x + 1 < grid; ++x) {
      mesh.outlineSegments.push_back({ base + x, base + x + 1 });
      mesh.outlineSegments.push_back({
        base + (grid - 1) * grid + x,
        base + (grid - 1) * grid + x + 1
      });
    }
    for(std::uint32_t y = 0; y + 1 < grid; ++y) {
      mesh.outlineSegments.push_back({ base + y * grid, base + (y + 1) * grid });
      mesh.outlineSegments.push_back({
        base + y * grid + grid - 1,
        base + (y + 1) * grid + grid - 1
      });
    }
    for(std::uint32_t y = 0; y + 1 < grid; ++y) {
      for(std::uint32_t x = 0; x + 1 < grid; ++x) {
        const std::uint32_t a = base + y * grid + x;
        const std::uint32_t b = a + 1;
        const std::uint32_t c = a + grid;
        const std::uint32_t d = c + 1;
        mesh.triangles.push_back({ a, b, c });
        mesh.triangles.push_back({ b, d, c });
      }
    }
  }
  output = std::move(mesh);
  return {};
}

ParseResult parseProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy
) {
  if (encounteredBytes.empty()) {
    return rejected(DiagnosticCode::emptyPayload, 0, "ICC payload is empty");
  }
  if (encounteredBytes.size() > policy.maxBytes) {
    return rejected(DiagnosticCode::payloadTooLarge, policy.maxBytes, "ICC payload exceeds validation limit");
  }
  if (encounteredBytes.size() < 132) {
    return rejected(DiagnosticCode::payloadTooSmall, encounteredBytes.size(), "ICC payload is too small");
  }
  if (!hasAcsProfileMagic(encounteredBytes)) {
    return rejected(DiagnosticCode::missingAcsProfileMagic, 36, "ICC payload is missing acsp magic");
  }

  const std::uint32_t declaredSize = readU32(encounteredBytes, 0);
  if (declaredSize < 132 || declaredSize > encounteredBytes.size()) {
    return rejected(DiagnosticCode::invalidDeclaredSize, 0, "ICC declared size is invalid");
  }

  ParseResult result;
  result.status = ProfileValidationStatus::valid;
  result.declaredSize = declaredSize;
  std::span<const std::uint8_t> validated = encounteredBytes.first(declaredSize);
  if (declaredSize < encounteredBytes.size()) {
    if (!policy.repairTrailingBytes) {
      return rejected(DiagnosticCode::invalidDeclaredSize, declaredSize, "ICC payload has trailing bytes");
    }
    result.status = ProfileValidationStatus::normalized;
    addDiagnostic(result, DiagnosticCode::trailingBytesRemoved, declaredSize, "removed bytes beyond declared ICC extent");
  }

  const std::uint32_t tagCount = readU32(validated, 128);
  if (tagCount > policy.maxTagCount) {
    return rejected(DiagnosticCode::tooManyTags, 128, "ICC tag count exceeds validation limit");
  }
  const std::uint64_t tagTableEnd = 132ull + static_cast<std::uint64_t>(tagCount) * 12ull;
  if (tagTableEnd > validated.size()) {
    return rejected(DiagnosticCode::tagTableOutOfBounds, 128, "ICC tag table extends beyond payload");
  }

  result.versionRaw = readU32(validated, 8);
  for(std::size_t index = 0; index < result.createdAt.size(); ++index) {
    result.createdAt[index] = readU16(validated, 24 + index * 2);
  }
  result.preferredCmm = headerFourcc(validated, 4);
  result.profileClass = headerFourcc(validated, 12);
  result.colorSpace = headerFourcc(validated, 16);
  result.pcs = headerFourcc(validated, 20);
  result.manufacturer = headerFourcc(validated, 48);
  result.model = headerFourcc(validated, 52);
  result.creator = headerFourcc(validated, 80);
  if (!knownProfileVersion(result.versionRaw)) {
    return rejected(DiagnosticCode::invalidVersion, 8, "ICC profile version is invalid");
  }
  if (!legalProfileClass(result.profileClass)) {
    return rejected(DiagnosticCode::invalidProfileClass, 12, "ICC profile class is invalid");
  }
  if (!legalDataColorSpace(result.colorSpace)) {
    return rejected(DiagnosticCode::invalidColorSpace, 16, "ICC data color space is invalid");
  }
  if (!legalPcs(result.pcs)) {
    return rejected(DiagnosticCode::invalidPcs, 20, "ICC PCS is invalid");
  }
  if (!bytesAreZero(validated, 100, 28)) {
    return rejected(DiagnosticCode::reservedFieldNonZero, 100, "ICC reserved header bytes are non-zero");
  }
  result.tags.reserve(tagCount);

  std::set<std::string> tagSignatures;
  for (std::uint32_t i = 0; i < tagCount; ++i) {
    const std::size_t recordOffset = 132ull + static_cast<std::uint64_t>(i) * 12ull;
    const std::string tagSignature = fourccAt(validated, recordOffset);
    const std::uint32_t tagOffset = readU32(validated, recordOffset + 4);
    const std::uint32_t tagSize = readU32(validated, recordOffset + 8);
    const std::uint64_t tagEnd = static_cast<std::uint64_t>(tagOffset) + tagSize;
    if (!tagSignatures.insert(tagSignature).second) {
      return rejected(DiagnosticCode::duplicateTag, recordOffset, "ICC tag signature is duplicated");
    }
    if ((tagOffset % 4u) != 0) {
      return rejected(DiagnosticCode::tagMisaligned, recordOffset, "ICC tag offset is not 4-byte aligned");
    }
    if (tagOffset < 132 || tagSize < 8 || tagEnd > validated.size()) {
      return rejected(DiagnosticCode::tagOutOfBounds, recordOffset, "ICC tag extent is invalid");
    }
    result.tags.push_back(TagRecord{ tagSignature, tagOffset, tagSize });
  }

  std::vector<TagRecord> orderedTags = result.tags;
  std::sort(orderedTags.begin(), orderedTags.end(), [](const TagRecord& a, const TagRecord& b) {
    return a.offset < b.offset;
  });
  for (std::size_t i = 1; i < orderedTags.size(); ++i) {
    const std::uint64_t previousEnd =
      static_cast<std::uint64_t>(orderedTags[i - 1].offset) + orderedTags[i - 1].size;
    if (orderedTags[i].offset < previousEnd) {
      if (orderedTags[i].offset == orderedTags[i - 1].offset &&
          orderedTags[i].size == orderedTags[i - 1].size) {
        continue;
      }
      return rejected(DiagnosticCode::tagOverlap, orderedTags[i].offset, "ICC tag payloads overlap");
    }
  }

  result.normalizedBytes.assign(validated.begin(), validated.end());
  if (const std::optional<Diagnostic> diagnostic = validateRequiredProfileTags(result)) {
    return rejected(diagnostic->code, diagnostic->offset, diagnostic->message);
  }
  result.identity = digest::blake3PrefixedBase58b12("icc", result.normalizedBytes);
  if (!executableProfileVersion(result.versionRaw)) {
    result.status = ProfileValidationStatus::unsupportedProfileModel;
    addDiagnostic(result, DiagnosticCode::unsupportedProfile, 8, "ICC profile is structurally valid but outside current ICC.1 profile-model support");
  } else if (!currentlyExecutableColorSpace(result.colorSpace)) {
    result.status = ProfileValidationStatus::unsupportedProfileModel;
    addDiagnostic(result, DiagnosticCode::unsupportedProfile, 16, "ICC profile is structurally valid but outside current RGB/Gray profile-model support");
  }
  return result;
}

ProfileValidationResult validateAndNormalizeProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy
) {
  return validationFromParse(parseProfile(encounteredBytes, policy));
}

std::string iccIdentityForBytes(std::span<const std::uint8_t> iccBytes) {
  const ProfileValidationResult validated = validateAndNormalizeProfile(iccBytes);
  if (!validated.valid()) {
    const std::string detail = validated.diagnostics.empty() ? std::string("unknown reason") : validated.diagnostics.front().message;
    throw std::invalid_argument("encountered ICC bytes were not validated: " + detail);
  }
  return validated.identity;
}

ProfileInspection inspectParsedProfile(const ParseResult& parsed) {
  ProfileInspection inspection;
  if (!parsed.parsed()) {
    return inspection;
  }

  inspection.identity = parsed.identity;
  inspection.versionRaw = parsed.versionRaw;
  inspection.createdAt = parsed.createdAt;
  inspection.preferredCmm = parsed.preferredCmm;
  inspection.profileClass = parsed.profileClass;
  inspection.colorSpace = parsed.colorSpace;
  inspection.pcs = parsed.pcs;
  inspection.manufacturer = parsed.manufacturer;
  inspection.model = parsed.model;
  inspection.creator = parsed.creator;
  inspection.tags = parsed.tags;
  inspection.description = readTextTag(parsed, "desc");
  inspection.copyright = readTextTag(parsed, "cprt");
  inspection.mediaWhitePoint = readXyzTag(parsed, "wtpt");
  inspection.redColorant = readXyzTag(parsed, "rXYZ");
  inspection.greenColorant = readXyzTag(parsed, "gXYZ");
  inspection.blueColorant = readXyzTag(parsed, "bXYZ");
  inspection.chromaticAdaptation = readChromaticAdaptationTag(parsed);
  inspection.hasChromaticAdaptation = inspection.chromaticAdaptation.has_value();
  inspection.redToneCurve = readToneCurve(parsed, "rTRC");
  inspection.greenToneCurve = readToneCurve(parsed, "gTRC");
  inspection.blueToneCurve = readToneCurve(parsed, "bTRC");
  inspection.grayToneCurve = readToneCurve(parsed, "kTRC");
  inspection.isRgb = inspection.colorSpace == "RGB ";
  inspection.isGray = inspection.colorSpace == "GRAY";
  inspection.hasMatrixRgb =
    inspection.isRgb &&
    inspection.redColorant.has_value() &&
    inspection.greenColorant.has_value() &&
    inspection.blueColorant.has_value();
  inspection.hasSharedRgbTrc =
    inspection.isRgb &&
    inspection.redToneCurve.has_value() &&
    inspection.greenToneCurve.has_value() &&
    inspection.blueToneCurve.has_value() &&
    hasTagBytesEqual(parsed, "rTRC", "gTRC") &&
    hasTagBytesEqual(parsed, "rTRC", "bTRC");
  return inspection;
}

ProfileInspection inspectProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy
) {
  return inspectParsedProfile(parseProfile(encounteredBytes, policy));
}

ProfileRegistry loadProfileRegistry(
  const std::filesystem::path& profileDirectory,
  const ProfileValidationPolicy& policy
) {
  const std::string manifest = readTextFile(profileDirectory / "manifest.json");
  const std::vector<ManifestObject> objects = parseManifestProfiles(manifest);
  if (objects.empty()) {
    throw std::runtime_error("ICC profile manifest has no profiles");
  }

  ProfileRegistry registry;
  std::set<std::string> tokens;
  std::set<std::string> identities;
  for (const ManifestObject& object : objects) {
    ProfileManifestEntry entry;
    entry.filename = requiredField(object, "filename");
    entry.token = requiredField(object, "token");
    entry.canonicalStandardName = requiredField(object, "canonical_standard_name");
    entry.iccIdentity = requiredField(object, "icc_identity");
    entry.sha256 = requiredField(object, "sha256");
    entry.byteLength = requiredSizeField(object, "byte_length");
    entry.profileClass = requiredField(object, "profile_class");
    entry.dataColorSpace = requiredField(object, "data_color_space");
    entry.pcs = requiredField(object, "pcs");
    entry.expectedGamut = requiredField(object, "expected_gamut");
    entry.expectedTransfer = requiredField(object, "expected_transfer");
    entry.expectedWhite = requiredField(object, "expected_white");
    entry.requiresChromaticAdaptation = requiredBoolField(object, "requires_chromatic_adaptation");
    entry.colorSpace = requiredField(object, "colorSpace");
    entry.origin = requiredField(object, "origin");
    entry.redistributionLicense = requiredField(object, "redistribution_license");
    if (!tokens.insert(entry.token).second) {
      throw std::runtime_error("ICC profile manifest has duplicate token: " + entry.token);
    }
    if (!identities.insert(entry.iccIdentity).second) {
      throw std::runtime_error("ICC profile manifest has duplicate identity: " + entry.iccIdentity);
    }

    const std::vector<std::uint8_t> bytes = readBinaryFile(profileDirectory / entry.filename);
    const ParseResult parsed = parseProfile(bytes, policy);
    if (!parsed.parsed()) {
      throw std::runtime_error("ICC profile manifest payload did not parse: " + entry.filename);
    }
    entry.normalizedBytes = parsed.normalizedBytes;
    entry.inspection = inspectParsedProfile(parsed);
    verifyManifestInspection(entry);
    registry.profiles.push_back(std::move(entry));
  }
  return registry;
}

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  const NamedProfileId& profile
) {
  const std::string canonical = canonicalProfileToken(profile.str());
  const auto found = std::find_if(
    registry.profiles.begin(),
    registry.profiles.end(),
    [&](const ProfileManifestEntry& entry) { return entry.token == canonical; }
  );
  return found == registry.profiles.end() ? nullptr : &*found;
}

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  const ColorProfileId& identity
) {
  const auto found = std::find_if(
    registry.profiles.begin(),
    registry.profiles.end(),
    [&](const ProfileManifestEntry& entry) {
      return entry.iccIdentity == identity.str();
    }
  );
  return found == registry.profiles.end() ? nullptr : &*found;
}

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  NclxColor nclx
) {
  const NclxColorSpace colorSpace = characterizeNclx(nclx);
  if (!colorSpace.namedEquivalent) return nullptr;
  return findProfile(registry, *colorSpace.namedEquivalent);
}

ExternalProfileFixtureManifest loadExternalProfileFixtureManifest(
  const std::filesystem::path& manifestPath
) {
  const std::string manifest = readTextFile(manifestPath);
  const std::vector<ManifestObject> objects = parseManifestArray(manifest, "fixtures");
  if (objects.empty()) {
    throw std::runtime_error("external ICC fixture manifest has no fixtures");
  }

  ExternalProfileFixtureManifest out;
  std::set<std::string> fixtureIds;
  std::set<std::string> identities;
  for (const ManifestObject& object : objects) {
    ExternalProfileFixtureEntry entry;
    entry.fixtureId = requiredField(object, "fixture_id");
    entry.token = requiredField(object, "token");
    entry.commonProfileName = requiredField(object, "common_profile_name");
    entry.sourceSystem = requiredField(object, "source_system");
    entry.sourcePath = requiredField(object, "source_path");
    entry.capturedAt = requiredField(object, "captured_at");
    entry.iccIdentity = requiredField(object, "icc_identity");
    entry.sha256 = requiredField(object, "sha256");
    entry.byteLength = requiredSizeField(object, "byte_length");
    entry.profileClass = requiredField(object, "profile_class");
    entry.dataColorSpace = requiredField(object, "data_color_space");
    entry.pcs = requiredField(object, "pcs");
    entry.expectedGamut = requiredField(object, "expected_gamut");
    entry.expectedTransfer = requiredField(object, "expected_transfer");
    entry.provenance = requiredField(object, "provenance");
    entry.redistributionLicense = requiredField(object, "redistribution_license");
    entry.distributedPayload = requiredBoolField(object, "distributed_payload");

    if (!fixtureIds.insert(entry.fixtureId).second) {
      throw std::runtime_error("external ICC fixture manifest has duplicate fixture_id: " + entry.fixtureId);
    }
    if (!identities.insert(entry.iccIdentity).second) {
      throw std::runtime_error("external ICC fixture manifest has duplicate icc_identity: " + entry.iccIdentity);
    }
    if (entry.distributedPayload) {
      throw std::runtime_error("external ICC fixture manifest must not claim distributed payload: " + entry.fixtureId);
    }
    if (!startsWith(entry.iccIdentity, "icc-")) {
      throw std::runtime_error("external ICC fixture manifest identity must be an icc-* identity: " + entry.fixtureId);
    }
    if (!isSha256Hex(entry.sha256)) {
      throw std::runtime_error("external ICC fixture manifest SHA-256 is invalid: " + entry.fixtureId);
    }
    if (entry.byteLength == 0) {
      throw std::runtime_error("external ICC fixture manifest byte_length must be positive: " + entry.fixtureId);
    }
    if (!currentlyRecognizedToken(entry.token)) {
      throw std::runtime_error("external ICC fixture manifest token is not recognized by this library: " + entry.fixtureId);
    }
    if (entry.expectedGamut != expectedGamutForToken(entry.token)) {
      throw std::runtime_error("external ICC fixture manifest expected gamut mismatch: " + entry.fixtureId);
    }
    if (entry.expectedTransfer != expectedTransferForToken(entry.token)) {
      throw std::runtime_error("external ICC fixture manifest expected transfer mismatch: " + entry.fixtureId);
    }

    out.fixtures.push_back(std::move(entry));
  }
  return out;
}

std::optional<NamedProfileRecognition> recognizeProfile(
  const ProfileInspection& inspection,
  const ProfileRegistry* registry
) {
  if (inspection.identity.empty()) {
    return std::nullopt;
  }

  if (registry) {
    for (const ProfileManifestEntry& entry : registry->profiles) {
      if (entry.iccIdentity == inspection.identity) {
        return NamedProfileRecognition{
          entry.token,
          true,
          structurallyRecognizedToken(inspection) == entry.token,
          entry.iccIdentity
        };
      }
    }
  }

  if (const std::optional<std::string> token = structurallyRecognizedToken(inspection)) {
    return NamedProfileRecognition{
      *token,
      false,
      true,
      {}
    };
  }
  return std::nullopt;
}

ProfileChromaticities profileChromaticities(const ProfileInspection& inspection) {
  return ProfileChromaticities{
    publicXyFromXyz(displayXyzFromPcs(inspection, inspection.redColorant)),
    publicXyFromXyz(displayXyzFromPcs(inspection, inspection.greenColorant)),
    publicXyFromXyz(displayXyzFromPcs(inspection, inspection.blueColorant)),
    publicXyFromXyz(displayXyzFromPcs(inspection, inspection.mediaWhitePoint))
  };
}

ProfileInfoCard profileInfoCard(const ProfileInspection& inspection) {
  return profileInfoCard(inspection, std::nullopt);
}

ProfileInfoCard profileInfoCard(
  const ProfileInspection& inspection,
  const std::optional<NamedProfileRecognition>& recognition
) {
  ProfileInfoCard card;
  card.displayName = profileDisplayName(inspection, recognition);
  card.profileClassLabel = profileClassLabel(inspection.profileClass);
  card.colorSpaceLabel = colorSpaceLabel(inspection.colorSpace);
  card.pcsLabel = pcsLabel(inspection.pcs);
  card.chromaticities = profileChromaticities(inspection);
  card.whitePointLabel = whitePointLabel(card.chromaticities);
  card.transferSummary = profileTransferSummary(inspection);
  return card;
}

std::vector<std::uint8_t> srgbProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL sRGB v1",
    "srgb",
    "SRGB",
    0x04400000,
    { 2026, 8, 11, 0, 0, 0 },
    { 28579, 14582, 913 },
    { 25236, 46981, 6364 },
    { 9377, 3973, 46804 },
    paraTagSrgb(),
    paraTagSrgb(),
    paraTagSrgb(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> srgbLinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL sRGB Linear RGB v1",
    "srgb@linear",
    "SRGL",
    0x02400000,
    { 2026, 8, 15, 0, 0, 0 },
    { 28579, 14582, 913 },
    { 25236, 46981, 6364 },
    { 9377, 3973, 46804 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> rec2020LinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL Rec.2020 Linear RGB v1",
    "rec2020@linear",
    "R20L",
    0x02400000,
    { 2026, 8, 9, 0, 0, 0 },
    { 44134, 18286, -126 },
    { 10855, 44259, 1965 },
    { 8200, 2991, 52254 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> adobeRgbProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL Adobe RGB v1",
    "adobe-rgb",
    "ADBR",
    0x02400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 39959, 20388, 1276 },
    { 13452, 41004, 3990 },
    { 9780, 4144, 48813 },
    curveTagGamma(0x0233),
    curveTagGamma(0x0233),
    curveTagGamma(0x0233),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> adobeRgbLinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL Adobe RGB Linear v1",
    "adobe-rgb@linear",
    "ADBL",
    0x02400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 39959, 20388, 1276 },
    { 13452, 41004, 3990 },
    { 9780, 4144, 48813 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> displayP3ProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL Display P3 v1",
    "display-p3",
    "DP3R",
    0x04400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 33758, 15806, -69 },
    { 19134, 45367, 2745 },
    { 10299, 4363, 51404 },
    paraTagSrgb(),
    paraTagSrgb(),
    paraTagSrgb(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> displayP3LinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL Display P3 Linear v1",
    "display-p3@linear",
    "DP3L",
    0x02400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 33758, 15806, -69 },
    { 19134, 45367, 2745 },
    { 10299, 4363, 51404 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d65ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> dciP3ProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL DCI-P3 v1",
    "dci-p3",
    "DCIP",
    0x02400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 31860, 14855, -52 },
    { 21223, 46552, 2834 },
    { 10108, 4129, 51298 },
    curveTagGamma(0x029a),
    curveTagGamma(0x029a),
    curveTagGamma(0x029a),
    dciToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> dciP3LinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL DCI-P3 Linear v1",
    "dci-p3@linear",
    "DCIL",
    0x02400000,
    { 2026, 8, 24, 0, 0, 0 },
    { 31860, 14855, -52 },
    { 21223, 46552, 2834 },
    { 10108, 4129, 51298 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    dciToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> aces2065LinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL ACES2065-1 Linear AP0 RGB v1",
    "aces2065-1@linear",
    "AP0L",
    0x02400000,
    { 2026, 9, 6, 0, 0, 0 },
    { 64936, 23716, -178 },
    { 802, 47350, 540 },
    { -2547, -5530, 53717 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d60ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> acesAp1LinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL ACEScg Linear AP1 RGB v1",
    "aces-ap1@linear",
    "AP1L",
    0x02400000,
    { 2026, 9, 6, 0, 0, 0 },
    { 45214, 18647, -396 },
    { 9816, 44018, 655 },
    { 8166, 2871, 53815 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    d60ToD50BradfordChad()
  );
  return profile;
}

std::vector<std::uint8_t> rommLinearProfileIcc() {
  static const std::vector<std::uint8_t> profile = makeRgbMatrixIcc(
    "OCL ROMM Linear RGB v1",
    "romm@linear",
    "ROML",
    0x02400000,
    { 2026, 8, 11, 0, 0, 0 },
    { 52276, 18877, 0 },
    { 8860, 46654, 0 },
    { 2054, 6, 54061 },
    curveTagGammaOne(),
    curveTagGammaOne(),
    curveTagGammaOne(),
    identityChad()
  );
  return profile;
}

std::vector<std::uint8_t> usWebCoatedSwopProfileIcc() {
#ifdef OCL_COLORAGENT_PROFILE_DIR
  static const std::vector<std::uint8_t> profile =
    readBinaryFile(std::filesystem::path(OCL_COLORAGENT_PROFILE_DIR) / "us-web-coated-swop.icc");
  return profile;
#else
  throw std::runtime_error("ColorAgent bundled CMYK profile directory is unavailable");
#endif
}

} // namespace ocl::coloragent
