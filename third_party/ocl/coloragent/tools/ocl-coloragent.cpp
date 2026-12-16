#include "ocl/coloragent/coloragent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::uint8_t> readBinaryFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if(!input) {
    throw std::runtime_error("failed to open " + path.string());
  }
  return std::vector<std::uint8_t>(
    std::istreambuf_iterator<char>(input),
    std::istreambuf_iterator<char>()
  );
}

struct TiffField {
  std::uint16_t type = 0;
  std::uint64_t count = 0;
  std::uint64_t offset = 0;
  std::array<std::uint8_t, 8> inlineBytes{};
};

struct TiffImage {
  std::filesystem::path path;
  bool littleEndian = true;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t rowsPerStrip = 0;
  std::vector<std::uint64_t> stripOffsets;
  std::vector<std::uint64_t> stripByteCounts;
  std::vector<std::uint8_t> iccProfile;
};

std::uint16_t readU16(const std::uint8_t* data, bool littleEndian) {
  if(littleEndian) {
    return static_cast<std::uint16_t>(data[0]) |
      static_cast<std::uint16_t>(data[1] << 8);
  }
  return static_cast<std::uint16_t>(data[1]) |
    static_cast<std::uint16_t>(data[0] << 8);
}

std::uint32_t readU32(const std::uint8_t* data, bool littleEndian) {
  if(littleEndian) {
    return static_cast<std::uint32_t>(data[0]) |
      (static_cast<std::uint32_t>(data[1]) << 8) |
      (static_cast<std::uint32_t>(data[2]) << 16) |
      (static_cast<std::uint32_t>(data[3]) << 24);
  }
  return static_cast<std::uint32_t>(data[3]) |
    (static_cast<std::uint32_t>(data[2]) << 8) |
    (static_cast<std::uint32_t>(data[1]) << 16) |
    (static_cast<std::uint32_t>(data[0]) << 24);
}

std::uint64_t readU64(const std::uint8_t* data, bool littleEndian) {
  if(littleEndian) {
    std::uint64_t value = 0;
    for(int index = 7; index >= 0; --index) {
      value = (value << 8) | data[index];
    }
    return value;
  }
  std::uint64_t value = 0;
  for(int index = 0; index < 8; ++index) {
    value = (value << 8) | data[index];
  }
  return value;
}

std::vector<std::uint8_t> readFileRange(std::ifstream& input, std::uint64_t offset, std::uint64_t size) {
  if(size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("TIFF range is too large to read");
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if(static_cast<std::size_t>(input.gcount()) != bytes.size()) {
    throw std::runtime_error("failed to read TIFF byte range");
  }
  return bytes;
}

std::uint64_t tiffTypeSize(std::uint16_t type) {
  switch(type) {
    case 1:
    case 2:
    case 6:
    case 7:
      return 1;
    case 3:
    case 8:
      return 2;
    case 4:
    case 9:
    case 11:
      return 4;
    case 5:
    case 10:
    case 12:
    case 16:
    case 17:
    case 18:
      return 8;
    default:
      throw std::runtime_error("unsupported TIFF field type " + std::to_string(type));
  }
}

std::vector<std::uint8_t> tiffFieldBytes(std::ifstream& input, const TiffField& field, bool littleEndian, std::uint64_t valueSize) {
  const std::uint64_t byteCount = tiffTypeSize(field.type) * field.count;
  if(byteCount <= valueSize) {
    return std::vector<std::uint8_t>(field.inlineBytes.begin(), field.inlineBytes.begin() + static_cast<std::ptrdiff_t>(byteCount));
  }
  return readFileRange(input, field.offset, byteCount);
}

std::uint64_t tiffScalar(const std::vector<std::uint8_t>& bytes, std::uint16_t type, std::size_t index, bool littleEndian) {
  const std::uint64_t stride = tiffTypeSize(type);
  const std::uint8_t* data = bytes.data() + index * stride;
  switch(type) {
    case 1:
    case 7:
      return data[0];
    case 3:
      return readU16(data, littleEndian);
    case 4:
      return readU32(data, littleEndian);
    case 16:
    case 18:
      return readU64(data, littleEndian);
    default:
      throw std::runtime_error("unsupported integer TIFF field type " + std::to_string(type));
  }
}

std::vector<std::uint64_t> tiffIntegerValues(std::ifstream& input, const TiffField& field, bool littleEndian, std::uint64_t valueSize) {
  const std::vector<std::uint8_t> bytes = tiffFieldBytes(input, field, littleEndian, valueSize);
  std::vector<std::uint64_t> values;
  values.reserve(static_cast<std::size_t>(field.count));
  for(std::uint64_t index = 0; index < field.count; ++index) {
    values.push_back(tiffScalar(bytes, field.type, static_cast<std::size_t>(index), littleEndian));
  }
  return values;
}

TiffImage readCaptureOneTiff(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if(!input) {
    throw std::runtime_error("failed to open TIFF " + path.string());
  }
  const std::vector<std::uint8_t> header = readFileRange(input, 0, 16);
  bool littleEndian = false;
  if(header[0] == 'I' && header[1] == 'I') {
    littleEndian = true;
  } else if(header[0] == 'M' && header[1] == 'M') {
    littleEndian = false;
  } else {
    throw std::runtime_error("unsupported TIFF byte order in " + path.string());
  }

  const std::uint16_t magic = readU16(header.data() + 2, littleEndian);
  std::uint64_t ifdOffset = 0;
  std::uint64_t entryCountSize = 0;
  std::uint64_t entrySize = 0;
  std::uint64_t valueSize = 0;
  if(magic == 42) {
    ifdOffset = readU32(header.data() + 4, littleEndian);
    entryCountSize = 2;
    entrySize = 12;
    valueSize = 4;
  } else if(magic == 43) {
    if(readU16(header.data() + 4, littleEndian) != 8) {
      throw std::runtime_error("unsupported BigTIFF offset size in " + path.string());
    }
    ifdOffset = readU64(header.data() + 8, littleEndian);
    entryCountSize = 8;
    entrySize = 20;
    valueSize = 8;
  } else {
    throw std::runtime_error("unsupported TIFF magic in " + path.string());
  }

  const std::vector<std::uint8_t> countBytes = readFileRange(input, ifdOffset, entryCountSize);
  const std::uint64_t entryCount = magic == 42
    ? readU16(countBytes.data(), littleEndian)
    : readU64(countBytes.data(), littleEndian);
  std::map<std::uint16_t, TiffField> fields;
  for(std::uint64_t index = 0; index < entryCount; ++index) {
    const std::vector<std::uint8_t> entry = readFileRange(input, ifdOffset + entryCountSize + index * entrySize, entrySize);
    TiffField field;
    const std::uint16_t tag = readU16(entry.data(), littleEndian);
    field.type = readU16(entry.data() + 2, littleEndian);
    field.count = magic == 42
      ? readU32(entry.data() + 4, littleEndian)
      : readU64(entry.data() + 4, littleEndian);
    if(magic == 42) {
      std::copy(entry.begin() + 8, entry.begin() + 12, field.inlineBytes.begin());
      field.offset = readU32(entry.data() + 8, littleEndian);
    } else {
      std::copy(entry.begin() + 12, entry.begin() + 20, field.inlineBytes.begin());
      field.offset = readU64(entry.data() + 12, littleEndian);
    }
    fields[tag] = field;
  }

  auto requireField = [&](std::uint16_t tag) -> const TiffField& {
    const auto it = fields.find(tag);
    if(it == fields.end()) {
      throw std::runtime_error("TIFF missing required tag " + std::to_string(tag) + ": " + path.string());
    }
    return it->second;
  };
  auto scalar = [&](std::uint16_t tag) -> std::uint64_t {
    const TiffField& field = requireField(tag);
    return tiffIntegerValues(input, field, littleEndian, valueSize).front();
  };

  const std::uint64_t compression = scalar(259);
  const std::uint64_t photometric = scalar(262);
  const std::uint64_t samplesPerPixel = scalar(277);
  const std::uint64_t planar = scalar(284);
  const std::vector<std::uint64_t> bitsPerSample =
    tiffIntegerValues(input, requireField(258), littleEndian, valueSize);
  if(compression != 1 || photometric != 2 || samplesPerPixel != 3 || planar != 1 ||
      bitsPerSample.size() != 3 || bitsPerSample[0] != 16 || bitsPerSample[1] != 16 || bitsPerSample[2] != 16) {
    throw std::runtime_error("unsupported TIFF sample layout in " + path.string());
  }

  TiffImage image;
  image.path = path;
  image.littleEndian = littleEndian;
  image.width = static_cast<std::uint32_t>(scalar(256));
  image.height = static_cast<std::uint32_t>(scalar(257));
  image.rowsPerStrip = static_cast<std::uint32_t>(scalar(278));
  for(const std::uint64_t value : tiffIntegerValues(input, requireField(273), littleEndian, valueSize)) {
    image.stripOffsets.push_back(value);
  }
  for(const std::uint64_t value : tiffIntegerValues(input, requireField(279), littleEndian, valueSize)) {
    image.stripByteCounts.push_back(value);
  }
  if(image.stripOffsets.size() != image.stripByteCounts.size() || image.stripOffsets.empty()) {
    throw std::runtime_error("invalid TIFF strip layout in " + path.string());
  }
  image.iccProfile = tiffFieldBytes(input, requireField(34675), littleEndian, valueSize);
  return image;
}

std::uint16_t readTiffU16(const std::vector<std::uint8_t>& bytes, std::size_t offset, bool littleEndian) {
  return readU16(bytes.data() + offset, littleEndian);
}

void appendU16Le(std::vector<std::uint8_t>& output, std::uint16_t value) {
  output.push_back(static_cast<std::uint8_t>(value & 0xffu));
  output.push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
}

std::vector<std::uint8_t> sampleTiffGrid(const TiffImage& image, std::uint32_t gridWidth, std::uint32_t gridHeight) {
  if(gridWidth < 2 || gridHeight < 2) {
    throw std::runtime_error("sample grid must be at least 2x2");
  }
  std::ifstream input(image.path, std::ios::binary);
  if(!input) {
    throw std::runtime_error("failed to reopen TIFF " + image.path.string());
  }
  std::vector<std::uint8_t> output;
  output.reserve(static_cast<std::size_t>(gridWidth) * gridHeight * 6);
  std::uint64_t cachedStrip = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::uint8_t> stripBytes;
  const std::uint64_t rowBytes = static_cast<std::uint64_t>(image.width) * 6;
  for(std::uint32_t gy = 0; gy < gridHeight; ++gy) {
    const std::uint32_t y = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(gy) * (image.height - 1)) / (gridHeight - 1)
    );
    const std::uint64_t strip = y / image.rowsPerStrip;
    if(strip >= image.stripOffsets.size()) {
      throw std::runtime_error("sampled row references missing TIFF strip");
    }
    if(strip != cachedStrip) {
      stripBytes = readFileRange(input, image.stripOffsets[strip], image.stripByteCounts[strip]);
      cachedStrip = strip;
    }
    const std::uint32_t stripY = y - static_cast<std::uint32_t>(strip * image.rowsPerStrip);
    for(std::uint32_t gx = 0; gx < gridWidth; ++gx) {
      const std::uint32_t x = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(gx) * (image.width - 1)) / (gridWidth - 1)
      );
      const std::uint64_t offset = static_cast<std::uint64_t>(stripY) * rowBytes +
        static_cast<std::uint64_t>(x) * 6;
      if(offset + 6 > stripBytes.size()) {
        throw std::runtime_error("sampled pixel falls outside TIFF strip");
      }
      appendU16Le(output, readTiffU16(stripBytes, static_cast<std::size_t>(offset), image.littleEndian));
      appendU16Le(output, readTiffU16(stripBytes, static_cast<std::size_t>(offset + 2), image.littleEndian));
      appendU16Le(output, readTiffU16(stripBytes, static_cast<std::size_t>(offset + 4), image.littleEndian));
    }
  }
  return output;
}

const char* profileValidationStatusName(ocl::coloragent::ProfileValidationStatus status) {
  switch(status) {
    case ocl::coloragent::ProfileValidationStatus::valid:
      return "valid";
    case ocl::coloragent::ProfileValidationStatus::normalized:
      return "normalized";
    case ocl::coloragent::ProfileValidationStatus::invalid:
      return "invalid";
    case ocl::coloragent::ProfileValidationStatus::unsupportedProfileModel:
      return "unsupported-profile-model";
  }
  return "unknown";
}

const char* toneCurveName(ocl::coloragent::ToneCurveKind kind) {
  switch(kind) {
    case ocl::coloragent::ToneCurveKind::identity:
      return "identity";
    case ocl::coloragent::ToneCurveKind::gamma:
      return "gamma";
    case ocl::coloragent::ToneCurveKind::table:
      return "table";
    case ocl::coloragent::ToneCurveKind::parametric:
      return "parametric";
  }
  return "unknown";
}

const char* channelLayoutName(ocl::coloragent::ChannelLayout layout) {
  switch(layout) {
    case ocl::coloragent::ChannelLayout::gray:
      return "gray";
    case ocl::coloragent::ChannelLayout::rgb:
      return "rgb";
    case ocl::coloragent::ChannelLayout::rgba:
      return "rgba";
  }
  return "unknown";
}

const char* sampleStorageName(ocl::coloragent::SampleStorage storage) {
  switch(storage) {
    case ocl::coloragent::SampleStorage::u8:
      return "u8";
    case ocl::coloragent::SampleStorage::u16le:
      return "u16le";
    case ocl::coloragent::SampleStorage::f32:
      return "f32";
    case ocl::coloragent::SampleStorage::f64:
      return "f64";
  }
  return "unknown";
}

const char* transferEncodingName(ocl::coloragent::TransferEncoding encoding) {
  switch(encoding) {
    case ocl::coloragent::TransferEncoding::linear:
      return "linear";
    case ocl::coloragent::TransferEncoding::profileEncoded:
      return "profile-encoded";
  }
  return "unknown";
}

const char* transformProgramKindName(ocl::coloragent::TransformProgramKind kind) {
  switch(kind) {
    case ocl::coloragent::TransformProgramKind::matrixShaperGray:
      return "matrix-shaper-gray";
    case ocl::coloragent::TransformProgramKind::matrixShaperRgb:
      return "matrix-shaper-rgb";
    case ocl::coloragent::TransformProgramKind::lutRgb:
      return "lut-rgb";
  }
  return "unknown";
}

const char* transformProgramOperationKindName(ocl::coloragent::TransformProgramOperationKind kind) {
  switch(kind) {
    case ocl::coloragent::TransformProgramOperationKind::inputTransferCurves:
      return "input-transfer-curves";
    case ocl::coloragent::TransformProgramOperationKind::grayToRgbNeutral:
      return "gray-to-rgb-neutral";
    case ocl::coloragent::TransformProgramOperationKind::sourceToPcsD50Matrix:
      return "source-to-pcs-d50-matrix";
    case ocl::coloragent::TransformProgramOperationKind::pcsD50ToDestinationMatrix:
      return "pcs-d50-to-destination-matrix";
    case ocl::coloragent::TransformProgramOperationKind::destinationToDisplaySrgbMatrix:
      return "destination-to-display-srgb-matrix";
    case ocl::coloragent::TransformProgramOperationKind::outputEncoding:
      return "output-encoding";
    case ocl::coloragent::TransformProgramOperationKind::lutClut:
      return "lut-clut";
  }
  return "unknown";
}

std::size_t parametricCurveParameterCount(std::uint32_t functionType) {
  switch(functionType) {
    case 0: return 1;
    case 1: return 3;
    case 2: return 4;
    case 3: return 5;
    case 4: return 7;
    default: return 0;
  }
}

std::string jsonString(std::string_view value) {
  std::string out = "\"";
  for(const char c : value) {
    switch(c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
        break;
    }
  }
  out += "\"";
  return out;
}

std::string jsonDouble(double value) {
  if(std::abs(value) < 0.0000000000005) {
    value = 0.0;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(12) << value;
  return out.str();
}

void printDiagnostics(const std::vector<ocl::coloragent::Diagnostic>& diagnostics) {
  for(const auto& diagnostic : diagnostics) {
    std::cout << "diagnostic " << diagnostic.offset << " " << diagnostic.message << '\n';
  }
}

void printToneCurve(const char* name, const std::optional<ocl::coloragent::ToneCurveInfo>& curve) {
  if(!curve) {
    std::cout << name << " none\n";
    return;
  }
  std::cout << name << " " << toneCurveName(curve->kind);
  if(curve->kind == ocl::coloragent::ToneCurveKind::gamma) {
    std::cout << " gamma=" << curve->gamma;
  } else if(curve->kind == ocl::coloragent::ToneCurveKind::table) {
    std::cout << " entries=" << curve->tableEntryCount;
  } else if(curve->kind == ocl::coloragent::ToneCurveKind::parametric) {
    std::cout << " function=" << curve->functionType;
  }
  std::cout << '\n';
}

void printChromaticity(const char* name, const std::optional<ocl::coloragent::XyChromaticity>& value) {
  if(!value) {
    return;
  }
  std::cout << name << " x=" << jsonDouble(value->x) << " y=" << jsonDouble(value->y) << '\n';
}

void printUsage() {
  std::cerr
    << "usage:\n"
    << "  ocl-coloragent version\n"
    << "  ocl-coloragent profile validate <icc>\n"
    << "  ocl-coloragent profile normalize <icc>\n"
    << "  ocl-coloragent profile inspect <icc>\n"
    << "  ocl-coloragent profile gamut <icc> [--space XYZ|xyY|Lab|Luv] [--grid N] [--messagepack]\n"
    << "  ocl-coloragent transform reference-fixtures <profile-dir>\n"
    << "  ocl-coloragent transform colorspace-sampled-fixtures <fixtures-dir>\n";
}

int validateProfile(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = readBinaryFile(path);
  const auto parsed = ocl::coloragent::parseProfile(std::span<const std::uint8_t>(bytes));
  const bool valid = parsed.parsed();
  const bool normalized = valid && parsed.normalizedBytes != bytes;
  const bool profileModelSupported = valid &&
    parsed.status != ocl::coloragent::ProfileValidationStatus::unsupportedProfileModel;
  std::cout << "valid " << (valid ? "yes" : "no") << '\n';
  std::cout << "status " << profileValidationStatusName(parsed.status) << '\n';
  std::cout << "normalized " << (normalized ? "yes" : "no") << '\n';
  std::cout << "inspectable " << (valid ? "yes" : "no") << '\n';
  std::cout << "profile-model-supported " << (profileModelSupported ? "yes" : "no") << '\n';
  std::cout << "ocl-identity " << (!parsed.identity.empty() ? "yes" : "no") << '\n';
  if(!parsed.identity.empty()) {
    std::cout << "identity " << parsed.identity << '\n';
  }
  if(parsed.declaredSize != 0) {
    std::cout << "declared-size " << parsed.declaredSize << '\n';
  }
  std::cout << "normalized-bytes " << parsed.normalizedBytes.size() << '\n';
  printDiagnostics(parsed.diagnostics);
  return valid ? 0 : 2;
}

int normalizeProfile(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = readBinaryFile(path);
  const auto validated = ocl::coloragent::validateAndNormalizeProfile(std::span<const std::uint8_t>(bytes));
  std::cout << "status " << profileValidationStatusName(validated.status) << '\n';
  if(!validated.identity.empty()) {
    std::cout << "identity " << validated.identity << '\n';
  }
  std::cout << "bytes " << validated.normalizedBytes.size() << '\n';
  printDiagnostics(validated.diagnostics);
  return validated.valid() ? 0 : 2;
}

int inspectProfile(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = readBinaryFile(path);
  const auto parsed = ocl::coloragent::parseProfile(std::span<const std::uint8_t>(bytes));
  std::cout << "status " << profileValidationStatusName(parsed.status) << '\n';
  if(!parsed.parsed()) {
    printDiagnostics(parsed.diagnostics);
    return 2;
  }

  const auto inspection = ocl::coloragent::inspectParsedProfile(parsed);
  const auto recognition = ocl::coloragent::recognizeProfile(inspection);
  const auto card = ocl::coloragent::profileInfoCard(inspection, recognition);
  std::cout << "identity " << inspection.identity << '\n';
  std::cout << "declared-size " << parsed.declaredSize << '\n';
  std::cout << "version-raw 0x" << std::hex << inspection.versionRaw << std::dec << '\n';
  std::cout << "profile-class " << inspection.profileClass << '\n';
  std::cout << "color-space " << inspection.colorSpace << '\n';
  std::cout << "pcs " << inspection.pcs << '\n';
  if(inspection.description) {
    std::cout << "description " << *inspection.description << '\n';
  }
  std::cout << "display-name " << card.displayName << '\n';
  std::cout << "profile-class-label " << card.profileClassLabel << '\n';
  std::cout << "color-space-label " << card.colorSpaceLabel << '\n';
  std::cout << "pcs-label " << card.pcsLabel << '\n';
  if(!card.whitePointLabel.empty()) {
    std::cout << "white-point " << card.whitePointLabel << '\n';
  }
  if(!card.transferSummary.empty()) {
    std::cout << "transfer-summary " << card.transferSummary << '\n';
  }
  if(recognition) {
    std::cout << "recognized-token " << recognition->token << '\n';
    std::cout << "recognized-exact " << (recognition->exactManifestMatch ? "yes" : "no") << '\n';
    std::cout << "recognized-structural " << (recognition->structuralMatch ? "yes" : "no") << '\n';
  }
  std::cout << "rgb " << (inspection.isRgb ? "yes" : "no") << '\n';
  std::cout << "gray " << (inspection.isGray ? "yes" : "no") << '\n';
  std::cout << "matrix-rgb " << (inspection.hasMatrixRgb ? "yes" : "no") << '\n';
  std::cout << "shared-rgb-trc " << (inspection.hasSharedRgbTrc ? "yes" : "no") << '\n';
  std::cout << "tags " << inspection.tags.size() << '\n';
  printChromaticity("red-xy", card.chromaticities.red);
  printChromaticity("green-xy", card.chromaticities.green);
  printChromaticity("blue-xy", card.chromaticities.blue);
  printChromaticity("white-xy", card.chromaticities.white);
  printToneCurve("red-trc", inspection.redToneCurve);
  printToneCurve("green-trc", inspection.greenToneCurve);
  printToneCurve("blue-trc", inspection.blueToneCurve);
  printToneCurve("gray-trc", inspection.grayToneCurve);
  printDiagnostics(parsed.diagnostics);
  return 0;
}

const char* gamutCoordinateSpaceName(ocl::coloragent::ProfileGamutCoordinateSpace value) {
  switch(value) {
    case ocl::coloragent::ProfileGamutCoordinateSpace::xyz: return "XYZ";
    case ocl::coloragent::ProfileGamutCoordinateSpace::xyy: return "xyY";
    case ocl::coloragent::ProfileGamutCoordinateSpace::lab: return "Lab";
    case ocl::coloragent::ProfileGamutCoordinateSpace::luv: return "Luv";
    case ocl::coloragent::ProfileGamutCoordinateSpace::yuv: return "Yuv";
  }
  return "unknown";
}

ocl::coloragent::ProfileGamutCoordinateSpace parseGamutCoordinateSpace(const std::string& value) {
  if(value == "XYZ" || value == "xyz") {
    return ocl::coloragent::ProfileGamutCoordinateSpace::xyz;
  }
  if(value == "xyY" || value == "XYY" || value == "xyy") {
    return ocl::coloragent::ProfileGamutCoordinateSpace::xyy;
  }
  if(value == "Lab" || value == "LAB" || value == "lab") {
    return ocl::coloragent::ProfileGamutCoordinateSpace::lab;
  }
  if(value == "Luv" || value == "LUV" || value == "luv") {
    return ocl::coloragent::ProfileGamutCoordinateSpace::luv;
  }
  if(value == "Yuv" || value == "YUV" || value == "yuv") {
    return ocl::coloragent::ProfileGamutCoordinateSpace::yuv;
  }
  throw std::runtime_error("unknown gamut coordinate space: " + value);
}

std::uint32_t parseU32Option(const std::string& value, const char* name) {
  std::size_t consumed = 0;
  const unsigned long parsed = std::stoul(value, &consumed, 10);
  if(consumed != value.size() || parsed > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error(std::string("invalid ") + name + ": " + value);
  }
  return static_cast<std::uint32_t>(parsed);
}

class MessagePackWriter {
public:
  explicit MessagePackWriter(std::ostream& output) : output_(output) {
  }

  void writeMap(std::size_t size) {
    if(size <= 15) {
      writeByte(0x80u | static_cast<std::uint8_t>(size));
      return;
    }
    writeSizedHeader(0xde, 0xdf, size);
  }

  void writeArray(std::size_t size) {
    if(size <= 15) {
      writeByte(0x90u | static_cast<std::uint8_t>(size));
      return;
    }
    writeSizedHeader(0xdc, 0xdd, size);
  }

  void writeString(std::string_view value) {
    if(value.size() <= 31) {
      writeByte(0xa0u | static_cast<std::uint8_t>(value.size()));
    } else if(value.size() <= std::numeric_limits<std::uint8_t>::max()) {
      writeByte(0xd9);
      writeByte(static_cast<std::uint8_t>(value.size()));
    } else if(value.size() <= std::numeric_limits<std::uint16_t>::max()) {
      writeByte(0xda);
      writeBigEndian(static_cast<std::uint16_t>(value.size()));
    } else {
      writeByte(0xdb);
      writeBigEndian(static_cast<std::uint32_t>(value.size()));
    }
    output_.write(value.data(), static_cast<std::streamsize>(value.size()));
  }

  void writeUInt(std::uint64_t value) {
    if(value <= 0x7f) {
      writeByte(static_cast<std::uint8_t>(value));
    } else if(value <= std::numeric_limits<std::uint8_t>::max()) {
      writeByte(0xcc);
      writeByte(static_cast<std::uint8_t>(value));
    } else if(value <= std::numeric_limits<std::uint16_t>::max()) {
      writeByte(0xcd);
      writeBigEndian(static_cast<std::uint16_t>(value));
    } else if(value <= std::numeric_limits<std::uint32_t>::max()) {
      writeByte(0xce);
      writeBigEndian(static_cast<std::uint32_t>(value));
    } else {
      writeByte(0xcf);
      writeBigEndian(value);
    }
  }

  void writeDouble(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    writeByte(0xcb);
    writeBigEndian(bits);
  }

  void writeNil() {
    writeByte(0xc0);
  }

private:
  template<typename T>
  void writeBigEndian(T value) {
    for(int shift = static_cast<int>(sizeof(T) * 8 - 8); shift >= 0; shift -= 8) {
      writeByte(static_cast<std::uint8_t>((value >> shift) & 0xffu));
    }
  }

  void writeSizedHeader(std::uint8_t mediumHeader, std::uint8_t largeHeader, std::size_t size) {
    if(size <= std::numeric_limits<std::uint16_t>::max()) {
      writeByte(mediumHeader);
      writeBigEndian(static_cast<std::uint16_t>(size));
      return;
    }
    if(size > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("MessagePack payload container is too large");
    }
    writeByte(largeHeader);
    writeBigEndian(static_cast<std::uint32_t>(size));
  }

  void writeByte(std::uint8_t value) {
    const char byte = static_cast<char>(value);
    output_.write(&byte, 1);
  }

  std::ostream& output_;
};

void writeMessagePackVertex(MessagePackWriter& writer, const ocl::coloragent::ProfileGamutVertex& value) {
  writer.writeMap(3);
  writer.writeString("position");
  writer.writeArray(3);
  writer.writeDouble(value.x);
  writer.writeDouble(value.y);
  writer.writeDouble(value.z);
  writer.writeString("source_rgb");
  writer.writeArray(3);
  writer.writeDouble(value.sourceR);
  writer.writeDouble(value.sourceG);
  writer.writeDouble(value.sourceB);
  writer.writeString("display_rgb");
  writer.writeArray(3);
  writer.writeDouble(value.displayR);
  writer.writeDouble(value.displayG);
  writer.writeDouble(value.displayB);
}

void writeMessagePackPosition(MessagePackWriter& writer, const ocl::coloragent::ProfileGamutVertex& value) {
  writer.writeArray(3);
  writer.writeDouble(value.x);
  writer.writeDouble(value.y);
  writer.writeDouble(value.z);
}

void writeMessagePackChromaticity(
  MessagePackWriter& writer,
  const std::optional<ocl::coloragent::XyChromaticity>& value
) {
  if(!value) {
    writer.writeNil();
    return;
  }
  writer.writeArray(2);
  writer.writeDouble(value->x);
  writer.writeDouble(value->y);
}

void writeProfileGamutMessagePack(
  std::ostream& output,
  const ocl::coloragent::ProfileGamutMesh& mesh
) {
  MessagePackWriter writer(output);
  writer.writeMap(11);
  writer.writeString("schema");
  writer.writeString("coloragent-profile-gamut-mesh@0");
  writer.writeString("identity");
  writer.writeString(mesh.identity);
  writer.writeString("coordinate_space");
  writer.writeString(gamutCoordinateSpaceName(mesh.coordinateSpace));
  writer.writeString("grid_points_per_axis");
  writer.writeUInt(mesh.gridPointsPerAxis);
  writer.writeString("bounds");
  writer.writeMap(2);
  writer.writeString("minimum");
  writeMessagePackPosition(writer, mesh.bounds.minimum);
  writer.writeString("maximum");
  writeMessagePackPosition(writer, mesh.bounds.maximum);
  writer.writeString("chromaticities");
  writer.writeMap(4);
  writer.writeString("red");
  writeMessagePackChromaticity(writer, mesh.chromaticities.red);
  writer.writeString("green");
  writeMessagePackChromaticity(writer, mesh.chromaticities.green);
  writer.writeString("blue");
  writeMessagePackChromaticity(writer, mesh.chromaticities.blue);
  writer.writeString("white");
  writeMessagePackChromaticity(writer, mesh.chromaticities.white);
  writer.writeString("vertices");
  writer.writeArray(mesh.vertices.size());
  for(const auto& vertex : mesh.vertices) {
    writeMessagePackVertex(writer, vertex);
  }
  writer.writeString("triangles");
  writer.writeArray(mesh.triangles.size());
  for(const auto& triangle : mesh.triangles) {
    writer.writeArray(3);
    writer.writeUInt(triangle.a);
    writer.writeUInt(triangle.b);
    writer.writeUInt(triangle.c);
  }
  writer.writeString("outline_segments");
  writer.writeArray(mesh.outlineSegments.size());
  for(const auto& segment : mesh.outlineSegments) {
    writer.writeArray(2);
    writer.writeUInt(segment.a);
    writer.writeUInt(segment.b);
  }
  writer.writeString("counts");
  writer.writeMap(3);
  writer.writeString("vertices");
  writer.writeUInt(mesh.vertices.size());
  writer.writeString("triangles");
  writer.writeUInt(mesh.triangles.size());
  writer.writeString("outline_segments");
  writer.writeUInt(mesh.outlineSegments.size());
}

int gamutProfile(const std::filesystem::path& path, int argc, char* argv[]) {
  ocl::coloragent::ProfileGamutOptions options;
  bool messagePack = false;
  for(int index = 4; index < argc; ++index) {
    const std::string argument = argv[index];
    if(argument == "--space" && index + 1 < argc) {
      options.coordinateSpace = parseGamutCoordinateSpace(argv[++index]);
      continue;
    }
    if(argument == "--grid" && index + 1 < argc) {
      options.gridPointsPerAxis = parseU32Option(argv[++index], "grid");
      continue;
    }
    if(argument == "--messagepack") {
      messagePack = true;
      continue;
    }
    throw std::runtime_error("unknown profile gamut option: " + argument);
  }

  const std::vector<std::uint8_t> bytes = readBinaryFile(path);
  ocl::coloragent::ProfileGamutMesh mesh;
  const ocl::coloragent::IccProfileStatus status = ocl::coloragent::buildProfileGamutMesh(
    std::span<const std::uint8_t>(bytes),
    options,
    mesh
  );
  if(!status.ok()) {
    if(messagePack) {
      std::cerr << "status " << ocl::coloragent::iccProfileStatusMessage(status.code) << '\n';
      return 2;
    }
    std::cout << "status " << ocl::coloragent::iccProfileStatusMessage(status.code) << '\n';
    return 2;
  }
  if(messagePack) {
    writeProfileGamutMessagePack(std::cout, mesh);
    return 0;
  }
  std::cout << "status " << ocl::coloragent::iccProfileStatusMessage(status.code) << '\n';
  std::cout << "identity " << mesh.identity << '\n';
  std::cout << "coordinate-space " << gamutCoordinateSpaceName(mesh.coordinateSpace) << '\n';
  std::cout << "grid-points-per-axis " << mesh.gridPointsPerAxis << '\n';
  std::cout << "vertices " << mesh.vertices.size() << '\n';
  std::cout << "triangles " << mesh.triangles.size() << '\n';
  std::cout << "outline-segments " << mesh.outlineSegments.size() << '\n';
  std::cout
    << "bounds-min"
    << " x=" << jsonDouble(mesh.bounds.minimum.x)
    << " y=" << jsonDouble(mesh.bounds.minimum.y)
    << " z=" << jsonDouble(mesh.bounds.minimum.z)
    << '\n';
  std::cout
    << "bounds-max"
    << " x=" << jsonDouble(mesh.bounds.maximum.x)
    << " y=" << jsonDouble(mesh.bounds.maximum.y)
    << " z=" << jsonDouble(mesh.bounds.maximum.z)
    << '\n';
  printChromaticity("red-xy", mesh.chromaticities.red);
  printChromaticity("green-xy", mesh.chromaticities.green);
  printChromaticity("blue-xy", mesh.chromaticities.blue);
  printChromaticity("white-xy", mesh.chromaticities.white);
  for(std::size_t index = 0; index < mesh.vertices.size(); ++index) {
    const auto& vertex = mesh.vertices[index];
    std::cout
      << "vertex " << index
      << " x=" << jsonDouble(vertex.x)
      << " y=" << jsonDouble(vertex.y)
      << " z=" << jsonDouble(vertex.z)
      << '\n';
  }
  for(std::size_t index = 0; index < mesh.triangles.size(); ++index) {
    const auto& triangle = mesh.triangles[index];
    std::cout
      << "triangle " << index
      << " a=" << triangle.a
      << " b=" << triangle.b
      << " c=" << triangle.c
      << '\n';
  }
  for(std::size_t index = 0; index < mesh.outlineSegments.size(); ++index) {
    const auto& segment = mesh.outlineSegments[index];
    std::cout
      << "outline-segment " << index
      << " a=" << segment.a
      << " b=" << segment.b
      << '\n';
  }
  return 0;
}

ocl::coloragent::ColorFrameFormat rgbU8Format(std::uint32_t width, std::uint32_t height) {
  ocl::coloragent::ColorFrameFormat format;
  format.width = width;
  format.height = height;
  format.bitDepth = 8;
  format.sampleStorage = ocl::coloragent::SampleStorage::u8;
  format.bands = { "R", "G", "B" };
  return format;
}

ocl::coloragent::ColorFrameFormat rgbU16LeFormat(std::uint32_t width, std::uint32_t height) {
  ocl::coloragent::ColorFrameFormat format;
  format.width = width;
  format.height = height;
  format.bitDepth = 16;
  format.sampleStorage = ocl::coloragent::SampleStorage::u16le;
  format.bands = { "R", "G", "B" };
  return format;
}

ocl::coloragent::ColorTransformPlan compileReferenceTransform(
  const std::vector<std::uint8_t>& srgb,
  ocl::coloragent::DestinationSpec destination
) {
  ocl::coloragent::SourceProfile sourceProfile;
  sourceProfile.iccProfile = srgb;
  ocl::coloragent::TransformOptions options;
  options.destination = std::move(destination);
  options.renderingIntent = ocl::coloragent::RenderingIntent::relativeColorimetric;
  options.blackPointCompensation = false;
  ocl::coloragent::ColorTransformPlan plan =
    ocl::coloragent::compileColorTransform(rgbU8Format(1, 1), sourceProfile, options);
  if(!plan.transformProgram) {
    throw std::runtime_error("reference transform did not compile: " + plan.reason);
  }
  return plan;
}

ocl::coloragent::ColorTransformPlan compileSampledTransform(
  const std::vector<std::uint8_t>& icc,
  const ocl::coloragent::ColorFrameFormat& format,
  ocl::coloragent::DestinationSpec destination
) {
  ocl::coloragent::SourceProfile sourceProfile;
  sourceProfile.iccProfile = icc;
  ocl::coloragent::TransformOptions options;
  options.destination = std::move(destination);
  options.renderingIntent = ocl::coloragent::RenderingIntent::relativeColorimetric;
  options.blackPointCompensation = false;
  ocl::coloragent::ColorTransformPlan plan =
    ocl::coloragent::compileColorTransform(format, sourceProfile, options);
  if(!plan.transformProgram) {
    throw std::runtime_error("sampled transform did not compile: " + plan.reason);
  }
  return plan;
}

ocl::coloragent::BufferView rgbU8SourceView(
  const std::vector<std::uint8_t>& bytes,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t pixelStride,
  std::size_t rowStride
) {
  ocl::coloragent::BufferView view;
  view.data = const_cast<std::uint8_t*>(bytes.data());
  view.byteLength = bytes.size();
  view.pixelStride = pixelStride;
  view.rowStride = rowStride;
  view.width = width;
  view.height = height;
  view.format.width = width;
  view.format.height = height;
  view.format.bitDepth = 8;
  view.format.sampleStorage = ocl::coloragent::SampleStorage::u8;
  view.format.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  return view;
}

ocl::coloragent::BufferView rgbU16LeSourceView(
  const std::vector<std::uint8_t>& bytes,
  std::uint32_t width,
  std::uint32_t height
) {
  ocl::coloragent::BufferView view;
  view.data = const_cast<std::uint8_t*>(bytes.data());
  view.byteLength = bytes.size();
  view.pixelStride = 6;
  view.rowStride = static_cast<std::size_t>(width) * 6;
  view.width = width;
  view.height = height;
  view.format.width = width;
  view.format.height = height;
  view.format.bitDepth = 16;
  view.format.sampleStorage = ocl::coloragent::SampleStorage::u16le;
  view.format.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  return view;
}

std::vector<double> executeReferenceF64(
  const ocl::coloragent::TransformProgram& program,
  ocl::coloragent::BufferView source,
  std::uint32_t width,
  std::uint32_t height
) {
  std::vector<double> output(static_cast<std::size_t>(width) * height * 3);
  ocl::coloragent::BufferView destination;
  destination.data = output.data();
  destination.byteLength = output.size() * sizeof(double);
  destination.pixelStride = 3 * sizeof(double);
  destination.rowStride = static_cast<std::size_t>(width) * 3 * sizeof(double);
  destination.width = width;
  destination.height = height;
  destination.format.width = width;
  destination.format.height = height;
  destination.format.bitDepth = 64;
  destination.format.sampleStorage = ocl::coloragent::SampleStorage::f64;
  destination.format.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  const ocl::coloragent::ExecutionResult result =
    ocl::coloragent::executeTransformProgram(program, source, destination);
  if(!result.ok()) {
    throw std::runtime_error("reference f64 execution failed: " + result.reason);
  }
  return output;
}

std::vector<std::uint8_t> executeReferenceRgbU8(
  const ocl::coloragent::TransformProgram& program,
  ocl::coloragent::BufferView source,
  std::uint32_t width,
  std::uint32_t height
) {
  std::vector<std::uint8_t> output(static_cast<std::size_t>(width) * height * 3);
  ocl::coloragent::BufferView destination;
  destination.data = output.data();
  destination.byteLength = output.size();
  destination.pixelStride = 3;
  destination.rowStride = static_cast<std::size_t>(width) * 3;
  destination.width = width;
  destination.height = height;
  destination.format.width = width;
  destination.format.height = height;
  destination.format.bitDepth = 8;
  destination.format.sampleStorage = ocl::coloragent::SampleStorage::u8;
  destination.format.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  const ocl::coloragent::ExecutionResult result =
    ocl::coloragent::executeTransformProgram(program, source, destination);
  if(!result.ok()) {
    throw std::runtime_error("reference RGB/u8 execution failed: " + result.reason);
  }
  return output;
}

void printByteArray(const std::vector<std::uint8_t>& values) {
  for(std::size_t index = 0; index < values.size(); ++index) {
    if(index != 0) {
      std::cout << ", ";
    }
    std::cout << static_cast<unsigned>(values[index]);
  }
}

void printDoubleArray(const std::vector<double>& values) {
  for(std::size_t index = 0; index < values.size(); ++index) {
    if(index != 0) {
      std::cout << ", ";
    }
    std::cout << jsonDouble(values[index]);
  }
}

void printDoubleArray(const std::array<double, 9>& values) {
  for(std::size_t index = 0; index < values.size(); ++index) {
    if(index != 0) {
      std::cout << ", ";
    }
    std::cout << jsonDouble(values[index]);
  }
}

void printDoubleArray(const std::array<double, 3>& values) {
  for(std::size_t index = 0; index < values.size(); ++index) {
    if(index != 0) {
      std::cout << ", ";
    }
    std::cout << jsonDouble(values[index]);
  }
}

void printDoubleArray(const std::array<double, 7>& values) {
  for(std::size_t index = 0; index < values.size(); ++index) {
    if(index != 0) {
      std::cout << ", ";
    }
    std::cout << jsonDouble(values[index]);
  }
}

bool hasNonzeroOffset(const std::array<double, 3>& values) {
  return std::any_of(values.begin(), values.end(), [](double value) {
    return value != 0.0;
  });
}

void printStructuredToneCurve(const ocl::coloragent::ToneCurveInfo& curve) {
  const std::size_t parameterCount =
    curve.kind == ocl::coloragent::ToneCurveKind::parametric
      ? parametricCurveParameterCount(curve.functionType)
      : (curve.kind == ocl::coloragent::ToneCurveKind::identity ||
          curve.kind == ocl::coloragent::ToneCurveKind::gamma ? 1 : 0);
  std::cout
    << "{"
    << "\"kind\": " << jsonString(toneCurveName(curve.kind)) << ", "
    << "\"gamma\": " << jsonDouble(curve.gamma) << ", "
    << "\"function_type\": " << curve.functionType << ", "
    << "\"parameter_count\": " << parameterCount << ", "
    << "\"parameters\": [";
  printDoubleArray(curve.parameters);
  std::cout
    << "], "
    << "\"table_entry_count\": " << curve.tableEntryCount;
  if(curve.kind == ocl::coloragent::ToneCurveKind::table) {
    std::cout << ", \"table_values\": [";
    printDoubleArray(curve.table);
    std::cout << "]";
  }
  std::cout << "}";
}

void printStructuredOperation(
  const ocl::coloragent::TransformProgramOperation& operation,
  std::size_t index
) {
  std::cout
    << "          {\n"
    << "            \"index\": " << index << ",\n"
    << "            \"kind\": " << jsonString(transformProgramOperationKindName(operation.kind)) << ",\n"
    << "            \"label\": " << jsonString(operation.label) << ",\n"
    << "            \"input_channel_layout\": " << jsonString(channelLayoutName(operation.inputChannelLayout)) << ",\n"
    << "            \"output_channel_layout\": " << jsonString(channelLayoutName(operation.outputChannelLayout));
  if(operation.kind == ocl::coloragent::TransformProgramOperationKind::inputTransferCurves) {
    std::cout << ",\n            \"curves\": [";
    for(std::size_t curve = 0; curve < operation.curves.size(); ++curve) {
      if(curve != 0) {
        std::cout << ", ";
      }
      printStructuredToneCurve(operation.curves[curve]);
    }
    std::cout << "]\n";
  } else if(operation.kind == ocl::coloragent::TransformProgramOperationKind::sourceToPcsD50Matrix ||
            operation.kind == ocl::coloragent::TransformProgramOperationKind::pcsD50ToDestinationMatrix ||
            operation.kind == ocl::coloragent::TransformProgramOperationKind::destinationToDisplaySrgbMatrix) {
    std::cout << ",\n            \"matrix\": [";
    printDoubleArray(operation.matrix.values);
    std::cout << "]";
    if(hasNonzeroOffset(operation.matrixOffsets)) {
      std::cout << ",\n            \"matrix_offsets\": [";
      printDoubleArray(operation.matrixOffsets);
      std::cout << "]";
    }
    std::cout << "\n";
  } else if(operation.kind == ocl::coloragent::TransformProgramOperationKind::outputEncoding) {
    std::cout
      << ",\n"
      << "            \"transfer_encoding\": " << jsonString(transferEncodingName(operation.transferEncoding)) << ",\n"
      << "            \"transfer_function\": " << jsonString(operation.transferFunction) << "\n";
  } else {
    std::cout << "\n";
  }
  std::cout << "          }";
}

void printSourceBuffer(
  const std::vector<std::uint8_t>& source,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t pixelStride,
  std::size_t rowStride,
  std::uint16_t bitDepth = 8,
  ocl::coloragent::SampleStorage sampleStorage = ocl::coloragent::SampleStorage::u8
) {
  std::cout
    << "      \"source_buffer\": {\n"
    << "        \"resource_kind\": \"cpu-pointer\",\n"
    << "        \"width\": " << width << ",\n"
    << "        \"height\": " << height << ",\n"
    << "        \"pixel_stride\": " << pixelStride << ",\n"
    << "        \"row_stride\": " << rowStride << ",\n"
    << "        \"format\": {\n"
    << "          \"bit_depth\": " << bitDepth << ",\n"
    << "          \"sample_storage\": " << jsonString(sampleStorageName(sampleStorage)) << ",\n"
    << "          \"channel_layout\": \"rgb\",\n"
    << "          \"planar\": false\n"
    << "        },\n"
    << "        \"bytes\": [";
  printByteArray(source);
  std::cout << "]\n      },\n";
}

void printDestinationBuffer(
  std::uint32_t width,
  std::uint32_t height,
  std::size_t pixelStride,
  std::size_t rowStride,
  const ocl::coloragent::DestinationSpec& destination
) {
  const int bitDepth = destination.sampleStorage == ocl::coloragent::SampleStorage::f64 ? 64 : 8;
  std::cout
    << "      \"destination_buffer\": {\n"
    << "        \"resource_kind\": \"cpu-pointer\",\n"
    << "        \"width\": " << width << ",\n"
    << "        \"height\": " << height << ",\n"
    << "        \"pixel_stride\": " << pixelStride << ",\n"
    << "        \"row_stride\": " << rowStride << ",\n"
    << "        \"format\": {\n"
    << "          \"bit_depth\": " << bitDepth << ",\n"
    << "          \"sample_storage\": " << jsonString(sampleStorageName(destination.sampleStorage)) << ",\n"
    << "          \"channel_layout\": " << jsonString(channelLayoutName(destination.channelLayout)) << ",\n"
    << "          \"planar\": false\n"
    << "        }\n"
    << "      },\n";
}

void printFixtureHeader(
  const char* name,
  const ocl::coloragent::TransformProgram& program
) {
  std::cout
    << "    {\n"
    << "      \"name\": " << jsonString(name) << ",\n"
    << "      \"source_profile_identity\": " << jsonString(program.sourceProfileIdentity) << ",\n"
    << "      \"transform_program_identity\": " << jsonString(program.identity) << ",\n";
}

void printProgramFields(const ocl::coloragent::TransformProgram& program) {
  std::cout
    << "      \"structured_program\": {\n"
    << "        \"kind\": " << jsonString(transformProgramKindName(program.kind)) << ",\n"
    << "        \"destination\": {\n"
    << "          \"profile\": " << jsonString(program.destination.profile) << ",\n"
    << "          \"transfer_encoding\": " << jsonString(transferEncodingName(program.destination.transferEncoding)) << ",\n"
    << "          \"channel_layout\": " << jsonString(channelLayoutName(program.destination.channelLayout)) << ",\n"
    << "          \"sample_storage\": " << jsonString(sampleStorageName(program.destination.sampleStorage)) << "\n"
    << "        },\n"
    << "        \"operation_count\": " << program.operations.size() << ",\n"
    << "        \"operations\": [\n";
  for(std::size_t index = 0; index < program.operations.size(); ++index) {
    if(index != 0) {
      std::cout << ",\n";
    }
    printStructuredOperation(program.operations[index], index);
  }
  std::cout
    << "\n"
    << "        ]\n"
    << "      },\n"
    << "      \"reference_report\": {\n"
    << "        \"executor\": \"scalar-cpu\",\n"
    << "        \"parallelism\": \"caller-owned\",\n"
    << "        \"precision\": \"strict\",\n"
    << "        \"conformance\": \"reference\",\n"
    << "        \"transform_program_identity\": " << jsonString(program.identity) << ",\n"
    << "        \"durable_rendering_eligible\": true\n"
    << "      },\n"
    << "      \"serialized_program\": " << jsonString(program.serialized) << ",\n";
}

void printF64Fixture(
  const char* name,
  const ocl::coloragent::TransformProgram& program,
  const std::vector<std::uint8_t>& source,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t sourcePixelStride,
  std::size_t sourceRowStride
) {
  const std::vector<double> output = executeReferenceF64(
    program,
    rgbU8SourceView(source, width, height, sourcePixelStride, sourceRowStride),
    width,
    height
  );
  printFixtureHeader(name, program);
  printSourceBuffer(source, width, height, sourcePixelStride, sourceRowStride);
  printDestinationBuffer(width, height, 3 * sizeof(double), static_cast<std::size_t>(width) * 3 * sizeof(double), program.destination);
  printProgramFields(program);
  std::cout
    << "      \"reference_output\": {\n"
    << "        \"status\": \"ok\",\n"
    << "        \"values\": [";
  printDoubleArray(output);
  std::cout << "]\n      }\n    }";
}

void printRgbU8Fixture(
  const char* name,
  const ocl::coloragent::TransformProgram& program,
  const std::vector<std::uint8_t>& source,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t sourcePixelStride,
  std::size_t sourceRowStride
) {
  const std::vector<std::uint8_t> output = executeReferenceRgbU8(
    program,
    rgbU8SourceView(source, width, height, sourcePixelStride, sourceRowStride),
    width,
    height
  );
  printFixtureHeader(name, program);
  printSourceBuffer(source, width, height, sourcePixelStride, sourceRowStride);
  printDestinationBuffer(width, height, 3, static_cast<std::size_t>(width) * 3, program.destination);
  printProgramFields(program);
  std::cout
    << "      \"reference_output\": {\n"
    << "        \"status\": \"ok\",\n"
    << "        \"bytes\": [";
  printByteArray(output);
  std::cout << "]\n      }\n    }";
}

bool startsWith(std::string_view value, std::string_view prefix) {
  return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

bool endsWith(std::string_view value, std::string_view suffix) {
  return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

std::filesystem::path findColorspaceVariant(
  const std::filesystem::path& fixturesDir,
  std::string_view fixtureId,
  std::string_view variant
) {
  const std::string prefix = std::string(fixtureId) + "_";
  const std::string suffix = "_" + std::string(variant) + ".tif";
  std::optional<std::filesystem::path> found;
  for(const auto& entry : std::filesystem::directory_iterator(fixturesDir)) {
    if(!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    if(startsWith(filename, prefix) && endsWith(filename, suffix)) {
      if(found) {
        throw std::runtime_error("duplicate colorspace variant for " + std::string(fixtureId) + " " + std::string(variant));
      }
      found = entry.path();
    }
  }
  if(!found) {
    throw std::runtime_error("missing colorspace variant for " + std::string(fixtureId) + " " + std::string(variant));
  }
  return *found;
}

ocl::coloragent::DestinationSpec sampledDestinationRec2020F64() {
  ocl::coloragent::DestinationSpec destination;
  destination.profile = std::string(ocl::coloragent::kRec2020LinearProfile);
  destination.transferEncoding = ocl::coloragent::TransferEncoding::linear;
  destination.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  destination.sampleStorage = ocl::coloragent::SampleStorage::f64;
  return destination;
}

ocl::coloragent::DestinationSpec sampledDestinationSrgbRgbU8() {
  ocl::coloragent::DestinationSpec destination;
  destination.profile = std::string(ocl::coloragent::kSrgbProfile);
  destination.transferEncoding = ocl::coloragent::TransferEncoding::profileEncoded;
  destination.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  destination.sampleStorage = ocl::coloragent::SampleStorage::u8;
  return destination;
}

void printSampledFixtureHeader(
  const std::string& name,
  const std::string& fixtureId,
  std::string_view variant,
  const TiffImage& image,
  const ocl::coloragent::TransformProgram& program,
  std::uint32_t sampleWidth,
  std::uint32_t sampleHeight
) {
  printFixtureHeader(name.c_str(), program);
  std::cout
    << "      \"source_image_ref\": {\n"
    << "        \"fixture_id\": " << jsonString(fixtureId) << ",\n"
    << "        \"variant\": " << jsonString(variant) << ",\n"
    << "        \"relative_path\": " << jsonString(image.path.filename().string()) << ",\n"
    << "        \"width\": " << image.width << ",\n"
    << "        \"height\": " << image.height << ",\n"
    << "        \"embedded_icc_bytes\": " << image.iccProfile.size() << "\n"
    << "      },\n"
    << "      \"sample_grid\": {\n"
    << "        \"width\": " << sampleWidth << ",\n"
    << "        \"height\": " << sampleHeight << ",\n"
    << "        \"x_policy\": \"floor(i * (source_width - 1) / (sample_width - 1))\",\n"
    << "        \"y_policy\": \"floor(i * (source_height - 1) / (sample_height - 1))\"\n"
    << "      },\n";
}

void printSampledF64Fixture(
  const std::string& name,
  const std::string& fixtureId,
  std::string_view variant,
  const TiffImage& image,
  const ocl::coloragent::TransformProgram& program,
  const std::vector<std::uint8_t>& source,
  std::uint32_t sampleWidth,
  std::uint32_t sampleHeight
) {
  const std::vector<double> output = executeReferenceF64(
    program,
    rgbU16LeSourceView(source, sampleWidth, sampleHeight),
    sampleWidth,
    sampleHeight
  );
  printSampledFixtureHeader(name, fixtureId, variant, image, program, sampleWidth, sampleHeight);
  printSourceBuffer(source, sampleWidth, sampleHeight, 6, static_cast<std::size_t>(sampleWidth) * 6, 16, ocl::coloragent::SampleStorage::u16le);
  printDestinationBuffer(sampleWidth, sampleHeight, 3 * sizeof(double), static_cast<std::size_t>(sampleWidth) * 3 * sizeof(double), program.destination);
  printProgramFields(program);
  std::cout
    << "      \"reference_output\": {\n"
    << "        \"status\": \"ok\",\n"
    << "        \"values\": [";
  printDoubleArray(output);
  std::cout << "]\n      }\n    }";
}

void printSampledRgbU8Fixture(
  const std::string& name,
  const std::string& fixtureId,
  std::string_view variant,
  const TiffImage& image,
  const ocl::coloragent::TransformProgram& program,
  const std::vector<std::uint8_t>& source,
  std::uint32_t sampleWidth,
  std::uint32_t sampleHeight
) {
  const std::vector<std::uint8_t> output = executeReferenceRgbU8(
    program,
    rgbU16LeSourceView(source, sampleWidth, sampleHeight),
    sampleWidth,
    sampleHeight
  );
  printSampledFixtureHeader(name, fixtureId, variant, image, program, sampleWidth, sampleHeight);
  printSourceBuffer(source, sampleWidth, sampleHeight, 6, static_cast<std::size_t>(sampleWidth) * 6, 16, ocl::coloragent::SampleStorage::u16le);
  printDestinationBuffer(sampleWidth, sampleHeight, 3, static_cast<std::size_t>(sampleWidth) * 3, program.destination);
  printProgramFields(program);
  std::cout
    << "      \"reference_output\": {\n"
    << "        \"status\": \"ok\",\n"
    << "        \"bytes\": [";
  printByteArray(output);
  std::cout << "]\n      }\n    }";
}

int emitSampledColorspaceFixtures(const std::filesystem::path& fixturesDir) {
  constexpr std::uint32_t sampleWidth = 8;
  constexpr std::uint32_t sampleHeight = 8;
  const std::array<std::string_view, 3> fixtureIds{ "fx001", "fx016", "fx076" };
  const std::array<std::string_view, 4> variants{ "SRGB", "ADOBE", "ROMM", "ACESCG" };
  bool first = true;

  std::cout
    << "{\n"
    << "  \"schema\": \"coloragent-colorspace-sampled-transform-reference@0\",\n"
    << "  \"source_corpus_root_hint\": " << jsonString(fixturesDir.string()) << ",\n"
    << "  \"source_refs_manifest\": \"cpp/coloragent/fixtures/colorspace-sets-reference-v0.json\",\n"
    << "  \"sampled_image_payloads_only\": true,\n"
    << "  \"sample_grid\": { \"width\": " << sampleWidth << ", \"height\": " << sampleHeight << " },\n"
    << "  \"fixtures\": [\n";

  for(const std::string_view fixtureId : fixtureIds) {
    for(const std::string_view variant : variants) {
      const std::filesystem::path path = findColorspaceVariant(fixturesDir, fixtureId, variant);
      const TiffImage image = readCaptureOneTiff(path);
      const std::vector<std::uint8_t> source = sampleTiffGrid(image, sampleWidth, sampleHeight);
      const ocl::coloragent::ColorFrameFormat sourceFormat = rgbU16LeFormat(sampleWidth, sampleHeight);

      const ocl::coloragent::ColorTransformPlan rec2020Plan =
        compileSampledTransform(image.iccProfile, sourceFormat, sampledDestinationRec2020F64());
      const ocl::coloragent::ColorTransformPlan srgbPlan =
        compileSampledTransform(image.iccProfile, sourceFormat, sampledDestinationSrgbRgbU8());

      if(!first) {
        std::cout << ",\n";
      }
      first = false;
      printSampledF64Fixture(
        "colorspace-" + std::string(fixtureId) + "-" + std::string(variant) + "-to-rec2020-linear-rgb-f64",
        std::string(fixtureId),
        variant,
        image,
        *rec2020Plan.transformProgram,
        source,
        sampleWidth,
        sampleHeight
      );
      std::cout << ",\n";
      printSampledRgbU8Fixture(
        "colorspace-" + std::string(fixtureId) + "-" + std::string(variant) + "-to-srgb-encoded-rgb-u8",
        std::string(fixtureId),
        variant,
        image,
        *srgbPlan.transformProgram,
        source,
        sampleWidth,
        sampleHeight
      );
    }
  }
  std::cout << "\n  ]\n}\n";
  return 0;
}

int emitReferenceFixtures(const std::filesystem::path& profileDir) {
  const std::vector<std::uint8_t> srgb = readBinaryFile(profileDir / "srgb.icc");
  ocl::coloragent::DestinationSpec rec2020;
  rec2020.profile = std::string(ocl::coloragent::kRec2020LinearProfile);
  rec2020.transferEncoding = ocl::coloragent::TransferEncoding::linear;
  rec2020.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  rec2020.sampleStorage = ocl::coloragent::SampleStorage::f64;
  const ocl::coloragent::ColorTransformPlan rec2020Plan = compileReferenceTransform(srgb, rec2020);

  ocl::coloragent::DestinationSpec srgbRgb;
  srgbRgb.profile = std::string(ocl::coloragent::kSrgbProfile);
  srgbRgb.transferEncoding = ocl::coloragent::TransferEncoding::profileEncoded;
  srgbRgb.channelLayout = ocl::coloragent::ChannelLayout::rgb;
  srgbRgb.sampleStorage = ocl::coloragent::SampleStorage::u8;
  const ocl::coloragent::ColorTransformPlan srgbRgbPlan = compileReferenceTransform(srgb, srgbRgb);

  const std::vector<std::uint8_t> twoPixels{ 255, 0, 0, 0, 255, 0 };
  const std::vector<std::uint8_t> ramp{
    0, 0, 0,
    64, 64, 64,
    128, 128, 128,
    255, 255, 255,
    255, 0, 0,
    0, 255, 0,
    0, 0, 255
  };
  const std::vector<std::uint8_t> nearBlackRamp{
    0, 0, 0,
    1, 1, 1,
    2, 2, 2,
    3, 3, 3,
    4, 4, 4,
    5, 5, 5,
    10, 10, 10,
    11, 11, 11,
    12, 12, 12,
    16, 16, 16,
    32, 32, 32,
    255, 255, 255
  };
  const std::vector<std::uint8_t> paddedImage{
    255, 0, 0, 0, 255, 0, 0xee, 0xee,
    0, 0, 255, 255, 255, 255, 0xee, 0xee
  };
  const std::vector<std::uint8_t> oddPaddedGrid{
    0, 0, 0, 0xdd,
    1, 1, 1, 0xdd,
    2, 2, 2, 0xdd,
    10, 10, 10, 0xdd,
    11, 11, 11, 0xdd,
    0xee, 0xee, 0xee, 0xee,
    12, 12, 12, 0xdd,
    16, 16, 16, 0xdd,
    32, 32, 32, 0xdd,
    64, 64, 64, 0xdd,
    128, 128, 128, 0xdd,
    0xee, 0xee, 0xee, 0xee,
    255, 255, 255, 0xdd,
    255, 0, 0, 0xdd,
    0, 255, 0, 0xdd,
    0, 0, 255, 0xdd,
    255, 0, 255, 0xdd,
    0xee, 0xee, 0xee, 0xee
  };
  const std::vector<std::uint8_t> clippedEndpointGrid{
    0, 0, 0, 0xcc, 0xcc,
    255, 255, 255, 0xcc, 0xcc,
    255, 0, 0, 0xcc, 0xcc,
    0, 255, 0, 0xcc, 0xcc,
    0, 0, 255, 0xcc, 0xcc,
    255, 255, 0, 0xcc, 0xcc,
    0xcc, 0xcc,
    0, 255, 255, 0xcc, 0xcc,
    255, 0, 255, 0xcc, 0xcc,
    1, 254, 2, 0xcc, 0xcc,
    254, 1, 253, 0xcc, 0xcc,
    2, 2, 252, 0xcc, 0xcc,
    253, 253, 3, 0xcc, 0xcc,
    0xcc, 0xcc
  };
  const std::vector<std::uint8_t> oddCheckerGrid{
    0, 0, 0, 0xbb,
    255, 255, 255, 0xbb,
    32, 16, 8, 0xbb,
    224, 240, 248, 0xbb,
    0xbb, 0xbb, 0xbb, 0xbb,
    255, 0, 0, 0xbb,
    0, 255, 0, 0xbb,
    0, 0, 255, 0xbb,
    255, 128, 0, 0xbb,
    0xbb, 0xbb, 0xbb, 0xbb,
    0, 255, 255, 0xbb,
    255, 0, 255, 0xbb,
    255, 255, 0, 0xbb,
    127, 127, 127, 0xbb,
    0xbb, 0xbb, 0xbb, 0xbb
  };

  std::cout
    << "{\n"
    << "  \"schema\": \"coloragent-transform-program-reference@0\",\n"
    << "  \"generated_on\": \"2026-08-27\",\n"
    << "  \"execution_policy\": {\n"
    << "    \"executor\": \"scalar-cpu\",\n"
    << "    \"parallelism\": \"caller-owned\",\n"
    << "    \"precision\": \"strict\",\n"
    << "    \"conformance\": \"reference\",\n"
    << "    \"durable_rendering_eligible\": true\n"
    << "  },\n"
    << "  \"fixtures\": [\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64", *rec2020Plan.transformProgram, twoPixels, 2, 1, 3, 6);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8", *srgbRgbPlan.transformProgram, twoPixels, 2, 1, 3, 6);
  std::cout << ",\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64-ramp", *rec2020Plan.transformProgram, ramp, 7, 1, 3, 21);
  std::cout << ",\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64-near-black", *rec2020Plan.transformProgram, nearBlackRamp, 12, 1, 3, 36);
  std::cout << ",\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64-odd-padded-grid", *rec2020Plan.transformProgram, oddPaddedGrid, 5, 3, 4, 24);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8-row-stride", *srgbRgbPlan.transformProgram, paddedImage, 2, 2, 3, 8);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8-near-black", *srgbRgbPlan.transformProgram, nearBlackRamp, 12, 1, 3, 36);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8-odd-padded-grid", *srgbRgbPlan.transformProgram, oddPaddedGrid, 5, 3, 4, 24);
  std::cout << ",\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64-clipped-endpoint-grid", *rec2020Plan.transformProgram, clippedEndpointGrid, 6, 2, 5, 32);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8-clipped-endpoint-grid", *srgbRgbPlan.transformProgram, clippedEndpointGrid, 6, 2, 5, 32);
  std::cout << ",\n";
  printF64Fixture("srgb-icc-to-rec2020-linear-rgb-f64-odd-checker-grid", *rec2020Plan.transformProgram, oddCheckerGrid, 4, 3, 4, 20);
  std::cout << ",\n";
  printRgbU8Fixture("srgb-icc-to-srgb-encoded-rgb-u8-odd-checker-grid", *srgbRgbPlan.transformProgram, oddCheckerGrid, 4, 3, 4, 20);
  std::cout << "\n  ]\n}\n";
  return 0;
}

} // namespace

int main(int argc, char* argv[]) {
  try {
    if(argc == 2 && std::string(argv[1]) == "version") {
      std::cout << "ColorAgent 0.1.0\n";
      return 0;
    }
    if(argc == 4 && std::string(argv[1]) == "profile") {
      const std::string command = argv[2];
      if(command == "validate") {
        return validateProfile(argv[3]);
      }
      if(command == "normalize") {
        return normalizeProfile(argv[3]);
      }
      if(command == "inspect") {
        return inspectProfile(argv[3]);
      }
    }
    if(argc >= 4 && std::string(argv[1]) == "profile" && std::string(argv[2]) == "gamut") {
      return gamutProfile(argv[3], argc, argv);
    }
    if(argc == 4 && std::string(argv[1]) == "transform") {
      const std::string command = argv[2];
      if(command == "reference-fixtures") {
        return emitReferenceFixtures(argv[3]);
      }
      if(command == "colorspace-sampled-fixtures") {
        return emitSampledColorspaceFixtures(argv[3]);
      }
    }
    printUsage();
    return 64;
  } catch(const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
