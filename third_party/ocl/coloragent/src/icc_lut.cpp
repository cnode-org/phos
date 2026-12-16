#include "ocl/coloragent/detail/icc_lut.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>

namespace ocl::coloragent::detail {
namespace {

std::uint32_t readU32(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return
    (static_cast<std::uint32_t>(bytes[offset]) << 24) |
    (static_cast<std::uint32_t>(bytes[offset + 1]) << 16) |
    (static_cast<std::uint32_t>(bytes[offset + 2]) << 8) |
    static_cast<std::uint32_t>(bytes[offset + 3]);
}

std::uint16_t readU16(std::span<const std::uint8_t> bytes, std::size_t offset) {
  return
    (static_cast<std::uint16_t>(bytes[offset]) << 8) |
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

std::size_t padded4(std::size_t value) {
  return (value + 3) & ~std::size_t{ 3 };
}

std::size_t parametricParameterCount(std::uint16_t functionType) {
  switch (functionType) {
    case 0: return 1;
    case 1: return 3;
    case 2: return 4;
    case 3: return 5;
    case 4: return 7;
    default: return 0;
  }
}

Matrix3 identityMatrix() {
  return Matrix3{ {
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0
  } };
}

ToneCurveInfo identityToneCurve() {
  ToneCurveInfo curve;
  curve.kind = ToneCurveKind::identity;
  return curve;
}

std::array<ToneCurveInfo, 3> identityCurves() {
  return { identityToneCurve(), identityToneCurve(), identityToneCurve() };
}

std::vector<double> readU16Table(
  std::span<const std::uint8_t> bytes,
  std::size_t offset,
  std::size_t count,
  double divisor
) {
  std::vector<double> values;
  values.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    values.push_back(static_cast<double>(readU16(bytes, offset + index * 2)) / divisor);
  }
  return values;
}

ToneCurveInfo tableToneCurve(std::vector<double> values) {
  ToneCurveInfo curve;
  curve.kind = ToneCurveKind::table;
  curve.tableEntryCount = static_cast<std::uint32_t>(values.size());
  curve.table = std::move(values);
  return curve;
}

bool parseCurveElement(
  std::span<const std::uint8_t> bytes,
  std::size_t offset,
  std::size_t end,
  ToneCurveInfo& curve,
  std::size_t& nextOffset
) {
  if (offset > end || end - offset < 12) {
    return false;
  }
  const std::string type = fourccAt(bytes, offset);
  if (type == "curv") {
    const std::uint32_t count = readU32(bytes, offset + 8);
    const std::size_t size = 12ull + static_cast<std::uint64_t>(count) * 2ull;
    if (size > end - offset) {
      return false;
    }
    curve = {};
    curve.tableEntryCount = count;
    if (count == 0) {
      curve.kind = ToneCurveKind::identity;
    } else if (count == 1) {
      curve.kind = ToneCurveKind::gamma;
      curve.gamma = u8Fixed8ToDouble(readU16(bytes, offset + 12));
    } else {
      curve.kind = ToneCurveKind::table;
      curve.table = readU16Table(bytes, offset + 12, count, 65535.0);
    }
    nextOffset = offset + padded4(size);
    return nextOffset <= end;
  }
  if (type == "para") {
    const std::uint16_t functionType = readU16(bytes, offset + 8);
    const std::size_t parameterCount = parametricParameterCount(functionType);
    const std::size_t size = 12ull + parameterCount * 4ull;
    if (parameterCount == 0 || size > end - offset) {
      return false;
    }
    curve = {};
    curve.kind = ToneCurveKind::parametric;
    curve.functionType = functionType;
    for (std::size_t index = 0; index < parameterCount; ++index) {
      curve.parameters[index] = s15Fixed16ToDouble(readI32(bytes, offset + 12 + index * 4));
    }
    nextOffset = offset + padded4(size);
    return nextOffset <= end;
  }
  return false;
}

bool parseCurveArray(
  std::span<const std::uint8_t> bytes,
  std::size_t offset,
  std::size_t end,
  std::array<ToneCurveInfo, 3>& curves
) {
  std::size_t cursor = offset;
  for (ToneCurveInfo& curve : curves) {
    if (!parseCurveElement(bytes, cursor, end, curve, cursor)) {
      return false;
    }
  }
  return true;
}

std::optional<A2BClut> parseMft1(std::span<const std::uint8_t> bytes, RgbA2B& output) {
  if (bytes.size() < 48 || fourccAt(bytes, 0) != "mft1") {
    return std::nullopt;
  }
  const std::uint8_t inputChannels = bytes[8];
  const std::uint8_t outputChannels = bytes[9];
  const std::uint8_t gridPoints = bytes[10];
  if (inputChannels != 3 || outputChannels != 3 || gridPoints < 2) {
    return std::nullopt;
  }

  constexpr std::size_t inputEntries = 256;
  constexpr std::size_t outputEntries = 256;
  const std::size_t inputOffset = 48;
  const std::size_t inputTableBytes = static_cast<std::size_t>(inputChannels) * inputEntries;
  const std::size_t clutOffset = inputOffset + inputTableBytes;
  const std::size_t clutEntries = static_cast<std::size_t>(gridPoints) * gridPoints * gridPoints;
  const std::size_t clutBytes = clutEntries * outputChannels;
  const std::size_t outputOffset = clutOffset + clutBytes;
  const std::size_t outputTableBytes = static_cast<std::size_t>(outputChannels) * outputEntries;
  if (outputOffset > bytes.size() || outputTableBytes > bytes.size() - outputOffset) {
    return std::nullopt;
  }

  for (std::size_t index = 0; index < output.inputMatrix.values.size(); ++index) {
    output.inputMatrix.values[index] = s15Fixed16ToDouble(readI32(bytes, 12 + index * 4));
  }
  for (std::size_t channel = 0; channel < 3; ++channel) {
    std::vector<double> inputValues;
    inputValues.reserve(inputEntries);
    for (std::size_t index = 0; index < inputEntries; ++index) {
      inputValues.push_back(static_cast<double>(bytes[inputOffset + channel * inputEntries + index]) / 255.0);
    }
    output.inputCurves[channel] = tableToneCurve(std::move(inputValues));

    std::vector<double> outputValues;
    outputValues.reserve(outputEntries);
    for (std::size_t index = 0; index < outputEntries; ++index) {
      outputValues.push_back(static_cast<double>(bytes[outputOffset + channel * outputEntries + index]) / 128.0);
    }
    output.outputCurves[channel] = tableToneCurve(std::move(outputValues));
  }

  A2BClut clut;
  clut.inputChannels = inputChannels;
  clut.gridPoints = { gridPoints, gridPoints, gridPoints };
  clut.outputChannels = outputChannels;
  clut.values.reserve(clutEntries * outputChannels);
  for (std::size_t index = 0; index < clutEntries * outputChannels; ++index) {
    clut.values.push_back(static_cast<double>(bytes[clutOffset + index]) / 255.0);
  }
  return clut;
}

std::optional<A2BClut> parseMft2(std::span<const std::uint8_t> bytes, RgbA2B& output) {
  if (bytes.size() < 52 || fourccAt(bytes, 0) != "mft2") {
    return std::nullopt;
  }
  const std::uint8_t inputChannels = bytes[8];
  const std::uint8_t outputChannels = bytes[9];
  const std::uint8_t gridPoints = bytes[10];
  const std::uint16_t inputEntries = readU16(bytes, 48);
  const std::uint16_t outputEntries = readU16(bytes, 50);
  if (inputChannels != 3 || outputChannels != 3 ||
      gridPoints < 2 || inputEntries < 2 || outputEntries < 2) {
    return std::nullopt;
  }

  const std::size_t inputOffset = 52;
  const std::size_t inputTableBytes = static_cast<std::size_t>(inputChannels) * inputEntries * 2;
  const std::size_t clutOffset = inputOffset + inputTableBytes;
  const std::size_t clutEntries = static_cast<std::size_t>(gridPoints) * gridPoints * gridPoints;
  const std::size_t clutBytes = clutEntries * outputChannels * 2;
  const std::size_t outputOffset = clutOffset + clutBytes;
  const std::size_t outputTableBytes = static_cast<std::size_t>(outputChannels) * outputEntries * 2;
  if (outputOffset > bytes.size() || outputTableBytes > bytes.size() - outputOffset) {
    return std::nullopt;
  }

  for (std::size_t index = 0; index < output.inputMatrix.values.size(); ++index) {
    output.inputMatrix.values[index] = s15Fixed16ToDouble(readI32(bytes, 12 + index * 4));
  }
  for (std::size_t channel = 0; channel < 3; ++channel) {
    output.inputCurves[channel] = tableToneCurve(readU16Table(
      bytes,
      inputOffset + channel * static_cast<std::size_t>(inputEntries) * 2,
      inputEntries,
      65535.0
    ));
    output.outputCurves[channel] = tableToneCurve(readU16Table(
      bytes,
      outputOffset + channel * static_cast<std::size_t>(outputEntries) * 2,
      outputEntries,
      32768.0
    ));
  }

  A2BClut clut;
  clut.inputChannels = inputChannels;
  clut.gridPoints = { gridPoints, gridPoints, gridPoints };
  clut.outputChannels = outputChannels;
  clut.values.reserve(clutEntries * outputChannels);
  for (std::size_t index = 0; index < clutEntries * outputChannels; ++index) {
    clut.values.push_back(static_cast<double>(readU16(bytes, clutOffset + index * 2)) / 65535.0);
  }
  return clut;
}

std::optional<A2BClut> parseMft1B2A(std::span<const std::uint8_t> bytes, DeviceB2A& output) {
  if (bytes.size() < 48 || fourccAt(bytes, 0) != "mft1") {
    return std::nullopt;
  }
  const std::uint8_t inputChannels = bytes[8];
  const std::uint8_t outputChannels = bytes[9];
  const std::uint8_t gridPoints = bytes[10];
  if (inputChannels != 3 || outputChannels != 4 || gridPoints < 2) {
    return std::nullopt;
  }

  constexpr std::size_t inputEntries = 256;
  constexpr std::size_t outputEntries = 256;
  const std::size_t inputOffset = 48;
  const std::size_t inputTableBytes = static_cast<std::size_t>(inputChannels) * inputEntries;
  const std::size_t clutOffset = inputOffset + inputTableBytes;
  const std::size_t clutEntries = static_cast<std::size_t>(gridPoints) * gridPoints * gridPoints;
  const std::size_t clutBytes = clutEntries * outputChannels;
  const std::size_t outputOffset = clutOffset + clutBytes;
  const std::size_t outputTableBytes = static_cast<std::size_t>(outputChannels) * outputEntries;
  if (outputOffset > bytes.size() || outputTableBytes > bytes.size() - outputOffset) {
    return std::nullopt;
  }

  for (std::size_t index = 0; index < output.inputMatrix.values.size(); ++index) {
    output.inputMatrix.values[index] = s15Fixed16ToDouble(readI32(bytes, 12 + index * 4));
  }
  for (std::size_t channel = 0; channel < 3; ++channel) {
    std::vector<double> inputValues;
    inputValues.reserve(inputEntries);
    for (std::size_t index = 0; index < inputEntries; ++index) {
      inputValues.push_back(static_cast<double>(bytes[inputOffset + channel * inputEntries + index]) / 255.0);
    }
    output.inputCurves[channel] = tableToneCurve(std::move(inputValues));
  }
  for (std::size_t channel = 0; channel < 4; ++channel) {
    std::vector<double> outputValues;
    outputValues.reserve(outputEntries);
    for (std::size_t index = 0; index < outputEntries; ++index) {
      outputValues.push_back(static_cast<double>(bytes[outputOffset + channel * outputEntries + index]) / 255.0);
    }
    output.outputCurves[channel] = tableToneCurve(std::move(outputValues));
  }

  A2BClut clut;
  clut.inputChannels = inputChannels;
  clut.gridPoints = { gridPoints, gridPoints, gridPoints };
  clut.outputChannels = outputChannels;
  clut.values.reserve(clutEntries * outputChannels);
  for (std::size_t index = 0; index < clutEntries * outputChannels; ++index) {
    clut.values.push_back(static_cast<double>(bytes[clutOffset + index]) / 255.0);
  }
  return clut;
}

std::optional<A2BClut> parseMft2B2A(std::span<const std::uint8_t> bytes, DeviceB2A& output) {
  if (bytes.size() < 52 || fourccAt(bytes, 0) != "mft2") {
    return std::nullopt;
  }
  const std::uint8_t inputChannels = bytes[8];
  const std::uint8_t outputChannels = bytes[9];
  const std::uint8_t gridPoints = bytes[10];
  const std::uint16_t inputEntries = readU16(bytes, 48);
  const std::uint16_t outputEntries = readU16(bytes, 50);
  if (inputChannels != 3 || outputChannels != 4 ||
      gridPoints < 2 || inputEntries < 2 || outputEntries < 2) {
    return std::nullopt;
  }

  const std::size_t inputOffset = 52;
  const std::size_t inputTableBytes = static_cast<std::size_t>(inputChannels) * inputEntries * 2;
  const std::size_t clutOffset = inputOffset + inputTableBytes;
  const std::size_t clutEntries = static_cast<std::size_t>(gridPoints) * gridPoints * gridPoints;
  const std::size_t clutBytes = clutEntries * outputChannels * 2;
  const std::size_t outputOffset = clutOffset + clutBytes;
  const std::size_t outputTableBytes = static_cast<std::size_t>(outputChannels) * outputEntries * 2;
  if (outputOffset > bytes.size() || outputTableBytes > bytes.size() - outputOffset) {
    return std::nullopt;
  }

  for (std::size_t index = 0; index < output.inputMatrix.values.size(); ++index) {
    output.inputMatrix.values[index] = s15Fixed16ToDouble(readI32(bytes, 12 + index * 4));
  }
  for (std::size_t channel = 0; channel < 3; ++channel) {
    output.inputCurves[channel] = tableToneCurve(readU16Table(
      bytes,
      inputOffset + channel * static_cast<std::size_t>(inputEntries) * 2,
      inputEntries,
      65535.0
    ));
  }
  for (std::size_t channel = 0; channel < 4; ++channel) {
    output.outputCurves[channel] = tableToneCurve(readU16Table(
      bytes,
      outputOffset + channel * static_cast<std::size_t>(outputEntries) * 2,
      outputEntries,
      65535.0
    ));
  }

  A2BClut clut;
  clut.inputChannels = inputChannels;
  clut.gridPoints = { gridPoints, gridPoints, gridPoints };
  clut.outputChannels = outputChannels;
  clut.values.reserve(clutEntries * outputChannels);
  for (std::size_t index = 0; index < clutEntries * outputChannels; ++index) {
    clut.values.push_back(static_cast<double>(readU16(bytes, clutOffset + index * 2)) / 65535.0);
  }
  return clut;
}

std::optional<A2BClut> parseMab(std::span<const std::uint8_t> bytes, RgbA2B& output) {
  if (bytes.size() < 32 || fourccAt(bytes, 0) != "mAB ") {
    return std::nullopt;
  }
  const std::uint8_t inputChannels = bytes[8];
  const std::uint8_t outputChannels = bytes[9];
  const std::uint32_t bCurveOffset = readU32(bytes, 12);
  const std::uint32_t matrixOffset = readU32(bytes, 16);
  const std::uint32_t mCurveOffset = readU32(bytes, 20);
  const std::uint32_t clutOffset = readU32(bytes, 24);
  const std::uint32_t aCurveOffset = readU32(bytes, 28);
  if (inputChannels != 3 || outputChannels != 3) {
    return std::nullopt;
  }
  const auto validOffset = [&](std::uint32_t offset) {
    return offset == 0 || (offset >= 32 && offset < bytes.size());
  };
  if (!validOffset(aCurveOffset) ||
      !validOffset(clutOffset) ||
      !validOffset(mCurveOffset) ||
      !validOffset(matrixOffset) ||
      !validOffset(bCurveOffset)) {
    return std::nullopt;
  }

  const bool hasA = aCurveOffset != 0;
  const bool hasClut = clutOffset != 0;
  const bool hasM = mCurveOffset != 0;
  const bool hasMatrix = matrixOffset != 0;
  const bool hasB = bCurveOffset != 0;
  const bool allowed =
    (!hasA && !hasClut && !hasM && !hasMatrix && hasB) ||
    (!hasA && !hasClut && hasM && hasMatrix && hasB) ||
    (hasA && hasClut && !hasM && !hasMatrix && hasB) ||
    (hasA && hasClut && hasM && hasMatrix && hasB);
  if (!allowed) {
    return std::nullopt;
  }

  output.inputCurves = identityCurves();
  output.outputCurves = identityCurves();
  if (hasA && !parseCurveArray(bytes, aCurveOffset, bytes.size(), output.inputCurves)) {
    return std::nullopt;
  }
  if (hasM) {
    std::array<ToneCurveInfo, 3> middle = identityCurves();
    if (!parseCurveArray(bytes, mCurveOffset, bytes.size(), middle)) {
      return std::nullopt;
    }
    output.middleCurves = std::move(middle);
  }
  if (hasB && !parseCurveArray(bytes, bCurveOffset, bytes.size(), output.outputCurves)) {
    return std::nullopt;
  }

  if (hasMatrix) {
    if (bytes.size() - matrixOffset < 48) {
      return std::nullopt;
    }
    MatrixStage matrix;
    for (std::size_t index = 0; index < matrix.matrix.values.size(); ++index) {
      matrix.matrix.values[index] = s15Fixed16ToDouble(readI32(bytes, matrixOffset + index * 4));
    }
    for (std::size_t index = 0; index < matrix.offsets.size(); ++index) {
      matrix.offsets[index] = s15Fixed16ToDouble(readI32(bytes, matrixOffset + 36 + index * 4));
    }
    output.postClutMatrix = matrix;
  }

  if (!hasClut) {
    output.inputMatrix = identityMatrix();
    return A2BClut{};
  }

  if (bytes.size() - clutOffset < 20) {
    return std::nullopt;
  }
  const std::array<std::uint8_t, 3> grid{
    bytes[clutOffset],
    bytes[clutOffset + 1],
    bytes[clutOffset + 2]
  };
  const std::uint8_t precisionBytes = bytes[clutOffset + 16];
  if (grid[0] < 2 || grid[1] < 2 || grid[2] < 2 ||
      (precisionBytes != 1 && precisionBytes != 2)) {
    return std::nullopt;
  }

  const std::size_t clutEntries = static_cast<std::size_t>(grid[0]) * grid[1] * grid[2];
  const std::size_t valueCount = clutEntries * outputChannels;
  const std::size_t valueOffset = clutOffset + 20;
  const std::size_t valueBytes = valueCount * static_cast<std::size_t>(precisionBytes);
  if (valueOffset > bytes.size() || valueBytes > bytes.size() - valueOffset) {
    return std::nullopt;
  }

  A2BClut clut;
  clut.inputChannels = inputChannels;
  clut.gridPoints = { grid[0], grid[1], grid[2] };
  clut.outputChannels = outputChannels;
  clut.values.reserve(valueCount);
  for (std::size_t index = 0; index < valueCount; ++index) {
    if (precisionBytes == 1) {
      clut.values.push_back(static_cast<double>(bytes[valueOffset + index]) / 255.0);
    } else {
      clut.values.push_back(static_cast<double>(readU16(bytes, valueOffset + index * 2)) / 32768.0);
    }
  }
  output.inputMatrix = identityMatrix();
  return clut;
}

double evaluateToneCurve(const ToneCurveInfo& curve, double raw) {
  const double value = std::clamp(raw, 0.0, 1.0);
  switch (curve.kind) {
    case ToneCurveKind::identity:
      return value;
    case ToneCurveKind::gamma:
      return std::pow(value, curve.gamma);
    case ToneCurveKind::table:
      if (curve.table.empty()) {
        return value;
      }
      if (curve.table.size() == 1) {
        return curve.table.front();
      }
      {
        const double scaled = value * static_cast<double>(curve.table.size() - 1);
        const auto left = static_cast<std::size_t>(std::floor(scaled));
        const std::size_t right = std::min(left + 1, curve.table.size() - 1);
        const double mix = scaled - static_cast<double>(left);
        return curve.table[left] * (1.0 - mix) + curve.table[right] * mix;
      }
    case ToneCurveKind::parametric:
      break;
  }

  const double g = curve.parameters[0];
  const double a = curve.parameters[1];
  const double b = curve.parameters[2];
  const double c = curve.parameters[3];
  const double d = curve.parameters[4];
  const double e = curve.parameters[5];
  const double f = curve.parameters[6];
  switch (curve.functionType) {
    case 0:
      return std::pow(value, g);
    case 1:
      return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) : 0.0;
    case 2:
      return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) + c : c;
    case 3:
      return value >= d ? std::pow(a * value + b, g) : c * value;
    case 4:
      return value >= d ? std::pow(a * value + b, g) + e : c * value + f;
    default:
      return value;
  }
}

std::array<double, 3> multiply(Matrix3 matrix, std::array<double, 3> vector) {
  return {
    matrix.values[0] * vector[0] + matrix.values[1] * vector[1] + matrix.values[2] * vector[2],
    matrix.values[3] * vector[0] + matrix.values[4] * vector[1] + matrix.values[5] * vector[2],
    matrix.values[6] * vector[0] + matrix.values[7] * vector[1] + matrix.values[8] * vector[2]
  };
}

std::array<double, 3> multiplyAffine(const MatrixStage& matrix, std::array<double, 3> vector) {
  std::array<double, 3> output = multiply(matrix.matrix, vector);
  output[0] += matrix.offsets[0];
  output[1] += matrix.offsets[1];
  output[2] += matrix.offsets[2];
  return output;
}

std::size_t clutIndex(const A2BClut& clut, std::uint32_t red, std::uint32_t green, std::uint32_t blue) {
  return ((static_cast<std::size_t>(red) * clut.gridPoints[1] + green) * clut.gridPoints[2] + blue) * clut.outputChannels;
}

std::array<double, 3> clutValue(const A2BClut& clut, std::uint32_t red, std::uint32_t green, std::uint32_t blue) {
  const std::size_t index = clutIndex(clut, red, green, blue);
  return { clut.values[index], clut.values[index + 1], clut.values[index + 2] };
}

std::array<double, 3> evaluateLinearClut(const A2BClut& clut, std::array<double, 3> input) {
  const std::array<std::uint32_t, 3> maxIndex{
    clut.gridPoints[0] - 1,
    clut.gridPoints[1] - 1,
    clut.gridPoints[2] - 1
  };
  std::array<std::uint32_t, 3> left{};
  std::array<std::uint32_t, 3> right{};
  std::array<double, 3> mix{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const double position = std::clamp(input[axis], 0.0, 1.0) * static_cast<double>(maxIndex[axis]);
    left[axis] = static_cast<std::uint32_t>(std::floor(position));
    right[axis] = std::min(left[axis] + 1, maxIndex[axis]);
    mix[axis] = position - static_cast<double>(left[axis]);
  }

  std::array<double, 3> output{};
  for (std::uint32_t r = 0; r < 2; ++r) {
    const double rw = r == 0 ? 1.0 - mix[0] : mix[0];
    const std::uint32_t ri = r == 0 ? left[0] : right[0];
    for (std::uint32_t g = 0; g < 2; ++g) {
      const double gw = g == 0 ? 1.0 - mix[1] : mix[1];
      const std::uint32_t gi = g == 0 ? left[1] : right[1];
      for (std::uint32_t b = 0; b < 2; ++b) {
        const double bw = b == 0 ? 1.0 - mix[2] : mix[2];
        const std::uint32_t bi = b == 0 ? left[2] : right[2];
        const std::array<double, 3> value = clutValue(clut, ri, gi, bi);
        const double weight = rw * gw * bw;
        output[0] += value[0] * weight;
        output[1] += value[1] * weight;
        output[2] += value[2] * weight;
      }
    }
  }
  return output;
}

void addWeightedClutDelta(
  std::array<double, 3>& output,
  const std::array<double, 3>& from,
  const std::array<double, 3>& to,
  double weight
) {
  output[0] += (to[0] - from[0]) * weight;
  output[1] += (to[1] - from[1]) * weight;
  output[2] += (to[2] - from[2]) * weight;
}

std::array<double, 3> evaluateTetrahedralClut(const A2BClut& clut, std::array<double, 3> input) {
  const std::array<std::uint32_t, 3> maxIndex{
    clut.gridPoints[0] - 1,
    clut.gridPoints[1] - 1,
    clut.gridPoints[2] - 1
  };
  std::array<std::uint32_t, 3> left{};
  std::array<std::uint32_t, 3> right{};
  std::array<double, 3> mix{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const double position = std::clamp(input[axis], 0.0, 1.0) * static_cast<double>(maxIndex[axis]);
    left[axis] = static_cast<std::uint32_t>(std::floor(position));
    right[axis] = std::min(left[axis] + 1, maxIndex[axis]);
    mix[axis] = position - static_cast<double>(left[axis]);
  }

  const std::array<double, 3> c000 = clutValue(clut, left[0], left[1], left[2]);
  const std::array<double, 3> c001 = clutValue(clut, left[0], left[1], right[2]);
  const std::array<double, 3> c010 = clutValue(clut, left[0], right[1], left[2]);
  const std::array<double, 3> c011 = clutValue(clut, left[0], right[1], right[2]);
  const std::array<double, 3> c100 = clutValue(clut, right[0], left[1], left[2]);
  const std::array<double, 3> c101 = clutValue(clut, right[0], left[1], right[2]);
  const std::array<double, 3> c110 = clutValue(clut, right[0], right[1], left[2]);
  const std::array<double, 3> c111 = clutValue(clut, right[0], right[1], right[2]);
  const double fx = mix[0];
  const double fy = mix[1];
  const double fz = mix[2];
  std::array<double, 3> output = c000;
  if (fx >= fy) {
    if (fy >= fz) {
      addWeightedClutDelta(output, c000, c100, fx);
      addWeightedClutDelta(output, c100, c110, fy);
      addWeightedClutDelta(output, c110, c111, fz);
    } else if (fx >= fz) {
      addWeightedClutDelta(output, c000, c100, fx);
      addWeightedClutDelta(output, c100, c101, fz);
      addWeightedClutDelta(output, c101, c111, fy);
    } else {
      addWeightedClutDelta(output, c000, c001, fz);
      addWeightedClutDelta(output, c001, c101, fx);
      addWeightedClutDelta(output, c101, c111, fy);
    }
  } else {
    if (fx >= fz) {
      addWeightedClutDelta(output, c000, c010, fy);
      addWeightedClutDelta(output, c010, c110, fx);
      addWeightedClutDelta(output, c110, c111, fz);
    } else if (fy >= fz) {
      addWeightedClutDelta(output, c000, c010, fy);
      addWeightedClutDelta(output, c010, c011, fz);
      addWeightedClutDelta(output, c011, c111, fx);
    } else {
      addWeightedClutDelta(output, c000, c001, fz);
      addWeightedClutDelta(output, c001, c011, fy);
      addWeightedClutDelta(output, c011, c111, fx);
    }
  }
  return output;
}

std::array<double, 3> evaluateClut(const A2BClut& clut, std::array<double, 3> input) {
  if (clut.interpolation == TransformProgramInterpolation::tetrahedral) {
    return evaluateTetrahedralClut(clut, input);
  }
  return evaluateLinearClut(clut, input);
}

std::uint32_t channelCount(ChannelLayout layout) {
  switch (layout) {
    case ChannelLayout::gray:
      return 1;
    case ChannelLayout::rgb:
    case ChannelLayout::xyz:
    case ChannelLayout::lab:
      return 3;
    case ChannelLayout::rgba:
    case ChannelLayout::cmyk:
      return 4;
  }
  return 0;
}

IccStageEndpoint endpoint(
  IccValueDomain domain,
  std::uint32_t channelCount,
  std::optional<ChannelLayout> channelModel = std::nullopt
) {
  IccStageEndpoint result;
  result.domain = domain;
  result.channelCount = channelCount;
  result.channelModel = channelModel;
  return result;
}

IccStageEndpoint deviceEndpoint(ChannelLayout channelModel) {
  return endpoint(IccValueDomain::device, channelCount(channelModel), channelModel);
}

IccStageEndpoint pcsEndpoint(std::uint32_t channelCount) {
  return endpoint(IccValueDomain::pcs, channelCount);
}

IccStageEndpoint unspecifiedEndpoint(std::uint32_t channelCount) {
  return endpoint(IccValueDomain::unspecified, channelCount);
}

std::vector<ToneCurveInfo> curveVector(const std::array<ToneCurveInfo, 3>& curves) {
  return { curves[0], curves[1], curves[2] };
}

std::vector<ToneCurveInfo> curveVector(const std::array<ToneCurveInfo, 4>& curves) {
  return { curves[0], curves[1], curves[2], curves[3] };
}

bool matrixIsIdentity(const Matrix3& matrix) {
  const Matrix3 identity = identityMatrix();
  for (std::size_t index = 0; index < matrix.values.size(); ++index) {
    if (std::abs(matrix.values[index] - identity.values[index]) > 0.000000000001) {
      return false;
    }
  }
  return true;
}

bool matrixStageIsIdentity(const MatrixStage& matrix) {
  if (!matrixIsIdentity(matrix.matrix)) {
    return false;
  }
  return std::all_of(matrix.offsets.begin(), matrix.offsets.end(), [](double value) {
    return std::abs(value) <= 0.000000000001;
  });
}

IccPipelineStage curveStage(
  IccStageEndpoint input,
  IccStageEndpoint output,
  std::vector<ToneCurveInfo> curves
) {
  IccPipelineStage stage;
  stage.kind = IccPipelineStageKind::curveSet;
  stage.input = std::move(input);
  stage.output = std::move(output);
  stage.curves = std::move(curves);
  return stage;
}

IccPipelineStage matrixStage(
  IccStageEndpoint input,
  IccStageEndpoint output,
  MatrixStage matrix
) {
  IccPipelineStage stage;
  stage.kind = IccPipelineStageKind::matrix;
  stage.input = std::move(input);
  stage.output = std::move(output);
  stage.matrix = matrix;
  return stage;
}

IccPipelineStage clutStageByArity(A2BClut clut) {
  IccPipelineStage stage;
  stage.kind = IccPipelineStageKind::clut;
  stage.input = unspecifiedEndpoint(clut.inputChannels);
  stage.output = unspecifiedEndpoint(clut.outputChannels);
  stage.clut = std::move(clut);
  return stage;
}

MatrixStage matrixStageFromMatrix3(Matrix3 matrix) {
  MatrixStage stage;
  stage.matrix = matrix;
  return stage;
}

IccStagePipeline pipelineFromRgbA2B(const RgbA2B& parsed) {
  IccStagePipeline pipeline;
  pipeline.typeSignature = parsed.typeSignature;
  pipeline.input = deviceEndpoint(ChannelLayout::rgb);
  pipeline.output = pcsEndpoint(3);
  pipeline.stages.push_back(curveStage(
    deviceEndpoint(ChannelLayout::rgb),
    deviceEndpoint(ChannelLayout::rgb),
    curveVector(parsed.inputCurves)
  ));
  if (parsed.clut) {
    if (!matrixIsIdentity(parsed.inputMatrix)) {
      pipeline.stages.push_back(matrixStage(
        deviceEndpoint(ChannelLayout::rgb),
        deviceEndpoint(ChannelLayout::rgb),
        matrixStageFromMatrix3(parsed.inputMatrix)
      ));
    }
    pipeline.stages.push_back(clutStageByArity(*parsed.clut));
  }
  if (parsed.middleCurves) {
    pipeline.stages.push_back(curveStage(unspecifiedEndpoint(3), unspecifiedEndpoint(3), curveVector(*parsed.middleCurves)));
  }
  if (parsed.postClutMatrix && !matrixStageIsIdentity(*parsed.postClutMatrix)) {
    pipeline.stages.push_back(matrixStage(unspecifiedEndpoint(3), pcsEndpoint(3), *parsed.postClutMatrix));
  }
  pipeline.stages.push_back(curveStage(pcsEndpoint(3), pcsEndpoint(3), curveVector(parsed.outputCurves)));
  return pipeline;
}

IccStagePipeline pipelineFromPcsToCmykB2A(const DeviceB2A& parsed) {
  IccStagePipeline pipeline;
  pipeline.typeSignature = parsed.typeSignature;
  pipeline.input = pcsEndpoint(3);
  pipeline.output = deviceEndpoint(ChannelLayout::cmyk);
  pipeline.stages.push_back(curveStage(pcsEndpoint(3), pcsEndpoint(3), curveVector(parsed.inputCurves)));
  if (parsed.middleCurves) {
    pipeline.stages.push_back(curveStage(unspecifiedEndpoint(3), unspecifiedEndpoint(3), curveVector(*parsed.middleCurves)));
  }
  if (parsed.clut) {
    if (!matrixIsIdentity(parsed.inputMatrix)) {
      pipeline.stages.push_back(matrixStage(unspecifiedEndpoint(3), unspecifiedEndpoint(3), matrixStageFromMatrix3(parsed.inputMatrix)));
    }
    IccPipelineStage stage = clutStageByArity(*parsed.clut);
    stage.output = deviceEndpoint(ChannelLayout::cmyk);
    pipeline.stages.push_back(std::move(stage));
  }
  pipeline.stages.push_back(curveStage(
    deviceEndpoint(ChannelLayout::cmyk),
    deviceEndpoint(ChannelLayout::cmyk),
    curveVector(parsed.outputCurves)
  ));
  return pipeline;
}

} // namespace

std::optional<RgbA2B> parseRgbA2B(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 4) {
    return std::nullopt;
  }
  RgbA2B output;
  output.typeSignature = fourccAt(bytes, 0);
  output.inputMatrix = identityMatrix();

  std::optional<A2BClut> clut;
  if (output.typeSignature == "mft1") {
    clut = parseMft1(bytes, output);
  } else if (output.typeSignature == "mft2") {
    clut = parseMft2(bytes, output);
  } else if (output.typeSignature == "mAB ") {
    clut = parseMab(bytes, output);
  }
  if (!clut) {
    return std::nullopt;
  }
  if (!clut->values.empty()) {
    output.clut = std::move(*clut);
  }
  return output;
}

std::optional<DeviceB2A> parsePcsToCmykB2A(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 4) {
    return std::nullopt;
  }
  DeviceB2A output;
  output.typeSignature = fourccAt(bytes, 0);
  output.inputMatrix = identityMatrix();

  std::optional<A2BClut> clut;
  if (output.typeSignature == "mft1") {
    clut = parseMft1B2A(bytes, output);
  } else if (output.typeSignature == "mft2") {
    clut = parseMft2B2A(bytes, output);
  }
  if (!clut) {
    return std::nullopt;
  }
  if (!clut->values.empty()) {
    output.clut = std::move(*clut);
  }
  return output;
}

std::optional<IccStagePipeline> parseRgbA2BPipeline(std::span<const std::uint8_t> bytes) {
  const std::optional<RgbA2B> parsed = parseRgbA2B(bytes);
  if (!parsed) {
    return std::nullopt;
  }
  return pipelineFromRgbA2B(*parsed);
}

std::optional<IccStagePipeline> parsePcsToCmykB2APipeline(std::span<const std::uint8_t> bytes) {
  const std::optional<DeviceB2A> parsed = parsePcsToCmykB2A(bytes);
  if (!parsed) {
    return std::nullopt;
  }
  return pipelineFromPcsToCmykB2A(*parsed);
}

std::array<double, 3> evaluateRgbA2B(const RgbA2B& evaluator, std::array<double, 3> rgb) {
  std::array<double, 3> value{
    evaluateToneCurve(evaluator.inputCurves[0], rgb[0]),
    evaluateToneCurve(evaluator.inputCurves[1], rgb[1]),
    evaluateToneCurve(evaluator.inputCurves[2], rgb[2])
  };
  value = multiply(evaluator.inputMatrix, value);
  if (evaluator.clut) {
    value = evaluateClut(*evaluator.clut, value);
  }
  if (evaluator.middleCurves) {
    value = {
      evaluateToneCurve((*evaluator.middleCurves)[0], value[0]),
      evaluateToneCurve((*evaluator.middleCurves)[1], value[1]),
      evaluateToneCurve((*evaluator.middleCurves)[2], value[2])
    };
  }
  if (evaluator.postClutMatrix) {
    value = multiplyAffine(*evaluator.postClutMatrix, value);
  }
  value = {
    evaluateToneCurve(evaluator.outputCurves[0], value[0]),
    evaluateToneCurve(evaluator.outputCurves[1], value[1]),
    evaluateToneCurve(evaluator.outputCurves[2], value[2])
  };
  return value;
}

TransformProgramClut transformProgramClutFromA2B(const A2BClut& clut) {
  TransformProgramClut output;
  output.inputChannels = clut.inputChannels;
  output.outputChannels = clut.outputChannels;
  output.gridPoints = clut.gridPoints;
  output.values = clut.values;
  output.interpolation = clut.interpolation;
  return output;
}

} // namespace ocl::coloragent::detail
