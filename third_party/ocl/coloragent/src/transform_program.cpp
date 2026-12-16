#include "ocl/coloragent/detail/transform_program.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace ocl::coloragent {

D50Lab d50XyzToLab(D50LinearXyz xyz) {
  constexpr double epsilon = 216.0 / 24389.0;
  constexpr double kappa = 24389.0 / 27.0;
  const auto f = [](double value) {
    return value > epsilon
      ? std::cbrt(value)
      : (kappa * value + 16.0) / 116.0;
  };
  const double fx = f(std::max(0.0, xyz.x / 0.9642));
  const double fy = f(std::max(0.0, xyz.y));
  const double fz = f(std::max(0.0, xyz.z / 0.8249));
  return {
    116.0 * fy - 16.0,
    500.0 * (fx - fy),
    200.0 * (fy - fz)
  };
}

namespace {

std::string executorToken(ExecutionExecutor executor) {
  switch (executor) {
    case ExecutionExecutor::automatic:
      return "automatic";
    case ExecutionExecutor::scalarCpu:
      return "scalar-cpu";
    case ExecutionExecutor::cpu:
      return "cpu";
    case ExecutionExecutor::gpu:
      return "gpu";
  }
  return "scalar-cpu";
}

std::string conformanceToken(ExecutionConformance conformance) {
  switch (conformance) {
    case ExecutionConformance::reference:
      return "reference";
    case ExecutionConformance::bounded:
      return "bounded";
    case ExecutionConformance::implementationDefined:
      return "implementation-defined";
  }
  return "reference";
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

std::array<double, 3> multiply(
  const Matrix3& matrix,
  const std::array<double, 3>& vector
) {
  return {
    matrix.values[0] * vector[0] + matrix.values[1] * vector[1] + matrix.values[2] * vector[2],
    matrix.values[3] * vector[0] + matrix.values[4] * vector[1] + matrix.values[5] * vector[2],
    matrix.values[6] * vector[0] + matrix.values[7] * vector[1] + matrix.values[8] * vector[2]
  };
}

std::array<double, 3> multiplyAffine(
  const TransformProgramOperation& operation,
  const std::array<double, 3>& vector
) {
  std::array<double, 3> output = multiply(operation.matrix, vector);
  output[0] += operation.matrixOffsets[0];
  output[1] += operation.matrixOffsets[1];
  output[2] += operation.matrixOffsets[2];
  return output;
}

std::uint32_t sampleMax(std::uint16_t bitDepth) {
  if (bitDepth == 0 || bitDepth > 16) {
    throw std::invalid_argument("ColorAgent bit depth must be in 1..16");
  }
  return bitDepth == 16 ? 0xffffu : ((1u << bitDepth) - 1u);
}

std::size_t channelCount(ChannelLayout layout) {
  switch (layout) {
    case ChannelLayout::gray:
      return 1;
    case ChannelLayout::rgb:
      return 3;
    case ChannelLayout::rgba:
      return 4;
    case ChannelLayout::xyz:
      return 3;
    case ChannelLayout::lab:
      return 3;
    case ChannelLayout::cmyk:
      return 4;
  }
  return 0;
}

std::size_t sampleBytes(SampleStorage storage) {
  switch (storage) {
    case SampleStorage::u8:
      return 1;
    case SampleStorage::u16le:
      return 2;
    case SampleStorage::f32:
      return 4;
    case SampleStorage::f64:
      return 8;
  }
  return 0;
}

bool sourceStorageSupportsBitDepth(SampleStorage storage, std::uint16_t bitDepth) {
  switch (storage) {
    case SampleStorage::u8:
      return bitDepth >= 1 && bitDepth <= 8;
    case SampleStorage::u16le:
      return bitDepth >= 1 && bitDepth <= 16;
    case SampleStorage::f32:
      return bitDepth == 32;
    case SampleStorage::f64:
      return bitDepth == 64;
  }
  return false;
}

std::uint32_t readU16Le(const std::byte* data) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(data);
  return static_cast<std::uint32_t>(bytes[0]) |
    (static_cast<std::uint32_t>(bytes[1]) << 8);
}

double readSample(const std::byte* data, SampleStorage storage, std::uint16_t bitDepth) {
  switch (storage) {
    case SampleStorage::u8:
      return static_cast<double>(
        std::min<std::uint32_t>(*reinterpret_cast<const std::uint8_t*>(data), sampleMax(bitDepth))
      ) / static_cast<double>(sampleMax(bitDepth));
    case SampleStorage::u16le:
      return static_cast<double>(std::min(readU16Le(data), sampleMax(bitDepth))) /
        static_cast<double>(sampleMax(bitDepth));
    case SampleStorage::f32: {
      float value = 0.0f;
      std::memcpy(&value, data, sizeof(value));
      if (!std::isfinite(value)) {
        throw std::invalid_argument("ColorAgent floating-point source sample must be finite");
      }
      return static_cast<double>(value);
    }
    case SampleStorage::f64: {
      double value = 0.0;
      std::memcpy(&value, data, sizeof(value));
      if (!std::isfinite(value)) {
        throw std::invalid_argument("ColorAgent floating-point source sample must be finite");
      }
      return value;
    }
  }
  return 0.0;
}

void writeF64(std::byte* data, double value) {
  std::memcpy(data, &value, sizeof(value));
}

void writeF32(std::byte* data, double value) {
  const float stored = static_cast<float>(value);
  std::memcpy(data, &stored, sizeof(stored));
}

void writeU8(std::byte* data, std::uint8_t value) {
  *reinterpret_cast<std::uint8_t*>(data) = value;
}

void writeU16Le(std::byte* data, std::uint16_t value) {
  auto* bytes = reinterpret_cast<std::uint8_t*>(data);
  bytes[0] = static_cast<std::uint8_t>(value & 0xffu);
  bytes[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
}

double encodeLinearSrgb(double value) {
  const double clamped = std::clamp(value, 0.0, 1.0);
  return clamped <= 0.0031308
    ? clamped * 12.92
    : 1.055 * std::pow(clamped, 1.0 / 2.4) - 0.055;
}

std::optional<double> gammaTransferValue(std::string_view transferFunction) {
  constexpr std::string_view prefix = "gamma:value=";
  if (transferFunction.substr(0, prefix.size()) != prefix) {
    return std::nullopt;
  }
  const std::string value(transferFunction.substr(prefix.size()));
  std::size_t consumed = 0;
  const double gamma = std::stod(value, &consumed);
  if (consumed != value.size() || !std::isfinite(gamma) || gamma <= 0.0) {
    return std::nullopt;
  }
  return gamma;
}

std::optional<std::string> expectedOutputTransferFunction(const DestinationSpec& destination);

double encodeWithToneCurve(double value, const ToneCurveInfo& curve) {
  value = std::max(0.0, value);
  switch (curve.kind) {
    case ToneCurveKind::identity:
      return value;
    case ToneCurveKind::gamma:
      return std::pow(value, 1.0 / curve.gamma);
    case ToneCurveKind::table:
      if (curve.table.empty()) {
        return value;
      }
      {
        const double target = std::clamp(value, 0.0, 1.0);
        for (std::size_t index = 1; index < curve.table.size(); ++index) {
          const double lo = curve.table[index - 1];
          const double hi = curve.table[index];
          if (target <= hi || index == curve.table.size() - 1) {
            const double denom = std::max(hi - lo, 0.000001);
            const double t = std::clamp((target - lo) / denom, 0.0, 1.0);
            return (static_cast<double>(index) - 1.0 + t) /
              static_cast<double>(curve.table.size() - 1);
          }
        }
        return 1.0;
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
      return std::pow(value, 1.0 / g);
    case 1:
      return (std::pow(value, 1.0 / g) - b) / a;
    case 2:
      return (std::pow(std::max(value - c, 0.0), 1.0 / g) - b) / a;
    case 3: {
      const double yd = std::pow(a * d + b, g);
      return value >= yd ? (std::pow(value, 1.0 / g) - b) / a : value / c;
    }
    case 4: {
      const double yd = std::pow(a * d + b, g) + e;
      return value >= yd ? (std::pow(std::max(value - e, 0.0), 1.0 / g) - b) / a :
        (value - f) / c;
    }
    default:
      return value;
  }
}

bool profileTrcOutputEncodingExecutable(const TransformProgramOperation& outputEncoding) {
  return outputEncoding.transferFunction == "profile-trc" &&
    outputEncoding.transferEncoding == TransferEncoding::profileEncoded;
}

bool outputEncodingMatchesDestination(
  const DestinationSpec& destination,
  const TransformProgramOperation& outputEncoding
) {
  const auto transferFunction = expectedOutputTransferFunction(destination);
  if (transferFunction.has_value()) {
    return outputEncoding.transferFunction == *transferFunction;
  }
  return profileTrcOutputEncodingExecutable(outputEncoding);
}

double encodeDestinationSample(
  const TransformProgram& program,
  double value,
  std::size_t channel
) {
  if (program.destination.transferEncoding == TransferEncoding::linear ||
      program.operations.back().transferFunction == "linear") {
    return value;
  }
  const TransformProgramOperation& outputEncoding = program.operations.back();
  if (outputEncoding.transferFunction == "profile-trc") {
    return encodeWithToneCurve(value, outputEncoding.curves[channel]);
  }
  if (outputEncoding.transferFunction == "srgb-iec61966-2-1") {
    return encodeLinearSrgb(value);
  }
  if (outputEncoding.transferFunction == "profile-lut-output") {
    return value;
  }
  if (const std::optional<double> gamma = gammaTransferValue(outputEncoding.transferFunction)) {
    return std::pow(std::clamp(value, 0.0, 1.0), 1.0 / *gamma);
  }
  throw std::invalid_argument("ColorAgent destination profile transfer function is not executable");
}

void writeNormalizedSample(
  std::byte* data,
  SampleStorage storage,
  std::uint16_t bitDepth,
  double value
) {
  if (storage == SampleStorage::f32) {
    writeF32(data, value);
    return;
  }
  if (storage == SampleStorage::f64) {
    writeF64(data, value);
    return;
  }
  const double clamped = std::clamp(value, 0.0, 1.0);
  const double max = static_cast<double>(sampleMax(bitDepth));
  const auto quantized = static_cast<std::uint32_t>(std::clamp(std::floor(clamped * max + 0.5), 0.0, max));
  if (storage == SampleStorage::u8) {
    writeU8(data, static_cast<std::uint8_t>(quantized));
    return;
  }
  if (storage == SampleStorage::u16le) {
    writeU16Le(data, static_cast<std::uint16_t>(quantized));
    return;
  }
  throw std::invalid_argument("ColorAgent destination sample storage is not executable");
}

enum class DestinationWriteKind {
  unsupported,
  linearFloat,
  profileEncodedInteger
};

DestinationWriteKind destinationWriteKind(
  const TransformProgram& program,
  const BufferView& destination
) {
  if (destination.format.channelLayout != program.destination.channelLayout ||
      destination.format.sampleStorage != program.destination.sampleStorage) {
    return DestinationWriteKind::unsupported;
  }
  if (program.destination.transferEncoding == TransferEncoding::linear &&
      (program.destination.sampleStorage == SampleStorage::f32 ||
       program.destination.sampleStorage == SampleStorage::f64) &&
      (program.destination.channelLayout == ChannelLayout::rgb ||
       program.destination.channelLayout == ChannelLayout::rgba)) {
    return DestinationWriteKind::linearFloat;
  }
  if (program.destination.transferEncoding == TransferEncoding::profileEncoded &&
      (program.destination.sampleStorage == SampleStorage::u8 ||
       program.destination.sampleStorage == SampleStorage::u16le) &&
      (program.destination.channelLayout == ChannelLayout::rgb ||
       program.destination.channelLayout == ChannelLayout::rgba ||
       program.destination.channelLayout == ChannelLayout::cmyk)) {
    return DestinationWriteKind::profileEncodedInteger;
  }
  return DestinationWriteKind::unsupported;
}

std::optional<std::string> expectedOutputTransferFunction(const DestinationSpec& destination) {
  if (destination.transferEncoding == TransferEncoding::linear) {
    return std::string("linear");
  }
  const std::string canonical = canonicalProfileToken(destination.profile);
  if (canonical == kSrgbProfile || canonical == kDisplayP3Profile) {
    return std::string("srgb-iec61966-2-1");
  }
  if (canonical == kAdobeRgbProfile) {
    return std::string("gamma:value=2.199218750");
  }
  if (canonical == kDciP3Profile) {
    return std::string("gamma:value=2.601562500");
  }
  if (canonical == kUsWebCoatedSwopProfile) {
    return std::string("profile-lut-output");
  }
  if (canonical == kSrgbLinearProfile ||
      canonical == kAdobeRgbLinearProfile ||
      canonical == kDisplayP3LinearProfile ||
      canonical == kDciP3LinearProfile ||
      canonical == kRec2020LinearProfile ||
      canonical == kAces2065LinearProfile ||
      canonical == kAcesAp1LinearProfile ||
      canonical == kRommLinearProfile) {
    return std::string("linear");
  }
  return std::nullopt;
}

struct MatrixShaperProgramView {
  const TransformProgramOperation* curves = nullptr;
  const TransformProgramOperation* sourceToPcs = nullptr;
  const TransformProgramOperation* pcsToDestination = nullptr;
  const TransformProgramOperation* outputEncoding = nullptr;
  ChannelLayout inputLayout = ChannelLayout::rgb;
};

struct LutRgbProgramView {
  const TransformProgramOperation* inputCurves = nullptr;
  const TransformProgramOperation* clut = nullptr;
  const TransformProgramOperation* middleCurves = nullptr;
  const TransformProgramOperation* postClutMatrix = nullptr;
  const TransformProgramOperation* outputCurves = nullptr;
  const TransformProgramOperation* pcsToDestination = nullptr;
  const TransformProgramOperation* outputEncoding = nullptr;
};

struct PcsToDeviceProgramView {
  const TransformProgramOperation* sourceCurves = nullptr;
  const TransformProgramOperation* sourceToPcs = nullptr;
  const TransformProgramOperation* xyzToLab = nullptr;
  const TransformProgramOperation* bCurves = nullptr;
  const TransformProgramOperation* clut = nullptr;
  const TransformProgramOperation* aCurves = nullptr;
  const TransformProgramOperation* outputEncoding = nullptr;
};

const TransformProgramOperation& requireOperationAt(
  const TransformProgram& program,
  std::size_t index,
  TransformProgramOperationKind kind
) {
  if (index >= program.operations.size() || program.operations[index].kind != kind) {
    throw std::invalid_argument("ColorAgent transform program operation topology is not executable by this backend");
  }
  return program.operations[index];
}

void requireStageContract(
  const TransformProgramOperation& operation,
  ChannelLayout input,
  ChannelLayout output,
  const char* reason
) {
  if (operation.inputChannelLayout != input || operation.outputChannelLayout != output) {
    throw std::invalid_argument(reason);
  }
  if (operation.inputChannelCount != channelCount(input) ||
      operation.outputChannelCount != channelCount(output)) {
    throw std::invalid_argument(reason);
  }
}

void requireStageRole(
  const TransformProgramOperation& operation,
  TransformProgramStageRole role,
  const char* message
) {
  if (operation.stageRole != role) {
    throw std::invalid_argument(message);
  }
}

MatrixShaperProgramView validateMatrixShaperProgram(const TransformProgram& program) {
  MatrixShaperProgramView view;
  if (program.kind == TransformProgramKind::matrixShaperRgb) {
    if (program.operations.size() != 4) {
      throw std::invalid_argument("ColorAgent RGB transform program operation count does not match the executable topology");
    }
    view.curves = &requireOperationAt(program, 0, TransformProgramOperationKind::inputTransferCurves);
    view.sourceToPcs = &requireOperationAt(program, 1, TransformProgramOperationKind::sourceToPcsD50Matrix);
    view.pcsToDestination = &requireOperationAt(program, 2, TransformProgramOperationKind::pcsD50ToDestinationMatrix);
    view.outputEncoding = &requireOperationAt(program, 3, TransformProgramOperationKind::outputEncoding);
    requireStageContract(*view.curves, ChannelLayout::rgb, ChannelLayout::rgb, "ColorAgent RGB program input curves must consume RGB");
    requireStageContract(*view.sourceToPcs, ChannelLayout::rgb, ChannelLayout::xyz, "ColorAgent source-to-PCS operation must produce PCS XYZ");
    requireStageContract(*view.pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb, "ColorAgent PCS-to-destination operation must consume PCS XYZ and produce RGB");
    view.inputLayout = ChannelLayout::rgb;
  } else if (program.kind == TransformProgramKind::matrixShaperGray) {
    if (program.operations.size() != 3) {
      throw std::invalid_argument("ColorAgent Gray transform program operation count does not match the executable topology");
    }
    view.curves = &requireOperationAt(program, 0, TransformProgramOperationKind::inputTransferCurves);
    const TransformProgramOperation& neutral =
      requireOperationAt(program, 1, TransformProgramOperationKind::grayToRgbNeutral);
    view.outputEncoding = &requireOperationAt(program, 2, TransformProgramOperationKind::outputEncoding);
    requireStageContract(*view.curves, ChannelLayout::gray, ChannelLayout::gray, "ColorAgent Gray program input curves must consume Gray");
    requireStageContract(neutral, ChannelLayout::gray, ChannelLayout::rgb, "ColorAgent Gray neutral operation must produce RGB");
    view.inputLayout = ChannelLayout::gray;
  } else {
    throw std::invalid_argument("ColorAgent transform program kind is not executable by this backend");
  }
  if (view.outputEncoding->outputChannelLayout != program.destination.channelLayout ||
      view.outputEncoding->transferEncoding != program.destination.transferEncoding) {
    throw std::invalid_argument("ColorAgent output encoding operation does not match the destination contract");
  }
  if (!outputEncodingMatchesDestination(program.destination, *view.outputEncoding)) {
    throw std::invalid_argument("ColorAgent output encoding operation does not match the destination profile transfer function");
  }
  return view;
}

LutRgbProgramView validateLutRgbProgram(const TransformProgram& program) {
  if (program.kind != TransformProgramKind::lutRgb) {
    throw std::invalid_argument("ColorAgent transform program kind is not an RGB LUT program");
  }
  const std::size_t minimumCount = 4;
  const std::size_t maximumCount = 7;
  if (program.operations.size() < minimumCount || program.operations.size() > maximumCount) {
    throw std::invalid_argument("ColorAgent RGB LUT transform program operation count does not match the executable topology");
  }

  LutRgbProgramView view;
  std::size_t index = 0;
  view.inputCurves = &requireOperationAt(program, index++, TransformProgramOperationKind::inputTransferCurves);
  requireStageRole(*view.inputCurves, TransformProgramStageRole::iccAtoBInputCurves,
    "ColorAgent RGB LUT input operation role does not match the executable topology");
  if (index < program.operations.size() && program.operations[index].kind == TransformProgramOperationKind::lutClut) {
    requireStageRole(program.operations[index], TransformProgramStageRole::iccAtoBClut,
      "ColorAgent RGB LUT CLUT operation role does not match the executable topology");
    view.clut = &program.operations[index++];
  }
  if (index < program.operations.size() &&
      program.operations[index].kind == TransformProgramOperationKind::inputTransferCurves &&
      program.operations[index].stageRole == TransformProgramStageRole::iccAtoBMiddleCurves) {
    view.middleCurves = &program.operations[index++];
  }
  if (index < program.operations.size() &&
      program.operations[index].kind == TransformProgramOperationKind::sourceToPcsD50Matrix &&
      program.operations[index].stageRole == TransformProgramStageRole::iccAtoBMatrix) {
    view.postClutMatrix = &program.operations[index++];
  }
  view.outputCurves = &requireOperationAt(program, index++, TransformProgramOperationKind::inputTransferCurves);
  requireStageRole(*view.outputCurves, TransformProgramStageRole::iccAtoBOutputCurves,
    "ColorAgent RGB LUT output operation role does not match the executable topology");
  view.pcsToDestination = &requireOperationAt(program, index++, TransformProgramOperationKind::pcsD50ToDestinationMatrix);
  requireStageRole(*view.pcsToDestination, TransformProgramStageRole::pcsD50ToDestinationMatrix,
    "ColorAgent RGB LUT PCS-to-destination operation role does not match the executable topology");
  view.outputEncoding = &requireOperationAt(program, index++, TransformProgramOperationKind::outputEncoding);
  requireStageRole(*view.outputEncoding, TransformProgramStageRole::outputEncoding,
    "ColorAgent RGB LUT output encoding role does not match the executable topology");
  if (index != program.operations.size()) {
    throw std::invalid_argument("ColorAgent RGB LUT transform program has trailing operations outside the executable topology");
  }
  if ((view.middleCurves == nullptr) != (view.postClutMatrix == nullptr)) {
    throw std::invalid_argument("ColorAgent RGB LUT M curves and matrix must appear together");
  }

  requireStageContract(*view.inputCurves, ChannelLayout::rgb, ChannelLayout::rgb, "ColorAgent RGB LUT input curves must consume RGB");
  if (view.clut != nullptr) {
    requireStageContract(*view.clut, ChannelLayout::rgb, ChannelLayout::rgb, "ColorAgent RGB LUT CLUT operation must consume RGB");
  }
  if (view.middleCurves != nullptr) {
    requireStageContract(*view.middleCurves, ChannelLayout::rgb, ChannelLayout::rgb, "ColorAgent RGB LUT M curves must consume RGB");
  }
  if (view.postClutMatrix != nullptr) {
    requireStageContract(*view.postClutMatrix, ChannelLayout::rgb, ChannelLayout::xyz, "ColorAgent RGB LUT matrix must produce PCS XYZ");
  }
  requireStageContract(*view.outputCurves, ChannelLayout::xyz, ChannelLayout::xyz, "ColorAgent RGB LUT output curves must produce PCS XYZ");
  requireStageContract(*view.pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb, "ColorAgent PCS-to-destination operation must consume PCS XYZ and produce RGB");
  if (view.clut != nullptr) {
    if (view.clut->clut.inputChannels != 3 ||
        view.clut->clut.outputChannels != 3 ||
        view.clut->clut.gridPoints.size() != 3 ||
        view.clut->clut.gridPoints[0] < 2 ||
        view.clut->clut.gridPoints[1] < 2 ||
        view.clut->clut.gridPoints[2] < 2) {
      throw std::invalid_argument("ColorAgent RGB LUT CLUT shape is not executable by this backend");
    }
    const std::size_t expectedValues =
      static_cast<std::size_t>(view.clut->clut.gridPoints[0]) *
      view.clut->clut.gridPoints[1] *
      view.clut->clut.gridPoints[2] *
      view.clut->clut.outputChannels;
    if (view.clut->clut.values.size() != expectedValues) {
      throw std::invalid_argument("ColorAgent RGB LUT CLUT value count does not match its grid");
    }
    if (view.clut->clut.interpolation != TransformProgramInterpolation::linear &&
        view.clut->clut.interpolation != TransformProgramInterpolation::tetrahedral) {
      throw std::invalid_argument("ColorAgent RGB LUT interpolation is not executable by this backend");
    }
  }
  if (view.outputEncoding->outputChannelLayout != program.destination.channelLayout ||
      view.outputEncoding->transferEncoding != program.destination.transferEncoding) {
    throw std::invalid_argument("ColorAgent output encoding operation does not match the destination contract");
  }
  if (!outputEncodingMatchesDestination(program.destination, *view.outputEncoding)) {
    throw std::invalid_argument("ColorAgent output encoding operation does not match the destination profile transfer function");
  }
  return view;
}

PcsToDeviceProgramView validatePcsToDeviceProgram(const TransformProgram& program) {
  if (program.kind != TransformProgramKind::lutPcsToDevice) {
    throw std::invalid_argument("ColorAgent transform program kind is not a PCS-to-device LUT program");
  }
  if (program.operations.size() != 7) {
    throw std::invalid_argument("ColorAgent PCS-to-device LUT operation count does not match the executable topology");
  }

  PcsToDeviceProgramView view;
  view.sourceCurves = &requireOperationAt(program, 0, TransformProgramOperationKind::inputTransferCurves);
  view.sourceToPcs = &requireOperationAt(program, 1, TransformProgramOperationKind::sourceToPcsD50Matrix);
  view.xyzToLab = &requireOperationAt(program, 2, TransformProgramOperationKind::pcsD50XyzToLab);
  view.bCurves = &requireOperationAt(program, 3, TransformProgramOperationKind::inputTransferCurves);
  view.clut = &requireOperationAt(program, 4, TransformProgramOperationKind::lutClut);
  view.aCurves = &requireOperationAt(program, 5, TransformProgramOperationKind::inputTransferCurves);
  view.outputEncoding = &requireOperationAt(program, 6, TransformProgramOperationKind::outputEncoding);
  requireStageContract(*view.sourceCurves, ChannelLayout::rgb, ChannelLayout::rgb, "ColorAgent PCS-to-device source curves must consume RGB");
  requireStageContract(*view.sourceToPcs, ChannelLayout::rgb, ChannelLayout::xyz, "ColorAgent PCS-to-device source matrix must produce PCS XYZ");
  requireStageContract(*view.xyzToLab, ChannelLayout::xyz, ChannelLayout::lab, "ColorAgent PCS-to-device Lab conversion must consume PCS XYZ");
  requireStageContract(*view.bCurves, ChannelLayout::lab, ChannelLayout::lab, "ColorAgent PCS-to-device B curves must consume PCS Lab");
  requireStageContract(*view.clut, ChannelLayout::lab, ChannelLayout::cmyk, "ColorAgent PCS-to-device CLUT must produce CMYK");
  requireStageContract(*view.aCurves, ChannelLayout::cmyk, ChannelLayout::cmyk, "ColorAgent PCS-to-device A curves must produce CMYK");
  if (view.clut->clut.inputChannels != 3 ||
      view.clut->clut.outputChannels != 4 ||
      view.clut->clut.gridPoints.size() != 3 ||
      view.clut->clut.gridPoints[0] < 2 ||
      view.clut->clut.gridPoints[1] < 2 ||
      view.clut->clut.gridPoints[2] < 2) {
    throw std::invalid_argument("ColorAgent PCS-to-device CLUT shape is not executable by this backend");
  }
  const std::size_t expectedValues =
    static_cast<std::size_t>(view.clut->clut.gridPoints[0]) *
    view.clut->clut.gridPoints[1] *
    view.clut->clut.gridPoints[2] *
    view.clut->clut.outputChannels;
  if (view.clut->clut.values.size() != expectedValues) {
    throw std::invalid_argument("ColorAgent PCS-to-device CLUT value count does not match its grid");
  }
  if (view.outputEncoding->outputChannelLayout != program.destination.channelLayout ||
      view.outputEncoding->transferEncoding != program.destination.transferEncoding) {
    throw std::invalid_argument("ColorAgent PCS-to-device output encoding does not match the destination contract");
  }
  if (!outputEncodingMatchesDestination(program.destination, *view.outputEncoding)) {
    throw std::invalid_argument("ColorAgent PCS-to-device output encoding does not match the destination profile transfer function");
  }
  return view;
}

std::size_t clutIndex(
  const TransformProgramClut& clut,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  const std::size_t greenGrid = clut.gridPoints[1];
  const std::size_t blueGrid = clut.gridPoints[2];
  return ((static_cast<std::size_t>(red) * greenGrid + green) * blueGrid + blue) * clut.outputChannels;
}

std::array<double, 3> clutValue(
  const TransformProgramClut& clut,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  const std::size_t index = clutIndex(clut, red, green, blue);
  return {
    clut.values[index],
    clut.values[index + 1],
    clut.values[index + 2]
  };
}

std::array<double, 3> evaluateLinearClut(
  const TransformProgramClut& clut,
  std::array<double, 3> input
) {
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

std::array<double, 3> evaluateTetrahedralClut(
  const TransformProgramClut& clut,
  std::array<double, 3> input
) {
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

std::array<double, 3> evaluateClut(
  const TransformProgramClut& clut,
  std::array<double, 3> input
) {
  if (clut.interpolation == TransformProgramInterpolation::tetrahedral) {
    return evaluateTetrahedralClut(clut, input);
  }
  return evaluateLinearClut(clut, input);
}

std::vector<double> clutValueVector(
  const TransformProgramClut& clut,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  const std::size_t index = clutIndex(clut, red, green, blue);
  std::vector<double> output(clut.outputChannels, 0.0);
  for (std::size_t channel = 0; channel < output.size(); ++channel) {
    output[channel] = clut.values[index + channel];
  }
  return output;
}

std::vector<double> evaluateLinearClutVector(
  const TransformProgramClut& clut,
  std::array<double, 3> input
) {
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

  std::vector<double> output(clut.outputChannels, 0.0);
  for (std::uint32_t r = 0; r < 2; ++r) {
    const double rw = r == 0 ? 1.0 - mix[0] : mix[0];
    const std::uint32_t ri = r == 0 ? left[0] : right[0];
    for (std::uint32_t g = 0; g < 2; ++g) {
      const double gw = g == 0 ? 1.0 - mix[1] : mix[1];
      const std::uint32_t gi = g == 0 ? left[1] : right[1];
      for (std::uint32_t b = 0; b < 2; ++b) {
        const double bw = b == 0 ? 1.0 - mix[2] : mix[2];
        const std::uint32_t bi = b == 0 ? left[2] : right[2];
        const std::vector<double> value = clutValueVector(clut, ri, gi, bi);
        const double weight = rw * gw * bw;
        for (std::size_t channel = 0; channel < output.size(); ++channel) {
          output[channel] += value[channel] * weight;
        }
      }
    }
  }
  return output;
}

std::array<double, 3> executeLutRgbProgram(const LutRgbProgramView& view, double red, double green, double blue) {
  std::array<double, 3> value = {
    evaluateToneCurve(view.inputCurves->curves[0], red),
    evaluateToneCurve(view.inputCurves->curves[1], green),
    evaluateToneCurve(view.inputCurves->curves[2], blue)
  };
  if (view.clut != nullptr) {
    value = multiply(view.clut->matrix, value);
    value = evaluateClut(view.clut->clut, value);
  }
  if (view.middleCurves != nullptr) {
    value = {
      evaluateToneCurve(view.middleCurves->curves[0], value[0]),
      evaluateToneCurve(view.middleCurves->curves[1], value[1]),
      evaluateToneCurve(view.middleCurves->curves[2], value[2])
    };
  }
  if (view.postClutMatrix != nullptr) {
    value = multiplyAffine(*view.postClutMatrix, value);
  }
  value = {
    evaluateToneCurve(view.outputCurves->curves[0], value[0]),
    evaluateToneCurve(view.outputCurves->curves[1], value[1]),
    evaluateToneCurve(view.outputCurves->curves[2], value[2])
  };
  return multiply(view.pcsToDestination->matrix, value);
}

std::array<double, 3> pcsXyzD50ToLabEncoded(std::array<double, 3> xyz) {
  const D50Lab lab = d50XyzToLab(D50LinearXyz{ xyz[0], xyz[1], xyz[2] });
  const double l = std::clamp(lab.l, 0.0, 100.0);
  const double a = std::clamp(lab.a, -128.0, 127.0);
  const double b = std::clamp(lab.b, -128.0, 127.0);
  return {
    l / 100.0,
    (a + 128.0) / 255.0,
    (b + 128.0) / 255.0
  };
}

std::array<double, 4> executePcsToDeviceProgram(
  const PcsToDeviceProgramView& view,
  double red,
  double green,
  double blue
) {
  std::array<double, 3> value = {
    evaluateToneCurve(view.sourceCurves->curves[0], red),
    evaluateToneCurve(view.sourceCurves->curves[1], green),
    evaluateToneCurve(view.sourceCurves->curves[2], blue)
  };
  value = multiply(view.sourceToPcs->matrix, value);
  value = pcsXyzD50ToLabEncoded(value);
  value = {
    evaluateToneCurve(view.bCurves->curves[0], value[0]),
    evaluateToneCurve(view.bCurves->curves[1], value[1]),
    evaluateToneCurve(view.bCurves->curves[2], value[2])
  };
  value = multiply(view.clut->matrix, value);
  const std::vector<double> clut = evaluateLinearClutVector(view.clut->clut, value);
  return {
    evaluateToneCurve(view.aCurves->curves[0], clut[0]),
    evaluateToneCurve(view.aCurves->curves[1], clut[1]),
    evaluateToneCurve(view.aCurves->curves[2], clut[2]),
    evaluateToneCurve(view.aCurves->curves[3], clut[3])
  };
}

std::uint32_t effectiveWidth(const BufferView& view) {
  if (view.region.width != 0) {
    return view.region.width;
  }
  if (view.width != 0) {
    return view.width;
  }
  return view.format.width;
}

std::uint32_t effectiveHeight(const BufferView& view) {
  if (view.region.height != 0) {
    return view.region.height;
  }
  if (view.height != 0) {
    return view.height;
  }
  return view.format.height;
}

std::uint32_t effectiveX(const BufferView& view) {
  return view.region.x;
}

std::uint32_t effectiveY(const BufferView& view) {
  return view.region.y;
}

std::byte* planeData(const BufferView& view, std::size_t plane) {
  if (!view.planes.empty()) {
    if (plane >= view.planes.size() || view.planes[plane].data == nullptr) {
      return nullptr;
    }
    return static_cast<std::byte*>(view.planes[plane].data) + view.planes[plane].byteOffset;
  }
  return static_cast<std::byte*>(view.data);
}

std::size_t planeByteLength(const BufferView& view, std::size_t plane) {
  if (!view.planes.empty()) {
    return plane < view.planes.size() ? view.planes[plane].byteLength : 0;
  }
  return view.byteLength;
}

std::size_t pixelStrideBytes(const BufferView& view) {
  if (!view.planes.empty() && view.planes.front().pixelStride != 0) {
    return view.planes.front().pixelStride;
  }
  if (view.pixelStride != 0) {
    return view.pixelStride;
  }
  return channelCount(view.format.channelLayout) * sampleBytes(view.format.sampleStorage);
}

std::size_t rowStrideBytes(const BufferView& view) {
  const std::size_t pixelStride = pixelStrideBytes(view);
  if (!view.planes.empty() && view.planes.front().rowStride != 0) {
    return view.planes.front().rowStride;
  }
  if (view.rowStride != 0) {
    return view.rowStride;
  }
  return static_cast<std::size_t>(effectiveWidth(view)) * pixelStride;
}

bool byteRangeFits(
  const BufferView& view,
  std::size_t channels,
  std::uint32_t width,
  std::uint32_t height
) {
  if (width == 0 || height == 0) {
    return true;
  }
  const std::size_t sampleSize = sampleBytes(view.format.sampleStorage);
  const std::size_t pixelStride = pixelStrideBytes(view);
  const std::size_t rowStride = rowStrideBytes(view);
  const std::size_t pixelBytes = channels * sampleSize;
  if (pixelStride < pixelBytes) {
    return false;
  }
  if (static_cast<std::size_t>(width - 1) > (std::numeric_limits<std::size_t>::max() / pixelStride)) {
    return false;
  }
  const std::size_t rowBytes = static_cast<std::size_t>(width - 1) * pixelStride + pixelBytes;
  if (rowStride < rowBytes) {
    return false;
  }
  if (static_cast<std::size_t>(height - 1) > (std::numeric_limits<std::size_t>::max() / rowStride)) {
    return false;
  }
  if (static_cast<std::size_t>(effectiveY(view)) > (std::numeric_limits<std::size_t>::max() / rowStride)) {
    return false;
  }
  const std::size_t yOffset = static_cast<std::size_t>(effectiveY(view)) * rowStride;
  if (static_cast<std::size_t>(effectiveX(view)) > (std::numeric_limits<std::size_t>::max() / pixelStride)) {
    return false;
  }
  const std::size_t xOffset = static_cast<std::size_t>(effectiveX(view)) * pixelStride;
  if (yOffset > std::numeric_limits<std::size_t>::max() - xOffset) {
    return false;
  }
  const std::size_t originOffset = yOffset + xOffset;
  const std::size_t spanBytes = static_cast<std::size_t>(height - 1) * rowStride + rowBytes;
  if (originOffset > std::numeric_limits<std::size_t>::max() - spanBytes) {
    return false;
  }
  const std::size_t required = originOffset + spanBytes;
  return planeByteLength(view, 0) >= required;
}

bool policySupported(const ExecutionPolicy& policy) {
  return
    (policy.executor == ExecutionExecutor::automatic ||
     policy.executor == ExecutionExecutor::scalarCpu ||
     policy.executor == ExecutionExecutor::cpu) &&
    policy.parallelism == ExecutionParallelism::callerOwned &&
    policy.precision == ExecutionPrecision::strict &&
    policy.conformance == ExecutionConformance::reference;
}

ExecutionResult resultFor(
  ExecutionStatus status,
  const TransformProgram& program,
  const ExecutionPolicy& policy,
  std::string reason
) {
  ExecutionResult result;
  result.status = status;
  result.report.executor = policy.executor == ExecutionExecutor::automatic || policy.executor == ExecutionExecutor::cpu
    ? "scalar-cpu"
    : executorToken(policy.executor);
  result.report.conformance = conformanceToken(policy.conformance);
  result.report.transformProgramIdentity = program.identity;
  result.reason = std::move(reason);
  return result;
}

TransformSupport supported() {
  return TransformSupport{ true, TransformSupportDimension::supported, "supported" };
}

TransformSupport unsupported(TransformSupportDimension dimension, std::string reason) {
  return TransformSupport{ false, dimension, std::move(reason) };
}

} // namespace

std::array<double, 3> executeTransformProgramRgb(
  const TransformProgram& program,
  double red,
  double green,
  double blue
) {
  if (program.kind == TransformProgramKind::lutRgb) {
    return executeLutRgbProgram(validateLutRgbProgram(program), red, green, blue);
  }
  const MatrixShaperProgramView view = validateMatrixShaperProgram(program);
  if (view.inputLayout != ChannelLayout::rgb) {
    throw std::invalid_argument("ColorAgent RGB execution requires an RGB transform program");
  }
  std::array<double, 3> value = {
    evaluateToneCurve(view.curves->curves[0], red),
    evaluateToneCurve(view.curves->curves[1], green),
    evaluateToneCurve(view.curves->curves[2], blue)
  };
  value = multiply(view.sourceToPcs->matrix, value);
  return multiply(view.pcsToDestination->matrix, value);
}

std::array<double, 3> executeTransformProgramGray(
  const TransformProgram& program,
  double gray
) {
  const MatrixShaperProgramView view = validateMatrixShaperProgram(program);
  if (view.inputLayout == ChannelLayout::rgb) {
    return executeTransformProgramRgb(program, gray, gray, gray);
  }
  const double value = evaluateToneCurve(view.curves->curves[0], gray);
  return { value, value, value };
}

TransformSupport validateTransformBuffers(
  const TransformProgram& program,
  const BufferView& source,
  const BufferView& destination,
  const ExecutionPolicy& policy
) {
  if (program.kind != TransformProgramKind::matrixShaperGray &&
      program.kind != TransformProgramKind::matrixShaperRgb &&
      program.kind != TransformProgramKind::lutRgb &&
      program.kind != TransformProgramKind::lutPcsToDevice) {
    return unsupported(
      TransformSupportDimension::programTopology,
      "transform program kind is not executable by this backend"
    );
  }

  MatrixShaperProgramView loweredProgram;
  LutRgbProgramView loweredLutProgram;
  PcsToDeviceProgramView loweredDeviceProgram;
  const bool lutProgram = program.kind == TransformProgramKind::lutRgb;
  const bool deviceProgram = program.kind == TransformProgramKind::lutPcsToDevice;
  try {
    if (deviceProgram) {
      loweredDeviceProgram = validatePcsToDeviceProgram(program);
    } else if (lutProgram) {
      loweredLutProgram = validateLutRgbProgram(program);
    } else {
      loweredProgram = validateMatrixShaperProgram(program);
    }
  } catch (const std::invalid_argument& error) {
    return unsupported(TransformSupportDimension::programTopology, error.what());
  }

  if (!policySupported(policy)) {
    return unsupported(
      TransformSupportDimension::executionBackend,
      "execution policy is not supported on this host"
    );
  }
  if (source.resourceKind != BufferResourceKind::cpuPointer ||
      destination.resourceKind != BufferResourceKind::cpuPointer) {
    return unsupported(
      TransformSupportDimension::resourceKind,
      "only CPU pointer BufferView resources execute on hwsbox"
    );
  }
  if (source.format.planar || destination.format.planar || !source.planes.empty() || !destination.planes.empty()) {
    return unsupported(
      TransformSupportDimension::planarLayout,
      "scalar BufferView execution currently supports interleaved CPU planes only"
    );
  }

  const DestinationWriteKind writeKind = destinationWriteKind(program, destination);
  if (writeKind == DestinationWriteKind::unsupported) {
    if (destination.format.channelLayout != program.destination.channelLayout) {
      return unsupported(TransformSupportDimension::channelLayout, "destination BufferView channel layout does not match the compiled destination contract");
    }
    if (destination.format.sampleStorage != program.destination.sampleStorage) {
      return unsupported(TransformSupportDimension::sampleStorage, "destination BufferView sample storage does not match the compiled destination contract");
    }
    if (program.destination.transferEncoding == TransferEncoding::linear) {
      return unsupported(TransformSupportDimension::sampleStorage, "linear TransformProgram output currently supports f32 and f64 storage");
    }
    if (program.destination.transferEncoding == TransferEncoding::profileEncoded) {
      return unsupported(TransformSupportDimension::sampleStorage, "profile-encoded TransformProgram output currently supports u8 and u16le storage");
    }
    return unsupported(TransformSupportDimension::transferEncoding, "TransformProgram destination transfer encoding is not executable");
  }

  if (!outputEncodingMatchesDestination(program.destination, program.operations.back())) {
    return unsupported(
      TransformSupportDimension::profileTransform,
      "destination profile output transfer is not executable by this backend"
    );
  }

  const std::uint32_t width = effectiveWidth(source);
  const std::uint32_t height = effectiveHeight(source);
  if (width != effectiveWidth(destination) || height != effectiveHeight(destination)) {
    return unsupported(TransformSupportDimension::bufferShape, "source and destination BufferView dimensions differ");
  }

  const std::size_t sourceChannels = channelCount(source.format.channelLayout);
  const std::size_t destinationChannels = channelCount(destination.format.channelLayout);
  const ChannelLayout inputLayout = (lutProgram || deviceProgram) ? ChannelLayout::rgb : loweredProgram.inputLayout;
  const bool sourceHasColour =
    source.format.channelLayout == inputLayout ||
    (inputLayout == ChannelLayout::rgb && source.format.channelLayout == ChannelLayout::rgba);
  if (sourceChannels == 0 || !sourceHasColour) {
    return unsupported(TransformSupportDimension::channelLayout, "source BufferView channel layout does not match the compiled source contract");
  }
  if (program.destination.channelLayout == ChannelLayout::rgba && source.format.channelLayout != ChannelLayout::rgba) {
    return unsupported(TransformSupportDimension::channelLayout, "ColorAgent RGBA output requires RGBA input so alpha can be copied unchanged");
  }
  if (program.destination.channelLayout == ChannelLayout::rgb && source.format.channelLayout == ChannelLayout::rgba) {
    return unsupported(TransformSupportDimension::channelLayout, "ColorAgent rejects RGBA to RGB channel removal; the caller owns alpha adaptation");
  }
  if (program.destination.channelLayout == ChannelLayout::cmyk && source.format.channelLayout != ChannelLayout::rgb) {
    return unsupported(TransformSupportDimension::channelLayout, "ColorAgent CMYK output consumes RGB colour channels only; the caller owns alpha adaptation");
  }
  if ((program.destination.channelLayout == ChannelLayout::rgb && destinationChannels != 3) ||
      (program.destination.channelLayout == ChannelLayout::rgba && destinationChannels != 4) ||
      (program.destination.channelLayout == ChannelLayout::cmyk && destinationChannels != 4)) {
    return unsupported(TransformSupportDimension::channelLayout, "destination BufferView channel count does not match the compiled destination contract");
  }

  if (!sourceStorageSupportsBitDepth(source.format.sampleStorage, source.format.bitDepth)) {
    return unsupported(TransformSupportDimension::sampleStorage, "source BufferView bit depth is incompatible with sample storage");
  }
  if (!sourceStorageSupportsBitDepth(destination.format.sampleStorage, destination.format.bitDepth)) {
    return unsupported(TransformSupportDimension::sampleStorage, "destination BufferView bit depth is incompatible with sample storage");
  }
  if (planeData(source, 0) == nullptr || planeData(destination, 0) == nullptr) {
    return unsupported(TransformSupportDimension::bufferShape, "BufferView CPU pointer is null");
  }
  if (!byteRangeFits(source, sourceChannels, width, height) ||
      !byteRangeFits(destination, destinationChannels, width, height)) {
    return unsupported(TransformSupportDimension::bufferShape, "BufferView byte range is too small for dimensions and strides");
  }
  if (source.data == destination.data && !source.inPlaceEligible && !destination.inPlaceEligible) {
    return unsupported(TransformSupportDimension::bufferShape, "in-place BufferView execution was not declared eligible");
  }

  return supported();
}

ExecutionResult executeTransformProgram(
  const TransformProgram& program,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy
) {
  const TransformSupport support = validateTransformBuffers(program, source, destination, policy);
  if (!support.supported) {
    const ExecutionStatus status =
      support.dimension == TransformSupportDimension::bufferShape ||
      support.dimension == TransformSupportDimension::channelLayout ||
      support.dimension == TransformSupportDimension::sampleStorage
      ? ExecutionStatus::invalidBuffer
      : ExecutionStatus::unsupported;
    return resultFor(status, program, policy, support.reason);
  }

  MatrixShaperProgramView loweredProgram;
  LutRgbProgramView loweredLutProgram;
  PcsToDeviceProgramView loweredDeviceProgram;
  const bool lutProgram = program.kind == TransformProgramKind::lutRgb;
  const bool deviceProgram = program.kind == TransformProgramKind::lutPcsToDevice;
  try {
    if (deviceProgram) {
      loweredDeviceProgram = validatePcsToDeviceProgram(program);
    } else if (lutProgram) {
      loweredLutProgram = validateLutRgbProgram(program);
    } else {
      loweredProgram = validateMatrixShaperProgram(program);
    }
  } catch (const std::invalid_argument& error) {
    return resultFor(ExecutionStatus::unsupported, program, policy, error.what());
  }

  const std::uint32_t width = effectiveWidth(source);
  const std::uint32_t height = effectiveHeight(source);

  const bool copyAlpha = source.format.channelLayout == ChannelLayout::rgba &&
    destination.format.channelLayout == ChannelLayout::rgba;

  std::byte* sourceBase = planeData(source, 0);
  std::byte* destinationBase = planeData(destination, 0);
  const std::size_t sourcePixelStride = pixelStrideBytes(source);
  const std::size_t sourceRowStride = rowStrideBytes(source);
  const std::size_t destinationPixelStride = pixelStrideBytes(destination);
  const std::size_t destinationRowStride = rowStrideBytes(destination);
  const std::size_t sourceSampleSize = sampleBytes(source.format.sampleStorage);
  sourceBase +=
    static_cast<std::size_t>(effectiveY(source)) * sourceRowStride +
    static_cast<std::size_t>(effectiveX(source)) * sourcePixelStride;
  destinationBase +=
    static_cast<std::size_t>(effectiveY(destination)) * destinationRowStride +
    static_cast<std::size_t>(effectiveX(destination)) * destinationPixelStride;

  try {
    for (std::uint32_t y = 0; y < height; ++y) {
      std::byte* sourceRow = sourceBase + static_cast<std::size_t>(y) * sourceRowStride;
      std::byte* destinationRow = destinationBase + static_cast<std::size_t>(y) * destinationRowStride;
      for (std::uint32_t x = 0; x < width; ++x) {
        const std::byte* sourcePixel = sourceRow + static_cast<std::size_t>(x) * sourcePixelStride;
        std::byte* destinationPixel = destinationRow + static_cast<std::size_t>(x) * destinationPixelStride;
        const std::size_t destinationSampleSize = sampleBytes(destination.format.sampleStorage);
        if (deviceProgram) {
          const std::array<double, 4> cmyk = executePcsToDeviceProgram(
            loweredDeviceProgram,
            readSample(sourcePixel, source.format.sampleStorage, source.format.bitDepth),
            readSample(sourcePixel + sourceSampleSize, source.format.sampleStorage, source.format.bitDepth),
            readSample(sourcePixel + sourceSampleSize * 2, source.format.sampleStorage, source.format.bitDepth)
          );
          for (std::size_t channel = 0; channel < cmyk.size(); ++channel) {
            const double encoded = encodeDestinationSample(program, cmyk[channel], channel);
            writeNormalizedSample(
              destinationPixel + destinationSampleSize * channel,
              destination.format.sampleStorage,
              destination.format.bitDepth,
              encoded
            );
          }
          continue;
        }
        std::array<double, 3> rgb;
        if (loweredProgram.inputLayout == ChannelLayout::gray) {
          const double gray =
            evaluateToneCurve(loweredProgram.curves->curves[0], readSample(sourcePixel, source.format.sampleStorage, source.format.bitDepth));
          rgb = { gray, gray, gray };
        } else if (lutProgram) {
          rgb = executeLutRgbProgram(
            loweredLutProgram,
            readSample(sourcePixel, source.format.sampleStorage, source.format.bitDepth),
            readSample(sourcePixel + sourceSampleSize, source.format.sampleStorage, source.format.bitDepth),
            readSample(sourcePixel + sourceSampleSize * 2, source.format.sampleStorage, source.format.bitDepth)
          );
        } else {
          rgb = {
            evaluateToneCurve(loweredProgram.curves->curves[0], readSample(sourcePixel, source.format.sampleStorage, source.format.bitDepth)),
            evaluateToneCurve(loweredProgram.curves->curves[1], readSample(sourcePixel + sourceSampleSize, source.format.sampleStorage, source.format.bitDepth)),
            evaluateToneCurve(loweredProgram.curves->curves[2], readSample(sourcePixel + sourceSampleSize * 2, source.format.sampleStorage, source.format.bitDepth))
          };
          rgb = multiply(loweredProgram.sourceToPcs->matrix, rgb);
          rgb = multiply(loweredProgram.pcsToDestination->matrix, rgb);
        }
        for (std::size_t channel = 0; channel < 3; ++channel) {
          const double encoded = encodeDestinationSample(program, rgb[channel], channel);
          writeNormalizedSample(
            destinationPixel + destinationSampleSize * channel,
            destination.format.sampleStorage,
            destination.format.bitDepth,
            encoded
          );
        }
        if (copyAlpha) {
          const double alpha = readSample(
            sourcePixel + sourceSampleSize * 3,
            source.format.sampleStorage,
            source.format.bitDepth
          );
          writeNormalizedSample(
            destinationPixel + destinationSampleSize * 3,
            destination.format.sampleStorage,
            destination.format.bitDepth,
            alpha
          );
        }
      }
    }
  } catch (const std::invalid_argument& error) {
    return resultFor(ExecutionStatus::invalidBuffer, program, policy, error.what());
  }

  return resultFor(ExecutionStatus::ok, program, policy, "executed by scalar CPU reference executor");
}

std::size_t transformProgramOperationCount(const TransformProgram& program) {
  return program.operations.size();
}

std::optional<TransformProgramOperationKind> transformProgramOperationKind(
  const TransformProgram& program,
  std::size_t index
) {
  if (index >= program.operations.size()) {
    return std::nullopt;
  }
  return program.operations[index].kind;
}

bool durableRenderingEligible(const ExecutionPolicy& policy, const ExecutionResult& result) {
  return result.ok() && policy.conformance != ExecutionConformance::implementationDefined;
}

} // namespace ocl::coloragent
