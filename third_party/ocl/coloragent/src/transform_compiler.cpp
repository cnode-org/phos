#include "ocl/coloragent/detail/transform_compiler.hpp"

#include "ocl/digest/digest.hpp"

#include <cmath>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace ocl::coloragent::detail {
namespace {

std::string fixedDecimal(double value, int digits) {
  const double scale = std::pow(10.0, digits);
  double rounded = std::round(value * scale) / scale;
  if (rounded == 0.0) {
    rounded = 0.0;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(digits) << rounded;
  return out.str();
}

std::string serializedMatrix(const Matrix3& matrix) {
  std::string out;
  for (std::size_t index = 0; index < matrix.values.size(); ++index) {
    if (index > 0) {
      out += ",";
    }
    out += fixedDecimal(matrix.values[index], 12);
  }
  return out;
}

std::string_view transferEncodingToken(TransferEncoding encoding) {
  switch (encoding) {
    case TransferEncoding::linear:
      return "linear";
    case TransferEncoding::profileEncoded:
      return "profile-encoded";
  }
  return "unknown";
}

std::string_view channelLayoutToken(ChannelLayout layout) {
  switch (layout) {
    case ChannelLayout::gray:
      return "gray";
    case ChannelLayout::rgb:
      return "rgb";
    case ChannelLayout::rgba:
      return "rgba";
    case ChannelLayout::xyz:
      return "xyz";
    case ChannelLayout::lab:
      return "lab";
    case ChannelLayout::cmyk:
      return "cmyk";
  }
  return "unknown";
}

std::string_view sampleStorageToken(SampleStorage storage) {
  switch (storage) {
    case SampleStorage::u8:
      return "u8";
    case SampleStorage::u16le:
      return "u16le";
    case SampleStorage::f32:
      return "f32";
    case SampleStorage::f64:
      return "f64";
  }
  return "unknown";
}

std::vector<std::uint8_t> bytesOf(std::string_view value) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(value.data());
  return std::vector<std::uint8_t>(data, data + value.size());
}

std::array<ToneCurveInfo, 4> curves4(const std::array<ToneCurveInfo, 3>& curves) {
  std::array<ToneCurveInfo, 4> out{};
  out[0] = curves[0];
  out[1] = curves[1];
  out[2] = curves[2];
  return out;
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

void setStageContract(
  TransformProgramOperation& operation,
  ChannelLayout input,
  ChannelLayout output
) {
  operation.inputChannelLayout = input;
  operation.outputChannelLayout = output;
  operation.inputChannelCount = channelCount(input);
  operation.outputChannelCount = channelCount(output);
}

std::optional<std::string> outputTransferFunction(
  std::string_view profile,
  TransferEncoding encoding
) {
  if (encoding == TransferEncoding::linear) {
    return std::string("linear");
  }
  const std::string canonical = canonicalProfileToken(profile);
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

} // namespace

std::shared_ptr<const TransformProgram> buildMatrixShaperTransformProgram(
  const MatrixShaperTransformProgramBuildRequest& request
) {
  if (!request.plan) {
    return {};
  }
  const ColorTransformPlan& plan = *request.plan;

  TransformProgram program;
  program.sourceProfileIdentity = request.sourceProfileIdentity;
  program.destination = plan.destination;
  program.renderingIntent = plan.renderingIntent;
  program.blackPointCompensation = plan.blackPointCompensation;

  const auto transferFunction =
    outputTransferFunction(plan.destination.profile, plan.destination.transferEncoding);
  if (!transferFunction) {
    return {};
  }

  std::ostringstream serialized;
  serialized
    << "coloragent-transform-program@0\n"
    << plan.identityInput;

  if (request.gray) {
    program.kind = TransformProgramKind::matrixShaperGray;
    TransformProgramOperation curves;
    curves.kind = TransformProgramOperationKind::inputTransferCurves;
    curves.stageRole = TransformProgramStageRole::sourceTransferCurves;
    curves.label = "gray-kTRC";
    setStageContract(curves, ChannelLayout::gray, ChannelLayout::gray);
    curves.curves[0] = request.grayCurve;
    program.operations.push_back(std::move(curves));

    TransformProgramOperation neutral;
    neutral.kind = TransformProgramOperationKind::grayToRgbNeutral;
    neutral.stageRole = TransformProgramStageRole::grayToRgbNeutral;
    neutral.label = "gray-to-neutral-rgb";
    setStageContract(neutral, ChannelLayout::gray, ChannelLayout::rgb);
    program.operations.push_back(std::move(neutral));

    serialized
      << "program_kind=matrix-shaper-gray\n"
      << "op0=input-transfer-curves:gray:kTRC=" << request.grayCurveToken << "\n"
      << "op1=gray-to-neutral-rgb\n";
  } else {
    program.kind = TransformProgramKind::matrixShaperRgb;

    TransformProgramOperation curves;
    curves.kind = TransformProgramOperationKind::inputTransferCurves;
    curves.stageRole = TransformProgramStageRole::sourceTransferCurves;
    curves.label = "rgb-rTRC-gTRC-bTRC";
    setStageContract(curves, ChannelLayout::rgb, ChannelLayout::rgb);
    curves.curves = curves4(request.rgbCurves);
    program.operations.push_back(std::move(curves));

    TransformProgramOperation sourceToPcs;
    sourceToPcs.kind = TransformProgramOperationKind::sourceToPcsD50Matrix;
    sourceToPcs.stageRole = TransformProgramStageRole::sourceToPcsD50Matrix;
    sourceToPcs.label = "source-rgb-to-pcs-d50-xyz";
    setStageContract(sourceToPcs, ChannelLayout::rgb, ChannelLayout::xyz);
    sourceToPcs.matrix = request.sourceToPcsD50;
    program.operations.push_back(std::move(sourceToPcs));

    TransformProgramOperation pcsToDestination;
    pcsToDestination.kind = TransformProgramOperationKind::pcsD50ToDestinationMatrix;
    pcsToDestination.stageRole = TransformProgramStageRole::pcsD50ToDestinationMatrix;
    pcsToDestination.label = "pcs-d50-xyz-to-destination-rgb";
    setStageContract(pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb);
    pcsToDestination.matrix = request.pcsD50ToDestination;
    program.operations.push_back(std::move(pcsToDestination));

    serialized
      << "program_kind=matrix-shaper-rgb\n"
      << "op0=input-transfer-curves:rgb:rTRC=" << request.rgbCurveTokens[0]
      << ";gTRC=" << request.rgbCurveTokens[1]
      << ";bTRC=" << request.rgbCurveTokens[2] << "\n"
      << "op1=source-to-pcs-d50-matrix:" << serializedMatrix(request.sourceToPcsD50) << "\n"
      << "op2=pcs-d50-to-destination-matrix:" << serializedMatrix(request.pcsD50ToDestination) << "\n";
  }

  TransformProgramOperation output;
  output.kind = TransformProgramOperationKind::outputEncoding;
  output.stageRole = TransformProgramStageRole::outputEncoding;
  output.label = "destination-output-encoding";
  setStageContract(output, plan.destination.channelLayout, plan.destination.channelLayout);
  output.transferEncoding = plan.destination.transferEncoding;
  output.transferFunction = std::string(*transferFunction);
  program.operations.push_back(std::move(output));
  serialized
    << "op" << (program.operations.size() - 1) << "=output-encoding:"
    << "transfer=" << transferEncodingToken(plan.destination.transferEncoding)
    << ";function=" << program.operations.back().transferFunction
    << ";channels=" << channelLayoutToken(plan.destination.channelLayout)
    << ";storage=" << sampleStorageToken(plan.destination.sampleStorage) << "\n";

  program.serialized = serialized.str();
  const std::vector<std::uint8_t> serializedBytes = bytesOf(program.serialized);
  program.identity = ocl::digest::blake3PrefixedBase58b12("tpg", serializedBytes);
  return std::make_shared<const TransformProgram>(std::move(program));
}

} // namespace ocl::coloragent::detail
